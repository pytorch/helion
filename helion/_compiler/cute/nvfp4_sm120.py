"""Native NVFP4 W4A4 ``hl.dot_scaled`` on SM120: the planner of the ``nvfp4`` SM120 block-scaled plan.

It proves the W4A4 contraction of an NVFP4 LLM FFN layer,

    out[m, n] = round((sum_k e2m1(a[m, k]) * sa[m, k // 16] * e2m1(w[n, k]) * sw[n, k // 16]) * g[m] * pts[0])

with plain full-K loads of the packed operands (``uint8 [rows, K / 2]``, two E2M1 values per byte, low nibble
first), per-16 ``float8_e4m3fn`` block scales ``[rows, K / 16]`` (unsigned UE4M3, as ``hl.dot_scaled`` documents
them), a zero FP32 carry, an FP32 row vector ``g`` broadcast along N and a one-element FP32 tensor ``pts``,
multiplied in that order, and at most one rounding to the bf16 / fp16 output.  ``pts`` may also hold one value per
output column, ``pts[col]`` broadcast along M (``* pts[n]`` in place of ``* pts[0]``: a per-output-column
scale, e.g. one per-tensor scale per part of a fused projection such as the attention's qkv, expanded to the
part's rows).
The fused gate_up form computes two such contractions over one activation with the same ``g`` and stores

    gate = round(acc_gate * g[m] * pts_gate), up = round(acc_up * g[m] * pts_up)
    out = round(round(gate / (1 + exp(-gate))) * up)

(``round`` to the output dtype, the rest in FP32), the SiLU written as ``gate / (1 + exp(-gate))``.  Each half's
scale is a one-element ``pts[0]`` (both halves may share it) or one value per output column, ``p[col]`` broadcast
along M (the weight row of its half: a per-row scale of the gate|up weight, split into its halves, the gate
half's rows first, then the up half's).

The block scales follow ``hl.dot_scaled``'s documented semantics: E4M3 scales are unsigned (UE4M3), so a set
sign bit is ignored and a scale counts as its magnitude.  The MMA reads them that way, and the preparation clears
the sign bit when it copies them.

Not planned on SM120 (they keep the generic path, which raises ``BackendUnsupported`` for e2m1 operands): a plain
NVFP4 GEMM whose store only rounds the contraction, a per-tensor scale alone (``(acc * pts[0])``, no ``g``), a
gate_up weight with ``w_up`` stored before ``w_gate``, separately allocated gate / up weights, operands stored as
``torch.float4_e2m1fn_x2`` (the plan takes the packed E2M1 pairs as ``uint8``), an M or N of 1 (batch-1 decode),
a weight read as ``w[:, col]`` from a ``[K / 2, N]`` tensor (the plan reads ``w[col, :].T``), a K that is not a
multiple of 64 (``hl.dot_scaled``'s per-16 groups allow any multiple of 16), an fp32 output (the epilogue stores
bf16 / fp16), a non-flat ``pid_type`` (the SM120 planners launch flat), and a gate_up ``w_gate`` whose base is not
16-byte aligned (a keyed runtime fact: such a call gets its own binding, without the plan).

Both run on the SM120 warp-level block-scaled GEMM (``sm120_block_scaled_plan``) with
``cute.nvgpu.warp.MmaMXF4NVF4Op`` (``mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X``):
the host entry (``sm120_block_scaled_entry``) packs the scales into the blocked layout of the plan workspace, then
runs the GEMM on the operands in place with the row-scale epilogue mode (``Sm120VectorScaleEpilogue``, or
``Sm120RowColumnScaleEpilogue`` for a per-column ``pts``), or with the gate_up mode over one view of
the gate|up weight interleaved by the epilogue's column block.  That view needs ``w_up`` to start ``N / 2`` rows
after ``w_gate`` in one storage: a runtime fact keyed in the bound kernel, so a binding with other storage does not
take the gate_up plan.

``sm120_nvfp4_operands`` is the whole proof short of the launch config; ``expose_nvfp4_sm120`` records it as
``ConfigSpec.cute_sm120_block_scaled_available`` (and the CTA tile K choices as
``ConfigSpec.cute_sm120_block_scaled_tile_k``), which makes ``cute_scaled_mma`` default to this plan on SM120.

The weight's scales may also come pre-blocked, prepared once by the caller (``sm120_prepared_scales``;
``helion.experimental.sm120_prepared.weight_scales`` / ``gate_up_weight_scales`` in place of ``sw[col, :]``): the plan
proves the gather and its GEMM reads the blocked tensor in place, so the per-call preparation copies the
activation's scales alone.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import NamedTuple
from typing import cast

import torch
from torch._subclasses import FakeTensor

from ..compile_environment import CompileEnvironment
from ..compile_environment import RuntimeInputSpecialization
from ..device_function import DeviceFunction
from ..host_function import HostFunction
from ..mxfp8 import unmask_zero_operand
from .block_scaled_config import SM120_TILE
from .block_scaled_config import sm120_nvfp4_tile_k_choices
from .block_scaled_config import sm120_nvfp4_workspace_shape
from .block_scaled_match import both_orders
from .block_scaled_match import broadcast_vector
from .block_scaled_match import covers_output
from .block_scaled_match import full_k_dot
from .block_scaled_match import full_k_scale
from .block_scaled_match import k_contiguous_rows
from .block_scaled_match import sm120_single_store_root
from .block_scaled_match import store_only_root_axes
from .block_scaled_match import store_target
from .block_scaled_match import strip_round
from .block_scaled_match import vector_load
from .block_scaled_mma import _metadata_resolver
from .block_scaled_mma import _nonoverlapping_output
from .fx_matcher import call_node
from .sm120_block_scaled_plan import Sm120BlockScaledPlan
from .sm120_block_scaled_plan import Sm120Operand
from .sm120_block_scaled_plan import bindable_tensors
from .sm120_block_scaled_plan import row_major_output
from .sm120_block_scaled_plan import scale_operand
from .sm120_prepared_scales import BlockedScale
from .sm120_prepared_scales import blocked_scale_load
from .sm120_prepared_scales import proves_blocked_gather

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo

# NVFP4 block scales: E4M3 bytes, one per 16 E2M1 values along K (``uint8`` scales are E8M0 in ``hl.dot_scaled``).
_SCALE_DTYPE = torch.float8_e4m3fn
_GROUP = 16
# The bound-kernel key of the gate_up plan's storage fact (``_gate_up_adjacency``).
_GATE_UP_ADJACENT_KEY = "cute_sm120_nvfp4_gate_up_adjacent"


@dataclasses.dataclass(frozen=True)
class Nvfp4Match:
    graph_id: int
    lhs: torch.Tensor
    rhs: torch.Tensor
    scale_a: torch.Tensor
    scale_b: torch.Tensor
    output: torch.Tensor
    row_scale: torch.Tensor
    pts: torch.Tensor
    m: int
    n: int  # the output width (N / 2 of the gate|up weight in the gate_up form)
    k: int  # E2M1 elements (twice the packed bytes)
    # gate_up form: ``rhs`` / ``scale_b`` are the gate half, these the up half
    rhs_up: torch.Tensor | None = None
    scale_b_up: torch.Tensor | None = None
    # gate_up with a scale per half: ``pts`` scales the gate half, this the up half (each one element, or one value
    # per output column); None when both halves share the one-element ``pts``
    pts_up: torch.Tensor | None = None
    # the weight's scales come pre-blocked (``sm120_prepared_scales``): ``scale_b`` is the 1-D blocked tensor (both
    # halves of a gate|up weight, interleaved; ``scale_b_up`` is then None), read by the GEMM in place
    rhs_blocked: bool = False
    # row-scale form with ``pts`` one value per output column (``pts[col]``: a per-output-column scale, e.g. of
    # a fused projection) rather than one element
    column_pts: bool = False


class _DotOperands(NamedTuple):
    lhs: torch.Tensor
    lhs_row: object
    rhs: torch.Tensor
    rhs_row: object
    scale_a: torch.Tensor
    scale_b: torch.Tensor
    # ``scale_b`` read through an in-kernel gather of a pre-blocked tensor (``scale_b`` is that tensor)
    gather: BlockedScale | None = None


def _dot_operands(dot: torch.fx.Node) -> _DotOperands | None:
    """The operands of a full-K E2M1 x E2M1 ``hl.dot_scaled(a[row, :], sa, "e2m1", w[col, :].T, sw, "e2m1")``
    with E4M3 scales and a zero FP32 carry; ``sw`` may also be a gather of pre-blocked weight scales
    (``sm120_prepared_scales``), which the match proves once the weight's extents are known."""
    operands = full_k_dot(dot, "e2m1")
    if operands is None:
        return None
    lhs, rhs, permuted = operands
    if not permuted or lhs[0].dtype != torch.uint8 or rhs[0].dtype != torch.uint8:
        return None
    sa = full_k_scale(dot.args[1], lhs[1][0], (_SCALE_DTYPE,))
    if sa is None:
        return None
    sb = full_k_scale(dot.args[4], rhs[1][0], (_SCALE_DTYPE,))
    if sb is not None:
        return _DotOperands(lhs[0], lhs[1][0], rhs[0], rhs[1][0], sa, sb)
    gather = blocked_scale_load(dot.args[4])
    if gather is None or gather.tensor.dtype != _SCALE_DTYPE:
        return None
    return _DotOperands(lhs[0], lhs[1][0], rhs[0], rhs[1][0], sa, gather.tensor, gather)


def _scalar_tensor(node: object) -> torch.Tensor | None:
    """``pts[0]``: a load of element 0 of an FP32 tensor."""
    loaded = vector_load(unmask_zero_operand(node))
    return loaded[0] if loaded is not None and loaded[1] == [0] else None


class _ScaledDot(NamedTuple):
    dot: torch.fx.Node
    g: torch.Tensor
    pts: torch.Tensor
    # ``pts[col]`` broadcast along M (one value per output column) rather than ``pts[0]``
    per_column: bool


def _scaled_dot(
    value: object, dots: Sequence[torch.fx.Node], row: object, col: object
) -> _ScaledDot | None:
    """``(dot * g[row][:, None]) * pts[0]`` or ``(dot * g[row][:, None]) * pts[col]`` (``pts[col]`` broadcast along
    M: the bare load or a [1, col tile] view) for one of ``dots``."""
    outer = call_node(value, torch.ops.aten.mul.Tensor, 2)
    if outer is None:
        return None
    for inner_value, factor in both_orders(outer):
        inner = call_node(inner_value, torch.ops.aten.mul.Tensor, 2)
        if inner is None:
            continue
        pts = _scalar_tensor(factor)
        per_column = pts is None
        if per_column:
            pts = broadcast_vector(factor, col, axis=1)
        if pts is None:
            continue
        for dot, vector in both_orders(inner):
            g = broadcast_vector(vector, row, axis=0)
            if dot in dots and g is not None:
                return _ScaledDot(cast("torch.fx.Node", dot), g, pts, per_column)
    return None


def _strip_rounded_float(node: object, dtype: torch.dtype) -> object:
    """``x.to(dtype).to(float32)`` -> x (None otherwise)."""
    inner = strip_round(node, torch.float32)
    return strip_round(inner, dtype) if inner is not None else None


def _silu_gate(node: object, dtype: torch.dtype) -> object:
    """``round(gate / (1 + exp(-gate)))`` in FP32 with ``gate = round(x)`` -> x (None otherwise)."""
    quotient = call_node(
        _strip_rounded_float(node, dtype), torch.ops.aten.div.Tensor, 2
    )
    if quotient is None:
        return None
    gate, denominator = quotient.args
    add = call_node(denominator, torch.ops.aten.add.Tensor, 2)
    if add is None:
        return None
    for one, exp_value in both_orders(add):
        exp = call_node(exp_value, torch.ops.aten.exp.default, 1)
        negated = (
            call_node(exp.args[0], torch.ops.aten.neg.default, 1)
            if exp is not None
            else None
        )
        if (
            type(one) in (int, float)
            and one == 1
            and negated is not None
            and negated.args[0] is gate
        ):
            return _strip_rounded_float(gate, dtype)
    return None


def _epilogues(
    value: object,
    dots: list[torch.fx.Node],
    row: object,
    col: object,
    dtype: torch.dtype,
) -> tuple[_ScaledDot, _ScaledDot | None] | None:
    """The stored value's scaled dots: ``(gate, None)`` for the row-scale form (a per-tensor or per-column ``pts``),
    ``(gate, up)`` for gate_up (one ``g``; each half's scale per tensor or per output column)."""
    rounded = strip_round(value, dtype)
    value = rounded if rounded is not None else value
    if len(dots) == 1:
        scaled = _scaled_dot(value, dots, row, col)
        return (scaled, None) if scaled is not None else None
    product = call_node(value, torch.ops.aten.mul.Tensor, 2)
    if product is None:
        return None
    for act, up_value in both_orders(product):
        gate_value = _silu_gate(act, dtype)
        up_inner = _strip_rounded_float(up_value, dtype)
        if gate_value is None or up_inner is None:
            continue
        gate = _scaled_dot(gate_value, dots, row, col)
        up = _scaled_dot(up_inner, dots, row, col)
        if (
            gate is not None
            and up is not None
            and gate.dot is not up.dot
            and gate.g is up.g
        ):
            return gate, up
    return None


def match_nvfp4_sm120(graphs: Sequence[GraphInfo], ir: DeviceIR) -> Nvfp4Match | None:
    """The row-scale or gate_up NVFP4 contraction of a single-root kernel on an SM120 target, or None."""
    env = CompileEnvironment.current()
    found = sm120_single_store_root(graphs, ir)
    if found is None or len(found[1]) not in (1, 2):
        return None
    root, dots, store = found
    operands = {dot: _dot_operands(dot) for dot in dots}
    gate_ops = operands[dots[0]]
    if gate_ops is None or any(o is None for o in operands.values()):
        return None
    rows = (gate_ops.lhs_row, gate_ops.rhs_row)
    output = store_target(store, rows)
    if output is None:
        return None
    epilogues = _epilogues(store.args[2], dots, *rows, output.dtype)
    if epilogues is None:
        return None
    gate, up = epilogues
    gate_ops = cast("_DotOperands", operands[gate.dot])
    up_ops = operands[up.dot] if up is not None else None
    if up_ops is not None and (
        up_ops.lhs is not gate_ops.lhs
        or up_ops.lhs_row != gate_ops.lhs_row
        or up_ops.scale_a is not gate_ops.scale_a
        or up_ops.rhs_row != gate_ops.rhs_row
    ):
        return None
    axes = store_only_root_axes(root, store, rows, ir)
    if axes is None:
        return None
    resolve = _metadata_resolver(env)
    m, kh = (resolve(s) for s in gate_ops.lhs.shape)
    n, rkh = (resolve(s) for s in gate_ops.rhs.shape)
    if m is None or n is None or kh is None or rkh != kh:
        return None
    k = 2 * kh
    if any(x <= 0 or x >= 1 << 31 for x in (m, n, k)) or k % 64:
        return None
    if not covers_output(output, axes, (m, n), resolve):
        return None
    weights = [gate_ops.rhs]
    scales = [(gate_ops.scale_a, m)]
    dot_ops = [gate_ops] if up_ops is None else [gate_ops, up_ops]
    blocked = gate_ops.gather is not None
    if any((o.gather is not None) != blocked for o in dot_ops):
        return None
    if blocked:
        # Pre-blocked weight scales: one blocked tensor (both halves of a gate|up weight) of the workspace's weight
        # scale extents, each dot's gather proved over every (weight row, group).
        _, np_, kp = sm120_nvfp4_workspace_shape(m, n, k, gate_up=up_ops is not None)
        halves = [None] if up_ops is None else [0, 1]
        if any(
            o.scale_b is not gate_ops.scale_b
            or not proves_blocked_gather(
                cast("BlockedScale", o.gather),
                gate_ops.rhs_row,
                n,
                k // _GROUP,
                (np_, kp // 32),
                half,
            )
            for o, half in zip(dot_ops, halves, strict=True)
        ):
            return None
    else:
        scales.append((gate_ops.scale_b, n))
    if up_ops is not None:
        # One view reads both halves: the up half has the gate half's layout (the binding proves where it starts).
        if tuple(resolve(x) for x in up_ops.rhs.shape) != (n, kh) or tuple(
            map(resolve, up_ops.rhs.stride())
        ) != tuple(map(resolve, gate_ops.rhs.stride())):
            return None
        weights.append(up_ops.rhs)
        if not blocked:
            scales.append((up_ops.scale_b, n))
    for tensor, extent in scales:
        if tuple(resolve(x) for x in tensor.shape) != (extent, k // _GROUP):
            return None
        if any(v is None or v < 0 for v in map(resolve, tensor.stride())):
            return None
    for tensor in (gate_ops.lhs, *weights):
        if not k_contiguous_rows(tuple(resolve(x) for x in tensor.stride()), kh):
            return None
    if tuple(resolve(x) for x in gate.g.shape) != (m,):
        return None
    # A per-tensor scale is one element, a per-column one an [N] vector; both halves share a per-tensor ``pts``
    # (``pts_up`` None) or each scales its own half, and the row-scale form takes either.
    half_scales = [gate] if up is None else [gate, up]
    if any(
        tuple(resolve(x) for x in s.pts.shape) != ((n,) if s.per_column else (1,))
        for s in half_scales
    ):
        return None
    shared = up is None or (
        up.pts is gate.pts and not gate.per_column and not up.per_column
    )
    if not _nonoverlapping_output(output, resolve):
        return None
    return Nvfp4Match(
        root.graph_id,
        gate_ops.lhs,
        gate_ops.rhs,
        gate_ops.scale_a,
        gate_ops.scale_b,
        output,
        gate.g,
        gate.pts,
        m,
        n,
        k,
        rhs_up=up_ops.rhs if up_ops is not None else None,
        scale_b_up=up_ops.scale_b if up_ops is not None and not blocked else None,
        pts_up=None if shared else cast("_ScaledDot", up).pts,
        rhs_blocked=blocked,
        column_pts=up is None and gate.per_column,
    )


def _gate_up_adjacency(values: Sequence[object]) -> bool:
    """Whether ``w_up`` (``values[1]``) starts right after ``w_gate`` (``values[0]``) in one storage with the same
    layout, from a 16-byte aligned base, and neither is a lazily negated view: the gate_up GEMM reads both through
    one TMA view of ``w_gate`` (the launcher would stage an under-aligned ``w_gate`` through a copy of that half
    alone, and refuses a negative view among the launch's tensors, the plan's operands, which ``w_up`` is not:
    it is read through ``w_gate``'s pointer)."""
    gate, up = values
    if (
        not isinstance(gate, torch.Tensor)
        or not isinstance(up, torch.Tensor)
        or isinstance(gate, FakeTensor)
        or isinstance(up, FakeTensor)
        or gate.ndim != 2
    ):
        return False
    return (
        gate.device == up.device
        and gate.dtype == up.dtype
        and gate.shape == up.shape
        and gate.stride() == up.stride()
        and gate.untyped_storage().data_ptr() == up.untyped_storage().data_ptr()
        and up.data_ptr() - gate.data_ptr()
        == gate.size(0) * gate.stride(0) * gate.element_size()
        and gate.data_ptr() % 16 == 0
        and not gate.is_neg()
        and not up.is_neg()
    )


def _gate_up_adjacent(match: Nvfp4Match, *, bound: bool) -> bool:
    """``_gate_up_adjacency`` of the binding's ``w_gate`` / ``w_up`` arguments, keyed in the bound kernel.

    The expose step (``bound=False``) registers the fact, so a call whose storage differs gets its own binding,
    and reads its live value; the planner reads the value the binding recorded."""
    env = CompileEnvironment.current()
    if bound:
        return env.runtime_input_specialization_matches_bound(
            _GATE_UP_ADJACENT_KEY, True
        )
    assert match.rhs_up is not None
    gate = env.tensor_input_source(match.rhs)
    up = env.tensor_input_source(match.rhs_up)
    if gate is None or up is None or gate == up:
        return False
    env.register_runtime_input_specialization(
        _GATE_UP_ADJACENT_KEY,
        RuntimeInputSpecialization(
            sources=(gate, up),
            classifier_identity=(
                "sm120_nvfp4_gate_up_adjacent_v1",
                repr(gate),
                repr(up),
            ),
            classifier=_gate_up_adjacency,
            reusable_tensor_properties=frozenset(("data_ptr", "storage_span")),
        ),
    )
    return _gate_up_adjacency(
        [env.runtime_value_for_tensor(t) for t in (match.rhs, match.rhs_up)]
    )


def sm120_nvfp4_operands(
    match: Nvfp4Match, *, bound: bool = True
) -> tuple[Sm120Operand, ...] | None:
    """The plan's operands (lhs, rhs and, for gate_up, the up half; each from ``sm120_block_scaled_plan.scale_operand``)
    when the SM120 GEMM can run ``match``.

    Adds what the GEMM needs: a bf16 / fp16 output TMA can store, M and N above one, keyed scale strides,
    argument or fresh tensors none of which aliases the output and, for gate_up, whole gate|up pairs per CTA tile
    and the binding's adjacency fact.  ``bound=False`` is the expose step (``mxfp8_sm120.sm120_mxfp8_operands``
    explains the difference)."""
    env = CompileEnvironment.current()
    output = match.output
    if (
        (bound and not env.exact_input_metadata_holds())
        or match.m < 2
        or match.n < 2
        # gate_up: whole gate|up column-block pairs per CTA tile (the epilogue folds each pair into one block)
        or (match.rhs_up is not None and match.n % (SM120_TILE[1] // 2))
        or not row_major_output(output, match.n)
    ):
        return None
    sources = [(match.lhs, match.scale_a), (match.rhs, match.scale_b)]
    if match.rhs_up is not None and not match.rhs_blocked:
        assert match.scale_b_up is not None
        sources.append((match.rhs_up, match.scale_b_up))
    operands: list[Sm120Operand] = []
    # The blocked weight scales are read in place (no preparation address); only the activation's are copied.
    for tensor, scale in sources[:1] if match.rhs_blocked else sources:
        operand = scale_operand(tensor, scale)
        if operand is None:
            return None
        operands.append(operand)
    if match.rhs_blocked:
        weights = [match.rhs] if match.rhs_up is None else [match.rhs, match.rhs_up]
        operands += [Sm120Operand(w, match.scale_b, None) for w in weights]
    inputs = [t for source in sources for t in source]
    if match.rhs_blocked and match.rhs_up is not None:
        # The per-call sources hold ``rhs_up`` already; the blocked ones carry no up-half scale.
        inputs.append(match.rhs_up)
    epilogue = [match.row_scale, match.pts]
    if match.pts_up is not None:
        epilogue.append(match.pts_up)
    if not bindable_tensors([*inputs, *epilogue], output, bound=bound):
        return None
    if match.rhs_up is not None and not _gate_up_adjacent(match, bound=bound):
        return None
    return tuple(operands)


def expose_nvfp4_sm120(device_ir: DeviceIR) -> bool:
    match = match_nvfp4_sm120(device_ir.graphs, device_ir)
    if match is None:
        return False
    env = CompileEnvironment.current()
    spec = env.config_spec
    spec.cute_scaled_mma_available = True
    proved = sm120_nvfp4_operands(match, bound=False) is not None
    spec.cute_sm120_block_scaled_available = proved
    # The generic CuTe ``dot_scaled`` lowering refuses e2m1 operands on every config: a proved kernel searches
    # the native plan alone.
    spec.cute_sm120_block_scaled_native_only = proved
    if proved:
        spec.cute_sm120_block_scaled_tile_k = sm120_nvfp4_tile_k_choices(match.k)
    return True


def _scale_words(scales: Sequence[torch.Tensor]) -> bool:
    """Whether the preparation can move a row's four groups ``4q .. 4q + 3`` of each of ``scales`` as one 32-bit
    word: unit group strides and 4-byte rows, by the strides the binding keyed (``scale_operand`` proved them
    keyed; K % 64 == 0 makes the group count a multiple of four; the launcher stages an under-aligned base,
    ``aligned_inputs``)."""
    env = CompileEnvironment.current()
    for scale in scales:
        row, group = (env.keyed_hint(s) for s in scale.stride())
        if group != 1 or row is None or row % 4:
            return False
    return True


@dataclasses.dataclass(frozen=True, kw_only=True)
class Sm120Nvfp4Plan(Sm120BlockScaledPlan):
    FORMAT: ClassVar[str] = "nvfp4"

    row_scale: torch.Tensor
    pts: torch.Tensor
    # ``cute_scaled_tile_k``: the CTA tile K, in E2M1 elements
    tile_k: int
    # ``_scale_words`` of the scales the preparation copies (lhs, rhs and up; the lhs alone with ``rhs_blocked``): it
    # moves 32-bit words, else bytes
    scale_words: bool
    # gate_up form: the up half of the weight (``n`` is the output width, N / 2)
    rhs_up: Sm120Operand | None = None
    # gate_up with a scale per half (``Nvfp4Match.pts_up``): the up half's, ``pts`` the gate half's
    pts_up: torch.Tensor | None = None
    # ``Nvfp4Match.rhs_blocked``: ``rhs.scale`` is the pre-blocked weight scale tensor (both halves), which the GEMM
    # reads in place; the workspace and the preparation hold the activation's scales only
    rhs_blocked: bool = False
    # ``Nvfp4Match.column_pts``: the row-scale form's ``pts`` holds one value per output column
    column_pts: bool = False

    @property
    def workspace_bytes(self) -> int:
        mp, np_, kp = sm120_nvfp4_workspace_shape(
            self.m, self.n, self.k, gate_up=self.rhs_up is not None
        )
        return (mp if self.rhs_blocked else mp + np_) * kp // 32

    def extra_tensors(self) -> dict[str, torch.Tensor]:
        tensors = {"row_scale": self.row_scale, "pts": self.pts}
        if self.rhs_up is not None and not self.rhs_blocked:
            # ``w_up`` itself is read through ``w_gate``'s view (``_gate_up_adjacency``).
            tensors["rhs_up_scale"] = self.rhs_up.scale
        if self.pts_up is not None:
            tensors["pts_up"] = self.pts_up
        return tensors

    def wrapper_options(self) -> dict[str, object]:
        options: dict[str, object] = {
            "tile_k": self.tile_k,
            "gate_up": self.rhs_up is not None,
            "half_scales": self.pts_up is not None,
            "column_pts": self.column_pts,
            "scale_words": self.scale_words,
            "rhs_blocked": self.rhs_blocked,
        }
        if self.rhs_up is not None and not self.rhs_blocked:
            options["rhs_up_scale_address"] = self.rhs_up.scale_address
        # The launcher stages an under-aligned base through an aligned copy: 32-bit scale loads of the preparation,
        # the GEMM's TMA of pre-blocked weight scales.
        aligned = ("lhs_scale_idx",) if self.scale_words else ()
        if self.rhs_blocked:
            aligned += ("rhs_scale_idx",)
        elif self.scale_words:
            aligned += (
                "rhs_scale_idx",
                *(("rhs_up_scale_idx",) if self.rhs_up is not None else ()),
            )
        if aligned:
            options["aligned_inputs"] = aligned
        return options


def plan_nvfp4_sm120(graphs: Sequence[GraphInfo]) -> Sm120Nvfp4Plan | None:
    """The ``nvfp4`` SM120 plan of a proved row-scale or gate_up contraction under a flat-pid config."""
    df = DeviceFunction.current()
    if df.config.pid_type != "flat":
        return None
    match = match_nvfp4_sm120(graphs, HostFunction.current().device_ir)
    if match is None:
        return None
    operands = sm120_nvfp4_operands(match)
    if operands is None:
        return None
    choices = sm120_nvfp4_tile_k_choices(match.k)
    # An omitted (implicit-default) key takes the first choice, as normalization fills it.
    tile_k = df.config.get("cute_scaled_tile_k", choices[0])
    if type(tile_k) is not int or tile_k not in choices:
        return None
    return Sm120Nvfp4Plan(
        root_graph_id=match.graph_id,
        lhs=operands[0],
        rhs=operands[1],
        output=match.output,
        m=match.m,
        n=match.n,
        k=match.k,
        num_sm=CompileEnvironment.current().config_spec.num_sm or 1,
        row_scale=match.row_scale,
        pts=match.pts,
        tile_k=tile_k,
        scale_words=_scale_words(
            [operand.scale for operand in operands[: 1 if match.rhs_blocked else None]]
        ),
        rhs_up=operands[2] if len(operands) == 3 else None,
        pts_up=match.pts_up,
        rhs_blocked=match.rhs_blocked,
        column_pts=match.column_pts,
    )
