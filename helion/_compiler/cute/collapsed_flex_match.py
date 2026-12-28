"""Matcher for the collapsed attention envelope with a pointwise stage.

The collapsed envelope is the form of ``examples/attention.py`` and of the
attention-gym kernels: a two-axis root grid ``hl.tile([B*H, M])`` over
contiguous ``[B*H, S, D]`` views, a Q tile loaded once per work item, one
static KV loop ``hl.tile(N)`` and an online-softmax step.  The attention
matcher (``analysis.attention_match``) classifies the score transforms it has
a dedicated body for (causal, sliding-window, prefix-LM, ``[B, S]`` document
ids, a per-row KV bound, the additive biases, softcap).  This matcher takes
the kernels it leaves: whatever sits between the QK matmul and the softmax
entry is captured as the pointwise regions of the FlexAttention envelope
(``flex_match._RegionBuilder``), so one mechanism hosts every stage that is
pointwise over the score, the coordinates, lifted host tensors (``hl.load``
inside the stage) and host scalars:

- the final ``where(pred, score, -inf)`` gives the mask region, the rest of
  the stage the score region;
- the coordinates are the kernel's own broadcast index vectors: ``b`` is
  the collapsed batch-head index (``tile_b.index``), ``q_idx`` /
  ``kv_idx`` the query / key positions, and ``h`` is 0;
- the KV walk is derived from the mask region instead of read from
  BlockMask tables (``FlexKvWalk.derived``): the host evaluates the
  predicate over every 128 x 128 tile pair once per version of the tensors
  it reads (``helion.runtime.cute.flash_flex.flex_derived_tables``), so
  tiles no query row sees are skipped and tiles every row sees run the
  plain dense body; every launch compares those tensors on the device
  with the contents the walk was derived from and walks every tile when
  they differ (``FlexDerivedGuard``), so a write the version counter does
  not see is still the mask the kernel computes; a stage without a mask
  walks every tile;
- a mask-only stage's exp2 pass subtracts the row max before it applies
  the softmax's multiplier (``AttentionScorePlan.centre_before_scale``),
  so a row's largest score is at exactly 0 whatever its size, as in the
  kernel's ``qk - m``.

The fused bodies apply the kernel's multipliers to the fp32 product of the
unscaled operands (the peeled multiplier of a mask-only stage in the exp2
pass, a score region's as fp32 multiplies of the region), where the kernel
rounds ``q * scale`` to the operands' dtype before the matmul.  That is
the value the kernel's statements approximate, computed with fewer
roundings, as the dedicated plans compute it; it is not the kernel's bits.
A continuous stage moves with it by that rounding.  A jump of the score
(``where(qk > t, a, b)``, ``qk // 0.1``) would take its other side for the
scores within that rounding of a step, so a stage that makes one, and a
mask that reads the score, is not captured and keeps the generic lowering
(``_score_jump_on_computed_float``).  The kernel's own ``max(m0, qk)``
against a finite sentinel is such a jump too: the kernel is taken only
where the scores cannot move a value of the sentinel's size
(``_score_reach``: a mask, a bounded transform, one bias).  The product
of the unscaled operands also has fp32's range, which bf16 operands can
pass where the kernel's product of the scaled Q does not yet (``q . k``
between 3.4e38 and 3.4e38 / scale): a limit of the fused bodies, which
the dedicated plans have for every bf16 kernel they fuse.

The result is a ``FlexMatch`` (``collapsed=True``) the flex surface and the
flex emitters take like the FlexAttention kernel's, with Q and K/V lengths
that may differ.  A kernel that starts its running max at a finite sentinel
(``-1e30``, as a kernel with a static KV loop over a sparse mask has to) is
reproduced through ``AttentionScorePlan.sentinel_start``, and only such a
kernel is taken.  From a start of ``-inf`` the kernel's statements compute
``-inf - -inf`` on a row whose first KV tile holds no finite score (a mask,
or a score transform that yields ``-inf``): a NaN row, where the fused
bodies compute the softmax of the scores the row does have.
"""

from __future__ import annotations

import dataclasses
import math
import struct
from typing import TYPE_CHECKING

import torch
import torch.fx

from ..fx_side_effects import is_impure_node
from ..inductor_lowering import prepare_added_node_lowering
from ..utils import is_full_slice
from .analysis.match_common import is_neg_inf
from .analysis.match_common import strip_new_var
from .attention_plan import AttentionScorePlan
from .attention_plan import FlexKvWalk
from .attention_plan import FlexRegion
from .flex_match import FLEX_KV_BLOCK
from .flex_match import LOG2E
from .flex_match import FlexMatch
from .flex_match import _capture_regions
from .flex_match import _const_true
from .flex_match import _Ctx
from .flex_match import _host_tensor_name
from .flex_match import _InnerLoop
from .flex_match import _is_call
from .flex_match import _loop_targets
from .flex_match import contiguous_strides
from .flex_match import single_tile_pair_walk_decline

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from ..compile_environment import CompileEnvironment
    from ..device_ir import GraphInfo
    from ..host_function import HostFunction
    from .analysis.attention_match import AttentionCarriedInputs

_aten = torch.ops.aten

# The kernel parameters a derived walk's tables are bound to
# (``FlexKvWalk.derived``), in ``FlexKvWalk`` order.
DERIVED_WALK_TABLE_NAMES = (
    "flash_flex_part_cnt",
    "flash_flex_part_idx",
    "flash_flex_full_cnt",
    "flash_flex_full_idx",
)


def _is_broadcast_index(node: object) -> bool:
    """``x[None, :, None]`` on a device value: a subscript, or the ``hl.load``
    a tile's index vector is subscripted through, whose indices are all
    ``None`` or full slices (the identity per element)."""
    from ...language import memory_ops
    from ...language import view_ops

    if not _is_call(node, memory_ops.load, view_ops.subscript):
        return False
    assert isinstance(node, torch.fx.Node)
    if len(node.args) < 2 or node.kwargs:
        return False
    source, indices = node.args[0], node.args[1]
    if not isinstance(source, torch.fx.Node) or _host_tensor_name(source) is not None:
        return False
    if any(arg is not None for arg in node.args[2:]):
        return False
    return isinstance(indices, (list, tuple)) and all(
        index is None or is_full_slice(index) for index in indices
    )


class _CollapsedCtx(_Ctx):
    """The collapsed envelope's coordinates: the root's ``(tile_b, tile_m)``
    and the KV loop's tile, read off ``tile.index`` under broadcast views.
    Inside the KV loop the root tiles' extents are the sizes of the carried
    Q tile, which resolve to the same block symbols."""

    prefix = "collapsed flex"

    def __init__(
        self,
        graphs: Sequence[GraphInfo],
        b_id: int,
        m_id: int,
        kv_id: int,
        env: CompileEnvironment,
        host: HostFunction,
        reasons: list[str] | None,
    ) -> None:
        # No head axis: -1 names no block.
        super().__init__(graphs, (b_id, -1, m_id), env, host, reasons)
        self.kv_id = kv_id

    def coord_vector(self, graph_id: int, node: object) -> str | None:
        from ...language import tile_ops

        for _ in range(8):
            node = strip_new_var(node)
            if _is_broadcast_index(node):
                assert isinstance(node, torch.fx.Node)
                node = node.args[0]
                continue
            break
        if not _is_call(node, tile_ops.tile_index):
            return None
        assert isinstance(node, torch.fx.Node)
        sym = self.scalar_sym(node.args[0] if node.args else None)
        if sym is None or sym.role != "block" or sym.div != 1 or sym.mod is not None:
            return None
        return self.coord_of_block(sym.block_id)


def _softmax_entry(
    graph: torch.fx.Graph, pv_node: torch.fx.Node
) -> tuple[torch.fx.Node, AttentionCarriedInputs] | None:
    """The score tile that enters the online-softmax chain and the inputs
    that carry the statistics: the one node the chain matches from."""
    from ...language._tracing_ops import _mask_to
    from .analysis.attention_match import _attention_exact_online_softmax_chain

    entries = []
    for node in graph.nodes:
        if not _is_call(node, _aten.amax.default) or not node.args:
            continue
        masked = node.args[0]
        if not _is_call(masked, _mask_to):
            continue
        assert isinstance(masked, torch.fx.Node)
        entry = masked.args[0] if masked.args else None
        if not isinstance(entry, torch.fx.Node):
            continue
        carried = _attention_exact_online_softmax_chain(entry, pv_node)
        if carried is not None:
            entries.append((entry, carried))
    if len(entries) != 1:
        return None
    return entries[0]


def _exact_float_targets() -> frozenset[object]:
    """The operations whose float result the hook computes exactly as the
    kernel does: a load, a literal, a conversion, a shape op, a select."""
    from ...language import memory_ops
    from .flash_score_mod import _LITERAL_TARGETS
    from .flash_score_mod import _SHAPE_OP_TARGETS
    from .flash_score_mod import _WHERE_TARGETS

    return frozenset(
        {
            memory_ops.load,
            torch.ops.prims.convert_element_type.default,
            *_LITERAL_TARGETS,
            *_SHAPE_OP_TARGETS,
            *_WHERE_TARGETS,
        }
    )


def _is_float(node: torch.fx.Node) -> bool:
    value = node.meta.get("val")
    return isinstance(value, torch.SymFloat) or (
        isinstance(value, torch.Tensor) and value.dtype.is_floating_point
    )


def _score_placeholder(region: FlexRegion) -> torch.fx.Node:
    """The QK score a region reads: its first placeholder."""
    return next(node for node in region.graph.nodes if node.op == "placeholder")


def _mask_float_operation(region: FlexRegion) -> str | None:
    """The first node of a mask region that computes a float, or None.

    A predicate decides what a row attends, so its value at a threshold has
    to be the kernel's.  Integers and booleans have one result per
    operation.  Floats are compared, selected, loaded, converted and
    written as literals exactly.  Whatever else produces one (arithmetic,
    a remainder, ``tanh``) the hook lowers mostly with the backend's own
    lowering (``tanh`` too, ``AttentionScorePlan.kernel_math``; a
    remainder, a sign and the roundings with helpers of its own), in
    another expression than the generic lowering's, and nothing holds the
    two to the same last bit (a contraction, an order of operations),
    which a threshold would turn into another set of keys.  The decline
    is conservative: a stage with
    such a predicate keeps the generic lowering, which computes it as
    written."""
    exact = _exact_float_targets()
    for node in region.graph.nodes:
        if node.op == "call_function" and node.target not in exact and _is_float(node):
            return node.name
    return None


def _score_jump_on_computed_float(region: FlexRegion) -> str | None:
    """The first node of a score region that makes a jump of a float the
    hook computed (the QK score among them), or None.

    A score region is float math, which the hook lowers mostly with the
    backend's own lowering (``tanh`` too, ``AttentionScorePlan.kernel_math``;
    a remainder, a sign and the roundings with helpers of its own).  That
    is the stage's value wherever the stage is continuous, to the last
    bits that another
    expression of the same operations can differ in.  A jump (a
    comparison, a logical op, a ``where`` condition, a sign, a rounding, a
    remainder or floor division, a conversion to an integer: anything that
    makes a boolean or an integer of a float, and the roundings that keep
    it one) turns such a difference into another branch, so it may only
    read floats the hook has exactly: a load, a literal, and conversions,
    shape ops and selects of those
    (``torch.where(torch.tanh(t[kv_idx]) > 0, qk, -inf) * 1.5`` is a mask
    in a score region).  The QK score is not one of them: the bodies scale
    the fp32 product of the unscaled operands where the kernel rounds
    ``q * scale`` to the operands' dtype first (module docstring), a
    difference of about ``2**-11`` of the score for fp16, far more than a
    last bit.  The decline is conservative: a stage with such a jump keeps
    the generic lowering."""
    from .flash_score_mod import _FLOORDIV_TARGETS
    from .flash_score_mod import _FMOD_TARGETS
    from .flash_score_mod import _REMAINDER_TARGETS
    from .flash_score_mod import _UNARY_MATH_TARGETS
    from .flash_score_mod import _WHERE_TARGETS

    exact = _exact_float_targets()
    # Jumps with a float result; whatever turns a float into a boolean or
    # an integer (a comparison, a logical op, a conversion) is one too.
    float_jumps = {
        *_FLOORDIV_TARGETS,
        *_FMOD_TARGETS,
        *_REMAINDER_TARGETS,
        *_UNARY_MATH_TARGETS,
        _aten.floor.default,
        _aten.sign.default,
    }
    # Nodes whose value depends on a float the hook computed: the score
    # (the region's first placeholder) and whatever is made of it.
    computed: set[torch.fx.Node] = {_score_placeholder(region)}
    for node in region.graph.nodes:
        if node.op != "call_function":
            continue
        inputs = [arg for arg in node.all_input_nodes if arg in computed]
        if node.target in _WHERE_TARGETS:
            if node.args[0] in computed:
                return node.name
        elif inputs and (node.target in float_jumps or not _is_float(node)):
            return node.name
        if inputs or (node.target not in exact and _is_float(node)):
            computed.add(node)
    return None


def _with_scaled_score(region: FlexRegion, scale: float) -> FlexRegion:
    """``region`` reading ``score * scale`` wherever it read its score
    placeholder: the collapsed kernel scales Q ahead of the matmul, the flex
    bodies hand the hook the raw ``Q @ K^T`` (the score region owns the
    multiply, as it does for the FlexAttention kernel's ``qk * scale``)."""
    graph = region.graph
    placeholders = [node for node in graph.nodes if node.op == "placeholder"]
    score = placeholders[0]
    if not score.users:
        return region
    with graph.inserting_after(placeholders[-1]):
        scaled = graph.call_function(_aten.mul.Tensor, (score, scale))
    scaled.meta["val"] = score.meta.get("val")
    for node in graph.nodes:
        if "location" in node.meta:
            # The multiply belongs to the kernel's first stage statement.
            scaled.meta["location"] = node.meta["location"]
            break
    score.replace_all_uses_with(scaled)
    scaled.args = (score, scale)
    graph.lint()
    _prepare_added_multiply(graph, scaled)
    return FlexRegion(graph, scaled if region.output is score else region.output)


def _prepare_added_multiply(graph: torch.fx.Graph, node: torch.fx.Node) -> None:
    """The lowering of the one node this matcher adds to a region. Without
    it the hook prepares the whole region again when it renders
    (``flash_score_mod._ensure_lowerings``), outside the bind's
    ``patch_inductor_lowerings``, and the stage's other nodes lose the
    lowerings the kernel's statements have: a float ``//`` would be
    ``floor(x / y)`` in the hook and eager's CUDA kernel in the generic
    lowering of the same stage. (A region built without lowerings, by a
    test or a harness, has no location for the node and is prepared whole.)"""
    if "location" in node.meta:
        prepare_added_node_lowering(graph, node)


# Interval arithmetic in fp32, as the bodies evaluate a score region.  An
# interval is ``(low, high)`` of fp32 values.  A rounded operation (``+``,
# ``-``, ``*``) of fp32 operands is the rounding of the exact result, which
# is monotone, so its interval is the exact endpoints rounded to fp32 and
# moved one more fp32 step outward (for the endpoint's own rounding).  The
# transcendental functions are approximations on the device: their interval
# is widened by ``_FN_SLACK`` of its magnitude.
_FN_SLACK = 2.0**-12
_UNKNOWN = (-math.inf, math.inf)


def _fp32(value: float) -> float:
    """``value`` rounded to fp32 (an infinity past its range)."""
    if math.isinf(value):
        return value
    try:
        return struct.unpack("f", struct.pack("f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def _fp32_step(value: float, *, up: bool) -> float:
    """The fp32 neighbour of the fp32 ``value`` toward ``+inf`` (``up``) or
    ``-inf``; an infinity stays."""
    if math.isinf(value):
        return value
    if value == 0.0:
        return math.copysign(2.0**-149, 1.0 if up else -1.0)
    (bits,) = struct.unpack("I", struct.pack("f", value))
    # The magnitude grows with the bits, whatever the sign.
    bits += 1 if (value > 0) == up else -1
    return struct.unpack("f", struct.pack("I", bits))[0]


def _fp32_outward(low: float, high: float) -> tuple[float, float]:
    """``[low, high]`` rounded to fp32 and widened by one fp32 step."""
    if math.isnan(low) or math.isnan(high):
        return _UNKNOWN
    return (_fp32_step(_fp32(low), up=False), _fp32_step(_fp32(high), up=True))


def _widened(low: float, high: float) -> tuple[float, float]:
    """An approximated function's interval: ``_FN_SLACK`` of its magnitude
    (and of 1, for values near 0) outward."""
    return _fp32_outward(
        low - _FN_SLACK * max(1.0, abs(low)), high + _FN_SLACK * max(1.0, abs(high))
    )


def _interval_product(a: float, b: float) -> float:
    return 0.0 if a == 0 or b == 0 else a * b


def _increasing(
    fn: Callable[[float], float], low: float, high: float, domain: float | None
) -> tuple[float, float]:
    """The range over ``[low, high]`` of an increasing ``fn`` that is
    defined above ``domain`` (None: everywhere); unbounded below where the
    interval leaves the domain."""

    def at(x: float) -> float:
        try:
            return fn(x)
        except OverflowError:
            return math.inf

    if domain is None:
        return _widened(at(low), at(high))
    if not high > domain:
        return _UNKNOWN
    return _widened(at(low) if low > domain else -math.inf, at(high))


def _region_ranges(
    region: FlexRegion,
    score: tuple[float, float] = _UNKNOWN,
    *,
    selects: bool = False,
) -> dict[torch.fx.Node, tuple[float, float]]:
    """The interval of every fp32 node of ``region`` whatever its inputs
    hold: interval arithmetic (above) over the ops whose range needs no
    knowledge of the coordinates or the tables (a bounded activation,
    arithmetic with literals, the increasing ``log`` / ``exp`` family),
    with the QK score in ``score``.  ``selects`` adds what ``_score_reach``
    reads beside those: a magnitude, a literal power of a positive base, a
    quotient by a literal, a maximum, a minimum, ``relu`` and the hull of a
    ``where``'s branches.  A node without an entry is unknown."""
    from .flash_score_mod import _WHERE_TARGETS

    ranges: dict[torch.fx.Node, tuple[float, float]] = {}
    if score != _UNKNOWN:
        ranges[_score_placeholder(region)] = score

    def of(arg: object) -> tuple[float, float]:
        if isinstance(arg, torch.fx.Node):
            return ranges.get(arg, _UNKNOWN)
        if isinstance(arg, (int, float)) and not isinstance(arg, bool):
            # A literal is an fp32 constant of the kernel.
            value = _fp32(float(arg))
            return (value, value)
        return _UNKNOWN

    for node in region.graph.nodes:
        if node.op != "call_function" or node.kwargs:
            continue
        value = node.meta.get("val")
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
            # Another dtype rounds elsewhere (bf16 drops a term fp32 keeps).
            continue
        target = node.target
        args = [of(arg) for arg in node.args]
        result = _UNKNOWN
        if target is _aten.sigmoid.default:
            result = _widened(0.0, 1.0)
        elif target is _aten.tanh.default:
            result = _widened(-1.0, 1.0)
        elif target in (_aten.add.Tensor, _aten.add.Scalar) and len(args) == 2:
            result = _fp32_outward(args[0][0] + args[1][0], args[0][1] + args[1][1])
        elif target in (_aten.sub.Tensor, _aten.sub.Scalar) and len(args) == 2:
            result = _fp32_outward(args[0][0] - args[1][1], args[0][1] - args[1][0])
        elif target in (_aten.mul.Tensor, _aten.mul.Scalar) and len(args) == 2:
            products = [_interval_product(a, b) for a in args[0] for b in args[1]]
            result = _fp32_outward(min(products), max(products))
        elif target is _aten.neg.default and len(args) == 1:
            result = (-args[0][1], -args[0][0])
        elif target is _aten.log.default and len(args) == 1:
            result = _increasing(math.log, *args[0], domain=0.0)
        elif target is _aten.log2.default and len(args) == 1:
            result = _increasing(math.log2, *args[0], domain=0.0)
        elif target is _aten.log1p.default and len(args) == 1:
            result = _increasing(math.log1p, *args[0], domain=-1.0)
        elif target is _aten.exp.default and len(args) == 1:
            result = _increasing(math.exp, *args[0], domain=None)
        elif target is _aten.exp2.default and len(args) == 1:
            result = _increasing(lambda x: 2.0**x, *args[0], domain=None)
        elif not selects:
            pass
        elif target is _aten.abs.default and len(args) == 1:
            low, high = args[0]
            nearest = 0.0 if low <= 0.0 <= high else min(abs(low), abs(high))
            result = (nearest, max(abs(low), abs(high)))
        elif target is _aten.pow.Tensor_Scalar and len(args) == 2:
            # A power of a positive base is monotone in the base.
            exponent = node.args[1]
            if isinstance(exponent, (int, float)) and args[0][0] > 0:
                try:
                    ends = [bound ** float(exponent) for bound in args[0]]
                except OverflowError:
                    ends = [math.inf]
                result = _widened(min(ends), max(ends))
        elif target in (_aten.div.Tensor, _aten.div.Scalar) and len(args) == 2:
            divisor = node.args[1]
            if isinstance(divisor, (int, float)) and _fp32(float(divisor)) != 0:
                quotients = [bound / _fp32(float(divisor)) for bound in args[0]]
                result = _fp32_outward(min(quotients), max(quotients))
        elif target in _WHERE_TARGETS and len(args) == 3:
            result = (min(args[1][0], args[2][0]), max(args[1][1], args[2][1]))
        elif target is _aten.maximum.default and len(args) == 2:
            result = (max(args[0][0], args[1][0]), max(args[0][1], args[1][1]))
        elif target is _aten.minimum.default and len(args) == 2:
            result = (min(args[0][0], args[1][0]), min(args[0][1], args[1][1]))
        elif target is _aten.relu.default and len(args) == 1:
            result = (max(args[0][0], 0.0), max(args[0][1], 0.0))
        ranges[node] = result
    return ranges


def _region_lower_bound(region: FlexRegion) -> float:
    """A lower bound of the fp32 value ``region`` produces whatever its
    inputs hold (``_region_ranges``, knowing nothing of the scores, the
    coordinates or the tables).  ``-inf`` when nothing is known."""
    return _region_ranges(region).get(region.output, _UNKNOWN)[0]


def _magnitude(interval: tuple[float, float]) -> float:
    return max(abs(interval[0]), abs(interval[1]))


# The largest part of a stage's value that ``_score_reach`` follows: half the
# spacing of the fp32 values in the top binade.  A part below it cannot carry
# ``t + d`` past the fp32 maximum for a finite ``t``.
_REACH_LIMIT = 2.0**103


def _score_reach(region: FlexRegion | None, score_bound: float) -> float:
    """How far the QK scores can move the fp32 value of a stage that may
    lie at a sentinel: a bound ``R`` such that every element of
    ``region``'s value, for scores of magnitude up to ``score_bound``, is
    one of

    - the same in the kernel's statements and in the hook (the scores do
      not reach it: a table, a coordinate, a literal, a masked ``-inf``);
    - of magnitude at most ``R``;
    - ``fl(t + d)`` with ``t`` a single fp32 value the scores do not
      reach and ``|d| <= R``, or ``fl(c * fl(t + d))`` with a factor ``c``
      the scores do not reach and ``|d| * |c| * 2 <= R``.

    ``inf`` when the stage is not of that form (``region`` None: the score
    itself).  With ``R`` below a sixteenth of an fp32 ulp of a sentinel
    ``m0`` the kernel and the hook, whose scores differ by the rounding of
    ``q * scale``, agree on which side of ``m0`` every element lies: an
    element of magnitude ``R`` is above it; in the third form ``t + d``
    rounds to ``t`` for both when ``t`` is of the sentinel's size (``d`` is
    less than half the spacing of the fp32 values there), and is above the
    sentinel for both otherwise.  No part may come near the fp32 limit on
    the way (``_REACH_LIMIT``): ``t + d`` would overflow for one score and
    not for the other.  A value the stage makes of a bounded one and that
    is not bounded itself, or has lost the forms above, ends the proof for
    the whole stage, whatever follows it: a later factor would hide how
    large it was, and a bounded activation (``tanh(x * 2.0**-100 +
    2.0**28)`` of an ``x`` that overflowed) would return a bounded value
    of another sign.  bf16 scores are not bounded to begin with (their
    product can pass the fp32 maximum, the limit of the bodies that the
    module docstring names).  Such a score may be negated, reshaped and
    made smaller on its way to a bounded activation
    (``log(sigmoid(qk * 0.125) + 1)``); a factor above 1, an addition or
    anything else that could carry it past the fp32 maximum by the
    stage's own arithmetic ends the proof as well.

    The third form holds one addition of a value the scores do not reach.
    A second one does not: ``(qk + t0) + t1`` rounds ``qk + t0`` at the
    size of ``t0``, where the two scores can round apart, and ``t1`` can
    put that difference on a rounding boundary of the sentinel's size.  So
    ``qk * scale + bias`` and ``where(keep, qk + bias, -inf) * 1.5`` have
    a reach, ``qk + t0 + t1`` has none, and ``qk * 2.0**100`` has
    ``2.0**100`` times the score's."""
    from .flash_score_mod import _SHAPE_OP_TARGETS
    from .flash_score_mod import _WHERE_TARGETS

    if region is None:
        return score_bound
    score = _score_placeholder(region)
    ranges = _region_ranges(region, (-score_bound, score_bound), selects=True)
    # ``(shifted, bound)`` of the nodes the scores reach: the first two
    # forms above (False) or the third as well (True).
    lost = (True, math.inf)
    # A score without a bound below the limit (bf16), which the stage has
    # not enlarged: only what interval arithmetic bounds whole, a bounded
    # activation, comes back from it.
    unbounded = (False, math.inf)
    reach: dict[object, tuple[bool, float]] = {
        score: (False, score_bound) if score_bound < _REACH_LIMIT else unbounded
    }

    def size(arg: object) -> float:
        if isinstance(arg, torch.fx.Node):
            return _magnitude(ranges.get(arg, _UNKNOWN))
        if isinstance(arg, (int, float)) and not isinstance(arg, bool):
            return abs(float(arg))
        return math.inf

    for node in region.graph.nodes:
        if node.op != "call_function":
            continue
        if not any(arg in reach for arg in node.all_input_nodes):
            continue
        whole = _magnitude(ranges.get(node, _UNKNOWN))
        if whole < _REACH_LIMIT:
            # Interval arithmetic bounds the value itself.
            reach[node] = (False, whole)
            continue
        target, args = node.target, node.args
        # (From here the node is bounded by its form or not at all.)
        moved = [arg for arg in args if arg in reach]
        result = lost
        if node.kwargs:
            pass
        elif (
            target
            in (_aten.add.Tensor, _aten.add.Scalar, _aten.sub.Tensor, _aten.sub.Scalar)
            and len(args) == 2
            and len(moved) == 1
            and not reach[moved[0]][0]
        ):
            (other,) = (arg for arg in args if arg is not moved[0])
            bound = reach[moved[0]][1]
            # A bounded addend keeps the form; a table makes the third.
            addend = size(other)
            result = (False, bound + addend) if addend < math.inf else (True, bound)
        elif (
            target in (_aten.mul.Tensor, _aten.mul.Scalar)
            and len(args) == 2
            and len(moved) == 1
        ):
            (other,) = (arg for arg in args if arg is not moved[0])
            shifted, bound = reach[moved[0]]
            factor = size(other)
            if factor < math.inf:
                # (Twice: the spacing of the fp32 values at the sentinel's
                # size over the factor, against the sentinel's own.)
                scaled = _interval_product(bound, factor) * (2.0 if shifted else 1.0)
                result = (shifted, scaled)
        elif target in (_aten.div.Tensor, _aten.div.Scalar) and len(args) == 2:
            divisor = args[1]
            if isinstance(divisor, (int, float)) and float(divisor) != 0:
                shifted, bound = reach[args[0]]
                scaled = bound / abs(float(divisor)) * (2.0 if shifted else 1.0)
                result = (shifted, scaled)
        elif target is _aten.neg.default or target in _SHAPE_OP_TARGETS:
            result = reach.get(args[0], lost)
        elif target in (_aten.abs.default, _aten.relu.default):
            if not reach[args[0]][0]:
                result = reach[args[0]]
        elif target in _WHERE_TARGETS and len(args) == 3 and args[0] not in reach:
            branches = [reach.get(arg, (False, 0.0)) for arg in args[1:]]
            result = (
                any(shifted for shifted, _ in branches),
                max(bound for _, bound in branches),
            )
        if not result[1] < _REACH_LIMIT:
            # Of bounded values: the stage's own arithmetic left the proof.
            # Of an unbounded score: only what cannot enlarge it keeps it.
            shrinks = (
                target is _aten.neg.default
                or target in _SHAPE_OP_TARGETS
                or (
                    target in (_aten.mul.Tensor, _aten.mul.Scalar)
                    and len(moved) == 1
                    and all(size(arg) <= 1.0 for arg in args if arg not in reach)
                )
                or (
                    target in (_aten.div.Tensor, _aten.div.Scalar)
                    and isinstance(args[1], (int, float))
                    and abs(float(args[1])) >= 1.0
                )
            )
            if not shrinks or any(reach[arg] != unbounded for arg in moved):
                return math.inf
            result = unbounded
        reach[node] = result
    return reach.get(region.output, (False, 0.0))[1]


def _fp32_ulp(value: float) -> float:
    """The distance from the fp32 magnitude of ``value`` to the next
    smaller fp32 value: the spacing of the fp32 values at ``value`` (half
    of it at a power of two), finite at the fp32 maximum too."""
    magnitude = _fp32(abs(value))
    return magnitude - _fp32_step(magnitude, up=False)


def _with_scaled_output(region: FlexRegion, factor: float) -> FlexRegion:
    """``region`` producing ``factor`` times its fp32 output: the kernel's
    trailing multiply into the softmax's base-2 units (``* log2(e)``) as
    the score region's last node, where the hook rounds it per element as
    the kernel does."""
    graph = region.graph
    (output_node,) = (node for node in graph.nodes if node.op == "output")
    with graph.inserting_before(output_node):
        scaled = graph.call_function(_aten.mul.Tensor, (region.output, factor))
    scaled.meta["val"] = region.output.meta.get("val")
    if "location" in region.output.meta:
        scaled.meta["location"] = region.output.meta["location"]
    output_node.args = (scaled,)
    graph.lint()
    _prepare_added_multiply(graph, scaled)
    return FlexRegion(graph, scaled)


def match_collapsed_flex_envelope(
    graphs: Sequence[GraphInfo],
    root_grid_ids: Sequence[int],
    *,
    env: CompileEnvironment,
    host_function: HostFunction,
    reasons: list[str] | None,
) -> FlexMatch | None:
    """Match a collapsed attention kernel whose stage the attention matcher
    does not classify (module docstring).  ``graphs`` and ``root_grid_ids``
    are ``flex_match.match_flex_envelope``'s."""
    from ...language import memory_ops
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import RootGraphInfo
    from .analysis.attention_match import AttentionSoftmaxPattern
    from .analysis.attention_match import _attention_loop_start_values
    from .analysis.attention_match import _attention_loop_starts_fused
    from .analysis.attention_match import _attention_online_softmax_exp_base
    from .analysis.attention_match import _attention_pv_operands
    from .analysis.attention_match import _attention_softmax_pattern_head_dim
    from .analysis.attention_match import attention_body_operands
    from .cute_flash import _FLASH_OUTPUT_EPILOGUE_IDENTITY
    from .cute_flash import _flash_graph_output_plan_from_graphs
    from .cute_flash import _flash_source_load_node
    from .cute_flash import _flash_supported_io_dtype

    prefix = _CollapsedCtx.prefix

    def decline(reason: str) -> None:
        if reasons is not None:
            reasons.append(f"{prefix}: {reason}")

    if len(root_grid_ids) != 2:
        decline("the root grid must have two axes (b, m)")
        return None
    if env.index_dtype != torch.int32:
        # The hook and the host predicate evaluate int32 coordinates; index
        # arithmetic of another width would wrap elsewhere than the kernel's.
        decline("the kernel's index type is not int32")
        return None
    b_id, m_id = (int(block_id) for block_id in root_grid_ids)
    roots = [info for info in graphs if isinstance(info, RootGraphInfo)]
    loops = [info for info in graphs if isinstance(info, ForLoopGraphInfo)]
    if len(roots) != 1 or len(loops) != 1 or len(graphs) != 2:
        decline("the kernel is not one root and one KV loop")
        return None
    kv_info = loops[0]
    if len(kv_info.block_ids) != 1 or kv_info.block_ids[0] in (b_id, m_id):
        decline("the KV loop is not one tile loop of its own")
        return None
    kv_id = int(kv_info.block_ids[0])
    graph = kv_info.graph
    # A stage the attention matcher classifies keeps its dedicated plan,
    # where that plan takes the loop's starts: it refuses a finite sentinel
    # under a custom literal scale (``_attention_loop_starts_fused``), which
    # the plans here reproduce at any scale.
    classified = _attention_softmax_pattern_head_dim(graph, kv_block_id=kv_id)
    if classified is not None and _attention_loop_starts_fused(
        classified, graphs, kv_info.graph_id
    ):
        decline("the attention matcher classifies the stage")
        return None
    operands = attention_body_operands(graph, kv_block_id=kv_id)
    if operands is None:
        decline("the KV body is not a QK / PV matmul pair")
        return None
    if (
        operands.score_rank != 3
        or operands.k_indices.flattened is not None
        or operands.v_indices.k_major
        or operands.deferred_max is not None
        or operands.score_root is not operands.qk_node
        # (Raw ``q @ k^T`` scores have the ``bmm`` as their root as well,
        # under an implicit scale of 1.0: no scale is on Q.)
        or not operands.pre_dot_scale
    ):
        decline("the KV body is not the bmm form with the scale on Q")
        return None
    if not _flash_supported_io_dtype(operands.io_dtype):
        decline("Q/K/V must be fp16 or bf16")
        return None
    scale = operands.q_scale
    if not isinstance(scale, float) or not scale > 0 or not math.isfinite(scale):
        decline("the softmax scale is not a positive literal")
        return None
    # The fused body computes the softmax step alone: a store, an atomic
    # or any other effect in the KV body would be dropped (the output plan
    # below declines the root's, ``_flash_graphs_have_dropped_effect``).
    for node in graph.nodes:
        if node.op == "call_function" and (
            is_impure_node(node) or _is_call(node, *_loop_targets())
        ):
            decline(f"the KV body has {getattr(node.target, '__name__', node.target)}")
            return None
    entry_match = _softmax_entry(graph, operands.pv_node)
    if entry_match is None:
        decline("cannot find the online-softmax entry")
        return None
    entry, carried = entry_match
    exp_base = _attention_online_softmax_exp_base(entry)
    if exp_base is None:
        decline("the softmax is neither exp nor exp2")
        return None
    base = LOG2E if exp_base == "exp" else 1.0

    # Trailing multiply, mask split and the regions.  The bodies fold the
    # softmax multiplier into the exponent (``fma(score, scale, -max *
    # scale)``), where the kernel rounds ``score * factor`` first; the two
    # agree for the factors of a softmax (``log2(e)`` here, the standard Q
    # scale below), not for a factor that makes the scores large.  Any other
    # trailing multiply stays in the stage, where the hook rounds it as the
    # kernel does.
    trailing_scale = 1.0
    pre_entry: object = strip_new_var(entry)
    if _is_call(pre_entry, _aten.mul.Tensor):
        assert isinstance(pre_entry, torch.fx.Node)
        lhs, rhs = pre_entry.args[:2]
        factor = rhs if isinstance(lhs, torch.fx.Node) else lhs
        tensor = lhs if isinstance(lhs, torch.fx.Node) else rhs
        if (
            isinstance(factor, float)
            and math.isclose(factor, LOG2E, rel_tol=1e-5)
            and isinstance(tensor, torch.fx.Node)
        ):
            trailing_scale = float(factor)
            pre_entry = strip_new_var(tensor)
    mask_pred: object = None
    score_src: object = pre_entry
    if _is_call(pre_entry, _aten.where.self, _aten.where.ScalarOther):
        assert isinstance(pre_entry, torch.fx.Node)
        if len(pre_entry.args) == 3 and is_neg_inf(pre_entry.args[2], allow_full=True):
            mask_pred, score_src = pre_entry.args[0], pre_entry.args[1]
            if _const_true(mask_pred):
                mask_pred = None
    score_src = strip_new_var(score_src)
    score_root = operands.score_root
    scale_peeled = score_src is score_root
    if scale_peeled and mask_pred is None:
        # Dense attention: the attention matcher's (it declined the kernel
        # for another reason, which stands).
        decline("the stage is neither a score transform nor a mask")
        return None
    softmax_scale = 1.0 / math.sqrt(operands.head_dim)
    if scale_peeled and not any(
        math.isclose(scale, standard, rel_tol=1e-5, abs_tol=1e-7)
        for standard in (softmax_scale, softmax_scale * LOG2E)
    ):
        # (The dedicated plans pin the scale the same way.  With a score
        # region the scale is its first multiply, rounded per element.)
        decline("the softmax scale is not 1 / sqrt(head_dim)")
        return None
    ctx = _CollapsedCtx(graphs, b_id, m_id, kv_id, env, host_function, reasons)
    inner = _InnerLoop(
        loop=operands.qk_node,
        graph_id=kv_info.graph_id,
        block_id=kv_id,
        idx_name="",
        idx_value=torch.empty(0),
        idx_index=[],
        block_size=FLEX_KV_BLOCK,
        axis_len=0,
    )
    regions = _capture_regions(
        ctx,
        inner,
        operands.qk_node,
        score_root,
        None if scale_peeled else score_src,
        mask_pred,
    )
    if regions is None:
        return None
    score_region = regions.score
    if score_region is not None:
        jump_node = _score_jump_on_computed_float(score_region)
        if jump_node is not None:
            decline(f"the stage makes a jump of a computed float ({jump_node})")
            return None
        if base != 1.0:
            # ``exp(score - max)`` converts to base 2 after the centring.
            # As the plan's multiplier (``fma(score, log2(e), -max *
            # log2(e))``) the conversion is off by the rounding of ``max *
            # log2(e)``, which a stage's own literals can make large; as a
            # multiply of the region it would round each score where the
            # kernel rounds none.
            decline("a score transform under torch.exp")
            return None
        if scale > 1.0:
            # The kernel's ``q * scale`` can pass the largest value of the
            # operands' dtype (inf scores, a NaN row) where the bodies'
            # product of the unscaled operands is finite.
            decline("a score transform under a Q scale above 1")
            return None
        score_region = _with_scaled_score(score_region, scale)
        if trailing_scale != 1.0:
            # The kernel's own ``* log2(e)`` is the region's last multiply,
            # rounded per element as the kernel rounds it (and not the
            # plan's multiplier, for the reason above).
            value = score_region.output.meta.get("val")
            if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
                decline("the stage's scores are not fp32")
                return None
            score_region = _with_scaled_output(score_region, trailing_scale)
    mask_region = regions.mask
    if mask_region is not None:
        float_node = _mask_float_operation(mask_region)
        if float_node is not None:
            decline(f"the mask predicate computes a float ({float_node})")
            return None
        if _score_placeholder(mask_region).users:
            # (Beside a score region; ``_capture_regions`` declines it for
            # a peeled scale.)  A threshold on a score that is not the
            # kernel's bits, as in ``_score_jump_on_computed_float``.
            decline("the mask predicate reads the score")
            return None
    # Closed world of the body's loads: K, V and the regions' tables.
    k_operand = operands.qk_node.args[1]
    pv_operands = _attention_pv_operands(operands.pv_node)
    assert isinstance(k_operand, torch.fx.Node) and pv_operands is not None
    k_load = _flash_source_load_node(k_operand)
    v_load = _flash_source_load_node(pv_operands[2])
    if k_load is None or v_load is None:
        decline("K/V are not loads")
        return None
    for node in graph.nodes:
        if (
            _is_call(node, memory_ops.load)
            and _host_tensor_name(node.args[0]) is not None
            and node not in (k_load, v_load)
            and node not in regions.load_nodes
        ):
            decline("the KV body loads a tensor outside the regions")
            return None

    # The root: the Q tile, the starts and the output store.
    aux_names = tuple(buffer.name for buffer in regions.aux)
    kv_seq = env.block_sizes[kv_id].size
    if not isinstance(kv_seq, int) or kv_seq <= 0 or kv_seq % FLEX_KV_BLOCK != 0:
        decline("the K/V length is not a static multiple of the KV tile")
        return None
    graph_plan = _flash_graph_output_plan_from_graphs(
        graphs,
        root_block_ids=root_grid_ids,
        kv_block_id=kv_id,
        kv_seq=kv_seq,
        region_aux_names=aux_names,
    )
    if graph_plan is None:
        decline("the root is not the Q tile, the KV loop and the output store")
        return None
    if (
        graph_plan.lse_name is not None
        or graph_plan.output_epilogue != _FLASH_OUTPUT_EPILOGUE_IDENTITY
        or graph_plan.row_epilogue is not None
        or graph_plan.o_batch_heads_split
        or graph_plan.flattened_rows
        or graph_plan.v_k_major
        or graph_plan.v_storage_k_major
    ):
        decline("the root stores more than the normalized output")
        return None
    if set(aux_names) & {
        graph_plan.q_name,
        graph_plan.k_name,
        graph_plan.v_name,
        graph_plan.o_name,
    }:
        decline("a region reads an operand")
        return None
    num_bh, q_seq = graph_plan.batch, graph_plan.seq
    head_dim, head_dim_v = graph_plan.head_dim, graph_plan.value_head_dim
    kv_group = graph_plan.kv_group
    if head_dim != operands.head_dim or head_dim_v != operands.head_dim_v:
        decline("the operands disagree on the head dims")
        return None
    if kv_group != operands.k_indices.kv_group:
        decline("the operands disagree on the GQA divisor")
        return None

    # A mask-only stage's softmax multiplier (the standard one, checked
    # above); a score region owns every multiply.
    qk_scale_log2 = scale * trailing_scale * base if scale_peeled else 1.0
    plan = AttentionScorePlan(
        head_dim=head_dim,
        qk_scale_log2=qk_scale_log2,
        modifiers=(),
        kv_group=kv_group,
        head_dim_v=None if head_dim_v == head_dim else head_dim_v,
        q_seq=q_seq,
        kv_seq=kv_seq,
        kv_walk=None,
        score_region=score_region,
        mask_region=mask_region,
        aux_buffers=regions.aux,
        host_scalars=regions.host_scalars,
        scale_peeled=scale_peeled,
        # A peeled multiplier is applied after the row max is subtracted,
        # so a row's largest score is at exactly 0 whatever the scores'
        # size, as in the kernel's ``qk - m``.  (A score region's
        # multiplier is 1: nothing to round.)
        centre_before_scale=scale_peeled,
        # The stage's float math as the generic lowering computed it.
        kernel_math=True,
    )
    # The starts: ``-inf``, or a sentinel the normalizer reproduces.
    pattern = AttentionSoftmaxPattern(
        score_plan=plan, io_dtype=operands.io_dtype, carried=carried
    )
    # (``sentinel_reproduced``: the plan finishes every row with the kernel's
    # start, ``sentinel_start`` below, so a sentinel is taken at any scale.)
    if not _attention_loop_starts_fused(
        pattern, graphs, kv_info.graph_id, sentinel_reproduced=True
    ):
        decline("the statistics start from values no fused body reproduces")
        return None
    starts = _attention_loop_start_values(pattern, graphs, kv_info.graph_id)
    assert starts is not None
    sentinels: set[tuple[float, float]] = set()
    for start in starts:
        # (``_attention_loop_starts_fused`` proved both constants.)
        assert start.m is not None and start.row_sum is not None
        if start.m != -math.inf:
            sentinels.add((start.m * base, start.row_sum))
    if len(sentinels) > 1 or (sentinels and len(starts) != 1):
        decline("the KV loop is entered from different starts")
        return None
    if not sentinels:
        # A row whose first KV tile holds no finite score (a mask hides it,
        # or the stage's transform gives ``-inf``): the kernel's statements
        # compute ``exp2(-inf - -inf)`` there and the row stays NaN; the
        # fused bodies store the softmax of the row's other scores.
        decline("the running max starts at -inf")
        return None
    sentinel_start = next(iter(sentinels))
    if not sentinel_start[1] > 0:
        # The normalizer reads a row sum of 0 as "no key above the
        # sentinel" (``sentinel_row_sum``); a start sum that is not positive
        # can cancel the body's sum to 0, or below.
        decline("the row sum starts at a value that is not positive")
        return None
    if operands.io_dtype == torch.bfloat16:
        # The bodies accumulate ``P @ V`` on scores below the sentinel too
        # and multiply the result by 0 afterwards (``sentinel_row_sum``).
        # That is the kernel's 0 while the fp32 accumulator is finite,
        # which fp16 values keep it; bf16 values near the fp32 limit can
        # overflow it (NaN where the kernel stores 0). So a bf16 kernel is
        # taken only when no finite score can lie below the sentinel (half
        # of it, for the rounding of the transform).
        lower = -math.inf
        if score_region is not None:
            lower = _region_lower_bound(score_region) * qk_scale_log2
        if not lower >= sentinel_start[0] / 2:
            decline("bf16 scores are not bounded above the sentinel")
            return None
    # The kernel's ``max(m0, score)`` decides whether a row keeps its start,
    # and the bodies' scores are not the kernel's bits (module docstring):
    # a score within that rounding of the sentinel would land on its other
    # side (the softmax of the row in one, 0 in the other).  So the part of
    # a stage's value that the scores move has to be lost in the last place
    # of a value of the sentinel's size (``_score_reach``, a sixteenth of
    # its fp32 ulp).  Then a score at or below the sentinel is one that a
    # table or a literal put there, the same in the kernel and in the
    # hook.  ``-1e30`` holds that for fp16 operands under a mask or with
    # one bias; a sentinel that the scores themselves reach, a stage that
    # amplifies them to it (``qk * 2.0**100``) and one that adds a second
    # table after the first (``qk + t0 + t1``) keep the generic lowering.
    operand_max = float(torch.finfo(operands.io_dtype).max)
    # (``1 + 2**-8``: the kernel's own rounding of ``q * scale``.)
    score_bound = operand_max * operand_max * head_dim * (1.0 + 2.0**-8)
    reach = _interval_product(_score_reach(score_region, score_bound), qk_scale_log2)
    if not (math.isfinite(reach) and reach <= _fp32_ulp(sentinel_start[0]) / 16):
        decline("the scores can reach the sentinel")
        return None

    mask_reads_batch = mask_region is not None and any(
        node.op == "placeholder" and node.target == "b_idx" and node.users
        for node in mask_region.graph.nodes
    )
    trivial = mask_region is None
    walk = FlexKvWalk(
        *DERIVED_WALK_TABLE_NAMES,
        q_block=q_seq if trivial else FLEX_KV_BLOCK,
        kv_block=kv_seq if trivial else FLEX_KV_BLOCK,
        table_batch=num_bh if mask_reads_batch else 1,
        table_heads=1,
        trivial=trivial,
        derived=True,
    )
    plan = dataclasses.replace(plan, kv_walk=walk, sentinel_start=sentinel_start)
    match = FlexMatch(
        plan=plan,
        b_block_id=b_id,
        h_block_id=None,
        q_block_id=m_id,
        kv_block_id=kv_id,
        full_nest=None,
        part_nest=None,
        q_name=graph_plan.q_name,
        k_name=graph_plan.k_name,
        v_name=graph_plan.v_name,
        o_name=graph_plan.o_name,
        lse_name=None,
        lse_log_base=None,
        row_max_name=None,
        batch=num_bh,
        heads=1,
        kv_heads=1,
        q_seq=q_seq,
        kv_seq=kv_seq,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        io_dtype=operands.io_dtype,
        aux_names=aux_names,
        scale_value=scale,
        exp_base=exp_base,
        trailing_scale=trailing_scale,
        q_strides=contiguous_strides((num_bh, 1, q_seq, head_dim)),
        k_strides=contiguous_strides((num_bh, 1, kv_seq, head_dim)),
        v_strides=contiguous_strides((num_bh, 1, kv_seq, head_dim_v)),
        o_strides=contiguous_strides((num_bh, 1, q_seq, head_dim_v)),
        collapsed=True,
    )
    reason = single_tile_pair_walk_decline(match)
    if reason is not None:
        if reasons is not None:
            reasons.append(reason)
        return None
    return match
