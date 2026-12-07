"""Native W4A8 (NVFP4 weight x MXFP8 activation) ``hl.dot_scaled`` on SM120: the planner of the ``w4a8`` plan.

It proves the full-K form of a W4A8 GEMM whose packed NVFP4 weight is decoded to MXFP8 in the kernel (the
attention projections of an NVFP4 LLM):

    W8[n, k], e[n, k // 32] = decode(qdata[n, :], scale[n, :])      (NVFP4 -> MXFP8)
        e  = ceil_log2(max(s16[2g], s16[2g + 1]) * (6 / 448)), clamped to [-127, 127]
        W8 = e4m3(fp16(e2m1(qdata) * fp16(s16 * 2^-e)))
    out[m, n] = round((sum_k e4m3(a[m, k]) * 2^(sa[m, k // 32] - 127) * W8[n, k] * 2^e[n, k // 32]) * cs[n])

with ``a`` E4M3 codes (``float8_e4m3fn``, or their ``uint8`` bit patterns, bare or viewed as float8) loaded full-K,
UE8M0 activation scales ``sa`` (``uint8`` or ``float8_e8m0fnu`` ``[M, K / 32]``), the packed E2M1 weight ``qdata``
(``uint8 [N, K / 2]``, low nibble first), its per-16 E4M3 scales ``scale`` (``uint8 [N, K / 16]``), a zero FP32 carry,
an FP32 column vector ``cs`` broadcast along M and at most one rounding to the bf16 / fp16 output.  The weight-decode
subgraph feeding the RHS operand and its scale must be ``decode_nvfp4_weight``'s, op for op (``_decode_operands``),
reading only the two full-K weight loads ``qdata[col, :]`` and ``scale[col, :]``: decode the weight with that
function to take the plan (``from helion.experimental._w4a8_decode import decode_nvfp4_weight``, as an integration's
kernels can; a private module, not public API, importable without Helion's test dependencies;
``helion._testing.w4a8_mx`` re-exports it).

The plan runs on the SM120 warp-level block-scaled GEMM (``sm120_block_scaled_plan``) with
``cute.nvgpu.warp.MmaMXF8Op``: the host entry (``sm120_block_scaled_entry``) launches one preparation kernel that
writes the activation scales into the blocked layout of the plan workspace and decodes the weight, with the same
arithmetic, into an E4M3 [N, K] workspace operand and its blocked UE8M0 scales; then the GEMM with the column-scale
epilogue mode (``Sm120ColumnScaleEpilogue``).  Its knobs: ``cute_w4a8_decode`` chooses the preparation's decode,
``cute_sm120_swizzle`` / ``cute_sm120_raster_m`` the GEMM's tile schedule (``block_scaled_config.SM120_W4A8_CHOICES``)
and the generic ``cute_pdl`` its programmatic launch; the plan carries their canonical values.

``sm120_w4a8_operands`` is the whole proof short of the launch config; ``expose_w4a8_sm120`` records it as
``ConfigSpec.cute_sm120_block_scaled_available``, which makes ``cute_scaled_mma`` default to this plan on SM120.

The weight may also come decoded once by the caller ("convert once", ``helion.experimental.sm120_prepared``): an E4M3
[N, K] weight loaded full-K, ``weight[col, :]``, with its UE8M0 group scales read through a gather of their
pre-blocked layout (``sm120_prepared_scales``), byte for byte what the decode would write.  The plan then runs the
same GEMM on the caller's tensors in place and the pre-pass copies the activation scales alone
(``ConfigSpec.cute_sm120_w4a8_predecoded``: no decode knob).
"""

from __future__ import annotations

import dataclasses
from itertools import starmap
import logging
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import NamedTuple
from typing import cast

import torch

from ...language import _tracing_ops
from ...language.inline_asm_ops import inline_asm_elementwise
from ...language.view_ops import join
from ..compile_environment import CompileEnvironment
from ..device_function import DeviceFunction
from ..host_function import HostFunction
from ..indexing_strategy import subscript_tile_info
from ..mxfp8 import tile_load as _tile_load
from ..mxfp8 import unmask_zero_operand
from .analysis.match_common import MatchFailure
from .block_scaled_config import SM120_W4A8_CHOICES
from .block_scaled_config import W4A8_GROUP_RATIO
from .block_scaled_config import canonicalize_sm120_w4a8_config
from .block_scaled_config import w4a8_workspace_layout
from .block_scaled_config import w4a8_workspace_shape
from .block_scaled_match import both_orders
from .block_scaled_match import broadcast_vector
from .block_scaled_match import covers_output
from .block_scaled_match import full_k_scale
from .block_scaled_match import is_fp32_scaled_dot
from .block_scaled_match import k_contiguous_rows
from .block_scaled_match import sm120_single_store_root
from .block_scaled_match import store_only_root_axes
from .block_scaled_match import store_target
from .block_scaled_match import strip_round
from .block_scaled_mma import _metadata_resolver
from .block_scaled_mma import _nonoverlapping_output
from .fx_matcher import call_node
from .fx_matcher import node_calling
from .fx_matcher import operand
from .fx_matcher import require_same
from .fx_matcher import same_constant
from .fx_matcher import through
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

log = logging.getLogger(__name__)

_aten = torch.ops.aten
_convert = torch.ops.prims.convert_element_type.default
# What ``decode_nvfp4_weight`` must compute, pinned on the plan's side rather than read from the decode's module: the
# preparation's CuTe decode forms (``sm120_block_scaled_entry._W4A8_GROUP_SCALE``, ``_w4a8_group_decode`` and
# ``_w4a8_half_group_decode`` with its PTX row ``ptx.scale_e2m1x8_to_e4m3x8``) compute with ``W4A8_GROUP_RATIO`` and
# decode E2M1 as this conversion does, so a change of the source decode fails the match
# (``test_canonical_kernel_takes_the_native_plan``) until the CuTe decode forms are changed with it.
_E2M1X2_TO_F16X2 = "{ .reg .b8 tmp,z1,z2,z3; mov.b32 {tmp,z1,z2,z3}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }"


class _Rows:
    """The ``rows`` argument of ``decode_nvfp4_weight``: the one ``_get_symnode`` every reshape of the decode starts
    with (``_decode`` checks that it is the column tile's block size)."""

    def __init__(self) -> None:
        self.node: torch.fx.Node | None = None

    def reshape(self, value: object, tail: tuple[int, ...], what: str) -> object:
        """``x`` of ``x.reshape(rows, *tail)`` (traced as ``view``)."""
        node = node_calling(value, _aten.view.default, 2, what)
        shape = node.args[1]
        if not isinstance(shape, list) or shape[1:] != list(tail):
            raise MatchFailure(what)
        rows = shape[0]
        if (
            not isinstance(rows, torch.fx.Node)
            or rows.target is not _tracing_ops._get_symnode
            or not isinstance(rows.meta.get("val"), torch.SymInt)
            or (self.node is not None and rows is not self.node)
        ):
            raise MatchFailure(what)
        self.node = rows
        return through(node.args[0])


def _ceil_log2(value: object) -> object:
    """``r`` of ``value = ceil_log2(r)`` (``helion.experimental._w4a8_decode``), as that function spells it:
    ``clamp(where(exponent == 0, -127, exponent - 127 + (mantissa != 0)), -127, 127)`` of ``r``'s FP32 bits."""
    what = "the shared exponent"
    clamped = operand(
        operand(value, _aten.clamp_max.default, what, 127),
        _aten.clamp_min.default,
        what,
        -127,
    )
    condition, fill, rounded = node_calling(clamped, _aten.where.self, 3, what).args
    exponent = operand(condition, _aten.eq.Scalar, what, 0)
    fill = through(fill)
    if not (
        isinstance(fill, torch.fx.Node)
        and fill.target is _aten.scalar_tensor.default
        and fill.args == (-127,)
        and fill.kwargs.get("dtype") is torch.int32
    ):
        raise MatchFailure(what)
    for unbiased, round_up in both_orders(
        node_calling(rounded, _aten.add.Tensor, 2, what)
    ):
        try:
            require_same(operand(unbiased, _aten.sub.Tensor, what, 127), exponent, what)
            nonzero = operand(
                operand(round_up, _convert, what, torch.int32), _aten.ne.Scalar, what, 0
            )
        except MatchFailure:
            continue
        bits = operand(nonzero, _aten.bitwise_and.Scalar, what, 8388607)
        shifted = operand(exponent, _aten.bitwise_and.Scalar, what, 255)
        require_same(operand(shifted, _aten.__rshift__.Scalar, what, 23), bits, what)
        return operand(bits, _aten.view.dtype, what, torch.int32)
    raise MatchFailure(what)


def _pow2(value: object) -> object:
    """``e`` of ``value = pow2(e)``: ``((clamp(e, -126, 127) + 127) << 23).view(torch.float32)``."""
    what = "the group scale's power of two"
    biased = operand(
        operand(value, _aten.view.dtype, what, torch.float32),
        _aten.__lshift__.Scalar,
        what,
        23,
    )
    clamped = operand(biased, _aten.add.Tensor, what, 127)
    return operand(
        operand(clamped, _aten.clamp_max.default, what, 127),
        _aten.clamp_min.default,
        what,
        -126,
    )


def _scaled_half(value: object, rows: _Rows, what: str) -> tuple[object, object]:
    """``(half, mult)`` of ``value = (half.reshape(rows, -1, 2, 8) * mult).reshape(rows, -1)``."""
    product = node_calling(rows.reshape(value, (-1,), what), _aten.mul.Tensor, 2, what)
    for half, mult in both_orders(product):
        try:
            return rows.reshape(half, (-1, 2, 8), what), through(mult)
        except MatchFailure:
            continue
    raise MatchFailure(what)


def _f16_half(value: object, target: object, constant: int, what: str) -> object:
    """``f16x2`` of ``value = target(f16x2, constant).to(torch.int16).view(torch.float16)``: one fp16 of each pair the
    E2M1 conversion packs in an int32 (``& 0xFFFF`` the low one, ``>> 16`` the high one)."""
    bits = operand(
        operand(value, _aten.view.dtype, what, torch.float16),
        _convert,
        what,
        torch.int16,
    )
    return operand(bits, target, what, constant)


def _decode_operands(
    weight: object, weight_scale: object, rows: _Rows
) -> tuple[object, object]:
    """``(qdata, scale)`` when ``weight`` and ``weight_scale`` are ``decode_nvfp4_weight(qdata, scale, rows)``'s two
    results, computed op for op as it spells them, with its constants; else raises ``MatchFailure``.  It allows only
    what changes no value: aliases and masking (``fx_matcher.through``) and the operand order of a product or a sum.
    Masking is transparent here: the decode reduces over no tile axis (its one ``amax`` runs over the two scales of a
    group within a weight row) and its loads are full-K, so the padded lanes are whole weight rows past N, which feed
    only output columns past N; the plan, which replaces the root, decodes exactly the N weight rows and K columns.

    The plan replaces the decode by the preparation's CuTe decode, which must agree with it bit for bit, so every
    rounding and constant is checked; a change of ``decode_nvfp4_weight``'s arithmetic needs the CuTe decode forms
    changed with it, and ``block_scaled_config.W4A8_GROUP_RATIO`` / ``_E2M1X2_TO_F16X2``.
    """
    # (e + 127).to(torch.uint8): the UE8M0 group scales, from e = ceil_log2(amax(s16, dim=-1) * ratio)
    e = operand(
        operand(weight_scale, _convert, "the group scales", torch.uint8),
        _aten.add.Tensor,
        "the group scales",
        127,
    )
    group_max = operand(
        _ceil_log2(e), _aten.mul.Tensor, "the group scale ratio", W4A8_GROUP_RATIO
    )
    s16 = operand(group_max, _aten.amax.default, "the group maximum", [-1])
    # s16 = scale.view(torch.float8_e4m3fn).to(torch.float32).reshape(rows, -1, 2)
    what = "the per-16 scales"
    scale = operand(
        operand(rows.reshape(s16, (-1, 2), what), _convert, what, torch.float32),
        _aten.view.dtype,
        what,
        torch.float8_e4m3fn,
    )
    # weight = hl.join(low, high).reshape(rows, -1).to(torch.float8_e4m3fn)
    what = "the decoded weight"
    halves = node_calling(
        rows.reshape(operand(weight, _convert, what, torch.float8_e4m3fn), (-1,), what),
        join,
        2,
        what,
    )
    low, mult = _scaled_half(halves.args[0], rows, "the low halves")
    high, high_mult = _scaled_half(halves.args[1], rows, "the high halves")
    require_same(high_mult, mult, "the high halves' multipliers")
    # low = (f16x2 & 0xFFFF).to(torch.int16).view(torch.float16); high = (f16x2 >> 16)...
    f16x2 = _f16_half(low, _aten.bitwise_and.Scalar, 0xFFFF, "the low halves")
    require_same(
        _f16_half(high, _aten.__rshift__.Scalar, 16, "the high halves"),
        f16x2,
        "the high halves",
    )
    # f16x2 = hl.inline_asm_elementwise(cvt.rn.f16x2.e2m1x2, "=r,r", [packed], torch.int32, True, 1)
    what = "the E2M1 conversion"
    asm, constraints, inputs, *options = node_calling(
        f16x2, inline_asm_elementwise, 6, what
    ).args
    expected = (_E2M1X2_TO_F16X2, "=r,r", torch.int32, True, 1)
    if not all(
        starmap(same_constant, zip((asm, constraints, *options), expected, strict=True))
    ) or not (isinstance(inputs, list) and len(inputs) == 1):
        raise MatchFailure(what)
    # packed = qdata.to(torch.int32).reshape(rows, -1, 16)
    qdata = operand(
        rows.reshape(inputs[0], (-1, 16), "the packed codes"),
        _convert,
        "the packed codes",
        torch.int32,
    )
    # mult = (s16 * pow2(-e).unsqueeze(-1)).to(torch.float16).unsqueeze(-1)
    what = "the multipliers"
    product = node_calling(
        operand(
            operand(mult, _aten.unsqueeze.default, what, -1),
            _convert,
            what,
            torch.float16,
        ),
        _aten.mul.Tensor,
        2,
        what,
    )
    for scales, power in both_orders(product):
        if through(scales) is not through(s16):
            continue
        require_same(
            operand(
                _pow2(operand(power, _aten.unsqueeze.default, what, -1)),
                _aten.neg.default,
                what,
            ),
            e,
            what,
        )
        return qdata, scale
    raise MatchFailure(what)


@dataclasses.dataclass(frozen=True)
class W4a8Match:
    graph_id: int
    lhs: torch.Tensor  # E4M3 codes [M, K] (float8_e4m3fn or uint8)
    scale_a: torch.Tensor  # UE8M0 bytes [M, K / 32]
    # The weight: packed E2M1 [N, K / 2]; with ``predecoded``, the caller's E4M3 [N, K] weight.
    qdata: torch.Tensor
    # Its scales: E4M3 bytes [N, K / 16]; with ``predecoded``, the 1-D blocked UE8M0 group scales.
    scale16: torch.Tensor
    output: torch.Tensor
    col_scale: torch.Tensor  # FP32 [N]
    m: int
    n: int
    k: int  # E4M3 elements
    # The weight comes decoded once by the caller (``sm120_prepared_scales``): the plan's GEMM reads it and its
    # pre-blocked group scales in place and the preparation copies the activation scales alone.
    predecoded: bool = False


def _e4m3_codes(node: object) -> tuple[torch.Tensor, list[object]] | None:
    """The 2-D load of E4M3 codes feeding a dot operand: a float8_e4m3fn load, or a uint8 load of their bit patterns
    (which ``hl.dot_scaled`` takes for "e4m3" as they are), bare or viewed as float8_e4m3fn.  The entry reads either
    storage as ``Float8E4M3FN`` (it recasts the operand's iterator)."""
    node = unmask_zero_operand(node)
    while (alias := call_node(node, torch.ops.aten.alias.default, 1)) is not None:
        node = unmask_zero_operand(alias.args[0])
    view = call_node(node, torch.ops.aten.view.dtype, 2)
    if view is not None:
        if view.args[1] != torch.float8_e4m3fn:
            return None
        node = unmask_zero_operand(view.args[0])
    loaded = _tile_load(node)
    return (
        loaded
        if loaded is not None and loaded[0].dtype in (torch.uint8, torch.float8_e4m3fn)
        else None
    )


def _activation_scale(node: object, row: object) -> torch.Tensor | None:
    """The UE8M0 scales of the activation rows ``row`` (``uint8`` bytes or ``float8_e8m0fnu``, which the
    preparation copies alike): their full-K load, or the whole tensor once
    ``dot_scaled_scales.expose_dot_scaled_scales`` has replaced that load by it."""
    return full_k_scale(
        unmask_zero_operand(node), row, (torch.uint8, torch.float8_e8m0fnu)
    )


class _W4a8Root(NamedTuple):
    root: GraphInfo
    dot: torch.fx.Node
    store: torch.fx.Node
    lhs: torch.Tensor
    lhs_row: object


def _w4a8_root(graphs: Sequence[GraphInfo], ir: DeviceIR) -> _W4a8Root | None:
    """The single ``e4m3`` x ``e4m3`` ``dot_scaled`` (zero FP32 carry, FP32 result) of a single-store SM120 root
    and its full-K E4M3 activation load."""
    found = sm120_single_store_root(graphs, ir)
    if found is None or len(found[1]) != 1:
        return None
    root, (dot,), store = found
    if not is_fp32_scaled_dot(dot, "e4m3"):
        return None
    lhs = _e4m3_codes(dot.args[0])
    if lhs is None or lhs[1][1] != slice(None):
        return None
    return _W4a8Root(root, dot, store, lhs[0], lhs[1][0])


class _Decode(NamedTuple):
    qdata: torch.Tensor
    scale: torch.Tensor
    col: object  # the column tile index of both weight loads


def _decode(found: _W4a8Root) -> _Decode | None:
    """The dot's RHS and its scale as ``decode_nvfp4_weight`` of two full-K ``uint8`` weight loads ``qdata[col, :]``
    and ``scale[col, :]`` of the root, ``rows`` the column tile's block size."""
    env = CompileEnvironment.current()
    permute = call_node(
        unmask_zero_operand(found.dot.args[3]), torch.ops.aten.permute.default, 2
    )
    if permute is None or permute.args[1] != [1, 0]:
        return None
    rows = _Rows()
    try:
        qdata_node, scale_node = _decode_operands(
            permute.args[0], found.dot.args[4], rows
        )
    except MatchFailure as error:
        log.debug("w4a8: not decode_nvfp4_weight's decode (%s)", error)
        return None
    q_loaded, s_loaded = _tile_load(qdata_node), _tile_load(scale_node)
    if q_loaded is None or s_loaded is None or rows.node is None:
        return None
    (qdata, q_index), (scale, s_index) = q_loaded, s_loaded
    col = q_index[0]
    tile = subscript_tile_info(env, col)
    block_id = env.get_block_id(rows.node.meta["val"])
    if (
        qdata.dtype != torch.uint8
        or scale.dtype != torch.uint8
        or q_index[1] != slice(None)
        or s_index[1] != slice(None)
        or s_index[0] is not col
        or col is found.lhs_row
        or tile is None
        or block_id is None
        or env.canonical_block_id(block_id) != env.canonical_block_id(tile.block_id)
    ):
        return None
    return _Decode(qdata, scale, col)


class _Predecoded(NamedTuple):
    weight: torch.Tensor  # E4M3 [N, K]
    gather: BlockedScale  # its blocked UE8M0 group scales
    col: object  # the column tile index of the weight load


def _predecoded(found: _W4a8Root) -> _Predecoded | None:
    """The dot's RHS as a full-K E4M3 weight load ``weight[col, :]`` (``float8_e4m3fn``, or ``uint8`` viewed as it)
    and its scale as a gather of pre-blocked UE8M0 group scales (``sm120_prepared_scales.blocked_scale_load``; the
    match proves it), else None: the weight decoded once by the caller."""
    permute = call_node(
        unmask_zero_operand(found.dot.args[3]), torch.ops.aten.permute.default, 2
    )
    if permute is None or permute.args[1] != [1, 0]:
        return None
    weight = _e4m3_codes(permute.args[0])
    gather = blocked_scale_load(found.dot.args[4])
    if (
        weight is None
        or weight[1][1] != slice(None)
        or weight[1][0] is found.lhs_row
        or gather is None
        or gather.tensor.dtype not in (torch.uint8, torch.float8_e8m0fnu)
    ):
        return None
    return _Predecoded(weight[0], gather, weight[1][0])


def match_w4a8_sm120(graphs: Sequence[GraphInfo], ir: DeviceIR) -> W4a8Match | None:
    """The W4A8 contraction of a single-root kernel on an SM120 target, or None."""
    env = CompileEnvironment.current()
    found = _w4a8_root(graphs, ir)
    if found is None:
        return None
    root, dot, store, lhs, lhs_row = found
    scale_a = _activation_scale(dot.args[1], lhs_row)
    decode = _decode(found)
    predecoded = _predecoded(found) if decode is None else None
    if scale_a is None or (decode is None and predecoded is None):
        return None
    if decode is not None:
        qdata, scale16, col = decode.qdata, decode.scale, decode.col
    else:
        assert predecoded is not None
        qdata, scale16, col = (
            predecoded.weight,
            predecoded.gather.tensor,
            predecoded.col,
        )
    output = store_target(store, (lhs_row, col))
    if output is None:
        return None
    value = store.args[2]
    rounded = strip_round(value, output.dtype)
    product = call_node(
        rounded if rounded is not None else value, torch.ops.aten.mul.Tensor, 2
    )
    if product is None:
        return None
    # ``cs[col]`` broadcast along M: the 1-D load or a [1, N tile] view (an [N tile, 1] view scales rows).
    col_scale = next(
        (
            vector
            for acc, operand in both_orders(product)
            if acc is dot
            and (vector := broadcast_vector(operand, col, axis=1)) is not None
        ),
        None,
    )
    if col_scale is None:
        return None
    # The plan replaces the whole root, so the grid may list the row and column tiles in either order.
    axes = store_only_root_axes(root, store, (lhs_row, col), ir, any_order=True)
    if axes is None:
        return None
    resolve = _metadata_resolver(env)
    m, k = (resolve(s) for s in lhs.shape)
    n, kw = (resolve(s) for s in qdata.shape)
    # The weight's K extent: packed E2M1 bytes (half of K), or K E4M3 values once pre-decoded.
    if m is None or n is None or k is None or kw is None:
        return None
    if kw != (k if predecoded is not None else k // 2):
        return None
    if any(x <= 0 or x >= 1 << 31 for x in (m, n, k)) or k % 32:
        return None
    if not covers_output(output, axes, (m, n), resolve):
        return None
    if tuple(resolve(x) for x in scale_a.shape) != (m, k // 32) or any(
        v is None or v < 0 for v in map(resolve, scale_a.stride())
    ):
        return None
    if predecoded is not None:
        # Pre-decoded: the GEMM reads the weight rows by TMA and the blocked group scales in place; their gather
        # is proved over every (weight row, group) of the workspace's weight-scale extents.
        _, np_, kp = w4a8_workspace_shape(m, n, k)
        if not k_contiguous_rows(
            tuple(resolve(x) for x in qdata.stride()), k
        ) or not proves_blocked_gather(
            predecoded.gather, col, n, k // 32, (np_, kp // 32)
        ):
            return None
    else:
        if tuple(resolve(x) for x in scale16.shape) != (n, k // 16) or any(
            v is None or v < 0 for v in map(resolve, scale16.stride())
        ):
            return None
        # The preparation reads the packed weight rows as 32-bit words.
        row_stride, k_stride = (resolve(x) for x in qdata.stride())
        if k_stride != 1 or row_stride is None or row_stride < kw or row_stride % 4:
            return None
    # The GEMM reads the activation rows by TMA.
    if not k_contiguous_rows(tuple(resolve(x) for x in lhs.stride()), k):
        return None
    if (
        tuple(resolve(x) for x in col_scale.shape) != (n,)
        or resolve(col_scale.stride()[0]) != 1
    ):
        return None
    if not _nonoverlapping_output(output, resolve):
        return None
    return W4a8Match(
        root.graph_id,
        lhs,
        scale_a,
        qdata,
        scale16,
        output,
        col_scale,
        m,
        n,
        k,
        predecoded=predecoded is not None,
    )


def sm120_w4a8_operands(
    match: W4a8Match, *, bound: bool = True
) -> tuple[Sm120Operand, ...] | None:
    """The plan's operands (the activation and the packed weight with their scales, ``scale_operand``; a
    pre-decoded weight's blocked scales are read in place, with no preparation address) when the SM120 GEMM can
    run ``match``: a bf16 / fp16 output TMA can store, M and N above one, keyed scale strides, and argument or
    fresh tensors none of which aliases the output.  ``bound=False`` is the expose step
    (``mxfp8_sm120.sm120_mxfp8_operands`` explains the difference)."""
    env = CompileEnvironment.current()
    if (
        (bound and not env.exact_input_metadata_holds())
        or match.m < 2
        or match.n < 2
        or not row_major_output(match.output, match.n)
    ):
        return None
    lhs = scale_operand(match.lhs, match.scale_a)
    rhs = (
        Sm120Operand(match.qdata, match.scale16, None)
        if match.predecoded
        else scale_operand(match.qdata, match.scale16)
    )
    inputs = [match.lhs, match.scale_a, match.qdata, match.scale16, match.col_scale]
    if (
        lhs is None
        or rhs is None
        or not bindable_tensors(inputs, match.output, bound=bound)
    ):
        return None
    return lhs, rhs


def expose_w4a8_sm120(device_ir: DeviceIR) -> bool:
    match = match_w4a8_sm120(device_ir.graphs, device_ir)
    if match is None:
        return False
    spec = CompileEnvironment.current().config_spec
    spec.cute_scaled_mma_available = True
    proved = sm120_w4a8_operands(match, bound=False) is not None
    spec.cute_sm120_block_scaled_available = proved
    # The generic CuTe lowering refuses the decode's tile reshapes on every config: a proved kernel searches the
    # native plan alone.
    spec.cute_sm120_block_scaled_native_only = proved
    if proved:
        spec.cute_sm120_w4a8_shape = (match.m, match.n, match.k)
        spec.cute_sm120_w4a8_predecoded = match.predecoded
    return True


@dataclasses.dataclass(frozen=True, kw_only=True)
class Sm120W4a8Plan(Sm120BlockScaledPlan):
    FORMAT: ClassVar[str] = "w4a8"

    # ``cs``: the FP32 [N] column scale of the epilogue
    col_scale: torch.Tensor
    # The canonical ``SM120_W4A8_CHOICES`` knobs (``block_scaled_config.canonicalize_sm120_w4a8_config``):
    # ``cute_w4a8_decode``, ``cute_sm120_raster_m`` and, as the base plan's ``swizzle``, ``cute_sm120_swizzle``; and
    # ``cute_pdl``, which drives the pre-pass trigger and the GEMM's wait and launch.
    decode: str
    pdl: bool
    raster_m: bool
    # ``W4a8Match.predecoded``: ``rhs`` is the caller's E4M3 [N, K] weight and ``rhs.scale`` its blocked group
    # scales, both read in place; the workspace holds the activation's blocked scales only
    predecoded: bool = False

    @property
    def workspace_bytes(self) -> int:
        lhs_count, _, weight_offset = w4a8_workspace_layout(self.m, self.n, self.k)
        return lhs_count if self.predecoded else weight_offset + self.n * self.k

    def extra_tensors(self) -> dict[str, torch.Tensor]:
        return {"col_scale": self.col_scale}

    def wrapper_options(self) -> dict[str, object]:
        options: dict[str, object] = {
            "decode": self.decode,
            "pdl": self.pdl,
            "raster_m": self.raster_m,
            "predecoded": self.predecoded,
        }
        if self.predecoded:
            # The GEMM's TMA of the blocked group scales: the launcher stages an under-aligned base.
            options["aligned_inputs"] = ("rhs_scale_idx",)
        return options


def plan_w4a8_sm120(graphs: Sequence[GraphInfo]) -> Sm120W4a8Plan | None:
    """The ``w4a8`` SM120 plan of a proved W4A8 contraction under a flat-pid config."""
    config = DeviceFunction.current().config
    if config.pid_type != "flat":
        return None
    match = match_w4a8_sm120(graphs, HostFunction.current().device_ir)
    if match is None:
        return None
    operands = sm120_w4a8_operands(match)
    if operands is None:
        return None
    num_sm = CompileEnvironment.current().config_spec.num_sm or 1
    # An omitted knob is an implicit default (normalization drops it again).
    knobs = {
        key: config.get(key, choices[0]) for key, choices in SM120_W4A8_CHOICES.items()
    }
    canonicalize_sm120_w4a8_config(
        knobs, (match.m, match.n, match.k), num_sm, predecoded=match.predecoded
    )
    return Sm120W4a8Plan(
        root_graph_id=match.graph_id,
        lhs=operands[0],
        rhs=operands[1],
        output=match.output,
        m=match.m,
        n=match.n,
        k=match.k,
        num_sm=num_sm,
        swizzle=cast("int", knobs["cute_sm120_swizzle"]),
        col_scale=match.col_scale,
        decode=cast("str", knobs["cute_w4a8_decode"]),
        # The generic dependent-launch knob, as the SM100 block-scaled plans read it.
        pdl=config.get("cute_pdl", False) is True,
        raster_m=knobs["cute_sm120_raster_m"] is True,
        predecoded=match.predecoded,
    )
