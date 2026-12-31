"""SM120 block-scaled plans with weight-side data prepared once (``helion.experimental.sm120_prepared``): pre-blocked
NVFP4 weight scales (W4A4 row-scale and gate_up) and the pre-decoded W4A8 weight.  CPU: the layout helpers and the
plans' proofs (``sm120_prepared_scales``); RTX 50xx: bit-identity with the per-call preparation."""

from __future__ import annotations

import functools
import math
import re

import pytest
import torch

import helion
from helion._compiler.cute.block_scaled_config import block_scaled_workspace_shape
from helion._compiler.cute.block_scaled_config import sm120_nvfp4_workspace_shape
from helion._compiler.cute.block_scaled_config import w4a8_workspace_layout
from helion._compiler.cute.block_scaled_config import w4a8_workspace_shape
from helion._compiler.cute.mxfp8_prepare import blocked_scale_position
from helion._compiler.cute.sm120_block_scaled_entry import nvfp4_entry_source
from helion._compiler.cute.sm120_block_scaled_entry import (
    nvfp4_scale_preparation_source,
)
from helion._compiler.cute.sm120_block_scaled_entry import w4a8_entry_source
from helion._compiler.cute.sm120_block_scaled_plan import SM120_KIND
from helion._compiler.cute.sm120_prepared_scales import blocked_extents
from helion._compiler.cute.sm120_prepared_scales import blocked_position
from helion._compiler.cute.sm120_prepared_scales import gate_up_row
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing import skipIfFn
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_offline import compile_sm120_offline
from helion._testing.cute_sm120 import not_sm120
from helion._testing.cute_sm120 import sm120_render_target
from helion._testing.w4a8_mx import w4a8_inputs
from helion._testing.w4a8_mx import w4a8_mx
from helion.experimental.sm120_prepared import blocked_scales
from helion.experimental.sm120_prepared import gate_up_blocked_scales
from helion.experimental.sm120_prepared import gate_up_weight_scales
from helion.experimental.sm120_prepared import nvfp4_weight_to_mxfp8
from helion.experimental.sm120_prepared import predecode_w4a8_weight
from helion.experimental.sm120_prepared import weight_scales
import helion.language as hl

pytestmark = pytest.mark.cpu_only


def _w4a4(a, sa, g, w, sw, pts, out):
    m, _ = a.shape
    n = w.shape[0]
    for row, col in hl.tile([m, n]):
        acc = hl.zeros([row, col], dtype=torch.float32)
        acc = hl.dot_scaled(
            a[row, :], sa[row, :], "e2m1", w[col, :].T, sw[col, :], "e2m1", acc=acc
        )
        out[row, col] = (acc * g[row][:, None] * pts[0]).to(out.dtype)
    return out


def _w4a4_prepared(a, sa, g, w, sw_blocked, pts, out):
    m, kh = a.shape
    n = w.shape[0]
    for row, col in hl.tile([m, n]):
        acc = hl.zeros([row, col], dtype=torch.float32)
        sw = weight_scales(sw_blocked, col, kh // 8)
        acc = hl.dot_scaled(
            a[row, :], sa[row, :], "e2m1", w[col, :].T, sw, "e2m1", acc=acc
        )
        out[row, col] = (acc * g[row][:, None] * pts[0]).to(out.dtype)
    return out


def _w4a4_row_pts(a, sa, g, w, sw, pts, out):
    """``_w4a4`` with a scale per output column (ExecuTorch's ROW_PTS of a fused projection)."""
    m, _ = a.shape
    n = w.shape[0]
    for row, col in hl.tile([m, n]):
        acc = hl.zeros([row, col], dtype=torch.float32)
        acc = hl.dot_scaled(
            a[row, :], sa[row, :], "e2m1", w[col, :].T, sw[col, :], "e2m1", acc=acc
        )
        out[row, col] = (acc * g[row][:, None] * pts[col][None, :]).to(out.dtype)
    return out


def _w4a4_row_pts_prepared(a, sa, g, w, sw_blocked, pts, out):
    m, kh = a.shape
    n = w.shape[0]
    for row, col in hl.tile([m, n]):
        acc = hl.zeros([row, col], dtype=torch.float32)
        sw = weight_scales(sw_blocked, col, kh // 8)
        acc = hl.dot_scaled(
            a[row, :], sa[row, :], "e2m1", w[col, :].T, sw, "e2m1", acc=acc
        )
        out[row, col] = (acc * g[row][:, None] * pts[col][None, :]).to(out.dtype)
    return out


def _w4a4_misread(a, sa, g, w, sw_blocked, pts, out):
    """``_w4a4_prepared`` reading the gate half's interleaved rows of a plain blocked tensor: not the weight's."""
    m, kh = a.shape
    n = w.shape[0]
    for row, col in hl.tile([m, n]):
        acc = hl.zeros([row, col], dtype=torch.float32)
        sw = gate_up_weight_scales(sw_blocked, col, kh // 8, 0)
        acc = hl.dot_scaled(
            a[row, :], sa[row, :], "e2m1", w[col, :].T, sw, "e2m1", acc=acc
        )
        out[row, col] = (acc * g[row][:, None] * pts[0]).to(out.dtype)
    return out


def _w4a4_rows_mixed(a, sa, g, w, sw_blocked, pts, out):
    """``_w4a4_prepared`` with a row index that depends on the tile's row count: the identity over N = 256 rows at
    once, but at a 32-row tile column 16 reads row 144's scales."""
    m, kh = a.shape
    n = w.shape[0]
    for row, col in hl.tile([m, n]):
        acc = hl.zeros([row, col], dtype=torch.float32)
        pairs = col.index.reshape(2, -1)
        r = (pairs % 128 + hl.arange(2).unsqueeze(1) * 128).reshape(-1)
        groups = kh // 8
        index = blocked_position(
            r.unsqueeze(1),
            hl.arange(groups).unsqueeze(0),
            blocked_extents(1, groups)[1],
        )
        acc = hl.dot_scaled(
            a[row, :],
            sa[row, :],
            "e2m1",
            w[col, :].T,
            hl.load(sw_blocked, [index]),
            "e2m1",
            acc=acc,
        )
        out[row, col] = (acc * g[row][:, None] * pts[0]).to(out.dtype)
    return out


def _w4a4_divides_by_zero(a, sa, g, w, sw_blocked, pts, out):
    """``_w4a4_prepared`` with an integer division by zero in its row index: evaluating it raises."""
    m, kh = a.shape
    n = w.shape[0]
    for row, col in hl.tile([m, n]):
        acc = hl.zeros([row, col], dtype=torch.float32)
        groups = kh // 8
        index = blocked_position(
            (col.index // 0).unsqueeze(1),
            hl.arange(groups).unsqueeze(0),
            blocked_extents(1, groups)[1],
        )
        acc = hl.dot_scaled(
            a[row, :],
            sa[row, :],
            "e2m1",
            w[col, :].T,
            hl.load(sw_blocked, [index]),
            "e2m1",
            acc=acc,
        )
        out[row, col] = (acc * g[row][:, None] * pts[0]).to(out.dtype)
    return out


def _gate_up(a, sa, g, wg, swg, wu, swu, pts_gate, pts_up, out):
    m, _ = a.shape
    n = wg.shape[0]
    for row, col in hl.tile([m, n]):
        acc_g = hl.zeros([row, col], dtype=torch.float32)
        acc_g = hl.dot_scaled(
            a[row, :], sa[row, :], "e2m1", wg[col, :].T, swg[col, :], "e2m1", acc=acc_g
        )
        acc_u = hl.zeros([row, col], dtype=torch.float32)
        acc_u = hl.dot_scaled(
            a[row, :], sa[row, :], "e2m1", wu[col, :].T, swu[col, :], "e2m1", acc=acc_u
        )
        gate = (
            (acc_g * g[row][:, None] * pts_gate[col][None, :])
            .to(torch.bfloat16)
            .to(torch.float32)
        )
        up = (
            (acc_u * g[row][:, None] * pts_up[col][None, :])
            .to(torch.bfloat16)
            .to(torch.float32)
        )
        act = (gate / (1.0 + torch.exp(-gate))).to(torch.bfloat16).to(torch.float32)
        out[row, col] = (act * up).to(out.dtype)
    return out


def _gate_up_prepared(a, sa, g, wg, wu, sw_blocked, pts_gate, pts_up, out):
    m, kh = a.shape
    n = wg.shape[0]
    for row, col in hl.tile([m, n]):
        acc_g = hl.zeros([row, col], dtype=torch.float32)
        swg = gate_up_weight_scales(sw_blocked, col, kh // 8, 0)
        acc_g = hl.dot_scaled(
            a[row, :], sa[row, :], "e2m1", wg[col, :].T, swg, "e2m1", acc=acc_g
        )
        acc_u = hl.zeros([row, col], dtype=torch.float32)
        swu = gate_up_weight_scales(sw_blocked, col, kh // 8, 1)
        acc_u = hl.dot_scaled(
            a[row, :], sa[row, :], "e2m1", wu[col, :].T, swu, "e2m1", acc=acc_u
        )
        gate = (
            (acc_g * g[row][:, None] * pts_gate[col][None, :])
            .to(torch.bfloat16)
            .to(torch.float32)
        )
        up = (
            (acc_u * g[row][:, None] * pts_up[col][None, :])
            .to(torch.bfloat16)
            .to(torch.float32)
        )
        act = (gate / (1.0 + torch.exp(-gate))).to(torch.bfloat16).to(torch.float32)
        out[row, col] = (act * up).to(out.dtype)
    return out


def _w4a8_predecoded(a, a_scale, weight, weight_scale_blocked, per_row_scale, out):
    m, k = a.size()
    n = weight.size(0)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc = hl.dot_scaled(
            a[tile_m, :].view(torch.float8_e4m3fn),
            a_scale[tile_m, :],
            "e4m3",
            weight[tile_n, :].T,
            weight_scales(weight_scale_blocked, tile_n, k // 32),
            "e4m3",
            acc=acc,
        )
        out[tile_m, tile_n] = (acc * per_row_scale[tile_n][None, :]).to(out.dtype)
    return out


def _w4a8_predecoded_bytes(
    a, a_scale, weight, weight_scale_blocked, per_row_scale, out
):
    """``_w4a8_predecoded`` with the weight's E4M3 codes in a uint8 tensor (ExecuTorch's C ABI carries no float8)."""
    m, k = a.size()
    n = weight.size(0)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc = hl.dot_scaled(
            a[tile_m, :].view(torch.float8_e4m3fn),
            a_scale[tile_m, :],
            "e4m3",
            weight[tile_n, :].view(torch.float8_e4m3fn).T,
            weight_scales(weight_scale_blocked, tile_n, k // 32),
            "e4m3",
            acc=acc,
        )
        out[tile_m, tile_n] = (acc * per_row_scale[tile_n][None, :]).to(out.dtype)
    return out


@functools.cache
def _kernel(fn, **config):
    """One ``helion.kernel`` per (function, config) for the module: each configuration compiles once."""
    return helion.kernel(
        fn,
        backend="cute",
        static_shapes=True,
        config=helion.Config(block_sizes=[32, 32], **config),
    )


def _e4m3(rows, cols, device, signed=False):
    values = torch.rand(rows, cols, device=device) * 1.5 + 0.25
    if signed:
        values = values * torch.where(
            torch.rand(rows, cols, device=device) < 0.5, -1.0, 1.0
        )
    return values.to(torch.float8_e4m3fn)


def _packed(rows, cols, device):
    return torch.randint(0, 256, (rows, cols), dtype=torch.uint8, device=device)


def _w4a4_inputs(m, n, k, device, signed=False):
    """(a, sa, g, w, sw, pts, out) of ``_w4a4`` (k E2M1 elements)."""
    return [
        _packed(m, k // 2, device),
        _e4m3(m, k // 16, device),
        torch.rand(m, device=device) + 0.5,
        _packed(n, k // 2, device),
        _e4m3(n, k // 16, device, signed),
        torch.rand(1, device=device) + 0.5,
        torch.empty(m, n, dtype=torch.bfloat16, device=device),
    ]


def _gate_up_inputs(m, n, k, device, signed=False):
    """(a, sa, g, wg, swg, wu, swu, pts_gate, pts_up, out): halves of one [2N] weight, scales and row scales."""
    w, sw, pts = (
        _packed(2 * n, k // 2, device),
        _e4m3(2 * n, k // 16, device, signed),
        torch.rand(2 * n, device=device),
    )
    return [
        _packed(m, k // 2, device),
        _e4m3(m, k // 16, device),
        torch.rand(m, device=device) + 0.5,
        w[:n],
        sw[:n],
        w[n:],
        sw[n:],
        pts[:n] + 0.5,
        pts[n:] + 0.5,
        torch.empty(m, n, dtype=torch.bfloat16, device=device),
    ]


def _fresh_out(args):
    """``args`` with a fresh output (the last argument) filled with NaN: an element a kernel leaves unwritten fails
    ``torch.equal``."""
    return [*args[:-1], torch.full_like(args[-1], float("nan"))]


def _prepared_w4a4_args(args):
    a, sa, g, w, sw, pts, out = args
    return [a, sa, g, w, blocked_scales(sw), pts, out]


def _prepared_gate_up_args(args):
    a, sa, g, wg, swg, wu, swu, pg, pu, out = args
    return [a, sa, g, wg, wu, gate_up_blocked_scales(swg, swu), pg, pu, out]


def _offset_view(tensor):
    """``tensor`` one element into a fresh buffer: a base that is not 16-byte aligned."""
    buffer = torch.empty(tensor.numel() + 1, dtype=tensor.dtype, device=tensor.device)
    view = buffer[1:].view(tensor.shape).copy_(tensor)
    assert view.data_ptr() % 16 != 0
    return view


def _predecoded_args(args, *, as_bytes=False):
    a, a_scale, qdata, scale, column, out = args
    weight, blocked = predecode_w4a8_weight(qdata, scale)
    return [
        a,
        a_scale,
        weight.view(torch.uint8) if as_bytes else weight,
        blocked,
        column,
        out,
    ]


@onlyBackends(["cute"])
class TestSm120PreparedLayout(TestCase):
    def test_blocked_scales_follow_the_blocked_position(self) -> None:
        for rows, groups in ((300, 12), (128, 4), (40, 8)):
            with self.subTest(rows=rows, groups=groups):
                scale = _e4m3(rows, groups, "cpu", signed=True)
                blocked = blocked_scales(scale)
                rp, gp = max(-(-rows // 128), 1) * 128, -(-groups // 4) * 4
                self.assertEqual(
                    (blocked.dtype, blocked.numel()), (torch.float8_e4m3fn, rp * gp)
                )
                r, g = torch.arange(rows)[:, None], torch.arange(groups)[None, :]
                # UE4M3: the sign bit cleared (hl.dot_scaled reads E4M3 scales as unsigned); padding zero.
                got = blocked.view(torch.uint8)[blocked_position(r, g, gp)]
                self.assertTrue(torch.equal(got, scale.view(torch.uint8) & 0x7F))
                self.assertEqual(int(blocked.view(torch.uint8).sum()), int(got.sum()))
        e8m0 = torch.randint(100, 140, (64, 8), dtype=torch.uint8)
        self.assertTrue(
            torch.equal(
                blocked_scales(e8m0)[
                    blocked_position(
                        torch.arange(64)[:, None], torch.arange(8)[None, :], 8
                    )
                ],
                e8m0,
            )
        )

    def test_layout_is_the_plans(self) -> None:
        # ``blocked_position`` is the expression the preparations render, and ``blocked_extents`` the weight-scale
        # extents of the plans' workspaces (what their GEMMs read).
        for padded_groups in (4, 8, 12):
            rendered = blocked_scale_position(0, "row", "group", padded_groups)
            row = torch.arange(300)[:, None]
            group = torch.arange(padded_groups)[None, :]
            self.assertTrue(
                torch.equal(
                    blocked_position(row, group, padded_groups),
                    eval(rendered, {"row": row, "group": group}),
                )
            )
        for m, n, k in ((300, 208, 192), (16, 96, 64), (4096, 6656, 19968)):
            _, np_, kp = sm120_nvfp4_workspace_shape(m, n, k, gate_up=False)
            self.assertEqual(blocked_extents(n, k // 16), (np_, kp // 32))
            _, np_, kp = sm120_nvfp4_workspace_shape(m, n, k, gate_up=True)
            self.assertEqual(blocked_extents(2 * n, k // 16), (np_, kp // 32))
            _, np_, kp = w4a8_workspace_shape(m, n, k)
            self.assertEqual(blocked_extents(n, k // 32), (np_, kp // 32))

    def test_gate_up_halves_interleave(self) -> None:
        gate, up = _e4m3(64, 8, "cpu"), _e4m3(64, 8, "cpu")
        blocked = gate_up_blocked_scales(gate, up).view(torch.uint8)
        self.assertEqual(blocked.numel(), 128 * 8)
        r, g = torch.arange(64)[:, None], torch.arange(8)[None, :]
        for half, scale in ((0, gate), (1, up)):
            got = blocked[blocked_position(gate_up_row(r, half), g, 8)]
            self.assertTrue(torch.equal(got, scale.view(torch.uint8)))

    def test_gate_up_row_inverts_the_preparation(self) -> None:
        # The per-call gate_up preparation (what the GEMM reads) fills blocked row ``blocked`` from weight row ``row``
        # of half ``half``, its rendered expressions; ``gate_up_row``, which the prepared gather is proved against
        # (and ``gate_up_blocked_scales`` lays out), must be their inverse.
        with sm120_render_target():
            bound = _kernel(_gate_up)._bind_isolated(
                tuple(_gate_up_inputs(300, 128, 192, "cpu"))
            )
            source = bound.to_code(bound.config_spec.default_config())
        (plan,) = [p for p in wrapper_plans(source) if p["kind"] == SM120_KIND]
        prepare, _ = nvfp4_scale_preparation_source(plan)
        row = re.search(r"^ +row = (blocked // .+)$", prepare, re.MULTILINE)
        half = re.search(r"^ +if (blocked // \d+ % 2) == 0:$", prepare, re.MULTILINE)
        assert row is not None and half is not None, prepare
        rows = torch.arange(128)
        for h in (0, 1):
            blocked = gate_up_row(rows, h)
            self.assertTrue(torch.equal(eval(row.group(1), {"blocked": blocked}), rows))
            self.assertTrue(
                torch.equal(
                    eval(half.group(1), {"blocked": blocked}), torch.full_like(rows, h)
                )
            )

    def test_predecode_is_the_canonical_decode(self) -> None:
        torch.manual_seed(0)
        rows, k = 64, 256
        _, _, qdata, scale, _, _ = w4a8_inputs(4, rows, k)
        weight, blocked = predecode_w4a8_weight(qdata, scale)
        row_major_weight, group_scales = nvfp4_weight_to_mxfp8(qdata, scale)
        self.assertEqual((weight.shape, weight.dtype), ((rows, k), torch.float8_e4m3fn))
        self.assertTrue(
            torch.equal(weight.view(torch.uint8), row_major_weight.view(torch.uint8))
        )
        self.assertTrue(torch.equal(blocked, blocked_scales(group_scales)))
        # The group exponent: ceil(log2(max(s16 pair) * 6 / 448)), from frexp of the FP32 product.
        s16 = scale.view(torch.float8_e4m3fn).float().reshape(rows, -1, 2)
        ratio = (s16.amax(-1) * (6.0 / 448.0)).tolist()
        expected = [
            [127 + (e if m > 0.5 else e - 1) for m, e in map(math.frexp, line)]
            for line in ratio
        ]
        self.assertEqual(group_scales.tolist(), expected)
        # The values: the NVFP4 product within the E4M3 rounding of the decoded weight (the GPU tests pin the bits
        # to the plan's in-kernel decode).
        nibbles = torch.stack((qdata & 15, qdata >> 4), -1).reshape(rows, -1).long()
        e2m1 = torch.tensor(
            (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), dtype=torch.float64
        )
        exact = e2m1[nibbles & 7] * (1 - 2 * (nibbles >> 3)).double()
        exact = exact * s16.double().reshape(rows, -1).repeat_interleave(16, 1)
        exponent = group_scales.double().repeat_interleave(32, 1) - 127
        torch.testing.assert_close(
            weight.double() * torch.exp2(exponent), exact, rtol=2**-4 + 2**-9, atol=0
        )

    def test_predecode_checks_its_inputs(self) -> None:
        _, _, qdata, scale, _, _ = w4a8_inputs(4, 64, 256)
        # An int8 qdata would decode wrong (its high nibble sign-extends).
        with self.assertRaisesRegex(TypeError, "uint8"):
            predecode_w4a8_weight(qdata.view(torch.int8), scale)
        with self.assertRaisesRegex(ValueError, "K / 16"):
            predecode_w4a8_weight(qdata, scale[:, :-1])
        # Scales in another 1-byte format would be read as E4M3.
        for dtype in (torch.float8_e8m0fnu, torch.float8_e5m2, torch.int8):
            with self.assertRaisesRegex(TypeError, "E4M3 bytes"):
                predecode_w4a8_weight(qdata, scale.view(dtype))
        # A K the plan does not take pre-decoded (padding groups in the blocked group scales).
        _, _, qdata, scale, _, _ = w4a8_inputs(4, 64, 192)
        with self.assertRaisesRegex(ValueError, "K % 128"):
            predecode_w4a8_weight(qdata, scale)


@functools.cache
def _cpu_bound(form: str) -> object:
    """The CPU (SM120 render target) binding of each prepared form and of the per-call W4A8 kernel, bound once for
    the module."""
    m, n, k = (
        (300, 128, 192)
        if form == "gate_up"
        else (300, 208, 256 if "w4a8" in form else 192)
    )
    if form == "w4a4":
        kernel, args = _w4a4_prepared, _prepared_w4a4_args(_w4a4_inputs(m, n, k, "cpu"))
    elif form == "w4a4_row_pts":
        args = _prepared_w4a4_args(_w4a4_inputs(m, n, k, "cpu"))
        kernel, args[5] = _w4a4_row_pts_prepared, torch.empty(n)
    elif form == "gate_up":
        kernel, args = (
            _gate_up_prepared,
            _prepared_gate_up_args(_gate_up_inputs(m, n, k, "cpu")),
        )
    elif form == "w4a8":
        kernel, args = _w4a8_predecoded, _predecoded_args(w4a8_inputs(m, n, k))
    elif form == "w4a8_bytes":
        kernel, args = (
            _w4a8_predecoded_bytes,
            _predecoded_args(w4a8_inputs(m, n, k), as_bytes=True),
        )
    else:
        assert form == "w4a8_per_call"
        kernel, args = w4a8_mx, w4a8_inputs(m, n, k)
    with sm120_render_target():
        return _kernel(kernel)._bind_isolated(tuple(args))


@onlyBackends(["cute"])
class TestSm120PreparedPlan(TestCase):
    def _plan(self, form: str, **config: object) -> dict[str, object]:
        bound = _cpu_bound(form)
        with sm120_render_target():
            spec = bound.config_spec  # pyrefly: ignore[missing-attribute]
            self.assertIs(spec.cute_sm120_block_scaled_available, True)
            source = bound.to_code(  # pyrefly: ignore[missing-attribute]
                helion.Config.from_dict(spec.default_config().config | config)
            )
        (plan,) = [p for p in wrapper_plans(source) if p["kind"] == SM120_KIND]
        return plan

    def _not_native(self, kernel, args):
        with sm120_render_target():
            bound = kernel._bind_isolated(tuple(args))
            self.assertIs(bound.config_spec.cute_sm120_block_scaled_available, False)

    def test_w4a4_blocked_weight_scales_take_the_native_plan(self) -> None:
        m, n, k = 300, 208, 192
        plan = self._plan("w4a4")
        mp, _, kp = block_scaled_workspace_shape(m, n, 2 * k, 128, 128)
        self.assertEqual(
            (plan["format"], plan["rhs_blocked"], plan["gate_up"]),
            ("nvfp4", True, False),
        )
        self.assertEqual(plan["workspace_bytes"], mp * kp // 32)
        self.assertEqual(plan["aligned_inputs"][-1], "rhs_scale_idx")
        # The GEMM reads the blocked weight scales in place: no preparation address.
        self.assertNotIn("rhs_scale_address", plan)
        source = nvfp4_entry_source(plan)
        self.assertIn("def _prepare(sa: cute.Tensor, workspace: cute.Tensor):", source)
        self.assertIn("_prepare(sa, workspace).launch", source)
        self.assertIn(
            "cute.recast_ptr(sb.iterator, dtype=cutlass.Float8E4M3FN)", source
        )
        self.assertIs(plan["column_pts"], False)
        # A scale per output column (ExecuTorch's ROW_PTS): the same prepared plan with the row-and-column epilogue.
        row_pts = self._plan("w4a4_row_pts")
        self.assertEqual(
            (row_pts["rhs_blocked"], row_pts["column_pts"], row_pts["workspace_bytes"]),
            (True, True, mp * kp // 32),
        )

    def test_gate_up_blocked_weight_scales_take_the_native_plan(self) -> None:
        plan = self._plan("gate_up")
        self.assertEqual(
            (plan["rhs_blocked"], plan["gate_up"], plan["half_scales"]),
            (True, True, True),
        )
        self.assertNotIn("rhs_up_scale_name", plan)
        self.assertEqual(
            plan["operands"],
            (
                "lhs",
                "rhs",
                "lhs_scale",
                "rhs_scale",
                "workspace",
                "out",
                "row_scale",
                "pts",
                "pts_up",
            ),
        )
        source = nvfp4_entry_source(plan)
        self.assertNotIn("sbu", source)

    def test_w4a8_predecoded_weight_takes_the_native_plan(self) -> None:
        m, n, k = 300, 208, 256
        plan = self._plan("w4a8")
        lhs_count, _, _ = w4a8_workspace_layout(m, n, k)
        self.assertEqual(
            (plan["format"], plan["predecoded"], plan["decode"]), ("w4a8", True, "vec")
        )
        self.assertEqual(plan["workspace_bytes"], lhs_count)
        self.assertNotIn("rhs_scale_address", plan)
        # The GEMM reads the blocked group scales in place as 32-bit words: an under-aligned tensor is staged.
        self.assertEqual(plan["aligned_inputs"], ("rhs_scale_idx",))
        source = w4a8_entry_source(plan)
        self.assertIn("_prepare(sa, workspace).launch", source)
        self.assertIn("cute.recast_ptr(b.iterator, dtype=cutlass.Float8E4M3FN)", source)
        self.assertNotIn("ptx.", source)
        # The weight's E4M3 codes in a uint8 tensor, viewed as float8 in the kernel.
        self.assertIs(self._plan("w4a8_bytes")["predecoded"], True)

    def test_predecoded_decode_knob_has_one_value(self) -> None:
        # The pre-decoded plan decodes nothing: the search offers one decode, normalization renders every value as
        # it, and so does the plan.  The per-call kernel of the same shape keeps the scalar decode.
        self.assertEqual(self._plan("w4a8", cute_w4a8_decode="scalar")["decode"], "vec")
        for form, searched, normalized in (
            ("w4a8", ("vec",), ("vec", "vec", "vec")),
            ("w4a8_per_call", None, ("vec", "vec", "scalar")),
        ):
            spec = _cpu_bound(form).config_spec  # pyrefly: ignore[missing-attribute]
            self.assertIs(spec.cute_sm120_w4a8_predecoded, form == "w4a8")
            with sm120_render_target():
                decode = spec._flat_fields()["cute_w4a8_decode"]
                if searched is None:
                    self.assertIn("scalar", decode.search_choices or decode.choices)
                else:
                    self.assertEqual(decode.search_choices, searched)
                values = []
                for value in ("vec", "vec_gs", "scalar"):
                    config = helion.Config.from_dict(
                        {"block_sizes": [32, 32], "cute_w4a8_decode": value}
                    ).config
                    spec.normalize(config)
                    values.append(config.get("cute_w4a8_decode", "vec"))
            self.assertEqual(tuple(values), normalized)

    def test_an_evaluation_error_propagates(self) -> None:
        # Only operands that do not broadcast refuse the proof; any other error of the index's evaluation (here an
        # integer division by zero) propagates rather than passing for a refusal.
        args = _prepared_w4a4_args(_w4a4_inputs(300, 208, 192, "cpu"))
        with (
            sm120_render_target(),
            self.assertRaisesRegex(RuntimeError, "ZeroDivisionError"),
        ):
            _kernel(_w4a4_divides_by_zero)._bind_isolated(tuple(args))

    def test_unproved_gathers_are_not_native(self) -> None:
        args = _prepared_w4a4_args(_w4a4_inputs(300, 208, 192, "cpu"))
        # The gather reads other bytes than the weight rows' scales.
        self._not_native(_kernel(_w4a4_misread), args)
        # A blocked tensor of other extents than the layout's.
        self._not_native(
            _kernel(_w4a4_prepared), [*args[:4], args[4][:-512], *args[5:]]
        )
        # A row index that depends on the tile's row count (the identity over the 256 rows the proof evaluates at
        # once, not at the kernel's block size): a reshape of the tile index is refused.
        self._not_native(
            _kernel(_w4a4_rows_mixed),
            _prepared_w4a4_args(_w4a4_inputs(300, 256, 192, "cpu")),
        )
        # A W4A8 K with a padding group in the blocked layout (K / 32 = 6; ``predecode_w4a8_weight`` refuses it).
        a, a_scale, qdata, scale, column, out = w4a8_inputs(300, 208, 192)
        weight, group_scales = nvfp4_weight_to_mxfp8(qdata, scale)
        self._not_native(
            _kernel(_w4a8_predecoded),
            [a, a_scale, weight, blocked_scales(group_scales), column, out],
        )


def _w4a4_row_pts_args(args):
    """``_w4a4_inputs`` with a pts per output column (``_w4a4_row_pts``)."""
    return [*args[:5], torch.rand(args[3].shape[0]) + 0.5, args[6]]


# The prepared plans the GPU tests run, (kernel, arguments, MMA kind): the blocked weight scales at both CTA tile Ks
# and with a pts per output column, the gate|up halves' interleaved blocked scales, and a pre-decoded W4A8 weight in
# float8 and in uint8 storage.
_PREPARED_PLANS = {
    "w4a4_tile_k_128": (
        _kernel(_w4a4_prepared, cute_scaled_tile_k=128),
        _prepared_w4a4_args(_w4a4_inputs(512, 384, 1024, "cpu")),
        "kind::mxf4nvf4",
    ),
    "w4a4_tile_k_256": (
        _kernel(_w4a4_prepared, cute_scaled_tile_k=256),
        _prepared_w4a4_args(_w4a4_inputs(512, 384, 1024, "cpu")),
        "kind::mxf4nvf4",
    ),
    "w4a4_row_pts": (
        _kernel(_w4a4_row_pts_prepared),
        _prepared_w4a4_args(_w4a4_row_pts_args(_w4a4_inputs(512, 384, 1024, "cpu"))),
        "kind::mxf4nvf4",
    ),
    "gate_up": (
        _kernel(_gate_up_prepared),
        _prepared_gate_up_args(_gate_up_inputs(300, 256, 768, "cpu")),
        "kind::mxf4nvf4",
    ),
    "w4a8_predecoded": (
        _kernel(_w4a8_predecoded),
        _predecoded_args(w4a8_inputs(300, 208, 512)),
        "kind::mxf8f6f4",
    ),
    "w4a8_predecoded_bytes": (
        _kernel(_w4a8_predecoded_bytes),
        _predecoded_args(w4a8_inputs(300, 208, 512), as_bytes=True),
        "kind::mxf8f6f4",
    ),
}


@pytest.mark.parametrize("plan", _PREPARED_PLANS.values(), ids=_PREPARED_PLANS.keys())
def test_prepared_plan_compiles_for_sm120a(plan) -> None:
    # Each prepared plan the GPU tests run, compiled offline for sm_120a as its launch on an RTX 5090 compiles it: the
    # activation's scale preparation alone and the GEMM reading the prepared weight data in place.
    kernel, args, kind = plan
    module = compile_sm120_offline(kernel, tuple(args))
    (wrapper,) = [p for p in wrapper_plans(module.source) if p["kind"] == SM120_KIND]
    assert wrapper.get("rhs_blocked") or wrapper.get("predecoded")
    assert ".target sm_120a" in module.ptx
    assert {
        mma.split(".")[3] for mma in module.instructions("mma.sync.aligned.kind")
    } == {kind}


@pytest.mark.sm120
@pytest.mark.cuda
@onlyBackends(["cute"])
@skipIfFn(not_sm120, "needs SM120 hardware")
class TestSm120PreparedGpu(RefEagerTestDisabled, TestCase):
    def _same(self, per_call, per_call_args, prepared, prepared_args) -> None:
        expected = per_call(*_fresh_out(per_call_args))
        got = prepared(*_fresh_out(prepared_args))
        self.assertTrue(torch.equal(got, expected), (got - expected).abs().max())

    def test_w4a4_bit_identical(self) -> None:
        torch.manual_seed(0)
        args = _w4a4_inputs(512, 384, 1024, DEVICE, signed=True)
        for tile_k in (128, 256):
            with self.subTest(tile_k=tile_k):
                self._same(
                    _kernel(_w4a4, cute_scaled_tile_k=tile_k),
                    args,
                    _kernel(_w4a4_prepared, cute_scaled_tile_k=tile_k),
                    _prepared_w4a4_args(args),
                )
        # A scale per output column (ExecuTorch's ROW_PTS).
        args[5] = torch.rand(args[3].shape[0], device=DEVICE) + 0.5
        self._same(
            _kernel(_w4a4_row_pts),
            args,
            _kernel(_w4a4_row_pts_prepared),
            _prepared_w4a4_args(args),
        )

    def test_blocked_sign_bits_are_ignored(self) -> None:
        # ``hl.dot_scaled`` reads E4M3 scales as unsigned and so does the MMA: a pre-blocked tensor whose bytes keep
        # their sign bit (``blocked_scales`` clears it) gives the same product.
        torch.manual_seed(0)
        args = _prepared_w4a4_args(_w4a4_inputs(256, 256, 512, DEVICE))
        signed = (args[4].view(torch.uint8) | 0x80).view(torch.float8_e4m3fn)
        kernel = _kernel(_w4a4_prepared)
        self._same(kernel, args, kernel, [*args[:4], signed, *args[5:]])

    def test_under_aligned_blocked_scales_are_staged(self) -> None:
        # A blocked tensor one byte into its storage gives the aligned tensor's result bit for bit: the launcher
        # copies it to an aligned buffer (``aligned_inputs``) for the GEMM's 32-bit scale reads.
        torch.manual_seed(0)
        w4a4 = _prepared_w4a4_args(_w4a4_inputs(256, 256, 512, DEVICE))
        kernel = _kernel(_w4a4_prepared)
        self._same(kernel, w4a4, kernel, [*w4a4[:4], _offset_view(w4a4[4]), *w4a4[5:]])
        w4a8 = _predecoded_args(w4a8_inputs(300, 208, 512, device=DEVICE))
        kernel = _kernel(_w4a8_predecoded)
        self._same(kernel, w4a8, kernel, [*w4a8[:3], _offset_view(w4a8[3]), *w4a8[4:]])

    def test_gate_up_bit_identical(self) -> None:
        torch.manual_seed(0)
        args = _gate_up_inputs(300, 256, 768, DEVICE, signed=True)
        self._same(
            _kernel(_gate_up),
            args,
            _kernel(_gate_up_prepared),
            _prepared_gate_up_args(args),
        )

    def test_w4a8_predecoded_bit_identical(self) -> None:
        # The pre-decoded kernel (float8 and uint8 weight) runs once; both per-call decodes must match it.
        torch.manual_seed(0)
        args = w4a8_inputs(300, 208, 512, device=DEVICE)
        prepared = {
            as_bytes: _kernel(fn)(
                *_fresh_out(_predecoded_args(args, as_bytes=as_bytes))
            )
            for fn, as_bytes in (
                (_w4a8_predecoded, False),
                (_w4a8_predecoded_bytes, True),
            )
        }
        self.assertTrue(torch.equal(prepared[True], prepared[False]))
        for decode in ("vec", "scalar"):
            with self.subTest(decode=decode):
                expected = _kernel(w4a8_mx, cute_w4a8_decode=decode)(*_fresh_out(args))
                self.assertTrue(
                    torch.equal(prepared[False], expected),
                    (prepared[False] - expected).abs().max(),
                )


@functools.cache
def _reference(fn):
    """``fn`` in reference mode (eager PyTorch), with ``_kernel``'s tiles, once per module."""
    return helion.kernel(
        fn,
        backend="cute",
        static_shapes=True,
        ref_mode=helion.RefMode.EAGER,
        config=helion.Config(block_sizes=[32, 32]),
    )


@onlyBackends(["cute"])
class TestSm120PreparedReference(TestCase):
    def test_prepared_sources_compute_the_per_call_sources(self) -> None:
        # In reference mode, on CPU, the prepared sources' gathers read the values the per-call sources load:
        # ``_w4a4_prepared`` over ``blocked_scales`` of signed weight scales gives ``_w4a4``'s result bit for bit, as
        # does ``_gate_up_prepared`` over ``gate_up_blocked_scales``, and so do blocked bytes that keep their sign bits
        # (``hl.dot_scaled``'s E4M3 scales are UE4M3; ``blocked_scales`` clears the bits, the GPU test
        # ``test_blocked_sign_bits_are_ignored`` sets them again).
        torch.manual_seed(0)
        w4a4 = _w4a4_inputs(256, 256, 512, "cpu", signed=True)
        gate_up = _gate_up_inputs(300, 256, 768, "cpu", signed=True)
        for name, per_call, args, prepared, prepared_args, blocked in (
            ("w4a4", _w4a4, w4a4, _w4a4_prepared, _prepared_w4a4_args(w4a4), 4),
            (
                "gate_up",
                _gate_up,
                gate_up,
                _gate_up_prepared,
                _prepared_gate_up_args(gate_up),
                5,
            ),
        ):
            with self.subTest(name):
                expected = _reference(per_call)(*_fresh_out(args))
                self.assertFalse(expected.isnan().any())
                got = _reference(prepared)(*_fresh_out(prepared_args))
                self.assertTrue(torch.equal(got, expected))
                signed = list(prepared_args)
                signed[blocked] = (signed[blocked].view(torch.uint8) | 0x80).view(
                    torch.float8_e4m3fn
                )
                got = _reference(prepared)(*_fresh_out(signed))
                self.assertTrue(torch.equal(got, expected))
