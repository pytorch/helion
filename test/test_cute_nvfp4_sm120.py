"""SM120 native NVFP4 W4A4 ``hl.dot_scaled`` (``nvfp4_sm120``): the row-scale and fused gate_up plans.

CPU tests bind for a modelled RTX 5090 (capability 12.0, 170 SMs, 99 KiB SMEM) and check which forms the native
plan proves (and so take it by default), its ``cute_scaled_tile_k`` knob, the wrapper plan and its rendered host
entry, and compile the plans the GPU tests run for sm_120a without a device.  The ``cuda`` tests run on SM120
hardware against the float64 product of the dequantized operands.
"""

from __future__ import annotations

import contextlib
import functools
import io
from typing import cast

import pytest
import torch

import helion
from helion._compiler.cute.block_scaled_config import block_scaled_workspace_shape
from helion._compiler.cute.block_scaled_config import normalize_block_scaled_config
from helion._compiler.cute.block_scaled_match import broadcast_vector
from helion._compiler.cute.sm120_block_scaled_entry import make_sm120_entry
from helion._compiler.cute.sm120_block_scaled_entry import nvfp4_entry_source
from helion._compiler.cute.sm120_block_scaled_plan import SM120_KIND
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing import skipIfFn
from helion._testing import skipIfNotCUDA
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_offline import compile_sm120_offline
from helion._testing.cute_sm120 import not_sm100
from helion._testing.cute_sm120 import not_sm120
from helion._testing.cute_sm120 import run_preparation
from helion._testing.cute_sm120 import sm120_plan
from helion._testing.cute_sm120 import sm120_render_target
from helion._testing.dot_scaled import decode_e2m1
from helion.autotuner.config_generation import ConfigGeneration
from helion.experimental.sm120_prepared import blocked_scales
from helion.experimental.sm120_prepared import gate_up_blocked_scales
import helion.language as hl
from helion.language import memory_ops
from helion.runtime.cute.launch_descriptor import _staged_operands

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_scale(
    x: torch.Tensor,
    sx: torch.Tensor,
    w: torch.Tensor,
    sw: torch.Tensor,
    g: torch.Tensor,
    pts: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    m, _ = x.shape
    n = w.shape[0]
    for row, col in hl.tile([m, n]):
        acc = hl.zeros([row, col], dtype=torch.float32)
        acc = hl.dot_scaled(
            x[row, :], sx[row, :], "e2m1", w[col, :].T, sw[col, :], "e2m1", acc=acc
        )
        out[row, col] = ((acc * g[row][:, None]) * pts[0]).to(out.dtype)
    return out


# The row-scale form with a per-output-column scale (a fused projection's per-part scales expanded to one per weight
# row), spelled with a fresh output and ``pts[col][None, :]``.
@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_pts(
    x: torch.Tensor,
    sx: torch.Tensor,
    g: torch.Tensor,
    w: torch.Tensor,
    sw: torch.Tensor,
    pts: torch.Tensor,
) -> torch.Tensor:
    m, _ = x.shape
    n = w.shape[0]
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for row, col in hl.tile([m, n]):
        acc = hl.zeros([row, col], dtype=torch.float32)
        acc = hl.dot_scaled(
            x[row, :], sx[row, :], "e2m1", w[col, :].T, sw[col, :], "e2m1", acc=acc
        )
        out[row, col] = (acc * g[row][:, None] * pts[col][None, :]).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_pts_bare(
    x: torch.Tensor,
    sx: torch.Tensor,
    w: torch.Tensor,
    sw: torch.Tensor,
    g: torch.Tensor,
    pts: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``_row_scale`` with the bare 1-D ``pts[col]`` load (broadcast along M) in place of ``pts[0]``."""
    m, _ = x.shape
    n = w.shape[0]
    for row, col in hl.tile([m, n]):
        acc = hl.zeros([row, col], dtype=torch.float32)
        acc = hl.dot_scaled(
            x[row, :], sx[row, :], "e2m1", w[col, :].T, sw[col, :], "e2m1", acc=acc
        )
        out[row, col] = ((acc * g[row][:, None]) * pts[col]).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_broadcast(
    x: torch.Tensor,
    sx: torch.Tensor,
    w: torch.Tensor,
    sw: torch.Tensor,
    g: torch.Tensor,
    pts: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    m, _ = x.shape
    n = w.shape[0]
    for row, col in hl.tile([m, n]):
        acc = hl.dot_scaled(
            x[row, :], sx[row, :], "e2m1", w[col, :].T, sw[col, :], "e2m1"
        )
        # ``g[row]`` along the columns: element [i, j] is scaled by g[j], not g[i].
        out[row, col] = ((acc * g[row].unsqueeze(0)) * pts[0]).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _broadcasts(x: torch.Tensor, v: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    for row, col in hl.tile([m, n]):
        t = x[row, col]
        out[row, col] = (
            t * v[col]
            + t * v[col][None, :]
            + t * v[col].unsqueeze(0)
            + t * v[col].view(1, -1)
            + t * v[col].expand(row.block_size, col.block_size)
            + t * v[row][:, None]
            + t * v[row].unsqueeze(1)
        )
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
)
def _gate_up(
    x: torch.Tensor,
    sx: torch.Tensor,
    w_gate: torch.Tensor,
    s_gate: torch.Tensor,
    w_up: torch.Tensor,
    s_up: torch.Tensor,
    g: torch.Tensor,
    pts: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    m, _ = x.shape
    n = w_gate.shape[0]
    for row, col in hl.tile([m, n]):
        gate = hl.dot_scaled(
            x[row, :], sx[row, :], "e2m1", w_gate[col, :].T, s_gate[col, :], "e2m1"
        )
        up = hl.dot_scaled(
            x[row, :], sx[row, :], "e2m1", w_up[col, :].T, s_up[col, :], "e2m1"
        )
        scale = g[row][:, None]
        gate = ((gate * scale) * pts[0]).to(out.dtype).to(torch.float32)
        up = ((up * scale) * pts[0]).to(out.dtype).to(torch.float32)
        act = (gate / (1 + torch.exp(-gate))).to(out.dtype).to(torch.float32)
        out[row, col] = (act * up).to(out.dtype)
    return out


# The gate_up epilogue with a scale per weight half, ``pts_gate[col]`` / ``pts_up[col]`` (the halves of one per-row
# ``pts`` vector of the gate|up weight) or one element each.
@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
)
def _gate_up_row_pts(
    x: torch.Tensor,
    sx: torch.Tensor,
    w_gate: torch.Tensor,
    s_gate: torch.Tensor,
    w_up: torch.Tensor,
    s_up: torch.Tensor,
    g: torch.Tensor,
    pts_gate: torch.Tensor,
    pts_up: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    m, _ = x.shape
    n = w_gate.shape[0]
    for row, col in hl.tile([m, n]):
        acc_g = hl.zeros([row, col], dtype=torch.float32)
        acc_g = hl.dot_scaled(
            x[row, :],
            sx[row, :],
            "e2m1",
            w_gate[col, :].T,
            s_gate[col, :],
            "e2m1",
            acc=acc_g,
        )
        acc_u = hl.zeros([row, col], dtype=torch.float32)
        acc_u = hl.dot_scaled(
            x[row, :],
            sx[row, :],
            "e2m1",
            w_up[col, :].T,
            s_up[col, :],
            "e2m1",
            acc=acc_u,
        )
        # the [1, col tile] view for the gate half, the bare 1-D load for the up half
        gate = (acc_g * g[row][:, None] * pts_gate[col][None, :]).to(torch.bfloat16)
        up = (acc_u * g[row][:, None] * pts_up[col]).to(torch.bfloat16)
        gate, up = gate.to(torch.float32), up.to(torch.float32)
        act = (gate / (1.0 + torch.exp(-gate))).to(torch.bfloat16).to(torch.float32)
        out[row, col] = (act * up).to(out.dtype)
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
)
def _gate_up_split_pts(
    x: torch.Tensor,
    sx: torch.Tensor,
    w_gate: torch.Tensor,
    s_gate: torch.Tensor,
    w_up: torch.Tensor,
    s_up: torch.Tensor,
    g: torch.Tensor,
    pts_gate: torch.Tensor,
    pts_up: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    m, _ = x.shape
    n = w_gate.shape[0]
    for row, col in hl.tile([m, n]):
        acc_g = hl.zeros([row, col], dtype=torch.float32)
        acc_g = hl.dot_scaled(
            x[row, :],
            sx[row, :],
            "e2m1",
            w_gate[col, :].T,
            s_gate[col, :],
            "e2m1",
            acc=acc_g,
        )
        acc_u = hl.zeros([row, col], dtype=torch.float32)
        acc_u = hl.dot_scaled(
            x[row, :],
            sx[row, :],
            "e2m1",
            w_up[col, :].T,
            s_up[col, :],
            "e2m1",
            acc=acc_u,
        )
        gate = (
            (acc_g * g[row][:, None] * pts_gate[0]).to(torch.bfloat16).to(torch.float32)
        )
        up = (acc_u * g[row][:, None] * pts_up[0]).to(torch.bfloat16).to(torch.float32)
        act = (gate / (1.0 + torch.exp(-gate))).to(torch.bfloat16).to(torch.float32)
        out[row, col] = (act * up).to(out.dtype)
    return out


def _scales(
    rows: int, groups: int, device: str, scale_max: float = 1.75
) -> torch.Tensor:
    if device == "cpu":
        return torch.empty((rows, groups), dtype=torch.float8_e4m3fn)
    low = scale_max / 7
    return (torch.rand(rows, groups, device=device) * (scale_max - low) + low).to(
        torch.float8_e4m3fn
    )


def _packed(rows: int, k: int, device: str) -> torch.Tensor:
    if device == "cpu":
        return torch.empty((rows, k // 2), dtype=torch.uint8)
    return torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8, device=device)


def _vectors(m: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    if device == "cpu":
        return torch.empty(m), torch.empty(1)
    return torch.rand(m, device=device) + 0.5, torch.tensor([0.75], device=device)


def _row_inputs(
    m: int,
    n: int,
    k: int,
    *,
    device: str = "cpu",
    out_dtype: torch.dtype = torch.bfloat16,
) -> list[torch.Tensor]:
    """(x, sx, w, sw, g, pts, out) of the row-scale kernel."""
    g, pts = _vectors(m, device)
    return [
        _packed(m, k, device),
        _scales(m, k // 16, device),
        _packed(n, k, device),
        _scales(n, k // 16, device),
        g,
        pts,
        torch.empty((m, n), dtype=out_dtype, device=device),
    ]


def _part_pts(parts: tuple[int, ...], device: str) -> torch.Tensor:
    """A per-row scale vector of a fused projection: one per-tensor scale per part (e.g. q, k, v), expanded to
    the part's weight rows."""
    if device == "cpu":
        return torch.empty(sum(parts))
    values = torch.rand(len(parts), device=device) + 0.5
    return torch.cat([v.expand(rows) for v, rows in zip(values, parts, strict=True)])


def _row_pts_inputs(
    m: int, n: int, k: int, *, device: str = "cpu", parts: tuple[int, ...] | None = None
) -> list[torch.Tensor]:
    """(x, sx, g, w, sw, pts) of ``_row_pts``: ``pts`` one value per output column, random or (``parts``) one per
    fused part."""
    x, sx, w, sw, g, _, _ = _row_inputs(m, n, k, device=device)
    if parts is not None:
        pts = _part_pts(parts, device)
    elif device == "cpu":
        pts = torch.empty(n)
    else:
        pts = torch.rand(n, device=device) + 0.5
    return [x, sx, g, w, sw, pts]


def _gate_up_inputs(
    m: int,
    n: int,
    k: int,
    *,
    device: str = "cpu",
    out_dtype: torch.dtype = torch.bfloat16,
    scale_max: float = 1.75,
) -> list[torch.Tensor]:
    """(x, sx, w_gate, s_gate, w_up, s_up, g, pts, out): the halves of one [2N, K / 2] gate|up weight."""
    w, sw = _packed(2 * n, k, device), _scales(2 * n, k // 16, device, scale_max)
    g, pts = _vectors(m, device)
    return [
        _packed(m, k, device),
        _scales(m, k // 16, device, scale_max),
        w[:n],
        sw[:n],
        w[n:],
        sw[n:],
        g,
        pts,
        torch.empty((m, n), dtype=out_dtype, device=device),
    ]


def _half_scale_inputs(
    m: int, n: int, k: int, *, device: str = "cpu", per_column: bool = True
) -> list[torch.Tensor]:
    """``_gate_up_inputs`` with a scale per weight half: the [N] halves of one per-row [2N] ``pts`` of the
    gate|up weight or, with ``per_column=False``, one element each."""
    args = _gate_up_inputs(m, n, k, device=device)
    rows = 2 * n if per_column else 2
    if device == "cpu":
        pts = torch.empty(rows)
    else:
        pts = torch.rand(rows, device=device) + 0.5
    half = rows // 2
    return [*args[:7], pts[:half], pts[half:], args[8]]


def _dequantize(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """float64 [rows, K] of E2M1 pairs (``decode_e2m1``: low nibble first) times their per-16 UE4M3 scales
    (``hl.dot_scaled``'s E4M3 scales are unsigned: a set sign bit is ignored)."""
    return decode_e2m1(packed, 1).double() * scale.double().abs().repeat_interleave(
        16, 1
    )


def _assert_row_scale(out: torch.Tensor, args: list[torch.Tensor]) -> None:
    """``out`` of a row-scale kernel (``_row_scale``'s argument order) is ``(acc * g[m]) * pts[n]`` (``pts`` one
    element, or one per output column) rounded once; the accumulator's own error stays far below an ulp."""
    x, sx, w, sw, g, pts = args[:6]
    accumulator = (_dequantize(x, sx) @ _dequantize(w, sw).T).float()
    expected = ((accumulator * g[:, None]) * pts[None, :]).to(out.dtype).double()
    torch.testing.assert_close(
        out.double(),
        expected,
        rtol={torch.bfloat16: 2**-7, torch.float16: 2**-10}[out.dtype],
        atol=2**-14 * expected.abs().max().item(),
    )


def _assert_gate_up(out: torch.Tensor, args: list[torch.Tensor]) -> None:
    """``out`` of a gate_up kernel (``_gate_up_row_pts``' argument order; a shared ``pts`` stands for both halves'):
    per half ``(acc * g[m]) * pts[n]`` rounded, then the rounded SiLU product."""
    x, sx, w_gate, s_gate, w_up, s_up, g, pts_gate, pts_up = args[:9]
    xd = _dequantize(x, sx)
    dtype = out.dtype
    gate, up = (
        (((xd @ _dequantize(w, s).T).float() * g[:, None]) * pts.expand(w.shape[0]))
        .to(dtype)
        .float()
        for w, s, pts in ((w_gate, s_gate, pts_gate), (w_up, s_up, pts_up))
    )
    act = (gate / (1 + torch.exp(-gate))).to(dtype).float()
    expected = (act * up).to(dtype).double()
    assert expected.isfinite().all()
    # The intermediate roundings can carry a one-ulp accumulator difference into the product.
    torch.testing.assert_close(
        out.double(),
        expected,
        rtol={torch.bfloat16: 2**-6, torch.float16: 2**-9}[dtype],
        atol=2**-14 * expected.abs().max().item(),
    )


@onlyBackends(["cute"])
class TestSm120Nvfp4Plan(TestCase):
    def _bind(self, kernel: object, args: list[torch.Tensor]) -> object:
        with sm120_render_target():
            return kernel._bind_isolated(tuple(args))  # pyrefly: ignore[missing-attribute]

    def _plan(self, bound: object, **config: object) -> dict[str, object]:
        with sm120_render_target():
            default = bound.config_spec.default_config().config  # pyrefly: ignore[missing-attribute]
            source = bound.to_code(helion.Config.from_dict(default | config))  # pyrefly: ignore[missing-attribute]
        (plan,) = [p for p in wrapper_plans(source) if p["kind"] == SM120_KIND]
        return plan

    def test_row_scale_takes_the_native_plan(self) -> None:
        # K = 192 is not a multiple of the 128-element CTA tile K: the last K tile is partial.
        m, n, k = 300, 208, 192
        bound = self._bind(_row_scale, _row_inputs(m, n, k))
        spec = bound.config_spec
        self.assertIs(spec.cute_sm120_block_scaled_available, True)
        self.assertEqual(spec.cute_sm120_block_scaled_tile_k, (128, 256))
        self.assertIs(spec.default_config().config.get("cute_scaled_mma"), True)
        plan = self._plan(bound)
        mp, np_, kp = block_scaled_workspace_shape(m, n, 2 * k, 128, 128)
        self.assertEqual(
            (plan["format"], plan["m"], plan["n"], plan["k"], plan["tile_k"]),
            ("nvfp4", m, n, k, 128),
        )
        self.assertEqual(plan["workspace_bytes"], (mp + np_) * kp // 32)
        self.assertEqual(
            plan["operands"],
            (
                *("lhs", "rhs", "lhs_scale", "rhs_scale", "workspace", "out"),
                *("row_scale", "pts"),
            ),
        )
        self.assertEqual(plan["lhs_scale_address"], "row * 12 + group * 1")
        self.assertIs(plan["scale_words"], True)
        self.assertIs(plan["gate_up"], False)
        # The 32-bit scale loads need aligned bases: the launcher stages both scale tensors when under-aligned.
        staged = dict(_staged_operands([plan]))
        for key in ("lhs_idx", "rhs_idx", "lhs_scale_idx", "rhs_scale_idx"):
            self.assertIs(staged[plan[key]], False)
        self.assertIs(staged[plan["out_idx"]], True)
        entry = nvfp4_entry_source(plan)
        compile(entry, "<entry>", "exec")
        # The 32-bit word holding groups 4q .. 4q + 3 (group = 4q) sits at the byte address of group 4q.
        self.assertIn(
            "[(row * 12 + group * 1) // 4]) & cutlass.Uint32(0x7F7F7F7F)", entry
        )
        self.assertIn(
            "dtype=cutlass.Float4E2M1FN), cute.make_layout((208, 192, 1)", entry
        )
        self.assertIn("_gemm(a3, b3, sfa, sfb, c3, (g, pts), 170, stream)", entry)
        self.assertIs(plan["column_pts"], False)

    def test_row_scale_per_column_pts_takes_the_plan(self) -> None:
        # The per-column row-scale form, ``pts[col][None, :]`` with a fresh output, and
        # the bare ``pts[col]`` load: one value per output column, the row-scale entry and operands.
        m, n, k = 300, 208, 192
        x, sx, g, w, sw, pts = _row_pts_inputs(m, n, k)
        for name, kernel, args in (
            ("[1, col] view, fresh output", _row_pts, [x, sx, g, w, sw, pts]),
            (
                "bare load",
                _row_pts_bare,
                [x, sx, w, sw, g, pts, torch.empty(m, n, dtype=torch.bfloat16)],
            ),
        ):
            with self.subTest(name):
                bound = self._bind(kernel, args)
                self.assertIs(bound.config_spec.cute_sm120_block_scaled_available, True)
                plan = self._plan(bound)
                self.assertEqual(
                    (plan["column_pts"], plan["gate_up"], plan["half_scales"]),
                    (True, False, False),
                )
                self.assertEqual(plan["operands"][-2:], ("row_scale", "pts"))
                entry = nvfp4_entry_source(plan)
                compile(entry, "<entry>", "exec")
                self.assertIn(
                    "_gemm(a3, b3, sfa, sfb, c3, (g, pts), 170, stream)", entry
                )

    def test_gate_up_takes_the_fused_plan(self) -> None:
        m, n, k = 300, 192, 512
        bound = self._bind(_gate_up, _gate_up_inputs(m, n, k))
        self.assertIs(bound.config_spec.cute_sm120_block_scaled_available, True)
        plan = self._plan(bound)
        mp, np_, kp = block_scaled_workspace_shape(m, 2 * n, 2 * k, 128, 128)
        self.assertEqual((plan["n"], plan["gate_up"]), (n, True))
        self.assertEqual(plan["workspace_bytes"], (mp + np_) * kp // 32)
        self.assertEqual(plan["operands"][-3:], ("row_scale", "pts", "rhs_up_scale"))
        entry = nvfp4_entry_source(plan)
        compile(entry, "<entry>", "exec")
        # One view of w_gate covers both halves, interleaved by the 32-column epilogue block.
        self.assertIn("cute.make_layout(((32, 2, 6), 512, 1)", entry)
        self.assertIn("row = blocked // 64 * 32 + blocked % 32", entry)
        self.assertEqual(plan["rhs_up_scale_address"], "row * 32 + group * 1")
        self.assertIn(
            "recast_ptr(sbu.iterator, dtype=cutlass.Uint32)[(row * 32 + group * 1) // 4]",
            entry,
        )

    def test_gate_up_scale_per_half_takes_the_plan(self) -> None:
        m, n, k = 300, 192, 512
        for name, kernel, per_column in (
            ("per output column", _gate_up_row_pts, True),
            ("per tensor", _gate_up_split_pts, False),
        ):
            with self.subTest(name):
                bound = self._bind(
                    kernel, _half_scale_inputs(m, n, k, per_column=per_column)
                )
                self.assertIs(bound.config_spec.cute_sm120_block_scaled_available, True)
                plan = self._plan(bound)
                self.assertEqual((plan["gate_up"], plan["half_scales"]), (True, True))
                self.assertEqual(
                    plan["operands"][-4:],
                    ("row_scale", "pts", "rhs_up_scale", "pts_up"),
                )
                entry = nvfp4_entry_source(plan)
                compile(entry, "<entry>", "exec")
                self.assertIn("sbu: cute.Tensor, pts_up: cute.Tensor, ", entry)
                self.assertIn(
                    "_gemm(a3, b3, sfa, sfb, c3, (g, pts, pts_up), 170, stream)", entry
                )
        # One shared per-tensor scale keeps the gate_up epilogue that multiplies it in the output conversion.
        plan = self._plan(self._bind(_gate_up, _gate_up_inputs(m, n, k)))
        self.assertIs(plan["half_scales"], False)
        self.assertIn("(g, pts), 170, stream)", nvfp4_entry_source(plan))

    def test_proved_gate_up_does_not_warn_fast_math_unused(self) -> None:
        # The gate_up kernels compute an exp and a division, but a proved plan's epilogue ignores fast_math (and
        # without the plan an e2m1 dot does not lower on SM120): no FastMathUnused. Unproved, the kernel warns.
        separate = _gate_up_inputs(256, 192, 512)
        separate[4] = separate[4].clone()
        for name, args, warns in (
            ("proved", _gate_up_inputs(256, 192, 512), False),
            ("separate gate and up weights", separate, True),
        ):
            with self.subTest(name):
                buffer = io.StringIO()
                with contextlib.redirect_stderr(buffer):
                    bound = self._bind(_gate_up, args)
                self.assertIs(
                    bound.config_spec.cute_sm120_block_scaled_available, not warns
                )
                self.assertEqual("FastMathUnused" in buffer.getvalue(), warns)

    def test_tile_k_knob(self) -> None:
        bound = self._bind(_row_scale, _row_inputs(256, 384, 512))
        spec = bound.config_spec
        self.assertEqual(spec.cute_sm120_block_scaled_tile_k, (128, 256))
        self.assertEqual(spec._flat_fields()["cute_scaled_tile_k"].choices, (128, 256))
        self.assertEqual(self._plan(bound, cute_scaled_tile_k=256)["tile_k"], 256)
        # Both knobs are implicit-default keys: a config that omits them takes the native plan at tile K 128.
        with sm120_render_target():
            source = bound.to_code(helion.Config(block_sizes=[32, 32]))
        (plan,) = [p for p in wrapper_plans(source) if p["kind"] == SM120_KIND]
        self.assertEqual(plan["tile_k"], 128)
        with self.assertRaisesRegex(helion.exc.InvalidConfig, "cute_scaled_tile_k"):
            self._plan(bound, cute_scaled_tile_k=64)
        config: dict[str, object] = {"cute_scaled_tile_k": 64}
        normalize_block_scaled_config(
            config,
            available=True,
            capability=(12, 0),
            fix_invalid=True,
            sm120_available=True,
            sm120_tile_k=(128, 256),
        )
        self.assertEqual(config, {"cute_scaled_mma": True, "cute_scaled_tile_k": 128})
        # K = 128: one 128-element tile covers K, a 256-element one would load only zeros past it.
        bound = self._bind(_row_scale, _row_inputs(300, 208, 128))
        self.assertEqual(bound.config_spec.cute_sm120_block_scaled_tile_k, (128,))
        with self.assertRaisesRegex(helion.exc.InvalidConfig, "cute_scaled_tile_k"):
            self._plan(bound, cute_scaled_tile_k=256)

    def test_entry_rechecks_the_tile_k(self) -> None:
        # The nvfp4 host entry re-checks the plan's CTA tile K against the knob's choices for its K before it builds
        # the GEMM (the SM120 host wrapper itself checks only what every format shares).
        for tile_k in (64, 256, 512):
            plan = {"format": "nvfp4", "tile_k": tile_k, "k": 128, "gate_up": False}
            with self.assertRaisesRegex(helion.exc.BackendUnsupported, "CTA tile K"):
                make_sm120_entry(plan)

    def test_proved_kernels_search_the_native_plan_alone(self) -> None:
        # The generic CuTe lowering refuses e2m1 operands on every config: a proved NVFP4 kernel offers
        # cute_scaled_mma=True alone, every config of its random population renders the native plan, and an explicit
        # False is invalid.
        for name, kernel, args in (
            ("row scale", _row_scale, _row_inputs(300, 208, 192)),
            ("gate_up", _gate_up, _gate_up_inputs(256, 192, 512)),
        ):
            with self.subTest(name), sm120_render_target():
                bound = kernel._bind_isolated(tuple(args))  # pyrefly: ignore[missing-attribute]
                spec = bound.config_spec
                self.assertIs(spec.cute_sm120_block_scaled_native_only, True)
                self.assertEqual(
                    spec._flat_fields()["cute_scaled_mma"].choices, (True,)
                )
                for config in ConfigGeneration(spec).random_population(12):
                    self.assertIsNot(config.config.get("cute_scaled_mma"), False)
                    self.assertIn(SM120_KIND, bound.to_code(config))
                default = spec.default_config().config
                with self.assertRaisesRegex(
                    helion.exc.InvalidConfig, "no generic CuTe lowering"
                ):
                    bound.to_code(
                        helion.Config.from_dict(default | {"cute_scaled_mma": False})
                    )

    def test_unproved_forms_are_not_native(self) -> None:
        separate = _gate_up_inputs(256, 192, 512)
        separate[4] = separate[4].clone()
        uint8_scales = _row_inputs(256, 256, 256)
        uint8_scales[1] = uint8_scales[1].view(torch.uint8)
        uint8_scales[3] = uint8_scales[3].view(torch.uint8)
        whole_pts = _half_scale_inputs(256, 192, 512)
        whole_pts[7] = whole_pts[8] = torch.empty(2 * 192)
        long_scalars = _half_scale_inputs(256, 192, 512, per_column=False)
        long_scalars[7] = long_scalars[8] = torch.empty(2)
        long_row_pts = _row_pts_inputs(256, 256, 256)
        long_row_pts[5] = torch.empty(512)
        for name, kernel, args in (
            # square tiles, so the [1, tile] view type-checks
            ("column broadcast", _column_broadcast, _row_inputs(256, 256, 256)),
            ("uint8 (E8M0) scales", _row_scale, uint8_scales),
            (
                "fp32 output",
                _row_scale,
                _row_inputs(256, 256, 256, out_dtype=torch.float32),
            ),
            # w_up is not the second half of w_gate's storage: the fused view would read past w_gate
            ("separate gate and up weights", _gate_up, separate),
            # N / 2 = 96: a CTA tile would hold half a gate|up column-block pair
            ("gate_up width", _gate_up, _gate_up_inputs(256, 96, 512)),
            # a per-column scale indexed by the column tile must hold one value per output column, not 2N
            ("per-column scale length", _gate_up_row_pts, whole_pts),
            # a per-tensor scale is one element
            ("per-tensor scale length", _gate_up_split_pts, long_scalars),
            # the row-scale form's per-column scale holds one value per output column, not 2N
            ("row-scale per-column scale length", _row_pts, long_row_pts),
        ):
            with self.subTest(name):
                bound = self._bind(kernel, args)
                self.assertIs(
                    bound.config_spec.cute_sm120_block_scaled_available, False
                )
                self.assertIsNot(
                    bound.config_spec.default_config().config.get("cute_scaled_mma"),
                    True,
                )

    def test_gate_up_binding_follows_the_weight_storage(self) -> None:
        # The fused view reads w_up through w_gate, so the bound kernel is keyed on their adjacency: separately
        # allocated weights bind apart (without the plan), and fresh adjacent halves reuse the native binding.
        m, n, k = 256, 192, 512
        separate = _gate_up_inputs(m, n, k)
        separate[4] = separate[4].clone()
        with sm120_render_target():
            first = _gate_up.bind(tuple(_gate_up_inputs(m, n, k)))
            apart = _gate_up.bind(tuple(separate))
            again = _gate_up.bind(tuple(_gate_up_inputs(m, n, k)))
        self.assertIs(first.config_spec.cute_sm120_block_scaled_available, True)
        self.assertIsNot(apart, first)
        self.assertIs(apart.config_spec.cute_sm120_block_scaled_available, False)
        self.assertIs(again, first)

    def test_broadcast_vector_axes(self) -> None:
        # ``block_scaled_match.broadcast_vector`` per axis: a column vector (axis 1: the bare 1-D load, ``[None, :]``,
        # ``unsqueeze(0)``, ``view(1, -1)``, the expanded bare load; the gate_up plan's per-column scales) and a row
        # vector (axis 0: ``[:, None]``, ``unsqueeze(1)``; ``g``); each orientation is refused for the other axis.
        m = n = 64
        args = (torch.empty(m, n), torch.empty(n), torch.empty(m, n))
        bound = self._bind(_broadcasts, list(args))
        host = bound.host_function
        graph = host.device_ir.graphs[host.device_ir.root_ids[0]].graph
        (store,) = graph.find_nodes(op="call_function", target=memory_ops.store)
        row, col = store.args[1]
        products = list(
            graph.find_nodes(op="call_function", target=torch.ops.aten.mul.Tensor)
        )
        self.assertEqual(len(products), 7)
        with bound.env:
            for product, axis in zip(products, (1, 1, 1, 1, 1, 0, 0), strict=True):
                vector, index = product.args[1], (row, col)[axis]
                with self.subTest(view=str(vector.target)):
                    found = broadcast_vector(vector, index, axis)
                    self.assertIsNotNone(found)
                    self.assertEqual(tuple(found.shape), (n,))
                    self.assertIsNone(broadcast_vector(vector, index, 1 - axis))

    def test_byte_preparation_for_strided_scales(self) -> None:
        # Column-major scales (group stride != 1): one byte per thread, nothing staged for the scales.
        args = _row_inputs(300, 208, 192)
        args[1] = args[1].T.contiguous().T
        plan = self._plan(self._bind(_row_scale, args))
        self.assertEqual(plan["lhs_scale_address"], "row * 1 + group * 300")
        self.assertIs(plan["scale_words"], False)
        self.assertNotIn("aligned_inputs", plan)
        self.assertNotIn(plan["lhs_scale_idx"], dict(_staged_operands([plan])))
        entry = nvfp4_entry_source(plan)
        compile(entry, "<entry>", "exec")
        self.assertIn("[row * 1 + group * 300]) & cutlass.Uint8(0x7F)", entry)


def _column_major_scales(args: list[torch.Tensor]) -> list[torch.Tensor]:
    """``args`` of ``_row_scale`` with both scale tensors column-major: the byte-wise preparation."""
    args = list(args)
    for index in (1, 3):
        args[index] = args[index].T.contiguous().T
    return args


# The GPU tests' plans (kernel, arguments, config): each epilogue mode (row scale with one pts or a pts per output
# column; gate_up with one shared pts, a pts per output column of each half, or one per half), both CTA tile Ks, both
# output dtypes with partial tiles, and the word and byte scale preparations.
_GPU_PLANS = {
    "row_scale_bf16_tile_k_256_partial": (_row_scale, _row_inputs(256, 384, 384), {"cute_scaled_tile_k": 256}),
    "row_scale_fp16_partial_tiles": (_row_scale, _row_inputs(300, 208, 192, out_dtype=torch.float16), {}),
    "row_scale_byte_preparation": (_row_scale, _column_major_scales(_row_inputs(300, 208, 192)), {}),
    "row_scale_per_column_pts": (_row_pts, _row_pts_inputs(300, 208, 192), {}),
    "gate_up_bf16_tile_k_256": (_gate_up, _gate_up_inputs(256, 256, 512), {"cute_scaled_tile_k": 256}),
    "gate_up_fp16_partial_tiles": (_gate_up, _gate_up_inputs(300, 192, 192, out_dtype=torch.float16), {}),
    "gate_up_per_column_scales": (_gate_up_row_pts, _half_scale_inputs(300, 192, 192), {}),
    "gate_up_per_tensor_scale_per_half": (_gate_up_split_pts, _half_scale_inputs(256, 256, 512, per_column=False), {}),
}  # fmt: skip


@pytest.mark.parametrize("plan", _GPU_PLANS.values(), ids=_GPU_PLANS.keys())
def test_plan_compiles_for_sm120a(
    plan: tuple[object, list[torch.Tensor], dict[str, object]],
) -> None:
    # Each plan the GPU tests run, compiled offline for sm_120a as its launch on an RTX 5090 compiles it: the scale
    # preparation and the block-scaled GEMM with the plan's epilogue mode (ptxas fails a GEMM whose stage ring
    # overflows the 99 KiB of SMEM).
    kernel, args, config = plan
    module = compile_sm120_offline(kernel, tuple(args), **config)
    assert SM120_KIND in module.source
    assert ".target sm_120a" in module.ptx
    assert {
        mma.split(".")[3] for mma in module.instructions("mma.sync.aligned.kind")
    } == {"kind::mxf4nvf4"}


@pytest.mark.sm120
@pytest.mark.cuda
@onlyBackends(["cute"])
@skipIfFn(not_sm120, "needs SM120 hardware")
class TestSm120Nvfp4Gpu(RefEagerTestDisabled, TestCase):
    def _run(
        self, kernel: object, args: list[torch.Tensor], **config: object
    ) -> torch.Tensor:
        out = args[-1]
        out.fill_(float("nan"))
        bound = kernel.bind(tuple(args))  # pyrefly: ignore[missing-attribute]
        default = bound.config_spec.default_config()
        self.assertIs(default.config.get("cute_scaled_mma"), True)
        chosen = helion.Config.from_dict(default.config | config)
        self.assertIn(SM120_KIND, bound.to_code(chosen))
        bound.compile_config(chosen)(*args)
        return out

    def _check_row_scale(self, args: list[torch.Tensor], **config: object) -> None:
        _assert_row_scale(self._run(_row_scale, args, **config), args)

    def _check_gate_up(self, args: list[torch.Tensor], **config: object) -> None:
        pts = args[7]
        _assert_gate_up(self._run(_gate_up, args, **config), [*args[:8], pts])

    def test_row_scale_bf16_tile_k_256_partial(self) -> None:
        # K = 384 at tile K 256: the second K tile is half past K.
        torch.manual_seed(0)
        self._check_row_scale(
            _row_inputs(256, 384, 384, device=DEVICE), cute_scaled_tile_k=256
        )

    def test_row_scale_fp16_partial_tiles(self) -> None:
        # K % 128 != 0 (a partial K tile), M and N not multiples of the CTA tile.
        torch.manual_seed(0)
        self._check_row_scale(
            _row_inputs(300, 208, 192, device=DEVICE, out_dtype=torch.float16)
        )

    def test_row_scale_under_aligned_scale_view(self) -> None:
        # A scale view one byte into its storage: the 32-bit preparation reads an aligned staged copy.
        torch.manual_seed(0)
        args = _row_inputs(300, 208, 192, device=DEVICE)
        storage = torch.empty(args[1].numel() + 1, dtype=torch.uint8, device=DEVICE)
        view = storage[1:].view(torch.float8_e4m3fn).view(args[1].shape)
        args[1] = view.copy_(args[1])
        self._check_row_scale(args)

    def test_negative_views_are_refused(self) -> None:
        # The epilogue reads the row scale ``g`` and writes ``out`` by data pointer, and the binding key does not tell
        # a lazily negated view from its storage: the launcher refuses either, after a plain call of the same binding
        # too.
        torch.manual_seed(0)
        args = _row_inputs(300, 208, 192, device=DEVICE)
        bound = _row_scale.bind(tuple(args))
        compiled = bound.compile_config(bound.config_spec.default_config())
        compiled(*args)
        for index in (4, 6):  # g, out
            negated = list(args)
            negated[index] = torch._neg_view(args[index])
            with self.assertRaisesRegex(helion.exc.BackendUnsupported, "negative view"):
                compiled(*negated)
        # gate_up reads ``w_up`` through ``w_gate``'s pointer, so ``w_up`` is not one of the launch's tensors, which the
        # launcher checks: a negated ``w_up`` is not adjacent, binds without the plan, and the generic lowering refuses
        # e2m1 operands.
        args = _gate_up_inputs(300, 192, 192, device=DEVICE)
        _gate_up(*args)
        negated = list(args)
        negated[4] = torch._neg_view(args[4])  # w_up
        with self.assertRaises(helion.exc.BackendUnsupported):
            _gate_up(*negated)

    def test_row_scale_scale_sign_bits_are_ignored(self) -> None:
        # hl.dot_scaled's E4M3 scales are UE4M3: a set sign bit is ignored (``_dequantize`` takes magnitudes).
        # Column-major scales take the byte-wise preparation.
        torch.manual_seed(0)
        args = _row_inputs(300, 208, 192, device=DEVICE)
        for index in (1, 3):
            scale = args[index].float()
            scale = torch.where(torch.rand_like(scale) < 0.3, -scale, scale)
            args[index] = scale.to(torch.float8_e4m3fn).T.contiguous().T
        self._check_row_scale(args)

    def test_gate_up_bf16_tile_k_256(self) -> None:
        torch.manual_seed(0)
        self._check_gate_up(
            _gate_up_inputs(256, 256, 512, device=DEVICE), cute_scaled_tile_k=256
        )

    def _run_row_pts(self, args: list[torch.Tensor], **config: object) -> torch.Tensor:
        """``_row_pts`` (a fresh output) on the native plan."""
        bound = _row_pts.bind(tuple(args))
        default = bound.config_spec.default_config()
        self.assertIs(default.config.get("cute_scaled_mma"), True)
        chosen = helion.Config.from_dict(default.config | config)
        self.assertIn(SM120_KIND, bound.to_code(chosen))
        return bound.compile_config(chosen)(*args)

    def test_row_scale_per_column_pts(self) -> None:
        # The per-column scale order, ``(acc * g[m]) * pts[n]`` rounded once. M, N and K end in partial tiles: the
        # padded rows and columns read the vectors' last elements and are not stored.
        torch.manual_seed(0)
        args = _row_pts_inputs(300, 208, 192, device=DEVICE)
        x, sx, g, w, sw, pts = args
        _assert_row_scale(self._run_row_pts(args), [x, sx, w, sw, g, pts])

    def test_row_scale_per_part_pts_matches_the_per_tensor_plan(self) -> None:
        # A fused projection's parts (q, k, v), one scale each: on every part's columns the per-column plan equals,
        # bit for bit, the per-tensor plan run with that part's scale (the same accumulators, multiplied in the same
        # order). The parts split CTA tiles, and the last ends in a partial N tile.
        torch.manual_seed(0)
        parts = (128, 64, 144)
        args = _row_pts_inputs(300, sum(parts), 384, device=DEVICE, parts=parts)
        x, sx, g, w, sw, pts = args
        got = self._run_row_pts(args, cute_scaled_tile_k=256)
        start = 0
        for rows in parts:
            out = torch.empty_like(got)
            part = pts[start : start + 1].clone()
            expected = self._run(
                _row_scale, [x, sx, w, sw, g, part, out], cute_scaled_tile_k=256
            )
            columns = slice(start, start + rows)
            self.assertTrue(torch.equal(got[:, columns], expected[:, columns]))
            start += rows

    def test_gate_up_fp16_partial_tiles(self) -> None:
        torch.manual_seed(0)
        self._check_gate_up(
            _gate_up_inputs(
                300, 192, 192, device=DEVICE, out_dtype=torch.float16, scale_max=0.25
            )
        )

    def _check_half_scales(self, kernel: object, args: list[torch.Tensor]) -> None:
        # The per-row scale order: (acc * g[m]) * pts[n] per half, rounded, then the rounded SiLU product.
        _assert_gate_up(self._run(kernel, args), args)

    def test_gate_up_per_column_scales(self) -> None:
        # Partial M tiles (M = 300). The plan requires N / 2 % 64 == 0, so every N tile is whole: no padded B row
        # reads a scale vector.
        torch.manual_seed(0)
        self._check_half_scales(
            _gate_up_row_pts, _half_scale_inputs(300, 192, 192, device=DEVICE)
        )

    def test_gate_up_per_tensor_scale_per_half(self) -> None:
        torch.manual_seed(0)
        args = _half_scale_inputs(256, 256, 512, device=DEVICE, per_column=False)
        self._check_half_scales(_gate_up_split_pts, args)

    def test_gate_up_scale_per_half_matches_the_shared_scale(self) -> None:
        # Both halves scaled by the same value: the scale-per-half epilogue multiplies in the same order as the
        # shared-scale one, so the outputs agree bit for bit (same MMA accumulators).
        torch.manual_seed(0)
        args = _gate_up_inputs(300, 192, 512, device=DEVICE)
        shared = self._run(_gate_up, args).clone()
        n, pts = args[2].shape[0], args[7]
        for name, kernel, gate_pts, up_pts in (
            (
                "per output column",
                _gate_up_row_pts,
                pts.expand(n).contiguous(),
                pts.expand(n).contiguous(),
            ),
            ("per tensor", _gate_up_split_pts, pts.clone(), pts.clone()),
        ):
            with self.subTest(name):
                out = self._run(kernel, [*args[:7], gate_pts, up_pts, args[8]])
                self.assertTrue(torch.equal(out, shared))


@functools.cache
def _triton(kernel: object) -> helion.Kernel:
    """``kernel``'s source on the Triton backend, once per module."""
    return helion.kernel(
        kernel.fn,
        backend="triton",
        static_shapes=True,
        autotune_effort="none",
    )


@pytest.mark.cuda
@onlyBackends(["cute"])
@skipIfFn(not_sm100, "needs SM100 hardware")
class TestSm120Nvfp4SourceSm100(RefEagerTestDisabled, TestCase):
    def test_sources_match_the_reference(self) -> None:
        # The sources the native plans replace, compiled by the Triton backend (``tl.dot_scaled`` on SM100's native
        # block-scaled MMA), against the references the SM120 GPU tests compare the plans with: each epilogue
        # (row-scale with one pts or a pts per output column; gate_up with a shared pts, a pts per output column of
        # each half, or one per half) with partial M / N tiles and both output dtypes, at a power-of-two K (a full-K
        # Triton tile does not pad).
        torch.manual_seed(0)
        row_bf16 = _row_inputs(256, 384, 512, device=DEVICE)
        row_fp16 = _row_inputs(300, 208, 256, device=DEVICE, out_dtype=torch.float16)
        row_pts = _row_pts_inputs(300, 208, 256, device=DEVICE)
        x, sx, g, w, sw, pts = row_pts
        gate_up_bf16 = _gate_up_inputs(256, 256, 512, device=DEVICE)
        gate_up_fp16 = _gate_up_inputs(
            300, 192, 256, device=DEVICE, out_dtype=torch.float16, scale_max=0.25
        )
        per_column = _half_scale_inputs(300, 192, 256, device=DEVICE)
        per_half = _half_scale_inputs(256, 256, 512, device=DEVICE, per_column=False)
        for args in (
            row_bf16,
            row_fp16,
            gate_up_bf16,
            gate_up_fp16,
            per_column,
            per_half,
        ):
            args[-1].fill_(float("nan"))
        # (name, kernel, arguments, check, the check's arguments: a row-scale kernel's in ``_row_scale``'s order, a
        # gate_up kernel's with a pts per half)
        for name, kernel, args, check, checked in (
            ("row scale bf16", _row_scale, row_bf16, _assert_row_scale, row_bf16),
            ("row scale fp16 partial tiles", _row_scale, row_fp16, _assert_row_scale, row_fp16),
            ("row scale per-column pts", _row_pts, row_pts, _assert_row_scale, [x, sx, w, sw, g, pts]),
            ("gate_up bf16", _gate_up, gate_up_bf16, _assert_gate_up, [*gate_up_bf16[:8], gate_up_bf16[7]]),
            ("gate_up fp16 partial tiles", _gate_up, gate_up_fp16, _assert_gate_up, [*gate_up_fp16[:8], gate_up_fp16[7]]),
            ("gate_up per-column scales", _gate_up_row_pts, per_column, _assert_gate_up, per_column),
            ("gate_up one scale per half", _gate_up_split_pts, per_half, _assert_gate_up, per_half),
        ):  # fmt: skip
            with self.subTest(name):
                check(_triton(kernel)(*args), checked)


@pytest.mark.cuda
@onlyBackends(["cute"])
@skipIfNotCUDA()
class TestSm120Nvfp4PreparationGpu(RefEagerTestDisabled, TestCase):
    def test_preparation_lays_the_scales_out_as_the_prepared_helpers(self) -> None:
        # The plans' scale preparation (their host entry without the GEMM: no SM120 instruction, so any CUDA GPU)
        # writes every workspace byte, the activation's scales then the weight's in the layout of
        # ``helion.experimental.sm120_prepared`` (``blocked_scales``, ``gate_up_blocked_scales`` for the gate|up
        # halves), the scales' sign bits cleared (UE4M3): the 32-bit and the byte-wise preparations, and gate_up.
        def signed(scale: torch.Tensor) -> torch.Tensor:
            values = scale.float()
            values = torch.where(torch.rand_like(values) < 0.3, -values, values)
            return values.to(torch.float8_e4m3fn)

        torch.manual_seed(0)
        cases = []
        for column_major in (False, True):
            cpu, gpu = (
                _row_inputs(300, 208, 192),
                _row_inputs(300, 208, 192, device=DEVICE),
            )
            for args in (cpu, gpu):
                for index in (1, 3):
                    scale = signed(args[index]) if args is gpu else args[index]
                    args[index] = scale.T.contiguous().T if column_major else scale
            x, sx, w, sw, g, pts, out = gpu
            cases.append(
                (
                    "byte-wise" if column_major else "32-bit words",
                    _row_scale,
                    cpu,
                    {
                        "lhs": x,
                        "rhs": w,
                        "lhs_scale": sx,
                        "rhs_scale": sw,
                        "out": out,
                        "row_scale": g,
                        "pts": pts,
                    },
                    blocked_scales(sw),
                )
            )
        gpu = _gate_up_inputs(300, 192, 192, device=DEVICE)
        gpu[1], gpu[3], gpu[5] = signed(gpu[1]), signed(gpu[3]), signed(gpu[5])
        x, sx, w_gate, s_gate, w_up, s_up, g, pts, out = gpu
        cases.append(
            (
                "gate_up",
                _gate_up,
                _gate_up_inputs(300, 192, 192),
                {
                    "lhs": x,
                    "rhs": w_gate,
                    "lhs_scale": sx,
                    "rhs_scale": s_gate,
                    "out": out,
                    "row_scale": g,
                    "pts": pts,
                    "rhs_up_scale": s_up,
                },
                gate_up_blocked_scales(s_gate, s_up),
            )
        )
        for name, kernel, cpu, operands, weight_scales in cases:
            with self.subTest(name):
                plan = sm120_plan(kernel, cpu)
                self.assertIs(plan["scale_words"], name != "byte-wise")
                workspace = torch.full(
                    (cast("int", plan["workspace_bytes"]),),
                    0xEE,
                    dtype=torch.uint8,
                    device=DEVICE,
                )
                operands = dict(operands, workspace=workspace)
                run_preparation(
                    plan,
                    [
                        operands[role]
                        for role in cast("tuple[str, ...]", plan["operands"])
                    ],
                )
                expected = torch.cat(
                    [blocked_scales(operands["lhs_scale"]), weight_scales]
                ).view(torch.uint8)
                self.assertTrue(torch.equal(workspace, expected))


@onlyBackends(["cute"])
class TestSm120Nvfp4Reference(TestCase):
    def test_scale_sign_bits_are_ignored(self) -> None:
        # The reference-mode half of ``TestSm120Nvfp4Gpu.test_row_scale_scale_sign_bits_are_ignored``, on CPU:
        # ``hl.dot_scaled``'s E4M3 scales are UE4M3, so the row-scale source with a set sign bit in some of its scales
        # (row-major and column-major) gives the result of their magnitudes bit for bit, and the reference the GPU
        # tests compare the plan with.
        torch.manual_seed(0)
        m, n, k = 300, 208, 192
        args = [
            torch.randint(0, 256, (m, k // 2), dtype=torch.uint8),
            (torch.rand(m, k // 16) * 1.5 + 0.25).to(torch.float8_e4m3fn),
            torch.randint(0, 256, (n, k // 2), dtype=torch.uint8),
            (torch.rand(n, k // 16) * 1.5 + 0.25).to(torch.float8_e4m3fn),
            torch.rand(m) + 0.5,
            torch.tensor([0.75]),
            torch.empty(m, n, dtype=torch.bfloat16),
        ]
        reference = helion.kernel(
            _row_scale.fn,
            backend="cute",
            static_shapes=True,
            ref_mode=helion.RefMode.EAGER,
        )
        unsigned = reference(*args).clone()
        _assert_row_scale(unsigned, args)
        signed = list(args)
        for index, column_major in ((1, False), (3, True)):
            sign = (torch.rand(args[index].shape) < 0.3).to(torch.uint8) << 7
            scale = (args[index].view(torch.uint8) | sign).view(torch.float8_e4m3fn)
            signed[index] = scale.T.contiguous().T if column_major else scale
        self.assertTrue(torch.equal(reference(*signed), unsigned))

    def test_a_negated_w_up_binds_without_the_plan(self) -> None:
        # The host-side half of ``TestSm120Nvfp4Gpu.test_negative_views_are_refused``, on CPU: gate_up reads w_up
        # through w_gate's pointer, so the launcher's refusal of negative views does not see a negated w_up; the
        # proof does not take such a w_up for w_gate's second half, so the kernel binds without the plan and the
        # generic lowering refuses its e2m1 operands.
        args = _gate_up_inputs(300, 192, 192)
        negated = list(args)
        negated[4] = torch._neg_view(args[4])
        with sm120_render_target():
            self.assertIs(
                _gate_up._bind_isolated(
                    tuple(args)
                ).config_spec.cute_sm120_block_scaled_available,
                True,
            )
            bound = _gate_up._bind_isolated(tuple(negated))
            self.assertIs(bound.config_spec.cute_sm120_block_scaled_available, False)
            with self.assertRaisesRegex(helion.exc.BackendUnsupported, "e2m1"):
                bound.to_code(bound.config_spec.default_config())
