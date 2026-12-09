from __future__ import annotations

import contextlib
import io
from typing import TYPE_CHECKING
import unittest

import torch

import helion
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
import helion.language as hl
from helion.runtime.settings import _get_backend

if TYPE_CHECKING:
    from collections.abc import Callable


def _normalize_rows(x: torch.Tensor) -> torch.Tensor:
    n, d = x.size()
    out = torch.empty_like(x)
    for tile_n in hl.tile(n):
        row = x[tile_n, :].to(torch.float32)
        scale = torch.sqrt(torch.mean(row * row, dim=-1) + 1e-5)
        out[tile_n, :] = (torch.exp(row / scale[:, None])).to(out.dtype)
    return out


def _expected(x: torch.Tensor) -> torch.Tensor:
    row = x.float()
    scale = torch.sqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-5)
    return torch.exp(row / scale).to(x.dtype)


def _stderr_of(kernel: object, x: torch.Tensor) -> str:
    buffer = io.StringIO()
    with contextlib.redirect_stderr(buffer):
        _, out = code_and_output(kernel, (x,))  # pyrefly: ignore[bad-argument-type]
    torch.testing.assert_close(out, _expected(x), atol=1e-2, rtol=1e-2)
    return buffer.getvalue()


def _sigmoid(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = torch.sigmoid(x[tile])
    return out


def _sigmoid_in_place(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        value = x[tile]
        value.sigmoid_()
        out[tile] = value
    return out


def _row_max(x: torch.Tensor) -> torch.Tensor:
    n, d = x.size()
    out = x.new_empty([n])
    for tile_n in hl.tile(n):
        out[tile_n] = torch.amax(x[tile_n, :], dim=-1)
    return out


def _exponentials(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = torch.exp2(x[tile]) + torch.exp(x[tile])
    return out


def _divide_by_a_number(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] / 4.0
    return out


def _divide_by_a_tensor(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] / (x[tile] + 1.0)
    return out


@onlyBackends(["triton", "cute"])
@skipIfTileIR(
    "TileIR keeps the exact forms under fast_math; the warning is not emitted"
)
class TestFastMathWarning(TestCase):
    def _assert_counts_on_triton_only(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        reference: Callable[[torch.Tensor], torch.Tensor],
        *expected: str,
    ) -> None:
        """``fn`` without fast_math matches ``reference`` and warns with
        every ``expected`` text on the Triton backend, and not on CuTe."""
        x = torch.randn([64, 128], device=DEVICE)
        buffer = io.StringIO()
        with contextlib.redirect_stderr(buffer):
            _, out = code_and_output(helion.kernel(fn, static_shapes=True), (x,))
        torch.testing.assert_close(out, reference(x))
        text = buffer.getvalue()
        if _get_backend() == "triton":
            for part in expected:
                self.assertIn(part, text)
        else:
            self.assertNotIn("FastMathUnused", text)

    @skipIfRefEager("Warning emitted in compile mode only")
    def test_max_reduction_counts_on_triton_only(self) -> None:
        # Under fast_math Triton lowers amax/amin and maximum/minimum without
        # NaN propagation; the CuTe backend keeps the propagating forms, so
        # only Triton kernels are told about them.
        self._assert_counts_on_triton_only(
            _row_max,
            lambda x: x.amax(-1),
            "WARNING[FastMathUnused]",
            "max/min reductions",
        )

    @skipIfRefEager("Warning emitted in compile mode only")
    def test_sigmoid_counts_on_triton_only(self) -> None:
        # Under fast_math Triton lowers torch.sigmoid with libdevice's fast exp
        # and divide; the CuTe backend lowers it to one contract with or
        # without the setting, so only Triton kernels are told about it.
        self._assert_counts_on_triton_only(
            _sigmoid,
            torch.sigmoid,
            "WARNING[FastMathUnused]: This kernel computes sigmoid,",
        )

    @skipIfRefEager("Warning emitted in compile mode only")
    def test_an_in_place_sigmoid_counts_as_sigmoid(self) -> None:
        # ``x.sigmoid_()`` lowers as ``aten.sigmoid``: the warning's tables
        # are read with the functional overload.
        self._assert_counts_on_triton_only(
            _sigmoid_in_place,
            torch.sigmoid,
            "WARNING[FastMathUnused]: This kernel computes sigmoid,",
        )

    @skipIfRefEager("Warning emitted in compile mode only")
    def test_division_and_exp_without_fast_math_warn(self) -> None:
        x = torch.randn([64, 128], device=DEVICE)
        text = _stderr_of(helion.kernel(_normalize_rows, static_shapes=True), x)
        self.assertIn("WARNING[FastMathUnused]", text)
        self.assertIn("exp, fp32 division", text)
        self.assertIn("fast_math=True", text)

    @skipIfRefEager("Warning emitted in compile mode only")
    @onlyBackends(["triton"])
    def test_division_by_a_number_does_not_count_on_triton(self) -> None:
        # Inductor lowers a division by a Python number to a multiply by its
        # reciprocal on a GPU (div_prim), which fast_math leaves as it is, so
        # the warning leaves it out; a division by a tensor is still one that
        # fast_math changes.
        x = torch.rand([64, 128], device=DEVICE) + 1
        for fast_math in (False, True):
            buffer = io.StringIO()
            with contextlib.redirect_stderr(buffer):
                code, out = code_and_output(
                    helion.kernel(
                        _divide_by_a_number, static_shapes=True, fast_math=fast_math
                    ),
                    (x,),
                )
            torch.testing.assert_close(out, x / 4.0)
            self.assertNotIn("FastMathUnused", buffer.getvalue())
            self.assertNotIn("fast_dividef", code)
            self.assertNotRegex(code, r"= \w+ / \w+\b")
        buffer = io.StringIO()
        with contextlib.redirect_stderr(buffer):
            _, out = code_and_output(
                helion.kernel(_divide_by_a_tensor, static_shapes=True, fast_math=False),
                (x,),
            )
        torch.testing.assert_close(out, x / (x + 1.0))
        self.assertIn("This kernel computes fp32 division,", buffer.getvalue())

    @skipIfRefEager("Warning emitted in compile mode only")
    def test_float64_exponentials_do_not_warn(self) -> None:
        # Neither backend has a float64 approximate exponential: a float64
        # exp or exp2 lowers the same way with or without fast_math.
        x = torch.randn([64, 128], device=DEVICE, dtype=torch.float64)
        buffer = io.StringIO()
        with contextlib.redirect_stderr(buffer):
            _, out = code_and_output(
                helion.kernel(_exponentials, static_shapes=True), (x,)
            )
        torch.testing.assert_close(out, torch.exp2(x) + torch.exp(x))
        self.assertNotIn("FastMathUnused", buffer.getvalue())

    @skipIfRefEager("Warning emitted in compile mode only")
    def test_fast_math_kernel_does_not_warn(self) -> None:
        x = torch.randn([64, 128], device=DEVICE)
        text = _stderr_of(
            helion.kernel(_normalize_rows, static_shapes=True, fast_math=True), x
        )
        self.assertNotIn("FastMathUnused", text)

    @skipIfRefEager("Warning emitted in compile mode only")
    def test_warning_can_be_ignored(self) -> None:
        x = torch.randn([64, 128], device=DEVICE)
        text = _stderr_of(
            helion.kernel(
                _normalize_rows,
                static_shapes=True,
                ignore_warnings=[helion.exc.FastMathUnused],
            ),
            x,
        )
        self.assertNotIn("FastMathUnused", text)


if __name__ == "__main__":
    unittest.main()
