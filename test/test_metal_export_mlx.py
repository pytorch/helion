"""Captured Metal launches run under MLX's ``mx.fast.metal_kernel``
(``MetalLaunch.to_mlx``) reproduce Helion's own launches, bit for bit but for
c10's erf: an elementwise kernel, one with a baked scalar, one with a 0-dim
input, one with torch's c10 headers, one with a reduction's threadgroup
scratch, one that writes part of an output the host zeroes, an MPP
matmul over device views, and a fragment matmul on the M5's 16x16 atom.
A dynamic-shape kernel's launch, captured once, reads its sizes at run
time: it runs at several sizes, matching eager.  Launches of ``hl.barrier()``
phases, per tile and ticketed, start their counters from MLX's zero fill on
every call.
Needs an Apple GPU and mlx."""

from __future__ import annotations

import importlib.util
import sys
from typing import TYPE_CHECKING
from typing import Literal
import unittest

import numpy as np
import pytest
import torch

import helion
from helion._compiler.metal.coop_layout import fast_half_inputs
from helion._testing import skipUnlessBackends
from helion._testing.metal import addmm_k_loop
from helion._testing.metal import lane_copy
from helion._testing.metal import mpp_only
from helion._testing.metal import scale_by_0dim
from helion._testing.metal_export import add_one
from helion._testing.metal_export import first_half
from helion._testing.metal_export import position_named
from helion._testing.metal_export import row_sum
from helion._testing.metal_export import rows_of_view
from helion._testing.metal_export import scatter_even
from helion._testing.metal_export import shift
from helion._testing.metal_export import widen
from helion._testing.metal_fragment import fragment_config
from helion._testing.metal_fragment import views_epilogue
from helion._testing.metal_phases import split_attention
from helion._testing.metal_phases import split_rows_then_sum
from helion._testing.metal_preamble import erf_of
from helion.runtime import capture_metal_launches

if TYPE_CHECKING:
    from collections.abc import Callable

DEVICE = "mps"

# Metal kernels on macOS only: other backends' suites skip the module.
pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
    skipUnlessBackends(["metal"]),
]
_requires_mps_and_mlx = unittest.skipUnless(
    sys.platform == "darwin"
    and torch.backends.mps.is_available()
    and importlib.util.find_spec("mlx") is not None,
    "requires a Metal GPU and mlx",
)


@_requires_mps_and_mlx
class TestRunUnderMLX(unittest.TestCase):
    def _check(
        self,
        kernel: helion.Kernel,
        args: tuple[object, ...],
        config: helion.Config | None = None,
        exact: bool = True,
        init_value: float | Literal["captured"] | None = None,
    ) -> torch.Tensor:
        """Run ``kernel``'s one launch under MLX and compare it with
        Helion's own launch; MLX's output."""
        import mlx.core as mx

        def to_mx(t: torch.Tensor) -> mx.array:
            t = t.detach().cpu()
            if t.dtype == torch.bfloat16:
                # numpy has no bfloat16: the bits, read back as MLX's.
                return mx.array(t.view(torch.int16).numpy()).view(mx.bfloat16)
            return mx.array(t.numpy())

        (launch,) = capture_metal_launches(kernel, args, config)
        k = launch.to_mlx(init_value=init_value)
        fn = mx.fast.metal_kernel(
            name=k.name,
            input_names=list(k.input_names),
            output_names=list(k.output_names),
            source=k.source,
            header=k.header,
        )
        (out,) = fn(
            inputs=[to_mx(t) for t in k.inputs],
            grid=k.grid,
            threadgroup=k.threadgroup,
            output_shapes=[list(s) for s in k.output_shapes],
            output_dtypes=[mx.float32 for _ in k.output_dtypes],
            init_value=k.init_value,
        )
        expected = kernel.bind(args).compile_config(config)(*args)
        torch.mps.synchronize()
        got = torch.from_numpy(np.array(out))
        if exact:
            self.assertTrue(torch.equal(got, expected.cpu()))
        else:
            torch.testing.assert_close(got, expected.cpu())
        return got

    def test_elementwise(self) -> None:
        self._check(add_one, (torch.randn(40, 72, device=DEVICE),))

    def test_vector_copy_of_constant_input(self) -> None:
        # MLX binds the seven-element input as constant, the output as device.
        x = torch.arange(7, dtype=torch.float32, device=DEVICE)
        config = helion.Config(block_sizes=[8], num_threads=[2])
        torch.testing.assert_close(self._check(lane_copy, (x,), config), x.cpu())

    def test_baked_scalar(self) -> None:
        self._check(shift, (torch.randn(1000, device=DEVICE), 3.0))

    def test_0dim_input(self) -> None:
        x = torch.randn(1000, device=DEVICE)
        self._check(scale_by_0dim, (x, torch.tensor(0.5, device=DEVICE)))

    def test_c10_headers(self) -> None:
        """erf, which Helion carries no copy of, takes torch's c10 headers,
        inlined into the header.  Compiled by MLX, c10's erf differs from
        torch's compile in the last bit for a few inputs (27 of 1000 here),
        so this one compares within float32's tolerance."""
        x = torch.randn(1000, device=DEVICE)
        config = erf_of.bind((x,)).config_spec.default_config()
        self._check(erf_of, (x,), config, exact=False)

    def test_threadgroup_scratch(self) -> None:
        (launch,) = capture_metal_launches(row_sum, (torch.randn(16, 256),))
        self.assertTrue(launch.msl.scratch)
        self._check(row_sum, (torch.randn(16, 256, device=DEVICE),))

    def test_partly_written_output(self) -> None:
        """The host zeroes the output, and the kernel writes half of it."""
        x = torch.randn(40, device=DEVICE)
        self._check(scatter_even, (x,), init_value="captured")

    def test_input_named_like_a_position_attribute(self) -> None:
        """An input MLX would declare under the same name as its position
        attribute runs under a name of its own."""
        x = torch.arange(64, dtype=torch.float32, device=DEVICE)
        self._check(position_named, (x,))

    def test_mpp_matmul(self) -> None:
        args = (
            torch.randn(64, 128, device=DEVICE),
            torch.randn(128, 64, device=DEVICE),
        )
        self._check(addmm_k_loop, args, mpp_only(addmm_k_loop, args, None))

    @pytest.mark.m5
    @unittest.skipUnless(
        sys.platform == "darwin"
        and torch.backends.mps.is_available()
        and fast_half_inputs(),
        "requires an M5's neural accelerators",
    )
    def test_fragment_matmul_on_the_16x16_atom(self) -> None:
        """A fragment matmul on the M5's 16x16 atom (bfloat views, a 32x32
        tile over two 32-deep K steps): in the template function MLX's
        export runs the body in, the atom's destination takes its operands'
        types without the ``thread`` that decltype keeps there."""
        args = (
            torch.randn(32, 64, device=DEVICE, dtype=torch.bfloat16),
            torch.randn(64, 32, device=DEVICE, dtype=torch.bfloat16),
            torch.randn(32, device=DEVICE),
        )
        config = fragment_config([32, 32, 64])
        (launch,) = capture_metal_launches(views_epilogue, args, config)
        self.assertIn("_nax_op.run(", launch.source)
        got = self._check(views_epilogue, args, config)
        x, y, bias = (a.cpu().double() for a in args)
        ref = torch.relu(x @ y + bias)
        torch.testing.assert_close(got.double(), ref, atol=1e-2, rtol=1e-2)

    @pytest.mark.m5
    @unittest.skipUnless(
        sys.platform == "darwin"
        and torch.backends.mps.is_available()
        and fast_half_inputs(),
        "requires an M5's neural accelerators",
    )
    def test_fragment_vector_reads_of_a_constant_input(self) -> None:
        """A fragment run on the 16x16 atom reads a masked view four
        elements at a time where all four are live, in the pointer's own
        address space: MLX binds the six-element x in constant memory.  Its
        K (3) is masked along a lane's run of four, so each four loads on
        its own."""
        args = (
            torch.randn(2, 3, device=DEVICE, dtype=torch.bfloat16),
            torch.randn(3, 16, device=DEVICE, dtype=torch.bfloat16),
        )
        config = fragment_config([16, 16, 32])
        (launch,) = capture_metal_launches(addmm_k_loop, args, config)
        self.assertIn("_helion_packed4<packed_ushort4>(x + ", launch.source)
        got = self._check(addmm_k_loop, args, config)
        x, y = (a.cpu().double() for a in args)
        torch.testing.assert_close(got.double(), x @ y, atol=1e-2, rtol=1e-2)


@_requires_mps_and_mlx
class TestRuntimeSizesUnderMLX(unittest.TestCase):
    def _run_sizes(
        self,
        kernel: helion.Kernel,
        captured: tuple[torch.Tensor, ...],
        cases: list[tuple[torch.Tensor, ...]],
        arrays: Callable[
            [tuple[torch.Tensor, ...], tuple[tuple[int, ...], ...]], list[object]
        ],
        expected: Callable[..., torch.Tensor],
    ) -> None:
        """Capture ``kernel`` once on ``captured`` (on MPS), then run its
        MLX kernel on each of ``cases`` (the kernel's arguments), its inputs
        ``arrays(args, input_shapes)`` and its grid and output shape as
        ``runtime_sizes`` gives them: each result is ``expected(*args)``,
        exactly."""
        import mlx.core as mx

        (launch,) = capture_metal_launches(
            kernel, tuple(t.to(DEVICE) for t in captured)
        )
        k = launch.to_mlx(init_value=None)
        assert k.runtime_sizes is not None
        fn = mx.fast.metal_kernel(
            name=k.name,
            input_names=list(k.input_names),
            output_names=list(k.output_names),
            source=k.source,
            header=k.header,
        )
        names = list(kernel.signature.parameters)
        for args in cases:
            with self.subTest(shapes=[tuple(a.shape) for a in args]):
                sizes = {n: tuple(a.shape) for n, a in zip(names, args, strict=True)}
                grid, inputs, (shape,) = k.runtime_sizes.at(sizes)
                (out,) = fn(
                    inputs=arrays(args, inputs),
                    grid=grid,
                    threadgroup=k.threadgroup,
                    output_shapes=[list(shape)],
                    output_dtypes=[mx.float32],
                )
                got = torch.from_numpy(np.array(out))
                self.assertTrue(torch.equal(got, expected(*args).reshape(shape)))

    def test_one_kernel_at_several_sizes(self) -> None:
        """Its sizes, ``m // 2`` and the strides among them, come from MLX's
        shape of the input at each launch."""
        import mlx.core as mx

        self._run_sizes(
            first_half,
            (torch.randn(40, 72),),
            [(torch.randn(m, n),) for m, n in ((40, 72), (9, 100), (2, 5), (300, 33))],
            lambda args, _: [mx.array(args[0].numpy())],
            lambda x: x[: x.size(0) // 2] * 2 + 1,
        )

    def test_views_of_arguments(self) -> None:
        """The launch reads views of its arguments, which the caller passes
        in the shapes ``runtime_sizes`` gives them."""
        import mlx.core as mx

        def args(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.randn(1, rows, 8, 16), torch.randn(128)

        self._run_sizes(
            rows_of_view,
            args(6),
            [args(rows) for rows in (6, 1, 33)],
            lambda args, shapes: [
                mx.array(a.numpy()).reshape(s)
                for a, s in zip(args, shapes, strict=True)
            ],
            lambda x, w: x * w.view(8, 16),
        )

    def test_input_of_another_dtype(self) -> None:
        """An int16 input passed as MLX's int32 array of the same bytes: its
        last dimension scales by the item sizes."""
        import mlx.core as mx

        def int16(m: int, n: int) -> torch.Tensor:
            w = torch.randint(-(2**31), 2**31 - 1, (m, n), dtype=torch.int32)
            return w.view(torch.int16)

        self._run_sizes(
            widen,
            (int16(24, 40),),
            [(int16(m, n),) for m, n in ((24, 40), (5, 3), (100, 257))],
            lambda args, _: [mx.array(args[0].view(torch.int32).numpy())],
            lambda w: w.to(torch.float32) * 2,
        )


@_requires_mps_and_mlx
class TestPhasesUnderMLX(unittest.TestCase):
    """A launch of ``hl.barrier()`` phases under MLX: its ticket counters an
    output MLX zero-fills before every call, the buffers its phases hand on
    outputs too.  Each call matches Helion's own launch bit for bit: four
    calls in one graph, each with counters of its own, and three in a row
    evaluated one at a time, where MLX hands the next call the buffers the
    last one freed, counters it left non-zero included.  Every grid is far
    larger than what the GPU keeps resident (4096 threadgroups)."""

    def _check(
        self,
        kernel: helion.Kernel,
        args: tuple[object, ...],
        config: helion.Config,
        result: str,
    ) -> None:
        """``kernel``'s one launch under MLX, against Helion's launch:
        ``result`` names the output to compare."""
        import mlx.core as mx

        (launch,) = capture_metal_launches(kernel, args, config)
        k = launch.to_mlx(init_value=None)
        self.assertEqual(k.init_value, 0.0)
        fn = mx.fast.metal_kernel(
            name=k.name,
            input_names=list(k.input_names),
            output_names=list(k.output_names),
            source=k.source,
            header=k.header,
        )
        dtypes = {torch.float32: mx.float32, torch.int32: mx.int32}
        inputs = [mx.array(t.detach().cpu().numpy()) for t in k.inputs]
        at = k.output_names.index(result)

        def call() -> mx.array:
            return fn(
                inputs=inputs,
                grid=k.grid,
                threadgroup=k.threadgroup,
                output_shapes=[list(s) for s in k.output_shapes],
                output_dtypes=[dtypes[d] for d in k.output_dtypes],
                init_value=k.init_value,
            )[at]

        expected = kernel.bind(args).compile_config(config)(*args)
        torch.mps.synchronize()
        expected = expected.cpu()
        together = [call() for _ in range(4)]
        mx.eval(together)
        in_turn = []
        for _ in range(3):
            out = call()
            mx.eval(out)
            in_turn.append(out)
        for i, out in enumerate([*together, *in_turn]):
            with self.subTest(call=i):
                self.assertTrue(torch.equal(torch.from_numpy(np.array(out)), expected))

    def test_split_rows(self) -> None:
        """Split-K row sums over 256 row tiles of 16 chunks: per tile (the
        last arriver of a row tile adds its chunks) and ticketed (phase 1's
        threadgroups wait for all of phase 0)."""
        x = torch.randn(4096, 1000, device=DEVICE)
        for barrier in ("per_tile", "ticketed"):
            config = helion.Config(
                block_sizes=[16, 64], pid_type="flat", metal_barrier=barrier
            )
            with self.subTest(barrier=barrier):
                out = torch.empty(4096, device=DEVICE)
                self._check(split_rows_then_sum, (x, out, 16), config, "out")

    def test_split_attention(self) -> None:
        """Split-key attention, its partials and log-sum-exps handed from
        phase 0 to phase 1's merge."""
        q = torch.randn(1024, 64, device=DEVICE)
        k = torch.randn(512, 64, device=DEVICE)
        v = torch.randn(512, 64, device=DEVICE)
        o = torch.empty(64, 1024, 64, device=DEVICE)
        config = helion.Config(
            block_sizes=[16, 64, 32],
            num_threads=[16, 8, 8],
            metal_matmul="scalar",
            pid_type="flat",
        )
        self._check(split_attention, (q, k, v, o), config, "out")


if __name__ == "__main__":
    unittest.main()
