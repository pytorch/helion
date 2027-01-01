"""A dynamic-shape Metal kernel's launches at any sizes: the capture's
expressions of its arguments' sizes (``metal/runtime_sizes.py``) and the
MLX kernel that reads its sizes at run time (``MetalLaunch.to_mlx``,
``RuntimeSizes``).  Binds CPU tensors only; ``test_metal_export_mlx.py``
runs such kernels under MLX at several sizes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import dataclasses
import json
import unittest

import pytest
import sympy
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import helion
from helion import exc
from helion._compiler.metal import runtime_sizes
from helion._testing import skipUnlessBackends
from helion._testing.metal_export import add_one
from helion._testing.metal_export import first_half
from helion._testing.metal_export import rows_of_view
from helion._testing.metal_export import widen
import helion.language as hl
from helion.runtime import capture_metal_launches

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=False)
def add_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        out[tm, tn] = x[tm, tn] + y[tm, tn] * 2.0
    return out


@helion.kernel(backend="metal", static_shapes=False)
def row_sum(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tm in hl.tile(m):
        out[tm] = x[tm, :].sum(-1)
    return out


@helion.kernel(backend="metal", static_shapes=False)
def double_first_four(x: torch.Tensor) -> torch.Tensor:
    """Each row's first four elements doubled, one ``hl.static_range`` step
    an element: a straight-line run whose alignment reads ``x``'s row
    stride, its run-time width (``lane_vectors.vector_straight_runs``)."""
    m, _ = x.size()
    out = torch.empty([m, 4], dtype=x.dtype, device=x.device)
    for tm in hl.tile(m):
        for v in hl.static_range(4):
            out[tm, v] = x[tm, v] * 2
    return out


@helion.kernel(backend="metal", static_shapes=False)
def matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], y[tk, tn])
        out[tm, tn] = acc
    return out


@helion.kernel(backend="metal", static_shapes=False)
def flat_div(x: torch.Tensor) -> torch.Tensor:
    """Elementwise over a flattened view, which the launch reads."""
    n = x.numel()
    out = torch.empty([n], dtype=x.dtype, device=x.device)
    flat = x.view(-1)
    for tile in hl.tile(n):
        out[tile] = flat[tile] / 7.0
    return out


@helion.kernel(backend="metal", static_shapes=False)
def lead_rows(x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
    """Rows of [1, R, H] tensors at index 0 of their leading dim, which only
    ``x`` specializes: ``res``'s size-1 dim stays a dynamic size."""
    one, r, h = x.size()
    hl.specialize(one)
    hl.specialize(h)
    out = torch.empty_like(x)
    for tile_r in hl.tile(r):
        out[0, tile_r, :] = x[0, tile_r, :] + res[0, tile_r, :]
    return out


@helion.kernel(backend="metal", static_shapes=False)
def specialized_rows(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    n = hl.specialize(n)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm in hl.tile(m):
        out[tm, :] = x[tm, :] * 3.0
    return out


@helion.kernel(backend="metal", static_shapes=False)
def add_bias(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty_like(x)
    for tm, tn in hl.tile([m, n]):
        out[tm, tn] = x[tm, tn] + b[tn]
    return out


@helion.kernel(backend="metal", static_shapes=False)
def branchy(x: torch.Tensor) -> torch.Tensor:
    """The host code picks a factor by ``x``'s size."""
    out = torch.empty_like(x)
    f = 2.0 if x.size(0) > 16 else 3.0
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * f
    return out


@helion.kernel(backend="metal", static_shapes=False)
def mean_scaled(x: torch.Tensor) -> torch.Tensor:
    """The host code passes a float of a size."""
    out = torch.empty_like(x)
    inv = 1.0 / x.size(0)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * inv
    return out


@helion.kernel(backend="metal", static_shapes=False)
def cubed_shift(x: torch.Tensor) -> torch.Tensor:
    """``x + (n * n * n) % 31``: the host code passes an integer whose
    expression's product outgrows a ``long`` long before its value would
    an ``int``."""
    n = x.size(0)
    shift = (n * n * n) % 31
    out = torch.empty_like(x)
    for tile in hl.tile(n):
        out[tile] = x[tile] + shift
    return out


@helion.kernel(backend="metal", static_shapes=False)
def doubled(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * 2
    return out


@helion.kernel(backend="metal", static_shapes=False)
def size_quotient(x: torch.Tensor) -> torch.Tensor:
    """``x + 11 // (n - 8)``: a floor division by a size expression."""
    n = x.size(0)
    shift = 11 // (n - 8)
    out = torch.empty_like(x)
    for tile in hl.tile(n):
        out[tile] = x[tile] + shift
    return out


@helion.kernel(backend="metal", static_shapes=False)
def quotient_of_quotient(x: torch.Tensor) -> torch.Tensor:
    """``x + (n // -2) // -2``, which PyTorch folds to ``n // 4``: equal at
    n = 4, not at n = 7."""
    n = x.size(0)
    shift = (n // -2) // -2
    out = torch.empty_like(x)
    for tile in hl.tile(n):
        out[tile] = x[tile] + shift
    return out


@helion.kernel(backend="metal", static_shapes=False)
def quotient_length(x: torch.Tensor) -> torch.Tensor:
    """Writes the first element of an output of ``64 // (n - 8)``: a shape
    that divides by a size expression."""
    n = x.size(0)
    out = torch.zeros([64 // (n - 8)], dtype=x.dtype)
    for tile in hl.tile(1):
        out[tile] = x[tile]
    return out


@helion.kernel(backend="metal", static_shapes=False)
def padded_rows(x: torch.Tensor) -> torch.Tensor:
    """Copies ``x`` into rows ``n + m - 32`` elements apart: contiguous only
    where ``m`` is 32."""
    m, n = x.size()
    out = torch.empty_strided((m, n), (n + m - 32, 1), dtype=x.dtype)
    for tm, tn in hl.tile([m, n]):
        out[tm, tn] = x[tm, tn]
    return out


@helion.kernel(backend="metal", static_shapes=False, index_dtype=torch.int64)
def squared_out(x: torch.Tensor) -> torch.Tensor:
    """Writes the first ``n`` of an output of ``n * n`` elements."""
    n = x.size(0)
    out = torch.zeros([n * n], dtype=x.dtype)
    for tile in hl.tile(n):
        out[tile] = x[tile]
    return out


@dataclasses.dataclass
class _Holder:
    w: torch.Tensor


@helion.kernel(backend="metal", static_shapes=False)
def held_scale(x: torch.Tensor, holder: _Holder) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * holder.w[tile]
    return out


@helion.kernel(backend="metal", static_shapes=False)
def copy_into(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Writes an output the caller passes, whose stride is its own size."""
    for tm, tn in hl.tile(x.size()):
        out[tm, tn] = x[tm, tn]
    return out


def _pair(m: int, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Two distinct ``[m, n]`` tensors (one tensor passed twice binds one
    buffer)."""
    return torch.randn(m, n), torch.randn(m, n)


def _capture(
    kernel: helion.Kernel,
    args: tuple[object, ...],
    config: helion.Config | None,
    num_sm: int | None = None,
) -> helion.runtime.MetalLaunch:
    (launch,) = capture_metal_launches(kernel, args, config, num_sm=num_sm)
    return launch


def _sizes(
    kernel: helion.Kernel, args: tuple[object, ...]
) -> dict[str, tuple[int, ...]]:
    """The shapes of a kernel's tensor arguments, by parameter name."""
    return {
        name: tuple(a.shape)
        for name, a in zip(kernel.signature.parameters, args, strict=False)
        if isinstance(a, torch.Tensor)
    }


def _computed_at(
    launch: helion.runtime.MetalLaunch, there: helion.runtime.MetalLaunch
) -> dict[str, int]:
    """Each integer ``launch``'s source computes at run time, at the sizes
    of the inputs of ``there``, a capture of it at other sizes."""
    sizes = launch.sizes
    assert sizes is not None
    tensors = {
        a.name: a.value for a in there.arguments if isinstance(a.value, torch.Tensor)
    }
    subs = {symbol: tensors[name].shape[d] for symbol, (name, d) in sizes.reads.items()}
    return {name: int(e.subs(subs)) for name, e in sizes.computed.items()}


#: Kernels, configs and the argument shapes they are captured at, then
#: compared at: an elementwise launch with runtime scalar sizes and baked
#: strides, a rolled reduction, a K loop, a persistent launch, which bakes
#: the core count, one whose host code passes ``m // 2``, and one over a
#: flattened view.
_CASES = [
    (
        "elementwise",
        add_rows,
        _pair,
        helion.Config(block_sizes=[16, 32]),
        None,
        [(100, 70), (33, 129), (512, 7), (2, 3)],
    ),
    (
        "rolled_reduction",
        row_sum,
        lambda m, n: (torch.randn(m, n),),
        helion.Config(block_sizes=[4], reduction_loops=[32]),
        None,
        [(16, 100), (5, 37), (64, 257)],
    ),
    (
        "k_loop",
        matmul,
        lambda m, k, n: (torch.randn(m, k), torch.randn(k, n)),
        helion.Config(block_sizes=[16, 16, 16]),
        None,
        [(64, 96, 48), (17, 40, 33), (1, 9, 2)],
    ),
    (
        "persistent",
        matmul,
        lambda m, k, n: (torch.randn(m, k), torch.randn(k, n)),
        helion.Config(block_sizes=[16, 16, 16], pid_type="persistent_blocked"),
        40,
        [(64, 96, 48), (300, 64, 140)],
    ),
    (
        "floordiv",
        first_half,
        lambda m, n: (torch.randn(m, n),),
        None,
        None,
        [(40, 72), (9, 100), (2, 5)],
    ),
    (
        "flattened_view",
        flat_div,
        lambda m, n: (torch.randn(m, n),),
        helion.Config(block_sizes=[64]),
        None,
        [(8, 50), (3, 1000), (1, 1)],
    ),
]


class TestRuntimeSizes(unittest.TestCase):
    def test_one_kernel_reads_the_sizes(self) -> None:
        """A dynamic kernel's launch bakes no size into what MLX compiles:
        its runtime scalars and the strides its source bakes come from
        MLX's ``<input>_shape`` arguments, so a capture at other sizes
        gives the same kernel, under the same name."""
        a = _capture(add_rows, _pair(100, 70), _CASES[0][3])
        b = _capture(add_rows, _pair(33, 129), _CASES[0][3])
        ka, kb = a.to_mlx(init_value=None), b.to_mlx(init_value=None)
        self.assertEqual(
            (ka.name, ka.header, ka.source), (kb.name, kb.header, kb.source)
        )
        self.assertIn("constexpr int x_stride_0 = 70;", a.source)
        for name in ("m", "n", "x_stride_0", "out_stride_0"):
            self.assertNotIn(f" {name} = ", ka.header)
            self.assertIn(f" {name}", ka.header)
        self.assertIn("long(x_shape[0])", ka.source)
        self.assertIn("int(long(y_shape[1] * sizeof(y[0]) / 4))", ka.source)
        self.assertEqual(ka.output_shapes, ((100, 70),))
        # The program id splits by a uint tile count, not by the long size;
        # a 64-bit kernel keeps the long split.
        self.assertIn("const long m", ka.header)
        self.assertIn("num_blocks_0 = static_cast<uint>(", ka.header)
        wide = helion.kernel(
            add_rows.fn, backend="metal", static_shapes=False, index_dtype=torch.int64
        )
        kw = _capture(wide, _pair(100, 70), _CASES[0][3]).to_mlx(init_value=None)
        self.assertIn("num_blocks_0 = (", kw.header)
        self.assertNotIn("static_cast<uint>", kw.header)

    def test_sizes_match_captures_at_other_sizes(self) -> None:
        """At other sizes, the grid and the inputs' and outputs' shapes the
        expressions give, and the integers the source computes, are those
        a capture at those sizes takes."""
        for name, kernel, make, config, num_sm, shapes in _CASES:
            launch = _capture(kernel, make(*shapes[0]), config, num_sm)
            k = launch.to_mlx(init_value=None)
            assert k.runtime_sizes is not None
            for shape in shapes[1:]:
                with self.subTest(kernel=name, shape=shape):
                    args = make(*shape)
                    there = _capture(kernel, args, config, num_sm)
                    kt = there.to_mlx(init_value=None)
                    self.assertEqual(
                        k.runtime_sizes.at(_sizes(kernel, args)),
                        (
                            kt.grid,
                            tuple(tuple(t.shape) for t in kt.inputs),
                            kt.output_shapes,
                        ),
                    )
                    self.assertEqual(kt.name, k.name)
                    computed = _computed_at(launch, there)
                    self.assertTrue(computed)
                    self.assertEqual(
                        computed,
                        {
                            a.name: a.value
                            for a in there.arguments
                            if a.name in computed
                        },
                    )

    def test_size_arithmetic_helpers(self) -> None:
        """A value of a floor division comes from a helper in the header,
        which rounds toward negative infinity as Python does."""
        launch = _capture(first_half, (torch.randn(40, 72),), None)
        k = launch.to_mlx(init_value=None)
        self.assertIn("_helion_size_floordiv(long(x_shape[0]), 2)", k.source)
        self.assertIn("inline long _helion_size_floordiv(long a, long b)", k.header)
        self.assertNotIn("_helion_size_mod", k.header)
        assert k.runtime_sizes is not None
        self.assertEqual(
            k.runtime_sizes.output_shapes,
            ((("floordiv", ("size", "x", 0), 2), ("size", "x", 1)),),
        )

    def test_views_of_arguments(self) -> None:
        """The expressions are of the kernel's arguments' sizes, and the
        inputs' shapes say which views of them the launch takes.  The
        source reads the rows from the shape of its view of ``x``, and
        bakes the sizes ``hl.specialize`` pins, whose guards it states."""
        args = (torch.randn(1, 6, 8, 16), torch.randn(128))
        launch = _capture(rows_of_view, args, None)
        k = launch.to_mlx(init_value=None)
        self.assertIn("long(x_shape[0])", k.source)
        self.assertNotIn("x_shape[1]", k.source)
        assert k.runtime_sizes is not None
        rows = ("size", "x", 1)
        self.assertEqual(k.runtime_sizes.input_shapes, ((rows, 8, 16), (8, 16)))
        self.assertEqual(k.runtime_sizes.output_shapes, ((rows, 8, 16),))
        for guard in (
            ("eq", ("size", "x", 0), 1),
            ("eq", ("size", "x", 2), 8),
            ("eq", ("size", "x", 3), 16),
            ("eq", ("size", "w", 0), 128),
        ):
            self.assertIn(guard, k.runtime_sizes.guards)
        for count in (1, 40):
            _, inputs, outputs = k.runtime_sizes.at(
                {"x": (1, count, 8, 16), "w": (128,)}
            )
            view = (count, 8, 16)
            self.assertEqual((inputs, outputs), ((view, (8, 16)), (view,)))

    def test_literal_zero_index_bakes_no_stride(self) -> None:
        """A dim indexed by the literal 0 adds nothing to the offset, so its
        stride, which here grows with the rows, is not in the source: the
        launch's source is the same at any row count."""
        config = helion.Config(block_sizes=[1], num_warps=4)
        sources = []
        for r in (16, 23):
            args = (torch.randn(1, r, 64), torch.randn(1, r, 64))
            sources.append(_capture(lead_rows, args, config).source)
        self.assertNotIn("res_stride_0", sources[0])
        self.assertEqual(sources[0], sources[1])

    def test_static_kernel_bakes_its_sizes(self) -> None:
        """A static-shape kernel has no sizes to read: its launch carries
        none, and its MLX kernel binds no shape."""
        launch = _capture(add_one, (torch.randn(40, 72),), None)
        self.assertIsNone(launch.sizes)
        k = launch.to_mlx(init_value=None)
        self.assertIsNone(k.runtime_sizes)
        self.assertNotIn("_shape", k.source)

    def test_expressions_are_json(self) -> None:
        """The expressions are tuples of strings and ints, which survive a
        JSON round trip as lists and evaluate the same."""
        launch = _capture(add_rows, _pair(100, 70), _CASES[0][3])
        sizes = launch.to_mlx(init_value=None).runtime_sizes
        assert sizes is not None
        loaded = helion.runtime.RuntimeSizes(
            *json.loads(json.dumps(dataclasses.astuple(sizes)))
        )
        shapes = {"x": (33, 129), "y": (33, 129)}
        self.assertEqual(loaded.at(shapes), sizes.at(shapes))

    def test_expressions_agree_with_the_capture(self) -> None:
        """At the sizes captured, the expressions give the launch captured
        and the guards hold, which the capture checks; at other sizes they
        do not."""
        launch = _capture(add_rows, _pair(100, 70), _CASES[0][3])
        sizes = launch.sizes
        assert sizes is not None
        shapes = {"x": (100, 70), "y": (100, 70)}
        hints = {s: shapes[name][d] for s, (name, d) in sizes.sizes.items()}

        def differs(hints: dict[object, int]) -> str | None:
            return runtime_sizes._differs(
                launch,
                hints,
                sizes.grid,
                sizes.shapes,
                sizes.computed,
                sizes.reads,
                sizes.guards,
            )

        self.assertIsNone(differs(hints))
        self.assertIn(
            "at the sizes captured", differs({s: v + 1 for s, v in hints.items()})
        )

    def test_element_view(self) -> None:
        """An input the caller passes as an array of another dtype counts
        its last dimension in the kernel's: the source scales MLX's shape
        by the item sizes, and the expressions count the kernel's
        elements."""
        w = torch.randint(-(2**31), 2**31 - 1, (24, 40), dtype=torch.int32)
        launch = _capture(widen, (w.view(torch.int16),), None)
        k = launch.to_mlx(init_value=None)
        self.assertIn("long(w_shape[0])", k.source)
        self.assertIn("long(w_shape[1] * sizeof(w[0]) / 2)", k.source)
        assert k.runtime_sizes is not None
        _, inputs, outputs = k.runtime_sizes.at({"w": (24, 80)})
        self.assertEqual((inputs, outputs), (((24, 80),), ((24, 80),)))


class TestGuards(unittest.TestCase):
    def _guards(
        self, kernel: helion.Kernel, args: tuple[object, ...], config: helion.Config
    ) -> tuple[tuple[object, ...], ...]:
        sizes = _capture(kernel, args, config).to_mlx(init_value=None).runtime_sizes
        assert sizes is not None
        return sizes.guards

    def test_runs_keep_the_strides_they_read(self) -> None:
        """A straight-line run whose alignment reads ``x``'s row stride, its
        run-time width, keeps that stride modulo four: the export refuses a
        width whose rows the run's vectors would read misaligned.  Its step,
        ``x``'s unit stride at every size, takes no guard."""
        x = torch.randn(13, 1000).bfloat16()
        launch = _capture(double_first_four, (x,), helion.Config(block_sizes=[16]))
        self.assertIn("_helion_vrun4_at(", launch.source)
        self.assertEqual(launch.msl.baked_reads, (("x_stride_0", 4), ("x_stride_1", 0)))
        sizes = launch.to_mlx(init_value=None).runtime_sizes
        assert sizes is not None
        self.assertIn(("eq", ("mod", ("size", "x", 1), 4), 0), sizes.guards)
        sizes.at({"x": (9, 1004)})
        with self.assertRaisesRegex(ValueError, "'eq'"):
            sizes.at({"x": (9, 1002)})

    def test_nonempty_and_index_width(self) -> None:
        """Every tensor argument is nonempty, and the kernel's 32-bit
        indices cover each tensor's elements."""
        launch = _capture(add_rows, _pair(100, 70), helion.Config(block_sizes=[16, 32]))
        sizes = launch.to_mlx(init_value=None).runtime_sizes
        assert sizes is not None
        sizes.at({"x": (33, 129), "y": (33, 129)})
        for x, y in (
            ((0, 70), (100, 70)),
            ((100, 70), (100, 0)),
            ((2**16, 2**16), (100, 70)),
        ):
            with self.subTest(x=x, y=y), self.assertRaisesRegex(ValueError, "'le'"):
                sizes.at({"x": x, "y": y})

    def test_grid_limit(self) -> None:
        """The threadgroups along x stay below 2**31, as metal_jit's launch
        requires: a flat launch's program ids are int sums of them."""
        guards = self._guards(
            add_rows, _pair(100, 70), helion.Config(block_sizes=[16, 32])
        )
        groups = (
            "mul",
            ("floordiv", ("add", 15, ("size", "x", 0)), 16),
            ("floordiv", ("add", 31, ("size", "x", 1)), 32),
        )
        self.assertIn(("le", groups, 2**31 - 1), guards)

    def test_long_arithmetic_fits(self) -> None:
        """Every partial product the source computes on the way to an
        integer fits a ``long``: at n = 2**21, n * n * n is 2**63, where
        Python's (n * n * n) % 31 is 8 and the shader's would wrap."""
        launch = _capture(
            cubed_shift, (torch.randn(100),), helion.Config(block_sizes=[64])
        )
        sizes = launch.to_mlx(init_value=None).runtime_sizes
        assert sizes is not None
        n = ("size", "x", 0)
        self.assertIn(("le", ("mul", n, n, n), 2**63 - 1), sizes.guards)
        sizes.at({"x": (2**20,)})
        with self.assertRaisesRegex(ValueError, "'le'"):
            sizes.at({"x": (2**21,)})

    def test_mlx_grid_fits_an_int(self) -> None:
        """MLX takes its grid in threads, as ``int``s: a 1-D extent of
        2**31 - 1 rounds up to 2**31 threads of 64-thread groups."""
        launch = _capture(doubled, (torch.randn(100),), helion.Config(block_sizes=[64]))
        sizes = launch.to_mlx(init_value=None).runtime_sizes
        assert sizes is not None
        threads = ("mul", 64, ("floordiv", ("add", 63, ("size", "x", 0)), 64))
        self.assertIn(("le", threads, 2**31 - 1), sizes.guards)
        with self.assertRaisesRegex(ValueError, "'le'"):
            sizes.at({"x": (2**31 - 1,)})

    def test_divisors_are_positive(self) -> None:
        """A floor division's divisor is at least 1: at n = 8, ``11 // (n -
        8)`` divides by 0.  PyTorch folds ``(n // -2) // -2`` to ``n // 4``,
        which holds only for positive divisors: the divisors the host code
        wrote are guarded, so its capture is refused.  A divisor's guard
        comes before those that divide by it, a shape's among them."""
        launch = _capture(
            size_quotient, (torch.randn(16),), helion.Config(block_sizes=[16])
        )
        sizes = launch.to_mlx(init_value=None).runtime_sizes
        assert sizes is not None
        self.assertIn(("le", 1, ("add", -8, ("size", "x", 0))), sizes.guards)
        sizes.at({"x": (9,)})
        with self.assertRaisesRegex(ValueError, "'le'"):
            sizes.at({"x": (8,)})
        launch = _capture(
            quotient_of_quotient, (torch.randn(4),), helion.Config(block_sizes=[16])
        )
        with self.assertRaisesRegex(exc.BackendUnsupported, "guard False"):
            launch.to_mlx(init_value=None)
        launch = _capture(
            quotient_length, (torch.randn(16),), helion.Config(block_sizes=[1])
        )
        sizes = launch.to_mlx(init_value=None).runtime_sizes
        assert sizes is not None
        sizes.at({"x": (9,)})
        with self.assertRaisesRegex(ValueError, "'le'"):
            sizes.at({"x": (8,)})

    def test_divisors_of_another_thread_are_not_recorded(self) -> None:
        shapes = ShapeEnv()
        size = FakeTensorMode(shape_env=shapes).from_tensor(torch.ones(30)).size(0)
        found: list[sympy.Expr] = []
        with ThreadPoolExecutor(1) as pool, runtime_sizes._recording_divisors(found):
            self.assertEqual(pool.submit(lambda: size // 3).result(), 10)
            self.assertEqual(size // 5, 6)
        self.assertEqual(found, [5])

    def test_buffers_stay_contiguous(self) -> None:
        """Each buffer is row-contiguous at the sizes given, as MLX allocates
        it: rows ``n + m - 32`` apart are, at m = 32, only."""
        launch = _capture(
            padded_rows, (torch.randn(32, 20),), helion.Config(block_sizes=[16, 16])
        )
        sizes = launch.to_mlx(init_value=None).runtime_sizes
        assert sizes is not None
        sizes.at({"x": (32, 50)})
        sizes.at({"x": (1, 50)})
        with self.assertRaisesRegex(ValueError, "'eq'"):
            sizes.at({"x": (40, 20)})

    def test_shapes_fit_an_int(self) -> None:
        """Each dimension of an output fits MLX's 32-bit shapes, as the
        grid does: at n = 46341 it fits, n * n does not."""
        launch = _capture(
            squared_out, (torch.randn(64),), helion.Config(block_sizes=[16])
        )
        sizes = launch.to_mlx(init_value=None).runtime_sizes
        assert sizes is not None
        n = ("size", "x", 0)
        self.assertIn(("le", ("mul", n, n), 2**31 - 1), sizes.guards)
        sizes.at({"x": (46340,)})
        with self.assertRaisesRegex(ValueError, "'le'"):
            sizes.at({"x": (46341,)})

    def test_kernel_facts(self) -> None:
        """What the kernel's code depends on: an ``hl.specialize``'d size,
        which its source bakes and its outputs' shapes hold; a size Helion
        keyed as not 1, where a broadcast would index otherwise; and a
        canonical layout's extent of more than one element."""
        config = helion.Config(block_sizes=[4])
        launch = _capture(specialized_rows, (torch.randn(20, 64),), config)
        k = launch.to_mlx(init_value=None)
        assert k.runtime_sizes is not None
        self.assertIn(("eq", ("size", "x", 1), 64), k.runtime_sizes.guards)
        self.assertEqual(k.runtime_sizes.output_shapes, ((("size", "x", 0), 64),))
        self.assertIn("constexpr int x_stride_0 = 64;", k.header)
        guards = self._guards(
            add_bias,
            (torch.randn(8, 50), torch.randn(50)),
            helion.Config(block_sizes=[4, 16]),
        )
        self.assertIn(("ne", ("size", "b", 0), 1), guards)
        self.assertIn(("le", 2, ("size", "x", 1)), guards)

    def test_host_branch(self) -> None:
        """A branch of the host code on a size guards the side it took."""
        config = helion.Config(block_sizes=[16])
        guards = self._guards(branchy, (torch.randn(64),), config)
        self.assertIn(("lt", 16, ("size", "x", 0)), guards)
        guards = self._guards(branchy, (torch.randn(8),), config)
        self.assertIn(("le", ("size", "x", 0), 16), guards)

    def test_facts_of_other_bindings(self) -> None:
        """Each binding of a kernel publishes the facts its code relied on,
        which every later binding evaluates: a capture guards each fact as
        it is at its own arguments."""
        config = helion.Config(block_sizes=[4, 16])
        not_one = ("ne", ("size", "b", 0), 1)
        for b, guard, other in ((50, not_one, 1), (1, ("eq", ("size", "b", 0), 1), 50)):
            with self.subTest(b=b):
                launch = _capture(
                    add_bias, (torch.randn(8, 50), torch.randn(b)), config
                )
                sizes = launch.to_mlx(init_value=None).runtime_sizes
                assert sizes is not None
                self.assertIn(guard, sizes.guards)
                sizes.at({"x": (8, 50), "b": (b,)})
                with self.assertRaisesRegex(ValueError, str(guard[0])):
                    sizes.at({"x": (8, 50), "b": (other,)})

    def test_device_view_holds_bytes_enough(self) -> None:
        """An input read through a device pointer holds the bytes of 8
        elements of MLX's widest type, so that MLX binds it in device
        memory whatever the dtype of the array that holds it."""
        launch = _capture(add_rows, _pair(4, 4), _CASES[0][3])
        sizes = launch.sizes
        assert sizes is not None
        msl = dataclasses.replace(launch.msl, device_views=frozenset({"x"}))
        viewed = dataclasses.replace(launch, msl=msl)
        guards = runtime_sizes._launch_guards(viewed, sizes.shapes, {})
        assert isinstance(guards, list)
        x_numel = sympy.Mul(*sizes.shapes["x"])
        self.assertIn(sympy.Le(64, 4 * x_numel, evaluate=False), guards)
        small = _capture(add_rows, _pair(2, 4), _CASES[0][3])
        assert small.sizes is not None
        viewed = dataclasses.replace(small, msl=msl)
        self.assertIn(
            "fewer than 64 bytes",
            runtime_sizes._launch_guards(viewed, small.sizes.shapes, {}),
        )

    def test_broken_guard_is_refused(self) -> None:
        config = helion.Config(block_sizes=[4])
        launch = _capture(specialized_rows, (torch.randn(20, 64),), config)
        sizes = launch.to_mlx(init_value=None).runtime_sizes
        assert sizes is not None
        self.assertEqual(sizes.at({"x": (3, 64)})[2], ((3, 64),))
        with self.assertRaisesRegex(ValueError, "eq"):
            sizes.at({"x": (3, 65)})


class TestRefusals(unittest.TestCase):
    def test_refusals(self) -> None:
        """A launch whose sizes cannot be read from its inputs' shapes: a
        stride of an output the caller passes, which is the output's own
        size; a float the host code computes from sizes; an argument empty
        at capture; tensors in a dataclass argument, which the symbolic run
        does not reach; a tensor passed for two arguments, which the launch
        binds as one buffer.  Without its sizes, the launch exports with
        those captured baked in."""
        twice = torch.randn(8, 7)
        for kernel, args, reason in (
            (copy_into, (torch.empty(8, 64), torch.randn(8, 64)), "no input"),
            (mean_scaled, (torch.randn(64),), "float computed from sizes"),
            (add_rows, _pair(0, 7), "is empty"),
            (held_scale, (torch.randn(64), _Holder(torch.randn(64))), "_Holder"),
            (add_rows, (twice, twice), "argument y is the tensor argument x is"),
        ):
            with self.subTest(kernel=kernel.name):
                blocks = [16] * (1 if kernel in (mean_scaled, held_scale) else 2)
                launch = _capture(kernel, args, helion.Config(block_sizes=blocks))
                with self.assertRaisesRegex(exc.BackendUnsupported, reason):
                    launch.to_mlx(init_value=None)
                baked = dataclasses.replace(launch, sizes=None)
                self.assertIsNone(baked.to_mlx(init_value=None).runtime_sizes)

    def test_captured_init_value(self) -> None:
        """The outputs' fill at the sizes captured can depend on them, so a
        launch that reads its sizes at run time refuses to take it."""
        launch = _capture(add_rows, _pair(8, 8), _CASES[0][3])
        with self.assertRaisesRegex(exc.BackendUnsupported, "captured"):
            launch.to_mlx(init_value="captured")


if __name__ == "__main__":
    unittest.main()
