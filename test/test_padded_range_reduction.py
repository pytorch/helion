"""A grid kernel's reduction of a load over ``hl.arange`` of a static extent
that is not a power of two.

The range runs over ``next_power_of_2(n)`` lanes, its padding lanes masked,
and the load over it has that padded size, so the reduction dim is the padded
one: a loop over it would read the load and the range from outside, at their
full extent.  The dim stays persistent, keeping the reduction_loops slot older
versions offered, pinned; on CuTe the range runs on the reduction's lanes,
whose reductions mask the lanes past the range.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import re

import pytest
import torch

import helion
from helion import exc
from helion._compat import gluon_api_available
from helion._compiler.triton.tracing_ops import _bfloat16_mask_bits
from helion._compiler.triton.tracing_ops import _typed_mask_literal
from helion._testing import TestCase
from helion._testing import _get_backend
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.padded_range_kernels import grid_offset_range_sum
from helion._testing.padded_range_kernels import grid_padded_range_sum
from helion._testing.padded_range_kernels import grid_padded_range_sum_and_max
from helion._testing.padded_range_kernels import grid_padded_range_sum_scales_a_row
from helion._testing.padded_range_kernels import grid_padded_range_sums_accumulated
from helion._testing.padded_range_kernels import grid_store_through_a_view_of_the_range
from helion._testing.triton_codegen import compile_ttgir
from helion._testing.triton_codegen import compiles_for_nvidia
from helion._testing.triton_codegen import gluon_cpu_codegen
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

pytestmark = pytest.mark.cpu_only


def _grid_sum_through_a_view_of_the_range(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for i in hl.grid(m):
        out[i] = hl.load(x, [i, hl.arange(n).view(n)]).sum(-1)
    return out


def _grid_padded_range_stats(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, n = x.shape
    mean = torch.empty([m], dtype=x.dtype, device=x.device)
    var = torch.empty([m, 1], dtype=x.dtype, device=x.device)
    var_mean = torch.empty([m, 1], dtype=x.dtype, device=x.device)
    for i in hl.grid(m):
        row = hl.load(x, [i, hl.arange(n)])
        mean[i] = row.mean(-1)
        var[i, :], var_mean[i, :] = torch.var_mean(
            row, dim=-1, keepdim=True, correction=0
        )
    return mean, var, var_mean


def _grid_range_read_in_an_inner_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for i in hl.grid(x.size(0)):
        cols = hl.arange(3, 203)
        acc = hl.zeros([], dtype=torch.float32)
        for _ in hl.grid(2):
            acc = acc + hl.load(x, [i, cols]).sum(-1)
        out[i] = acc
    return out


def _grid_padded_range_rows_accumulate_then_reduce(x: torch.Tensor) -> torch.Tensor:
    m, k, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for i in hl.grid(m):
        acc = hl.zeros([n], dtype=torch.float32)
        for j in hl.grid(k):
            acc = acc + hl.load(x, [i, j, hl.arange(n)])
        out[i] = acc.sum(-1)
    return out


def _grid_reduced_range_scales_a_row(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for i in hl.grid(m):
        scale = hl.arange(200).sum().to(x.dtype)
        out[i] = (x[i, :] * scale).sum(-1)
    return out


def _tile_reduced_range_scales_a_row(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        s = hl.load(w, [tile_m, hl.arange(3000)]).sum(-1)
        out[tile_m] = (x[tile_m, :] * s[:, None]).sum(-1)
    return out


def _mean_divisors(code: str) -> list[int]:
    """The constants the sums of the mean lowerings (``*_extra``) are divided
    by, followed through the casts of the divisor."""
    assigned = dict(re.findall(r"^\s*(v_\d+) = (.+)$", code, flags=re.MULTILINE))

    def constant(name: str) -> int:
        value = assigned[name]
        cast = re.fullmatch(
            r"(?:cutlass\.Float32\((v_\d+)\)|tl\.cast\((v_\d+), .*\))", value
        )
        if cast is not None:
            return constant(cast.group(1) or cast.group(2))
        return int(value)

    # The round-to-nearest division of a statistic's sum by its count.
    quotient = {
        "triton": r"= tl\.div_rn\(tl\.cast\(\w+_extra\w*, tl\.float32\), "
        r"tl\.cast\((v_\d+), tl\.float32\)\)$",
        "cute": r"= cute\.math\.div\(cutlass\.Float32\(\w+_extra\w*\), "
        r"cutlass\.Float32\((v_\d+)\), "
        r"rounding=cute\.math\.RoundingMode\.NEAREST_EVEN\)$",
    }.get(_get_backend(), r"= \w+_extra\w* / (v_\d+)$")
    return [
        constant(divisor) for divisor in re.findall(quotient, code, flags=re.MULTILINE)
    ]


def _range_summed_directly_and_through_a_load(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for i in hl.grid(x.size(0)):
        cols = hl.arange(5)
        out[i] = hl.load(x, [i, cols]).sum(-1) + cols.sum()
    return out


def _bind(fn: object, *shapes: tuple[int, ...]) -> helion.BoundKernel:
    return cpu_bind(
        helion.kernel(fn, static_shapes=True), tuple(torch.empty(s) for s in shapes)
    )


@onlyBackends(["triton", "cute"])
@helion._testing.skipIfRefEager(
    "inspects config specs and generated code; ref mode has neither"
)
class TestPaddedRangeReduction(TestCase):
    def test_padded_reduction_dim_stays_persistent(self) -> None:
        # 3000 pads to 4096, past the thread budget that rolls a slot's dim by
        # default.  Saved chunk sizes still load, as the persistent reduction
        # (a chunk never compiled on Triton and folded one chunk on CuTe).
        for fn, width, length, padded in (
            (grid_padded_range_sum, 200, 200, 256),
            (grid_padded_range_sum, 3000, 3000, 4096),
            (grid_offset_range_sum, 210, 200, 256),
            # A view of the range in its own shape is the range.
            (_grid_sum_through_a_view_of_the_range, 200, 200, 256),
        ):
            with self.subTest(kernel=fn.__name__, width=width), cpu_render_target():
                bound = _bind(fn, (16, width))
                spec = bound.config_spec
                rdims = [info.size for info in bound.env.block_sizes if info.reduction]
                self.assertEqual(rdims, [padded])
                self.assertEqual(spec.default_config().reduction_loops, [None])
                for saved in (None, 32, padded):
                    config = spec.normalized_config(
                        helion.Config(reduction_loops=[saved])
                    )
                    self.assertEqual(config.reduction_loops, [None])
                code = bound.to_code(
                    spec.normalized_config(helion.Config(reduction_loops=[32]))
                )
                self.assertNotIn("roffset", code)
                (slot,) = spec.reduction_loops
                self.assertTrue(slot.pinned)
                if _get_backend() == "cute":
                    # The range takes the reduction's index, whose lanes past
                    # the range's length the load masks, also when the row
                    # has columns there; no lane loop of its own.
                    self.assertNotIn("arange_lane", code)
                    (index,) = set(
                        re.findall(
                            rf"cutlass\.Int32\((indices_\d+)\) < {length}\b", code
                        )
                    )
                    self.assertIn(f"{index} = cutlass.Int32(", code)
                    # The masked load is zero past the range already, the
                    # sum's identity: its input is not masked again.
                    self.assertNotIn("padded_range_masked", code)

    def test_a_range_reduced_away_does_not_pin_the_row(self) -> None:
        # The range is summed to a scalar, or over its own 3000 columns,
        # before the row's reduction: it never reaches the row's lanes, whose
        # dim keeps its chunks (and on CuTe a rolled default).
        with cpu_render_target():
            grid = _bind(_grid_reduced_range_scales_a_row, (16, 256))
            tile = _bind(_tile_reduced_range_scales_a_row, (64, 4096), (64, 3000))
            grid_config = grid.config_spec.normalized_config(
                helion.Config(reduction_loops=[32])
            )
            tile_config = tile.config_spec.normalized_config(
                helion.Config(block_sizes=[1], reduction_loops=[32])
            )
            tile_default = tile.config_spec.default_config()
        for bound in (grid, tile):
            (slot,) = bound.config_spec.reduction_loops
            self.assertFalse(slot.pinned)
        self.assertEqual(grid_config.reduction_loops, [32])
        self.assertEqual(tile_config.reduction_loops, [32])
        if _get_backend() == "cute":
            self.assertIsNotNone(tile_default.reduction_loops[0])

    def test_a_pinned_dim_offers_no_reduction_fusion(self) -> None:
        # Its two reductions would fuse in a loop no config can roll.
        with cpu_render_target():
            bound = _bind(grid_padded_range_sum_and_max, (16, 200))
        self.assertTrue(bound.config_spec.reduction_loops[0].pinned)
        self.assertFalse(bound.config_spec.reduction_fusion_available)

    @onlyBackends(["cute"])
    def test_reductions_mask_the_lanes_past_the_range(self) -> None:
        # The reductions run over all 256 (or 8) lanes, and ``v * 2 + 1`` is
        # one past the range: each reduction's input takes its identity there.
        for width, lanes in ((200, 256), (5, 8)):
            with self.subTest(width=width), cpu_render_target():
                bound = _bind(grid_padded_range_sum_and_max, (16, width))
                code = bound.to_code(bound.config_spec.default_config())
            self.assertEqual(
                re.findall(
                    rf"padded_range_masked_\d+ = [^\n]* if cutlass\.Int32\(indices_\d+\)"
                    rf" < {width} else cutlass\.Float32\((0|float\('-inf'\))\)",
                    code,
                ),
                ["0", "float('-inf')"],
                code,
            )
            self.assertNotIn(f"< {lanes} else", code)

    def test_a_mean_and_var_mean_count_the_range(self) -> None:
        # The row has 200 elements, not the 256 of its padded dim, and on CuTe
        # the squared deviations from its mean are masked past them.
        with cpu_render_target():
            bound = _bind(_grid_padded_range_stats, (16, 200))
            code = bound.to_code(bound.config_spec.default_config())
        self.assertEqual(_mean_divisors(code), [200] * 3, code)
        if _get_backend() == "cute":
            self.assertRegex(
                code,
                r"(v_\d+) = (v_\d+) \* \2\n\s+padded_range_masked_\d+ = "
                r"cutlass\.Float32\(\1\) if cutlass\.Int32\(indices_\d+\) < 200 ",
            )

    @onlyBackends(["cute"])
    def test_a_reduced_range_may_reach_a_loop(self) -> None:
        # The sum of the range's lanes is a scalar: carried by an inner loop
        # or read in one, it needs no mask, and the range runs on the
        # reduction's lanes.  Treating it as the range escaping into the loop
        # ran the range on a lane loop of its own around the reduction, which
        # summed 256 copies of one element a pass (512, not 400, for an
        # all-ones accumulator over two 200-column rows).
        for fn, shapes in (
            (grid_padded_range_sums_accumulated, [(16, 2, 200)]),
            (grid_padded_range_sum_scales_a_row, [(16, 200), (16, 4)]),
        ):
            with self.subTest(kernel=fn.__name__), cpu_render_target():
                bound = _bind(fn, *shapes)
                code = bound.to_code(bound.config_spec.default_config())
            self.assertNotIn("arange_lane", code)
            (index,) = set(re.findall(r"cutlass\.Int32\((indices_\d+)\) < 200\b", code))
            self.assertIn(f"{index} = cutlass.Int32(cute.arch.thread_idx()[0])", code)
            self.assertIn("group_count=1", code)

    @onlyBackends(["cute"])
    def test_a_view_of_the_range_keeps_its_length_mask(self) -> None:
        # ``hl.arange(1, 6).reshape(5)`` beside the sum of an 8-column row
        # runs on the row's 8 lanes: the load and store through the view are
        # masked to the range's 5 lanes (lanes 5 and 6 wrote columns 6 and 7).
        with cpu_render_target():
            bound = _bind(grid_store_through_a_view_of_the_range, (16, 8))
            code = bound.to_code(bound.config_spec.default_config())
        (index,) = set(re.findall(r"iota = 1 \+ (indices_\d+)", code))
        guard = f"cutlass.Int32({index}) < 5"
        self.assertRegex(code, rf"load_\d+ = [^\n]*\.load\(\) if {re.escape(guard)}")
        self.assertIn(f"if {guard}", code)

    @onlyBackends(["cute"])
    def test_a_range_on_lanes_of_its_own_reduced_through_a_load_is_refused(
        self,
    ) -> None:
        # ``cols.sum()`` gives the range a reduction dim of its own length, 5,
        # while the load over it has the padded 8 and its sum runs on that
        # dim's lanes, which hold copies of one element: refused.
        with cpu_render_target():
            bound = _bind(_range_summed_directly_and_through_a_load, (16, 5))
            with self.assertRaisesRegex(
                exc.BackendUnsupported, "does not run on the reduction's lanes"
            ):
                bound.to_code(bound.config_spec.default_config())

    @onlyBackends(["cute"])
    def test_lanes_carried_out_of_a_loop_into_a_reduction_are_refused(self) -> None:
        # The accumulated row carries the range's lanes out of the inner loop
        # into the sum, past the placeholder its masks cannot follow: refused
        # rather than run on a lane loop of the range's own around the sum.
        with cpu_render_target():
            bound = _bind(_grid_padded_range_rows_accumulate_then_reduce, (16, 2, 200))
            with self.assertRaisesRegex(
                exc.BackendUnsupported, "padded lanes reach a loop or branch body"
            ):
                bound.to_code(bound.config_spec.default_config())

    @onlyBackends(["cute"])
    def test_a_range_read_in_an_inner_loop_is_refused(self) -> None:
        # Its loads in the loop body read it through a placeholder, past which
        # their mask cannot follow the range to its length (they summed
        # columns 3..209 of a 210-column row): refused, as before.
        with cpu_render_target():
            bound = _bind(_grid_range_read_in_an_inner_loop, (16, 210))
            with self.assertRaisesRegex(
                exc.BackendUnsupported, "padded lanes reach a loop or branch body"
            ):
                bound.to_code(bound.config_spec.default_config())


def _half_row_variance(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    var = torch.empty([m, 1], dtype=x.dtype, device=x.device)
    for i in hl.grid(m):
        row = hl.load(x, [i, hl.arange(n)])
        var[i, :], _ = torch.var_mean(row, dim=-1, keepdim=True, correction=0)
    return var


def _sorted_range_sum(x: torch.Tensor) -> torch.Tensor:
    m = x.size(0)
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for i in hl.grid(m):
        row = hl.load(x, [i, hl.arange(5)])
        values, _ = torch.sort(row, dim=-1)
        out[i] = values.sum(-1)
    return out


def _running_max(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.maximum(left, right)


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets the generated reduction loop")
def test_rolled_reduction_selects_each_stack_row_once(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def product(x, out, shifted):
        for tile in hl.tile(x.numel(), block_size=8):
            v = x[tile] + 1
            out[tile] = torch.stack((v, v + 1, v + 2)).prod(0)
            shifted[tile] = (torch.stack((v, v, v), dim=-1) + 1).prod(-1)
        return out, shifted

    x = torch.arange(8, dtype=torch.float32)
    args = (x, torch.empty_like(x), torch.empty_like(x))
    with cpu_render_target():
        bound = cpu_bind(product, args)
        source = bound.to_code(
            helion.Config(reduction_loops=[2]), output_origin_lines=False
        )
    assert "roffset" in source
    # TileIR can ship the NVIDIA backend and ptxas without emitting TTGIR.
    if _get_backend() != "tileir" and compiles_for_nvidia():
        compile_ttgir(source, args, tmp_path / "native_stack.py")
    result = interpret_triton_selection(
        source, args, tmp_path / "stack.py", monkeypatch
    )
    assert isinstance(result, tuple)
    torch.testing.assert_close(result[0], (x + 1) * (x + 2) * (x + 3))
    torch.testing.assert_close(result[1], (x + 2) ** 3)


def _single_product(left, right):
    return (left[0] * right[0],)


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets the generated reverse scan")
def test_scan_of_a_declared_block_uses_all_lanes(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scan(x, out):
        for tile in hl.tile(5, block_size=8):
            v = hl.full([tile.block_size], 2, torch.int32)
            (p,) = hl.associative_scan(_single_product, (v,), 0, reverse=True)
            hl.store(out, [0, hl.arange(8)], p)
            hl.store(out, [1, hl.arange(8)], hl.cumprod(v, 0, reverse=True))
            # Reading block_size must leave the tile and its loads at five lanes.
            values = x[tile]
            a = hl.full([values.size(0)], 2, torch.int32)
            b = hl.full(values.shape, 2, torch.int32)
            c = hl.full([tile], 2, torch.int32)
            out[2, tile] = hl.cumprod(a, 0, reverse=True)
            (q,) = hl.associative_scan(_single_product, (b,), 0, reverse=True)
            out[3, tile] = q
            out[4, tile] = hl.cumprod(c, 0, reverse=True)
        return out

    x = torch.ones(5, dtype=torch.int32)
    args = (x, torch.full((5, 8), -1, dtype=x.dtype))
    with cpu_render_target():
        bound = cpu_bind(scan, args)
        source = bound.to_code(bound.config_spec.default_config())
    result = interpret_triton_selection(
        source, args, tmp_path / "block_scan.py", monkeypatch
    )
    expected = torch.full_like(args[1], -1)
    expected[:2] = 2 ** torch.arange(8, 0, -1, dtype=x.dtype)
    expected[2:, :5] = 2 ** torch.arange(5, 0, -1, dtype=x.dtype)
    torch.testing.assert_close(result, expected)
    reference = helion.kernel(scan.fn, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(reference(x, torch.full_like(args[1], -1)), expected)


def _product_and_two_sums(a, b, c, d, e, f):
    return a * d, b + e, c + f


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets the generated reverse scan")
@pytest.mark.parametrize(
    "first",
    ["factory", "range", "tile", "full_width", "full_width_first", "full_width_all"],
)
def test_tuple_scan_later_tile_extent(tmp_path, monkeypatch, first):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scan(x, out, first: hl.constexpr):
        for row in hl.grid(x.size(0)):
            for i, j in hl.tile([5, 5], block_size=[8, 8]):
                if first == "full_width_all":
                    a = hl.full([i.block_size], 2, torch.int32)
                    b = hl.full([i.block_size], 3, torch.int32)
                    c = hl.full([j.block_size], 4, torch.int32)
                elif first == "tile":
                    a = hl.load(x, [row, hl.arange(5)]) + 1
                    b = hl.full([i], 3, torch.int32)
                    c = hl.full([j], 4, torch.int32)
                elif first == "full_width_first":
                    a = hl.full([i.block_size], 2, torch.int32)
                    b = hl.full([8], 3, torch.int32)
                    c = hl.full([j.block_size], 4, torch.int32)
                elif first == "full_width":
                    a = hl.full([8], 2, torch.int32)
                    b = hl.full([i.block_size], 3, torch.int32)
                    c = hl.full([j.block_size], 4, torch.int32)
                else:
                    if first == "factory":
                        a = hl.full([5], 2, torch.int32)
                    else:
                        a = hl.load(x, [row, hl.arange(5)]) + 1
                    b = x[row, i] + 2
                    c = x[row, j] + 3
                p, s, t = hl.associative_scan(
                    _product_and_two_sums, (a, b, c), -1, reverse=True
                )
                hl.store(out, [row, 0, hl.arange(out.size(2))], p)
                hl.store(out, [row, 1, hl.arange(out.size(2))], s)
                hl.store(out, [row, 2, hl.arange(out.size(2))], t)
        return out

    width = 8 if first.startswith("full_width") else 5
    x = torch.ones((2, 5), dtype=torch.int32)
    args = (x, torch.empty((2, 3, width), dtype=x.dtype), first)
    with cpu_render_target():
        bound = cpu_bind(scan, args)
        source = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    if _get_backend() != "tileir" and compiles_for_nvidia():
        compile_ttgir(source, args, tmp_path / "native_tuple.py")
    result = interpret_triton_selection(
        source, args, tmp_path / "tuple.py", monkeypatch
    )
    powers = torch.arange(width, 0, -1, dtype=x.dtype)
    expected = torch.stack((2**powers, 3 * powers, 4 * powers))
    torch.testing.assert_close(result, expected.expand_as(args[1]))
    reference = helion.kernel(scan.fn, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(reference(x, torch.empty_like(args[1]), first), result)


def _reverse_scans_of_the_range(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = x.size(0)
    prods = torch.empty([m], dtype=x.dtype, device=x.device)
    maxes = torch.empty([m], dtype=x.dtype, device=x.device)
    for i in hl.grid(m):
        row = hl.load(x, [i, hl.arange(5)])
        prods[i] = hl.cumprod(row, 0, reverse=True).sum(-1)
        maxes[i] = hl.associative_scan(_running_max, row, 0, reverse=True).sum(-1)
    return prods, maxes


def _full_row_sorted_beside_a_range_sum(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m = x.size(0)
    sums = torch.empty([m], dtype=x.dtype, device=x.device)
    rows = torch.empty_like(y)
    for i in hl.grid(m):
        sums[i] = hl.load(x, [i, hl.arange(5)]).sum(-1)
        values, _ = torch.sort(y[i, :], dim=-1)
        rows[i, :] = values
    return sums, rows


@onlyBackends(["cute"])
def test_masked_half_precision_reductions_select_in_float32() -> None:
    # The lowering computes a float16 row's mean and squared deviations in
    # float32; a select back in float16 rounded them before the sums, and a
    # squared deviation of 400 overflowed.
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(_half_row_variance, static_shapes=True),
            (torch.empty(4, 5, dtype=torch.float16),),
        )
        code = bound.to_code(bound.config_spec.default_config())
    selects = [line for line in code.splitlines() if "padded_range_masked_" in line]
    assert selects and all("cutlass.Float16(" not in line for line in selects), code


@onlyBackends(["cute"])
def test_a_sort_over_the_range_ranks_its_lanes_only() -> None:
    # The sort walks the 8 lanes of the row's padded reduction dim; the 3 past
    # the range hold no elements and must neither take nor shift a rank.
    with cpu_render_target():
        bound = _bind(_sorted_range_sum, (4, 8))
        code = bound.to_code(bound.config_spec.default_config())
    (selected,) = [line for line in code.splitlines() if "sort_selected =" in line]
    assert "< 5" in selected, code


@onlyBackends(["cute"])
def test_reverse_scans_of_the_range_walk_its_lanes_only() -> None:
    # The range's 3 padding lanes on the row's 8 hold the load's zeros, which
    # the shuffle scan folded into each element (five ones' reverse cumprod
    # summed to 0); the serial walk stops at the range's 5.
    with cpu_render_target():
        bound = _bind(_reverse_scans_of_the_range, (4, 8))
        code = bound.to_code(bound.config_spec.default_config())
    assert "shuffle_sync" not in code, code
    assert "< 5" in code, code


@onlyBackends(["cute"])
def test_a_full_row_sorted_beside_the_range_ranks_all_its_lanes() -> None:
    # The range takes the lanes of the 8-wide reduction dim that the sorted
    # row's slice allocates, and only a walk over the range's own values ends
    # at its 5: this sort selected none of its last 3 outputs.
    with cpu_render_target():
        bound = _bind(_full_row_sorted_beside_a_range_sum, (4, 8), (4, 8))
        code = bound.to_code(bound.config_spec.default_config())
    (selected,) = [line for line in code.splitlines() if "sort_selected =" in line]
    assert "< 5" not in selected, code


@pytest.mark.cuda
@helion._testing.onlyOn(["cuda", "xpu"])
@onlyBackends(["triton", "cute"])
def test_half_variance_and_sorted_sum_of_the_range_match_eager() -> None:
    device = helion._testing.DEVICE
    x = torch.zeros(16, 5, dtype=torch.float16, device=device)
    x[:, 0] = 500.0
    _, var = helion._testing.code_and_output(
        helion.kernel(_half_row_variance, static_shapes=True), (x,)
    )
    torch.testing.assert_close(
        var, x.float().var(-1, correction=0, keepdim=True).half()
    )
    values = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, -10.0, -20.0, -30.0])
    _, out = helion._testing.code_and_output(
        helion.kernel(_sorted_range_sum, static_shapes=True),
        (values.repeat(16, 1).to(device),),
    )
    torch.testing.assert_close(out, torch.full([16], 15.0, device=device))


@pytest.mark.cuda
@helion._testing.onlyOn(["cuda", "xpu"])
@onlyBackends(["triton", "cute"])
def test_a_full_row_sorted_beside_the_range_matches_eager() -> None:
    device = helion._testing.DEVICE
    x = torch.randn(16, 8, device=device)
    y = torch.randn(16, 8, device=device)
    _, (sums, rows) = helion._testing.code_and_output(
        helion.kernel(_full_row_sorted_beside_a_range_sum, static_shapes=True),
        (x, y),
    )
    torch.testing.assert_close(sums, x[:, :5].sum(-1))
    torch.testing.assert_close(rows, y.sort(dim=-1).values)


@pytest.mark.cuda
@helion._testing.onlyOn(["cuda", "xpu"])
@onlyBackends(["triton", "cute"])
def test_reverse_scans_of_the_range_match_eager() -> None:
    x = -torch.rand(16, 8, device=helion._testing.DEVICE) - 0.5
    _, (prods, maxes) = helion._testing.code_and_output(
        helion.kernel(_reverse_scans_of_the_range, static_shapes=True), (x,)
    )
    row = x[:, :5].flip(-1)
    torch.testing.assert_close(prods, row.cumprod(-1).sum(-1))
    torch.testing.assert_close(maxes, row.cummax(-1).values.sum(-1))


# FX normalizes this user combine to caf__0 on the tested graph.
def café(left, right):  # noqa: FURB118, PLC2401
    return left * right


def _sum_combine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:  # noqa: FURB118
    return a + b


def _max_combine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.maximum(a, b)


def _range_reduced_by_hl_reduce(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, _ = x.shape
    total = torch.empty([m], dtype=x.dtype, device=x.device)
    top = torch.empty([m], dtype=x.dtype, device=x.device)
    counted = torch.empty([m], dtype=x.dtype, device=x.device)
    for i in hl.grid(m):
        row = hl.load(x, [i, hl.arange(200)])
        total[i] = hl.reduce(_sum_combine, row + 1.0, dim=0)
        top[i] = hl.reduce(_max_combine, row, dim=0, other=float("-inf"))
        counted[i] = hl.reduce(_sum_combine, row, dim=0, other=1.0)
    return total, top, counted


@onlyBackends(["triton", "cute"])
@helion._testing.skipIfRefEager("inspects generated code; ref mode has none")
def test_hl_reduce_takes_its_other_past_the_range() -> None:
    # The combine functions' inputs are masked on their tiles' masks, which
    # do not cover the 56 lanes past the range: those take each reduction's
    # ``other`` (0, -inf, 1.0), as masked tile elements do, also where it is
    # not the combine's identity; on Triton before ``tl.reduce``.
    with cpu_render_target():
        bound = _bind(_range_reduced_by_hl_reduce, (16, 200))
        code = bound.to_code(bound.config_spec.default_config())
    if _get_backend() == "cute":
        pattern = (
            r"padded_range_masked_\d+ = [^\n]* < 200 "
            r"else cutlass\.Float32\((0|float\('-inf'\)|1\.0)\)"
        )
    else:
        pattern = (
            r"tl\.reduce\(tl\.where\(tl\.arange\(0, 256\) < 200, \w+, "
            r"tl\.full\(\[\], (0|float\('-inf'\)|1\.0), tl\.float32\)\)"
        )
    assert re.findall(pattern, code) == ["0", "float('-inf')", "1.0"], code


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets generated Triton code; ref mode has none")
def test_padded_bfloat16_reduction_identity_in_the_interpreter(
    tmp_path, monkeypatch
) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def products(x, y, out):
        for row in hl.grid(x.size(0)):
            a = hl.load(x, [row, hl.arange(200)])
            b = hl.load(y, [row, hl.arange(200)])
            # The padding value rounds to exactly one at bf16 precision.
            out[row] = hl.reduce(torch.mul, a / b, dim=0, other=0.999)
        return out

    x = torch.ones((2, 200), dtype=torch.bfloat16)
    out = torch.zeros(2, dtype=x.dtype)
    args = (x, x.clone(), out)
    with cpu_render_target():
        bound = cpu_bind(products, args)
        code = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    result = interpret_triton_selection(
        code, args, tmp_path / "products.py", monkeypatch
    )
    assert isinstance(result, torch.Tensor)
    torch.testing.assert_close(result, torch.ones_like(out))


@onlyBackends(["triton"])
def test_bfloat16_mask_literal_is_independent_of_host_denormal_mode() -> None:
    value = 2.0**-127 + 2.0**-155

    def word(flush: bool) -> int | None:
        if not torch.set_flush_denormal(flush):
            return None
        return _bfloat16_mask_bits(value)

    # The CPU denormal mode belongs to a thread. The worker exits without
    # changing the floating environment used by subsequent pytest cases.
    with ThreadPoolExecutor(max_workers=1) as worker:
        modes = [worker.submit(word, flush).result() for flush in (False, True)]
    if None in modes:
        pytest.skip("the host does not support changing its denormal mode")
    assert modes == [0x0040, 0x0040]


def _sum_and_word_product(left_int, left_word, right_int, right_word):
    return left_int + right_int, left_word * right_word


@onlyBackends(["triton"])
@helion._testing.skipIfTileIR("executes Triton's bfloat16 word interpreter")
@helion._testing.skipIfRefEager("checks the interpreter's encoded bfloat16 scan slots")
def test_interpreted_bfloat16_product_rounds_live_words(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def interpreted_bf16_mul(x, output):
        for row in hl.grid(x.numel()):
            _helion_interpreted_bf16_mul_ = x[row]
            v = _helion_interpreted_bf16_mul_
            values = torch.stack((v, v, v))
            product = hl.associative_scan(torch.mul, values, 0, reverse=True)
            hl.store(output, [row, hl.arange(4)], product)
        return output

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def mixed_suffix(x, output, counts):
        for row in hl.grid(x.numel()):
            v = x[row]
            values = torch.stack((v, v, v))
            integers = hl.full([3], 1, torch.int32)
            sums, product = hl.associative_scan(
                _sum_and_word_product, (integers, values), 0, reverse=True
            )
            hl.store(output, [row, hl.arange(4)], product)
            hl.store(counts, [row, hl.arange(4)], sums)
        return output, counts

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def _helion_interpreted_bf16_mul__(interpreted_bf16_mul, output):
        for row in hl.grid(interpreted_bf16_mul.numel()):
            value = interpreted_bf16_mul[row]
            v = hl.triton_kernel(
                "@triton.jit\ndef triton(_helion_interpreted_bf16_mul, _helion_interpreted_bf16_mul_):\n"
                "    return interpreted_bf16_mul(_helion_interpreted_bf16_mul)\n"
                "def interpreted_bf16_mul(value):\n    return value",
                args=(value, value),
                output_like=value,
            )
            triplet = torch.stack((v, v, v))
            product = hl.associative_scan(torch.mul, triplet, 0, reverse=True)
            result = hl.triton_kernel(
                "len: int\nTAG = (interpreted_bf16_combine_word := tl.constexpr(7))\n"
                "def max(value, limit=max(2, len((1, 2, 3)))):\n"
                "    return take(value, limit) if interpreted_bf16_combine_word == 7 else -value\n"
                "def take(value, interpreted_bf16_combine_word):\n"
                "    return value if interpreted_bf16_combine_word == 3 else -value",
                args=(product,),
                output_like=product,
            )
            hl.store(output, [row, hl.arange(4)], result)
        return output

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def later_inline_entry(x, output, aligned):
        for row in hl.grid(x.numel()):
            value = x[row]
            # Both the raw device local and the following user function are
            # live. Each must retain its original spelling across the scan.
            f = hl.inline_triton("{value}", args={"value": value}, output_like=value)
            value = hl.inline_triton(
                "mul_0_bf16_scan = 0\n"
                "mul_0_bf16_scan_val{0:.1}d_lanes = 0\n"
                "i{0} = {0}\n"
                "i{0} if mul_0_bf16_scan == 0 and mul_0_bf16_scan_val{0:.1}d_lanes == 0 else -i{0}",
                args=(f,),
                output_like=f,
            )
            four = torch.stack((value, value, value, value))
            entire = hl.associative_scan(torch.mul, four, 0, reverse=True)
            hl.store(aligned, [row, hl.arange(4)], entire)
            values = torch.stack((value, value, value))
            product = hl.associative_scan(torch.mul, values, 0, reverse=True)
            result = hl.triton_kernel(
                "def interpreted\uff3fbf16_mul(value):\n"
                "    return mul_0_bf16_scan__valid_lanes(value)\n"
                "def mul_0_bf16_scan__valid_lanes(value, n=len(interpreted\uff3fbf16_mul.arg_names)):\n"
                "    return value if n == 1 else -value\n"
                "LABEL = f'{(interpreted_bf16_array := 2)}'",
                args=(product,),
                output_like=product,
            )
            hl.store(output, [row, hl.arange(4)], result)
        return output, aligned

    words = torch.tensor(
        [1, -32767, 16256, -16512, -32768, 32640, -128, 32705, 0x3F89],
        dtype=torch.int16,
    )
    x = words.view(torch.bfloat16)
    expected = torch.tensor(
        [
            [0, 0, 1],
            [-32768, 0, -32767],
            [16256, 16256, 16256],
            [-16512, 16256, -16512],
            [-32768, 0, -32768],
            [32640, 32640, 32640],
            [-128, 32640, -128],
            [32704, 32704, 32705],
            [0x3F9D, 0x3F93, 0x3F89],
        ],
        dtype=torch.int16,
    )
    output = torch.full((len(words), 4), -79, dtype=x.dtype)
    args = (x, output)
    with cpu_render_target():
        bound = cpu_bind(interpreted_bf16_mul, args)
        code = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    actual = interpret_triton_selection(
        code, args, tmp_path / "product.py", monkeypatch
    )
    assert isinstance(actual, torch.Tensor)
    torch.testing.assert_close(actual[:, :3].view(torch.int16), expected)
    inline_args = (x, torch.full_like(output, -83))
    with cpu_render_target():
        inline_bound = cpu_bind(_helion_interpreted_bf16_mul__, inline_args)
        inline_code = inline_bound.to_code(
            inline_bound.config_spec.default_config(), output_origin_lines=False
        )
    inline_result = interpret_triton_selection(
        inline_code, inline_args, tmp_path / "inline_names.py", monkeypatch
    )
    assert isinstance(inline_result, torch.Tensor)
    torch.testing.assert_close(inline_result[:, :3].view(torch.int16), expected)

    later_args = (x, torch.full_like(output, -89), torch.full_like(output, -91))
    with cpu_render_target():
        later_bound = cpu_bind(later_inline_entry, later_args)
        later_code = later_bound.to_code(
            later_bound.config_spec.default_config(), output_origin_lines=False
        )
    (array_helper,) = (
        node.name
        for node in ast.parse(later_code).body
        if isinstance(node, ast.FunctionDef)
        and [arg.arg for arg in node.args.args]
        == ["output", "left", "right", "multiply"]
    )
    assert array_helper != "interpreted_bf16_array"
    later_result = interpret_triton_selection(
        later_code, later_args, tmp_path / "later.py", monkeypatch
    )
    assert isinstance(later_result, tuple)
    torch.testing.assert_close(later_result[0][:, :3].view(torch.int16), expected)
    torch.testing.assert_close(later_result[1][:, 1:].view(torch.int16), expected)

    # Invoke the emitted operator on an actual two-by-four broadcast, with
    # the helper name chosen in the presence of both host and local shadows.
    word_op = next(
        node.name
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef)
        and [arg.arg for arg in node.args.args] == ["left", "right"]
        and any(
            isinstance(op, ast.BinOp) and isinstance(op.op, ast.Mult)
            for op in ast.walk(node)
        )
    )
    vector_code = (
        code
        + f"""
@triton.jit
def _word_broadcast(left, right, out):
    rows = tl.arange(0, 2)
    cols = tl.arange(0, 4)
    a = tl.load(left + rows)[:, None]
    b = tl.load(right + cols)[None, :]
    tl.store(out + rows[:, None] * 6 + cols[None, :], {word_op}(a, b))
def run_broadcast(left, right, out, *, _launcher=None):
    _launcher(_word_broadcast, (1,), left, right, out, num_warps=4, num_stages=1)
    return out
"""
    )
    left = torch.tensor([1, 0x3F89], dtype=torch.int16).view(torch.bfloat16)
    right = torch.tensor([1, 0x3F80, 0x3F89, -32768], dtype=torch.int16).view(
        torch.bfloat16
    )
    backing = torch.full((2, 6), -79, dtype=torch.int16)
    interpret_triton_selection(
        vector_code,
        (left, right, backing[:, 1:5].view(torch.bfloat16)),
        tmp_path / "vector.py",
        monkeypatch,
    )
    torch.testing.assert_close(
        backing,
        torch.tensor(
            [[-79, 0, 1, 1, -32768, -79], [-79, 1, 0x3F89, 0x3F93, -32768, -79]],
            dtype=torch.int16,
        ),
    )
    mixed_args = (
        x,
        torch.full((len(words), 4), -79, dtype=x.dtype),
        torch.full((len(words), 4), -83, dtype=torch.int32),
    )
    with cpu_render_target():
        bound = cpu_bind(mixed_suffix, mixed_args)
        code = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    mixed = interpret_triton_selection(
        code, mixed_args, tmp_path / "tuple.py", monkeypatch
    )
    assert isinstance(mixed, tuple)
    torch.testing.assert_close(mixed[0][:, :3].view(torch.int16), expected)
    torch.testing.assert_close(
        mixed[1][:, :3],
        torch.tensor([3, 2, 1], dtype=torch.int32).expand(len(words), 3),
    )


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("executes generated raw Triton statements")
def test_raw_local_keeps_its_value_beside_a_forward_scan(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def forward(x, output, totals):
        for row in hl.grid(x.numel()):
            value = x[row]
            local = hl.inline_triton(
                "mul_0 = 0\n{0} + mul_0", args=(value,), output_like=value
            )
            four = torch.stack((local, local, local, local))
            result = hl.associative_scan(torch.mul, four, 0)
            hl.store(output, [row, hl.arange(4)], result)
            totals[row] = hl.reduce(torch.mul, four, dim=0)
        return output, totals

    x = torch.tensor([-2, 0, 3], dtype=torch.int32)
    backing = torch.full((3, 6), -79, dtype=torch.int32)
    totals = torch.full((5,), -81, dtype=torch.int32)
    args = (x, backing[:, 1:-1], totals[1:-1])
    with cpu_render_target():
        bound = cpu_bind(forward, args)
        code = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    interpret_triton_selection(code, args, tmp_path / "forward.py", monkeypatch)
    expected = torch.full_like(backing, -79)
    expected[:, 1:-1] = torch.stack((x, x * x, x * x * x, x * x * x * x), 1)
    torch.testing.assert_close(backing, expected)
    torch.testing.assert_close(
        totals, torch.tensor([-81, 16, 0, 81, -81], dtype=x.dtype)
    )


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("executes the generated inline and scan functions")
def test_normalized_scan_callback_leaves_an_inline_secondary_unchanged(
    tmp_path, monkeypatch
):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def normalized(x, output):
        for row in hl.grid(x.numel()):
            v = x[row]
            observed = hl.triton_kernel(
                "def entry(value):\n    return caf__0(value)\n"
                "def caf__0(value):\n    return value + 1",
                args=(v,),
                output_like=v,
            )
            four = torch.stack((v, v, v, v))
            values = hl.associative_scan(café, four, 0)
            hl.store(output, [row, hl.arange(4)], values)
            output[row, 4] = observed
        return output

    x = torch.tensor([-2, 0, 3], dtype=torch.int32)
    backing = torch.full((3, 7), -79, dtype=torch.int32)
    args = (x, backing[:, 1:6])
    with cpu_render_target():
        bound = cpu_bind(normalized, args)
        code = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    interpret_triton_selection(code, args, tmp_path / "normalized.py", monkeypatch)
    expected = torch.full_like(backing, -79)
    expected[:, 1:6] = torch.stack((x, x * x, x * x * x, x * x * x * x, x + 1), 1)
    torch.testing.assert_close(backing, expected)


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets the Triton mask literal")
def test_bfloat16_mask_literal_preserves_signed_zero_and_subnormals(
    tmp_path, monkeypatch
) -> None:
    # This integer sits one above an fp32 midpoint that itself rounds onto
    # a bf16 midpoint. Converting the Python integer to fp64 loses that one.
    midpoint = 2**60 + 2**52 + 2**36 + 1
    values = (
        -(2.0**-140),
        2.0**-127 + 2.0**-155,
        -0.0,
        0.999,
        midpoint,
        -midpoint,
        -float("inf"),
        -float("nan"),
    )
    writes = "\n".join(
        f"    tl.store(out + {i}, tl.cast({_typed_mask_literal(value, torch.bfloat16)}, tl.uint16, bitcast=True))"
        for i, value in enumerate(values)
    )
    code = f"""
import triton
import triton.language as tl
@triton.jit
def kernel(out):
{writes}
def wrapper(out, *, _launcher):
    _launcher(kernel, (1,), out)
    return out
"""
    out = torch.empty(len(values), dtype=torch.uint16)
    result = interpret_triton_selection(code, (out,), tmp_path / "bits.py", monkeypatch)
    assert isinstance(result, torch.Tensor)
    assert result.tolist() == [
        0x8000,
        0x0040,
        0x8000,
        0x3F80,
        0x5D81,
        0xDD81,
        0xFF80,
        0x7FC0,
    ]


@helion.kernel(static_shapes=True, autotune_effort="none", fast_math=False)
def _bfloat16_range_extrema(
    x, y, lo, hi, low_fill: hl.constexpr, high_fill: hl.constexpr
):
    for row in hl.grid(x.size(0)):
        cols = hl.arange(x.size(1))
        lo[row] = hl.reduce(
            torch.minimum, hl.load(x, [row, cols]), dim=0, other=low_fill
        )
        hi[row] = hl.reduce(
            torch.maximum, hl.load(y, [row, cols]), dim=0, other=high_fill
        )
    return lo, hi


@helion.kernel(static_shapes=True, autotune_effort="none", fast_math=False)
def _pairwise_extrema_reference(x, lo, hi):
    for row in hl.tile(x.size(0), block_size=8):
        left = x[row, 0]
        right = x[row, 1]
        lo[row] = torch.minimum(left, right)
        hi[row] = torch.maximum(left, right)
    return lo, hi


def _bfloat16_range_extrema_cases(device: torch.device | str):
    # Equal zeros choose the second operand. A NaN on the left wins; a NaN
    # on the right is selected when the left is a number.
    pairs = torch.tensor(
        [
            [0xBF80, 0x3F80],
            [0, 0x8000],
            [0x8000, 0],
            [0x7FC1, 0x3F80],
            [0x3F80, 0xFFC2],
            [0x7FC1, 0xFFC2],
            [0xFFC2, 0x7FC1],
            [0x0040, 0x8040],
        ],
        dtype=torch.uint16,
        device=device,
    ).view(torch.bfloat16)
    pair_out = torch.empty(pairs.size(0), dtype=pairs.dtype, device=device)
    yield (
        (pairs, pairs, pair_out, torch.empty_like(pair_out), 0.0, 0.0),
        [0xBF80, 0x8000, 0, 0x7FC1, 0xFFC2, 0x7FC1, 0xFFC2, 0x8040],
        [0x3F80, 0x8000, 0, 0x7FC1, 0xFFC2, 0x7FC1, 0xFFC2, 0x0040],
    )
    x = torch.ones((2, 200), dtype=pairs.dtype, device=device)
    x[1, 0] = -2.0
    row_out = torch.empty(2, dtype=x.dtype, device=device)
    yield (
        (x, -x, row_out, torch.empty_like(row_out), -(2.0**-140), 2.0**-127),
        [0x8000, 0xC000],
        [0x0040, 0x4000],
    )


@onlyBackends(["triton"])
@helion._testing.skipIfTileIR("exercises the Triton bf16 comparison helper")
@helion._testing.skipIfRefEager("interprets the compiled Triton reduction helper")
def test_bfloat16_range_extrema_compare_values_and_select_the_original_words(
    tmp_path, monkeypatch
) -> None:
    for i, (args, low, high) in enumerate(_bfloat16_range_extrema_cases("cpu")):
        with cpu_render_target():
            bound = cpu_bind(_bfloat16_range_extrema, args)
            code = bound.to_code(
                bound.config_spec.default_config(), output_origin_lines=False
            )
        actual = interpret_triton_selection(
            code, args, tmp_path / f"extrema_{i}.py", monkeypatch
        )
        assert isinstance(actual, tuple)
        if args[0].size(1) == 2:
            # The installed comparison helper decides the sign on an equal
            # pair: older releases select the right word; newer min/max
            # intrinsics prefer negative/positive zero respectively.
            zeros = args[0][1:3].float()
            reference_args = (zeros, torch.empty(2), torch.empty(2))
            with cpu_render_target():
                reference = cpu_bind(_pairwise_extrema_reference, reference_args)
                source = reference.to_code(
                    reference.config_spec.default_config(), output_origin_lines=False
                )
            zero_lo, zero_hi = interpret_triton_selection(
                source, reference_args, tmp_path / "fp32_zero_order.py", monkeypatch
            )
            assert torch.all(zero_lo == 0) and torch.all(zero_hi == 0)
            low[1:3] = zero_lo.to(torch.bfloat16).view(torch.uint16).tolist()
            high[1:3] = zero_hi.to(torch.bfloat16).view(torch.uint16).tolist()
        assert actual[0].view(torch.uint16).tolist() == low
        assert actual[1].view(torch.uint16).tolist() == high


def _capped_bfloat16_minimum(left, right):
    cap = torch.minimum(left[1], right[1])
    return torch.minimum(torch.minimum(left[0], right[0]), cap), cap


# Keep the reduction's fp32 slot. Dtype asserts would insert a cast to
# its eager bf16 dtype before the store.
@helion.kernel(
    static_shapes=True,
    autotune_effort="none",
    fast_math=False,
    debug_dtype_asserts=False,
)
def _bfloat16_mixed_minimum(x, y, threshold, out, cap_out):
    for row in hl.grid(x.size(0)):
        cols = hl.arange(2)
        quotient = hl.load(x, [row, cols]) / hl.load(y, [row, cols])
        cap = hl.load(threshold, [row, cols])
        low, selected_cap = hl.reduce(
            _capped_bfloat16_minimum, (quotient, cap), dim=0, other=(1.0, 1.0)
        )
        out[row] = low
        cap_out[row] = selected_cap
    return out, cap_out


@onlyBackends(["triton"])
@helion._testing.skipIfTileIR("exercises the Triton bf16 comparison helper")
@helion._testing.skipIfRefEager("interprets the compiled Triton reduction helper")
def test_bfloat16_extrema_order_subnormals_in_both_denormal_modes(tmp_path) -> None:
    bits = [
        [0x40, 0],
        [0, 0x40],
        [0x8040, 0x8000],
        [0x8000, 0x8040],
        [0x41, 0x40],
        [0x40, 0x3F80],
        [0xBF80, 0x8040],
    ]
    x = torch.tensor(bits, dtype=torch.uint16).view(torch.bfloat16)
    out = torch.empty(len(bits), dtype=x.dtype)
    args = (x, x, out, torch.empty_like(out), 0.0, 0.0)
    with cpu_render_target():
        bound = cpu_bind(_bfloat16_range_extrema, args)
        source = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )

    def check(flush: bool) -> None:
        if not torch.set_flush_denormal(flush) and flush:
            pytest.skip("the host does not support changing its denormal mode")
        with pytest.MonkeyPatch.context() as local:
            values = interpret_triton_selection(
                source, args, tmp_path / f"order_{flush}.py", local
            )
        assert isinstance(values, tuple)
        assert values[0].view(torch.uint16).tolist() == [
            0,
            0,
            0x8040,
            0x8040,
            0x40,
            0x40,
            0xBF80,
        ]
        assert values[1].view(torch.uint16).tolist() == [
            0x40,
            0x40,
            0x8000,
            0x8000,
            0x41,
            0x3F80,
            0x8040,
        ]

    with ThreadPoolExecutor(max_workers=1) as worker:
        for flush in (False, True):
            worker.submit(check, flush).result()


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets the compiled Triton reduction helper")
def test_bfloat16_extrema_keep_a_subnormal_in_an_fp32_tuple_slot(tmp_path) -> None:
    cap = torch.full((2, 2), 0x8040, dtype=torch.uint16).view(torch.bfloat16)
    args = (
        torch.zeros_like(cap),
        torch.ones_like(cap),
        cap,
        torch.empty(2, dtype=torch.float32),
        torch.empty(2, dtype=torch.bfloat16),
    )
    with cpu_render_target():
        bound = cpu_bind(_bfloat16_mixed_minimum, args)
        source = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )

    def check() -> None:
        # Triton's generic FP32 reducer serializes each scalar through
        # Python. Exercise its supported non-flushing FP32 arithmetic.
        torch.set_flush_denormal(False)
        with pytest.MonkeyPatch.context() as local:
            values = interpret_triton_selection(
                source, args, tmp_path / "mixed.py", local
            )
        assert isinstance(values, tuple)
        assert values[0].view(torch.uint32).tolist() == [0x80400000, 0x80400000]
        assert values[1].view(torch.uint16).tolist() == [0x8040, 0x8040]

    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(check).result()


def _or_bf16_words(a, b):
    return (a.view(torch.int16) | b.view(torch.int16)).view(torch.bfloat16)


@onlyBackends(["triton"])
@helion._testing.skipIfTileIR("exercises Triton's bf16 interpreter")
@helion._testing.skipIfRefEager("interprets a Triton binary-add scan")
def test_interpreted_bfloat16_suffix_adds_values_instead_of_word_encodings(
    tmp_path,
) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none", fast_math=False)
    def divmod(x, suffix, prefix):  # noqa: A001 - exercise the generated host name
        for tile in hl.tile(x.numel(), block_size=8):
            values = x[tile]
            suffix[tile] = hl.associative_scan(torch.add, values, 0, reverse=True)
            prefix[tile] = hl.associative_scan(torch.add, values, 0)
        return suffix, prefix

    x = torch.empty(7, dtype=torch.bfloat16)
    args = (x, torch.empty_like(x), torch.empty_like(x))
    with cpu_render_target():
        bound = cpu_bind(divmod, args)
        source = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    # Forward and reverse scans share the same scalar-word rounder. Other
    # constexpr helpers may construct vector results or resolve a builtin.
    rounders = [
        fn.name
        for fn in ast.walk(ast.parse(source))
        if isinstance(fn, ast.FunctionDef)
        and [arg.arg for arg in fn.args.args] == ["left", "right", "multiply"]
        and any(
            isinstance(dec, ast.Attribute) and dec.attr == "constexpr_function"
            for dec in fn.decorator_list
        )
    ]
    assert len(rounders) == 1
    negative_sums = [0xBFC0, 0xC040, 0xC090, 0xC0C0, 0xC0F0, 0xC110, 0xC128]
    cases = (
        ([0x8000] * 7, [0x8000] * 7, [0x8000] * 7),
        ([0xBFC0] * 7, negative_sums[::-1], negative_sums),
        (
            [0x3F80, 0x3B80, 0x3B80, 0, 0, 0, 0],
            [0x3F81, 0x3C00, 0x3B80, 0, 0, 0, 0],
            [0x3F80] * 7,
        ),
        ([1] * 7, list(range(7, 0, -1)), list(range(1, 8))),
        (
            [0x7F7F, 0x7F7F, 0, 0, 0, 0, 0],
            [0x7F80, 0x7F7F, 0, 0, 0, 0, 0],
            [0x7F7F] + [0x7F80] * 6,
        ),
        (
            [0x7F80, 0xFF80, 0, 0, 0, 0, 0],
            [0x7FC0, 0xFF80, 0, 0, 0, 0, 0],
            [0x7F80] + [0x7FC0] * 6,
        ),
    )

    def check(flush: bool) -> None:
        if not torch.set_flush_denormal(flush) and flush:
            return
        with pytest.MonkeyPatch.context() as patch:
            for words, suffix, prefix in cases:
                x.view(torch.uint16).copy_(torch.tensor(words, dtype=torch.uint16))
                result = interpret_triton_selection(
                    source, args, tmp_path / "add.py", patch
                )
                assert isinstance(result, tuple)
                assert result[0].view(torch.uint16).tolist() == suffix
                assert result[1].view(torch.uint16).tolist() == prefix

    with ThreadPoolExecutor(max_workers=1) as worker:
        for flush in (False, True):
            worker.submit(check, flush).result()


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("inspects generated Triton code")
def test_xpu_transports_a_rounded_negative_zero_as_an_integer(monkeypatch) -> None:
    args, _, _ = next(
        case
        for case in _bfloat16_range_extrema_cases("cpu")
        if case[0][0].size(1) == 200
    )
    with cpu_render_target():
        bound = cpu_bind(_bfloat16_range_extrema, args)
        monkeypatch.setattr(bound.env, "device", torch.device("xpu"))
        source = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    low, high = [line for line in source.splitlines() if " = tl.reduce(" in line]
    # The chosen word has the actual register's width, including a wider
    # physical fp32 slot. The positive subnormal keeps the normal bf16 path.
    assert ".dtype.primitive_bitwidth" in low and "bitcast=True" in low
    assert (
        "tl.full([], 64, tl.uint16)" in high and ".dtype.primitive_bitwidth" not in high
    )


def _multiply_through_singletons(a, b):
    return (a.unsqueeze(0)[:] * b).squeeze(0)


def _negative_product_through_singletons(a, b):
    return -(a.unsqueeze(0) * b).squeeze(0)


def _scalar_left_product(a, b):
    return (a.squeeze(0).float() * b.unsqueeze(0)).squeeze(0)


def _scalar_right_product(a, b):
    return (a.unsqueeze(0) * b.float().squeeze()).squeeze(0)


def _sum_and_cast_to_bfloat16(a0, a1, b0, b1):
    return a0 + b0, b0.to(torch.bfloat16) + a1


@onlyBackends(["triton"])
@helion._testing.skipIfTileIR("exercises Triton's bf16 interpreter")
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_integer_scan_rounds_through_fp32_to_bfloat16(tmp_path, monkeypatch) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scan(x, y, sums, converted):
        for t in hl.tile(2, block_size=2):
            a, b = hl.associative_scan(_sum_and_cast_to_bfloat16, (x[t], y[t]), 0)
            sums[t] = a
            converted[t] = b
        return sums, converted

    # One above a bf16 midpoint. Eager first rounds to the midpoint in
    # fp32 and then resolves the tie to even. A direct cast gives 33816576.
    x = torch.tensor([0, 33685505], dtype=torch.int32)
    y = torch.zeros(2, dtype=torch.bfloat16)
    args = (x, y, torch.empty_like(x), torch.empty_like(y))
    with cpu_render_target():
        bound = cpu_bind(scan, args)
        source = bound.to_code(bound.config_spec.default_config())
    interpret_triton_selection(source, args, tmp_path / "integer_scan.py", monkeypatch)
    torch.testing.assert_close(args[-1], x.float().bfloat16(), atol=0, rtol=0)


def _subtract_negative(a, b):
    return a - (-b)


def _select_singleton(a, b):
    return (a.unsqueeze(0) * b)[0]


def _maximum_through_singletons(a, b):
    return torch.where(a.unsqueeze(0) > b, a, b).squeeze(0)


def _where_greater(a, b):
    return torch.where(a > b, a, b)


def _add_and_increment(a, b):
    return a + b + 1.0


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets the generated combines")
def test_interpreted_bfloat16_custom_comparison_and_constant(tmp_path, monkeypatch):
    from triton.runtime.interpreter import InterpreterBuilder
    from triton.runtime.interpreter import interpreter_builder

    @helion.kernel(static_shapes=True, autotune_effort="none", fast_math=False)
    def combines(x, high, sums, maximum):
        for tile in hl.tile(3, block_size=4):
            high[tile] = hl.associative_scan(_where_greater, x[tile], 0, reverse=True)
            sums[tile] = hl.associative_scan(
                _add_and_increment, x[tile], 0, reverse=True
            )
        for tile in hl.tile(4, block_size=4):
            maximum[tile] = hl.reduce(
                _maximum_through_singletons, x[tile], dim=0, other=-float("inf")
            )
        return high, sums, maximum

    x = torch.tensor([-1, -2, -3, -4], dtype=torch.bfloat16)
    args = (x, torch.empty_like(x[:3]), torch.empty_like(x[:3]), torch.empty_like(x))
    with cpu_render_target():
        bound = cpu_bind(combines, args)
        source = bound.to_code(bound.config_spec.default_config())
    monkeypatch.delattr(InterpreterBuilder, "get_bf16", raising=False)
    high, sums, maximum = interpret_triton_selection(
        source, args, tmp_path / "combines.py", monkeypatch
    )
    assert not hasattr(interpreter_builder, "get_bf16")
    assert high.tolist() == [-1, -2, -3]
    assert sums.tolist() == [-4, -4, -3]
    assert maximum.tolist() == [-1] * 4


def _mixed_product_through_singletons(a, b):
    return (a.unsqueeze(0) * b.float()).squeeze(0).to(torch.bfloat16)


def _add_through_singletons(a, b):
    return (a.view(1, 1).permute(1, 0) + b).view(())


def _multiply_cast_through_singletons(a, b):
    return (a.float().unsqueeze(0) * b.float()).squeeze(0).to(torch.bfloat16)


@onlyBackends(["triton"])
@helion._testing.skipIfTileIR("exercises Triton's bf16 interpreter")
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_singleton_views_in_scan_callback(tmp_path, monkeypatch) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none", fast_math=False)
    def scans(
        x, y, products, sums, cast_products, negated, totals, high, mixed, left, right
    ):
        for t in hl.tile(x.size(0), block_size=4):
            products[t] = hl.associative_scan(
                _multiply_through_singletons, x[t], 0, reverse=True
            )
            sums[t] = hl.associative_scan(
                _add_through_singletons, x[t], 0, reverse=True
            )
            cast_products[t] = hl.associative_scan(
                _multiply_cast_through_singletons, y[t], 0, reverse=True
            )
            negated[t] = hl.associative_scan(
                _negative_product_through_singletons, x[t], 0, reverse=True
            )
            totals[t] = hl.reduce(_multiply_through_singletons, x[t], dim=0, other=1.0)
            high[t] = hl.associative_scan(
                _maximum_through_singletons, x[t], 0, reverse=True
            )
            mixed[t] = hl.associative_scan(
                _mixed_product_through_singletons, y[t], 0, reverse=True
            )
            left[t] = hl.associative_scan(_scalar_left_product, y[t], 0, reverse=True)
            right[t] = hl.associative_scan(_scalar_right_product, y[t], 0, reverse=True)
        return products, sums, cast_products, negated, totals, high, mixed, left, right

    x = torch.tensor([2.0, 3.0, 4.0], dtype=torch.bfloat16)
    # 1.09375 * 1.0625 must round up, not truncate to 1.15625.
    y = torch.tensor([1.0, 1.09375, 1.0625], dtype=torch.bfloat16)
    args = (x, y, *(torch.empty_like(x) for _ in range(9)))
    with cpu_render_target():
        bound = cpu_bind(scans, args)
        source = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    if compiles_for_nvidia():
        # The interpreter accepts one-element blocks for some scalar slots
        # that the native verifier rejects.
        compile_ttgir(source, args, tmp_path / "native_scan_views.py")
    result = interpret_triton_selection(
        source, args, tmp_path / "scan_views.py", monkeypatch
    )
    assert isinstance(result, tuple)
    assert result[0].tolist() == [24.0, 12.0, 4.0]
    assert result[1].tolist() == [9.0, 7.0, 4.0]
    assert result[2].tolist() == [1.1640625, 1.1640625, 1.0625]
    assert result[3].tolist() == [24.0, -12.0, 4.0]
    assert result[4].tolist() == [24.0, 24.0, 24.0]
    assert result[5].tolist() == [4.0, 4.0, 4.0]
    for value in result[6:]:
        torch.testing.assert_close(value, result[2], rtol=0, atol=0)


def _uniform_product(a, b):
    expanded = a.unsqueeze(0).expand(2, 1)
    return (expanded * b + torch.zeros_like(b))[1, 0]


def _weighted_product(a, b):
    weights = torch.arange(1, 3, device=b.device).view(2, 1)
    return (a.unsqueeze(0) * b * weights)[0, 0]


def _difference_of_weights(a, b):
    weights = torch.arange(1, 9, 2, device=b.device).view(2, 2)
    scaled = a * b * weights.t()
    return scaled[0, -1] - scaled[1, 0]


def _slice_product(a, b):
    return (a.unsqueeze(0) * b).squeeze(0)


@onlyBackends(["triton"])
@helion._testing.skipIfTileIR("exercises Triton's interpreter")
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_scan_combine_varying_views(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scan(x, y, products, totals, selected, rows):
        for t in hl.tile(x.numel(), block_size=4):
            products[t] = hl.associative_scan(_weighted_product, x[t], 0, reverse=True)
            totals[t] = hl.reduce(_weighted_product, x[t], dim=0, other=1)
            selected[t] = hl.associative_scan(_difference_of_weights, x[t], 0)
        for i, j in hl.tile(y.size(), block_size=[2, 2]):
            rows[i, j] = hl.associative_scan(_slice_product, y[i, j], 1)
        return products, totals, selected, rows

    x = torch.tensor([2.0, 3.0, 4.0])
    y = torch.tensor([[2, 3], [4, 5]], dtype=torch.int32)
    args = (x, y, *(torch.empty_like(x) for _ in range(3)), torch.empty_like(y))
    with cpu_render_target():
        bound = cpu_bind(scan, args)
        source = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    if compiles_for_nvidia():
        compile_ttgir(source, args, tmp_path / "native_varying.py")
    result = interpret_triton_selection(
        source, args, tmp_path / "varying.py", monkeypatch
    )
    assert isinstance(result, tuple)
    assert result[0].tolist() == [24.0, 12.0, 4.0]
    assert result[1].tolist() == [24.0] * 3
    # The selected weights are 5 and 3, so the combine is 2 * a * b.
    assert result[2].tolist() == [2.0, 12.0, 96.0]
    assert result[3].tolist() == [[2, 6], [4, 20]]


def _signed_or(a, b):
    v = a.to(torch.int8).unsqueeze(0) | b.to(torch.int8)
    return torch.where(v < 0, v, v.squeeze().byte()).squeeze(0).int()


def _or_through_bfloat16(a, b):
    m = a.squeeze().bool() | b.squeeze().bool()
    return torch.where(m, m.int(), a.squeeze().bfloat16()).float()


def _add_with_wrapped_start(a, b):
    c = torch.arange(-1, 0, dtype=torch.uint8, device=a.device)[0]
    return a + b + c


def _where_with_dimensioned_byte(a, b):
    v = a | b
    w = v.unsqueeze(0)
    return torch.where(w < 0, w.byte(), v).squeeze(0).int()


def _or_with_dimensioned_byte(a, b):
    v = a | b
    return (v.unsqueeze(0).byte() | v).squeeze(0).int()


def _legacy_vector_sum(a, b):
    (n,) = a.shape
    assert n == 1
    return a[:] + b[:]


def _vector_only_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.dim() != 1:
        raise ValueError("combine expects a vector")
    return _legacy_vector_sum(a, b)


def _sum_with_int64_scalar(a, b):
    return a + b + torch.ones((), dtype=torch.int64, device=a.device)


def _where_with_vector_int(a, b):
    v = a | b
    return torch.where(v == 0, v.byte(), v.squeeze(0)).int()


def _checked_scalar_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.ndim == 0:
        torch._assert_async(a >= 0)
    return a + b


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("traces a device combine")
def test_scalar_combine_refusal_does_not_retry_a_vector() -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def checked(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0), block_size=4):
            out[t] = hl.associative_scan(_checked_scalar_add, x[t], 0)
        return out

    with (
        cpu_render_target(),
        pytest.raises(exc.BackendUnsupported, match="device assertions"),
    ):
        cpu_bind(checked, (torch.ones(4),))


@onlyBackends(["triton"])
@helion._testing.skipIfTileIR("exercises Triton's interpreter")
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
@pytest.mark.parametrize("asserts", [False, True])
def test_scalar_combine_inputs_preserve_eager_promotion(
    tmp_path, monkeypatch, asserts: bool
) -> None:
    @helion.kernel(
        static_shapes=True, autotune_effort="none", debug_dtype_asserts=asserts
    )
    def combine(x, y, reduced, scanned, legacy, wide, rows):
        for t in hl.tile(x.size(0), block_size=2):
            reduced[t] = hl.reduce(_where_with_dimensioned_byte, x[t], dim=0, other=0)
            scanned[t] = hl.associative_scan(_or_with_dimensioned_byte, x[t], 0)
            legacy[t] = hl.associative_scan(_vector_only_add, x[t], 0)
            wide[t] = hl.reduce(_sum_with_int64_scalar, x[t], dim=0, other=0)
        for i, j in hl.tile(y.size(), block_size=[2, 2]):
            rows[i, j] = hl.associative_scan(_where_with_vector_int, y[i, j], 1)
        return reduced, scanned, legacy, wide, rows

    x = torch.tensor([256, 1], dtype=torch.int32)
    y = torch.stack((x, x))
    args = (x, y, *(torch.empty_like(x) for _ in range(4)), torch.empty_like(y))
    with cpu_render_target():
        bound = cpu_bind(combine, args)
        source = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    if compiles_for_nvidia():
        compile_ttgir(source, args, tmp_path / "native_scalar_inputs.py")
    result = interpret_triton_selection(
        source, args, tmp_path / "scalar_inputs.py", monkeypatch
    )
    assert isinstance(result, tuple)
    # Eager gives the dimensioned uint8 operand precedence over the
    # scalar int32 operand. Tracing both as vectors would keep 257.
    assert result[0].tolist() == [1, 1]
    assert result[1].tolist() == [256, 1]
    assert result[2].tolist() == [256, 257]
    assert result[3].tolist() == [258, 258]
    # A two-row scan passes vectors. The int32 arm stays dimensioned.
    assert result[4].tolist() == [[256, 257], [256, 257]]


@onlyBackends(["triton"])
@helion._testing.skipIfTileIR("exercises Triton's interpreter")
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_uniform_views_preserve_scalar_promotion(tmp_path, monkeypatch) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scans(x, y, products, bits, logical, sums):
        for t in hl.tile(x.size(0), block_size=4):
            products[t] = hl.associative_scan(_uniform_product, x[t], 0, reverse=True)
            bits[t] = hl.associative_scan(_signed_or, x[t], 0, reverse=True)
            logical[t] = hl.associative_scan(
                _or_through_bfloat16, y[t], 0, reverse=True
            )
            sums[t] = hl.associative_scan(
                _add_with_wrapped_start, y[t], 0, reverse=True
            )
        return products, bits, logical, sums

    x = torch.tensor([-3, 2, 4], dtype=torch.int32)
    y = torch.tensor([1.0, 0.0, 0.0])
    args = (x, y, *(torch.empty_like(v) for v in (x, x, y, y)))
    with cpu_render_target():
        bound = cpu_bind(scans, args)
        source = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    # Some interpreter versions also accept a negative start for uint8.
    assert "([], 255, tl.uint8)" in source
    result = interpret_triton_selection(
        source, args, tmp_path / "scan_promotion.py", monkeypatch
    )
    assert isinstance(result, tuple)
    assert result[0].tolist() == [-24, 8, 4]
    # A scalar uint8 arm must not turn the negative int8 result into 255.
    assert result[1].tolist() == [-1, 6, 4]
    # Converting integer 1 to bf16 must produce 1.0, not storage word 1.
    assert result[2].tolist() == [1.0, 0.0, 0.0]
    assert result[3].tolist() == [511.0, 255.0, 0.0]


@onlyBackends(["triton"])
@helion._testing.skipIfTileIR("exercises Triton's bf16 interpreter")
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_scan_subtraction_and_subnormal_cast(tmp_path) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none", fast_math=False)
    def scan(x, y, sums, products, selected):
        for t in hl.tile(x.size(0), block_size=4):
            value = hl.inline_triton(
                "interpreted_bf16_neg = {0}\n"
                "interpreted_bf16_round = interpreted_bf16_neg\n"
                "interpreted_bf16_widen = interpreted_bf16_round\n"
                "interpreted_bf16_widen",
                args=(x[t],),
                output_like=x[t],
            )
            sums[t] = hl.associative_scan(_subtract_negative, value, 0, reverse=True)
            products[t] = hl.associative_scan(
                _multiply_cast_through_singletons, y[t], 0, reverse=True
            )
            selected[t] = hl.associative_scan(_select_singleton, x[t], 0, reverse=True)
        return sums, products, selected

    x = torch.tensor([2.0, 1.0, 0.0], dtype=torch.bfloat16)
    # Widening the middle operand must preserve the subnormal: its
    # product with two is the smallest normal bf16 (0x0080).
    y = torch.tensor([0x3F80, 0x0040, 0x4000], dtype=torch.uint16).view(torch.bfloat16)
    args = (x, y, *(torch.empty_like(x) for _ in range(3)))
    with cpu_render_target():
        bound = cpu_bind(scan, args)
        source = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )

    def interpret():
        torch.set_flush_denormal(False)
        with pytest.MonkeyPatch.context() as patch:
            return interpret_triton_selection(
                source, args, tmp_path / "rounded_scan.py", patch
            )

    with ThreadPoolExecutor(max_workers=1) as worker:
        result = worker.submit(interpret).result()
    assert isinstance(result, tuple)
    assert result[0].tolist() == [3.0, 1.0, 0.0]
    assert result[1].view(torch.uint16).tolist() == [0x0080, 0x0080, 0x4000]
    assert result[2].tolist() == [0.0, 0.0, 0.0]


def _reduce_inside_scan(a, b):
    return ((a.unsqueeze(0).expand(2, 1) * b).sum(0) * 0.5).squeeze(0)


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("checks compiled helper restrictions")
def test_scan_with_a_reduction_in_the_helper_is_refused():
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scan(x):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0), block_size=4):
            out[t] = hl.associative_scan(_reduce_inside_scan, x[t], 0, reverse=True)
        return out

    with cpu_render_target(), pytest.raises(exc.NotAllowedInHelperFunction):
        bound = cpu_bind(scan, (torch.ones(3),))
        bound.to_code(bound.config_spec.default_config())


@onlyBackends(["triton"])
@helion._testing.skipIfTileIR("exercises Triton's bf16 interpreter")
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_kernel_named_hasattr_keeps_the_scan_and_extremum_handle_checks(
    tmp_path, monkeypatch
) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none", fast_math=False)
    def hasattr(x, suffix, lowest, do_scan: hl.constexpr):  # noqa: A001 - exercise the generated host name
        for tile in hl.tile(x.numel(), block_size=8):
            value = x[tile]
            value = hl.triton_kernel(
                "def _helion_hasattr_(value):\n    return value",
                args=(value,),
                output_like=value,
            )
            if do_scan:
                suffix[tile] = hl.associative_scan(torch.add, value, 0, reverse=True)
            lowest[0] = hl.reduce(torch.minimum, value, dim=0, other=1.0)
        return suffix, lowest

    x = torch.full((7,), -1.5, dtype=torch.bfloat16)
    for do_scan in (False, True):
        args = (x, torch.full_like(x, -71.0), torch.empty(1, dtype=x.dtype), do_scan)
        with cpu_render_target():
            bound = cpu_bind(hasattr, args)
            source = bound.to_code(
                bound.config_spec.default_config(), output_origin_lines=False
            )
        result = interpret_triton_selection(
            source, args, tmp_path / f"named_{do_scan}.py", monkeypatch
        )
        assert isinstance(result, tuple)
        expected = [-10.5, -9, -7.5, -6, -4.5, -3, -1.5] if do_scan else [-71.0] * 7
        assert result[0].tolist() == expected
        assert result[1].tolist() == [-1.5]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("inspects generated Triton code")
def test_xpu_bfloat16_product_masks_each_padded_axis_once(monkeypatch) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none", fast_math=False)
    def product(x, out):
        for i in hl.grid(x.numel()):
            v = x[i]
            row = torch.stack((v, v, v))
            plane = torch.stack((row, row, row))
            cube = torch.stack((plane, plane, plane))
            out[i] = hl.reduce(torch.mul, cube, dim=None, other=-0.0)

    x = torch.ones(2, dtype=torch.bfloat16)
    with cpu_render_target():
        bound = cpu_bind(product, (x, torch.empty_like(x)))
        monkeypatch.setattr(bound.env, "device", torch.device("xpu"))
        source = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    # Each three-element axis contributes its own guard, even though the
    # integer transport also needs the input's physical dtype.
    assert source.count("tl.arange(0, 4) < 3") == 3


@helion.kernel(static_shapes=True, autotune_effort="none", fast_math=False)
def _bfloat16_padded_words(x, lo, hi, low_fill: hl.constexpr, high_fill: hl.constexpr):
    for row in hl.grid(x.size(0)):
        values = hl.load(x, [row, hl.arange(x.size(1))])
        lo[row] = hl.reduce(_or_bf16_words, values, dim=0, other=low_fill).view(
            torch.int16
        )
        hi[row] = hl.reduce(_or_bf16_words, values, dim=0, other=high_fill).view(
            torch.int16
        )
    return lo, hi


@pytest.mark.cuda
@helion._testing.onlyOn(["cuda", "xpu"])
@onlyBackends(["triton"])
@helion._testing.skipIfTileIR("exercises the Triton bf16 comparison helper")
@helion._testing.skipIfRefEager("checks the compiled Triton reduction's selected words")
def test_native_bfloat16_range_extrema_preserve_nan_payloads_and_zero_signs() -> None:
    for args, low, high in _bfloat16_range_extrema_cases(helion._testing.DEVICE):
        actual = _bfloat16_range_extrema(*args)
        if args[0].size(1) == 2:
            # Compare bitwise to native pointwise min/max on the same ordered
            # inputs, including that backend's NaN canonicalization policy.
            pair_lo, pair_hi = _pairwise_extrema_reference(
                args[0], torch.empty_like(args[2]), torch.empty_like(args[3])
            )
            low = pair_lo.view(torch.uint16).tolist()
            high = pair_hi.view(torch.uint16).tolist()
        else:
            x, y, lo, hi, low_fill, high_fill = args
            # Observe the padding independently of floating min/max: every
            # live word is zero, so OR can return only the actual fill word.
            raw = torch.empty_like(lo, dtype=torch.int16)
            words = _bfloat16_padded_words(
                torch.zeros_like(x), raw, torch.empty_like(raw), low_fill, high_fill
            )
            assert words[0].view(torch.uint16).tolist() == [low[0]] * x.size(0)
            assert words[1].view(torch.uint16).tolist() == [high[0]] * x.size(0)
            # All live values in the first row are positive. The only
            # zero the minimum can select is the negative padding word,
            # regardless of the device's reduction order.
            width = 1 << (x.size(1) - 1).bit_length()
            tail = (x.size(0), width - x.size(1))
            low_tail = words[0].view(x.dtype)[:, None].expand(tail)
            high_tail = words[1].view(y.dtype)[:, None].expand(tail)
            materialized_lo, materialized_hi = _bfloat16_range_extrema(
                torch.cat((x, low_tail), dim=1),
                torch.cat((y, high_tail), dim=1),
                torch.empty_like(lo),
                torch.empty_like(hi),
                0.0,
                0.0,
            )
            assert materialized_lo.view(torch.uint16).tolist() == low
            assert materialized_hi.view(torch.uint16).tolist() == high
        assert actual[0].view(torch.uint16).tolist() == low
        assert actual[1].view(torch.uint16).tolist() == high


def _primitive_minimum(left, right):
    return torch.ops.prims.minimum.default(left, right)


def _primitive_maximum(left, right):
    return torch.ops.prims.maximum.default(left, right)


@pytest.mark.cuda
@helion._testing.onlyOn(["cuda", "xpu"])
@onlyBackends(["triton"])
@helion._testing.skipIfTileIR("checks the physical types of Triton combine slots")
def test_bfloat16_primitive_extrema_preserve_the_reduction_slot() -> None:
    @helion.kernel(autotune_effort="none", static_shapes=True, fast_math=False)
    def extrema(x, low, high):
        for row in hl.grid(x.size(0)):
            values = hl.load(x, [row, hl.arange(x.size(1))])
            low[row] = hl.reduce(_primitive_minimum, values, dim=0, other=0.0)
            high[row] = hl.reduce(_primitive_maximum, values, dim=0, other=0.0)

    x = torch.tensor(
        [[-3, 7], [4, -5]], device=helion._testing.DEVICE, dtype=torch.bfloat16
    )
    low = torch.empty_like(x[:, 0])
    high = torch.empty_like(low)
    extrema(x, low, high)
    torch.testing.assert_close(low, x.amin(1), atol=0, rtol=0)
    torch.testing.assert_close(high, x.amax(1), atol=0, rtol=0)


def _renarrowed_bfloat16_extrema(left, right):
    low = torch.minimum(left[0].half().bfloat16(), right[0].half().bfloat16())
    high = torch.maximum(left[1], right[1])
    return low, high


@pytest.mark.cuda
@helion._testing.onlyOn(["cuda", "xpu"])
@onlyBackends(["triton"])
@helion._testing.skipIfTileIR("checks the physical types of Triton combine slots")
def test_bfloat16_extremum_returns_the_type_of_each_reduction_slot() -> None:
    @helion.kernel(autotune_effort="none", static_shapes=True, fast_math=False)
    def extrema(x, y, cap, out, seen_cap):
        for row in hl.grid(x.size(0)):
            cols = hl.arange(2)
            quotient = hl.load(x, [row, cols]) / hl.load(y, [row, cols])
            bound = hl.load(cap, [row, cols])
            low, high = hl.reduce(
                _renarrowed_bfloat16_extrema, (quotient, bound), dim=0, other=(0.0, 0.0)
            )
            out[row] = low
            seen_cap[row] = high
        return out, seen_cap

    device = helion._testing.DEVICE
    x = torch.tensor([[2, 4], [-4, -2]], dtype=torch.bfloat16, device=device)
    y = torch.ones_like(x)
    cap = torch.tensor([[1, 3], [-1, -3]], dtype=x.dtype, device=device)
    out = torch.empty(2, dtype=torch.float32, device=device)
    seen_cap = torch.empty(2, dtype=x.dtype, device=device)
    actual, actual_cap = extrema(x, y, cap, out, seen_cap)
    torch.testing.assert_close(actual, x.amin(1).float(), atol=0, rtol=0)
    torch.testing.assert_close(actual_cap, cap.amax(1), atol=0, rtol=0)


@pytest.mark.cuda
@helion._testing.onlyOn(["cuda", "xpu"])
@onlyBackends(["triton", "cute"])
@helion._testing.skipIfRefEager(
    "ref mode's hl.arange has no padding lanes for other to fill"
)
def test_hl_reduce_of_the_range_matches_eager() -> None:
    # A negative row, whose padding's 0 would win the max.
    x = -torch.rand(16, 200, device=helion._testing.DEVICE) - 1.0
    _, (total, top, counted) = helion._testing.code_and_output(
        helion.kernel(_range_reduced_by_hl_reduce, static_shapes=True), (x,)
    )
    torch.testing.assert_close(total, (x + 1.0).sum(-1), rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(top, x.amax(-1))
    # Each of the 56 padding lanes counts its ``other``.
    torch.testing.assert_close(counted, x.sum(-1) + 56.0, rtol=1e-4, atol=1e-3)


def _tile_rows_reduced_by_hl_reduce(x: torch.Tensor) -> torch.Tensor:
    m, k, _ = x.shape
    out = torch.empty([m, k], dtype=x.dtype, device=x.device)
    for tile_m, tile_k in hl.tile([m, k]):
        row = hl.load(x, [tile_m, tile_k, hl.arange(5)])
        out[tile_m, tile_k] = hl.reduce(_sum_combine, row + 1.0, dim=2)
    return out


def _tile_range_reduced_by_hl_reduce(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = hl.reduce(
            _sum_combine, hl.load(x, [tile_m, hl.arange(200)]) + 1.0, dim=1
        )
    return out


_FLATTENED = helion.Config(block_sizes=[2, 2], flatten_loops=[True])


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("inspects generated code; ref mode has none")
def test_hl_reduce_masks_the_range_on_the_physical_dims() -> None:
    # A flattened tile keeps tile_m and tile_k in one dimension, so the mask
    # of the 3 lanes past the range spans the value's two physical dims, and
    # tl.reduce reduces the second; a three-dim mask broadcast the value.
    with cpu_render_target():
        bound = _bind(_tile_rows_reduced_by_hl_reduce, (4, 4, 8))
        code = bound.to_code(bound.config_spec.normalized_config(_FLATTENED))
    assert re.search(
        r"tl\.reduce\(tl\.where\(\(tl\.arange\(0, 8\) < 5\)\[None, :\], \w+, "
        r"tl\.full\(\[\], 0, tl\.float32\)\), 1,",
        code,
    ), code


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("inspects generated code; ref mode has none")
def test_hl_reduce_of_a_range_with_its_own_reduction_dim_is_masked_once() -> None:
    # The range's reduction dim, 200 long, masks the lanes past it already
    # (``_mask_to``).
    with cpu_render_target():
        bound = _bind(_tile_range_reduced_by_hl_reduce, (16, 200))
        code = bound.to_code(bound.config_spec.default_config())
    assert re.search(r"tl\.reduce\(_mask_to, 1,", code), code
    assert "tl.arange(0, 256) < 200" not in code, code


@pytest.mark.cuda
@helion._testing.onlyOn(["cuda", "xpu"])
@onlyBackends(["triton"])
def test_hl_reduce_of_a_flattened_tile_matches_eager() -> None:
    x = torch.rand(4, 4, 8, device=helion._testing.DEVICE)
    _, out = helion._testing.code_and_output(
        helion.kernel(_tile_rows_reduced_by_hl_reduce, static_shapes=True),
        (x,),
        **_FLATTENED.config,
    )
    torch.testing.assert_close(out, (x[..., :5] + 1.0).sum(-1))


def _two_ranges_reduced_by_hl_reduce(x: torch.Tensor) -> torch.Tensor:
    m = x.size(0)
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for i in hl.grid(m):
        row = hl.load(x, [i, hl.arange(5), hl.arange(3)])
        # The aten sums give both padded dims (8 and 4 lanes) reduction dims.
        out[i] = hl.reduce(_sum_combine, row, other=1.0) + row.sum(-1).sum(-1)
    return out


def _argmax_combine(
    left: tuple[torch.Tensor, torch.Tensor], right: tuple[torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    take_right = right[0] > left[0]
    return (
        torch.where(take_right, right[0], left[0]),
        torch.where(take_right, right[1], left[1]),
    )


def _range_argmax_by_hl_reduce(
    x: torch.Tensor, idx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, _ = x.shape
    values = torch.empty([m], dtype=x.dtype, device=x.device)
    indices = torch.empty([m], dtype=idx.dtype, device=x.device)
    sums = torch.empty([m], dtype=x.dtype, device=x.device)
    for i in hl.grid(m):
        row = hl.load(x, [i, hl.arange(5)])
        values[i], indices[i] = hl.reduce(
            _argmax_combine, (row, hl.load(idx, [i, hl.arange(5)])), other=(0.0, -1)
        )
        # The sum gives the range's 8 lanes a reduction dim.
        sums[i] = row.sum(-1)
    return values, indices, sums


@onlyBackends(["cute"])
@helion._testing.skipIfRefEager("inspects generated code; ref mode has none")
def test_hl_reduce_fills_the_lanes_past_every_range_before_reducing() -> None:
    # One select gives the lanes past either range ``other`` before the first
    # reduction: one per dim replaced each padded row's sum with one ``other``.
    # An arg-reduction's padding lanes take the ``other`` pair, not the
    # identities of the reductions that find the fold's element.
    with cpu_render_target():
        bound = _bind(_two_ranges_reduced_by_hl_reduce, (4, 5, 3))
        code = bound.to_code(bound.config_spec.default_config())
        fills = [line for line in code.splitlines() if "cutlass.Float32(1.0)" in line]
        assert len(fills) == 1 and "< 5 and " in fills[0] and "< 3" in fills[0], code
        bound = cpu_bind(
            helion.kernel(_range_argmax_by_hl_reduce, static_shapes=True),
            (torch.empty(4, 5), torch.empty(4, 5, dtype=torch.int64)),
        )
        code = bound.to_code(bound.config_spec.default_config())
    masks = re.findall(r"padded_range_masked_\d+ = [^\n]* < 5 else ([^\n]*)", code)
    assert masks == ["cutlass.Float32(0)", "cutlass.Int64(-1)"], code


@pytest.mark.cuda
@helion._testing.onlyOn(["cuda", "xpu"])
@onlyBackends(["triton", "cute"])
@helion._testing.skipIfRefEager(
    "ref mode's hl.arange has no padding lanes for other to fill"
)
def test_hl_reduce_takes_its_other_past_every_range_and_in_arg_reductions() -> None:
    # The 8 x 4 lanes of the load hold 15 elements: the 17 past either range
    # count ``other`` (1.0) once each.
    x = torch.randn(4, 5, 3, device=helion._testing.DEVICE)
    _, out = helion._testing.code_and_output(
        helion.kernel(_two_ranges_reduced_by_hl_reduce, static_shapes=True), (x,)
    )
    torch.testing.assert_close(out, 2 * x.sum((1, 2)) + 17.0, rtol=1e-4, atol=1e-4)
    # The padding lanes' (0.0, -1) beats the five negative values.
    x = -torch.rand(4, 5, device=helion._testing.DEVICE) - 1.0
    idx = torch.arange(5, device=helion._testing.DEVICE).repeat(4, 1)
    _, (values, indices, _) = helion._testing.code_and_output(
        helion.kernel(_range_argmax_by_hl_reduce, static_shapes=True), (x, idx)
    )
    assert values.tolist() == [0.0] * 4, values
    assert indices.tolist() == [-1] * 4, indices


def _range_outer_product_sums(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for i in hl.grid(m):
        out[i] = (hl.arange(200)[:, None] * x[i, :][None, :]).sum(-1).sum(-1)
    return out


@onlyBackends(["triton", "cute"])
@helion._testing.skipIfRefEager("inspects the config spec; ref mode has none")
def test_a_range_on_another_axis_does_not_pin_the_row() -> None:
    # The range pads the product's first axis, which has a reduction dim of
    # its own (200), not the row's 256 columns: their dim keeps its chunks.
    with cpu_render_target():
        bound = _bind(_range_outer_product_sums, (4, 256))
        config = bound.config_spec.normalized_config(
            helion.Config(reduction_loops=[32])
        )
    (slot,) = bound.config_spec.reduction_loops
    assert not slot.pinned
    assert config.reduction_loops == [32]


@pytest.mark.cuda
@helion._testing.onlyOn(["cuda", "xpu"])
@onlyBackends(["triton", "cute"])
def test_a_range_on_another_axis_reduces_in_chunks_of_the_row() -> None:
    # A fixed input, one of whose rows nearly cancels: the 256 columns of
    # its third row add up to -0.0055.
    x = torch.randn(4, 256, generator=torch.Generator().manual_seed(10))
    x = x.to(helion._testing.DEVICE)
    _, out = helion._testing.code_and_output(
        helion.kernel(_range_outer_product_sums, static_shapes=True),
        (x,),
        reduction_loops=[32],
    )
    # The kernel adds the 200 * 256 products in fp32 and in an order of its
    # own, so its error follows the size of the products, 19900 * |x| a row,
    # not the size of their sum: a tolerance relative to the sum allows
    # nothing where the row cancels.
    exact = 19900.0 * x.double().sum(-1)
    products = 19900.0 * x.double().abs().sum(-1)
    error = (out.double() - exact).abs()
    assert bool((error <= 1e-6 * products).all()), (out, exact)


def _tile_range_rows_amax(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 200], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        rows = hl.arange(200)
        out[tile, rows] = x[tile, rows, :].amax(-1)
    return out


def _grid_range_rows_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([200], dtype=x.dtype, device=x.device)
    for _ in hl.grid(1):
        rows = hl.arange(200)
        out[rows] = hl.load(x, [rows, slice(None)]).sum(-1)
    return out


_ROWS_KERNELS = [
    (_tile_range_rows_amax, (4, 200, 256), {"block_sizes": [2]}),
    (_grid_range_rows_sum, (200, 256), {}),
]


@onlyBackends(["triton", "cute"])
@helion._testing.skipIfRefEager("inspects generated code; ref mode has none")
@pytest.mark.parametrize(("fn", "shape", "config"), _ROWS_KERNELS, ids=["tile", "grid"])
def test_a_range_indexing_another_dim_of_the_load_pins_nothing(
    fn: object, shape: tuple[int, ...], config: dict[str, object]
) -> None:
    # ``rows`` indexes the load's second dim, which has a reduction dim of its
    # own (200): the 256 columns' sum reads no padding lanes, so CuTe needs no
    # mask and refuses nothing, and their dim keeps its chunks.
    with cpu_render_target():
        bound = _bind(fn, shape)
        bound.to_code(bound.config_spec.default_config())
        normalized = bound.config_spec.normalized_config(
            helion.Config(**config, reduction_loops=[32])
        )
    (slot,) = bound.config_spec.reduction_loops
    assert not slot.pinned
    assert normalized.reduction_loops == [32]


@pytest.mark.cuda
@helion._testing.onlyOn(["cuda", "xpu"])
@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize(("fn", "shape", "config"), _ROWS_KERNELS, ids=["tile", "grid"])
@pytest.mark.parametrize("loops", [None, 32])
def test_a_range_indexing_another_dim_of_the_load_matches_eager(
    fn: object, shape: tuple[int, ...], config: dict[str, object], loops: int | None
) -> None:
    x = torch.randn(*shape, device=helion._testing.DEVICE)
    _, out = helion._testing.code_and_output(
        helion.kernel(fn, static_shapes=True),
        (x,),
        **config,
        reduction_loops=[loops],
    )
    expected = x.amax(-1) if fn is _tile_range_rows_amax else x.sum(-1)
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


def _tuple_sum_combine(
    left: tuple[torch.Tensor, torch.Tensor], right: tuple[torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    return left[0] + right[0], left[1] + right[1]


def _range_and_row_reduced_by_hl_reduce(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, _ = x.shape
    ranged = torch.empty([m], dtype=x.dtype, device=x.device)
    full = torch.empty([m], dtype=x.dtype, device=x.device)
    for i in hl.grid(m):
        ranged[i], full[i] = hl.reduce(
            _tuple_sum_combine,
            (hl.load(x, [i, hl.arange(5)]), x[i, :]),
            dim=0,
            other=1.0,
        )
    return ranged, full


@onlyBackends(["cute"])
@helion._testing.skipIfRefEager("inspects generated code; ref mode has none")
def test_hl_reduce_fills_only_the_inputs_that_read_the_range() -> None:
    # The full row beside the range keeps its columns 5 to 7, as on Triton,
    # which masks each input of ``tl.reduce`` on its own.
    with cpu_render_target():
        bound = _bind(_range_and_row_reduced_by_hl_reduce, (4, 8))
        code = bound.to_code(bound.config_spec.default_config())
    masks = re.findall(r"padded_range_masked_\d+ = [^\n]*", code)
    assert len(masks) == 1 and masks[0].endswith("else cutlass.Float32(1.0)"), code


@pytest.mark.cuda
@helion._testing.onlyOn(["cuda", "xpu"])
@onlyBackends(["triton", "cute"])
@helion._testing.skipIfRefEager(
    "ref mode's hl.arange has no padding lanes for other to fill"
)
def test_hl_reduce_of_a_range_beside_a_full_row_matches_eager() -> None:
    x = torch.randn(4, 8, device=helion._testing.DEVICE)
    _, (ranged, full) = helion._testing.code_and_output(
        helion.kernel(_range_and_row_reduced_by_hl_reduce, static_shapes=True), (x,)
    )
    # The 3 lanes past the range count ``other``; the row has no padding.
    torch.testing.assert_close(ranged, x[:, :5].sum(-1) + 3.0, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(full, x.sum(-1), rtol=1e-4, atol=1e-4)


@onlyBackends(["triton"])
def test_negative_zero_mask_literal_uses_the_signed_word() -> None:
    for dtype in (
        torch.float16,
        torch.float32,
        torch.float64,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
    ):
        bits = dtype.itemsize * 8
        expression = _typed_mask_literal(-0.0, dtype)
        assert f"{1 << (bits - 1)}, tl.uint{bits}" in expression
        assert "bitcast=True" in expression
        assert "bitcast=True" not in _typed_mask_literal(0.0, dtype)


@pytest.mark.cuda
@helion._testing.onlyOn(["cuda", "xpu"])
@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("ref mode has no padding lanes to multiply")
def test_negative_zero_padding_survives_custom_product() -> None:
    @helion.kernel(autotune_effort="none", static_shapes=True, fast_math=False)
    def product(x, out, negative_first: hl.constexpr):
        for tile in hl.tile(x.numel(), block_size=32):
            values = x[tile]
            # A plain load's default fill is +0. A mask requesting -0 stays.
            out[0] = hl.reduce(torch.mul, values, dim=0, other=-0.0)
            changed = values + 1.0
            # Neither fill equals the computed fill of one. The two masks
            # cannot be shared, whichever reduction was encountered first.
            if negative_first:
                negative = hl.reduce(torch.mul, changed, dim=0, other=-0.0)
                positive = hl.reduce(torch.mul, changed, dim=0, other=0.0)
            else:
                positive = hl.reduce(torch.mul, changed, dim=0, other=0.0)
                negative = hl.reduce(torch.mul, changed, dim=0, other=-0.0)
            out[1] = negative
            out[2] = positive

    device = helion._testing.DEVICE
    x = torch.ones(31, device=device, dtype=torch.float32)
    for negative_first in (False, True):
        backing = torch.full((5,), -377.0, device=device)
        product(x, backing[1:4], negative_first)
        assert backing[1:4].view(torch.uint32).tolist() == [0x80000000, 0x80000000, 0]
        assert backing[0].item() == backing[-1].item() == -377.0


def _run_lane_kernel(
    kernel, args, tmp_path, monkeypatch, config=None, *, libdevice=False
):
    with cpu_render_target():
        bound = cpu_bind(kernel, args)
        spec = bound.config_spec
        source = bound.to_code(
            spec.default_config() if config is None else spec.normalized_config(config)
        )
    if _get_backend() != "tileir" and compiles_for_nvidia():
        compile_ttgir(source, args, tmp_path / "compiled.py")
    return interpret_triton_selection(
        source, args, tmp_path / "lanes.py", monkeypatch, libdevice=libdevice
    )


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
@pytest.mark.parametrize("width", [5, 200, 256])
def test_explicit_range_scan_suffix(tmp_path, monkeypatch, width):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scan(x, out):
        for r in hl.grid(x.size(0)):
            i = hl.arange(x.size(1))
            v = hl.load(x, [r, i])
            p = hl.associative_scan(torch.maximum, v, 0, reverse=True)
            hl.store(out, [r, i], p)
        return out

    x = -torch.arange(1, 2 * width + 1, dtype=torch.float32).reshape(2, width)
    args = (x, torch.empty_like(x))
    result = _run_lane_kernel(scan, args, tmp_path, monkeypatch)
    torch.testing.assert_close(result, x.flip(1).cummax(1).values.flip(1))


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_explicit_range_scan_negative_zero(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scan(x, out):
        for r in hl.grid(x.size(0)):
            i = hl.arange(5)
            v = hl.load(x, [r, i])
            hl.store(out, [r, i], hl.cumsum(v, 0, reverse=True, dtype=torch.bfloat16))
        return out

    x = torch.full((2, 5), -0.0, dtype=torch.bfloat16)
    result = _run_lane_kernel(scan, (x, torch.zeros_like(x)), tmp_path, monkeypatch)
    torch.testing.assert_close(result.view(torch.int16), x.view(torch.int16))


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
@pytest.mark.parametrize("width", [5, 8])
def test_scan_lanes_across_branches_and_indexed_effects(tmp_path, monkeypatch, width):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scan(x, counts, sums, words, width: hl.constexpr):
        for r in hl.grid(x.size(0)):
            v = hl.load(x, [r, hl.arange(5)])
            p = hl.cumprod(v, 0, reverse=True, dtype=torch.int32)
            hl.atomic_add(counts, [r, p], 1)
            if x[r, 0] == 0:
                p = hl.full([width], 1, torch.int32)
            old = hl.atomic_add(counts, [r, p + 2], p)
            sums[r, 0] = p.sum()
            sums[r, 1] = p.numel()
            sums[r, 2] = old.numel()
            twos = hl.full([5], 2, torch.int32)
            q = hl.cumprod(twos, 0, reverse=True, dtype=torch.int32)
            hl.atomic_add(counts, [r, hl.full([5], 4, torch.int32)], q)
            hl.store(words, [r, hl.arange(8)], q)
        return counts, sums, words

    args = (
        torch.tensor([[1] * 5, [0] * 5], dtype=torch.int32),
        torch.zeros(2, 5, dtype=torch.int32),
        torch.zeros(2, 3, dtype=torch.int32),
        torch.zeros(2, 8, dtype=torch.int32),
        width,
    )
    counts, sums, words = _run_lane_kernel(scan, args, tmp_path, monkeypatch)
    assert counts.tolist() == [[0, 5, 0, 5, 62], [5, 0, 0, width, 62]]
    assert sums.tolist() == [[5] * 3, [width] * 3]
    # An independent physical reader can still see the original suffix.
    assert words.tolist() == [[32, 16, 8, 4, 2, 8, 4, 2]] * 2


def _rank_sensitive_scan(a, b):
    scalar = a.squeeze(0)
    return scalar + b + (scalar.ndim + 1)


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_scan_squeeze_changes_a_constant(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scan(x, out):
        for t in hl.tile(x.size(0), block_size=2):
            out[t, :] = hl.associative_scan(_rank_sensitive_scan, x[t, :], 1)
        return out

    x = torch.tensor([[2, 3]] * 3, dtype=torch.int32)
    args = (x, torch.empty_like(x))
    out = _run_lane_kernel(scan, args, tmp_path, monkeypatch)
    assert out[:, 1].tolist() == [7, 7, 6]


def _size_sensitive_scan(a, b):
    s = a.squeeze(0)
    return s + b + (2 if s.numel() == 2 else 1)


def _add_numel(a, b):
    return a + b + a.numel()


def _add_explicit_lengths(a, b):
    return a + b + len(a) + int(a.numel())


def _add_width_and_rank(a, b):
    # Unpacking needs the whole slice rank. Both views preserve lane order.
    _, width = a.shape
    return a.view(a.shape) + b[:] + width + a.ndim


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_scan_size_reads_without_squeeze(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scan(x, y, rows, tiles):
        for t in hl.tile(x.size(0), block_size=2):
            rows[t, :] = hl.associative_scan(_add_numel, x[t, :], 1)
        for i, j in hl.tile([y.size(0), y.size(1)], block_size=[2, 4]):
            tiles[i, j, :] = hl.associative_scan(_add_width_and_rank, y[i, j, :], -1)
        return rows, tiles

    x = torch.tensor([[2, 3]] * 3, dtype=torch.int32)
    y = x[:1].repeat(3, 5, 1)
    args = (x, y, torch.empty_like(x), torch.empty_like(y))
    rows, tiles = _run_lane_kernel(scan, args, tmp_path, monkeypatch)
    assert rows[:, 1].tolist() == [7, 7, 6]
    assert tiles[..., 1].tolist() == [[11, 11, 11, 11, 8]] * 3


def _add_slice_length(a, b):
    return a + b + a.squeeze(0).numel()


def _or_with_size_read(a, b):
    v = a | b
    return (v.byte() | v.squeeze(0)).int() + 0 * a.numel()


def _add_squeezed_rank(a, b):
    return a + b + a.squeeze().ndim


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_scan_squeeze_repeated_selection_is_one_choice(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scan(flags, out):
        for i in hl.grid(flags.size(0)):
            v = hl.full([5], 1.0)
            if flags[i] != 0:
                v = hl.full([8], 1.0)
            n = v.size(0) // 4
            w = hl.full([n, n, n, n, n, n, n, 2], 1.0)
            s = hl.associative_scan(_add_squeezed_rank, w, -1)
            out[i] = s.amax((0, 1, 2, 3, 4, 5, 6, 7))
        return out

    # Seven surviving axes would exceed the trace budget if independent.
    args = (torch.arange(2), torch.empty(2))
    assert _run_lane_kernel(scan, args, tmp_path, monkeypatch).tolist() == [2, 9]


def _add_length_and_branch(a, b, c, d):
    s = a.squeeze(0)
    return a + c + s.numel(), b + d + (7 if s.numel() == 128 else 9)


def _add_wide_size(a, b, c, d):
    offset = a.squeeze(0).numel() + 2**34
    return a + c + offset, b + d + offset


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_scan_squeeze_widens_before_adding_a_constant(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def scan(x, y, wide, narrow):
        for i in hl.tile(x.size(0), block_size=128):
            # Reverse also carries validity. Only the full-tile helper
            # needs the dynamic size, so the two internal tuples differ.
            a, b = hl.associative_scan(
                _add_wide_size, (x[i, :], y[i, :]), 1, reverse=True
            )
            wide[i, :] = a
            narrow[i, :] = b
        return wide, narrow

    x = torch.tensor([[2, 3]] * 129, dtype=torch.int64)
    y = x.byte()
    args = (x, y, torch.empty_like(x), torch.empty_like(y))
    wide, narrow = _run_lane_kernel(scan, args, tmp_path, monkeypatch)
    assert wide[:, 0].tolist() == [2**34 + 133] * 128 + [2**34 + 6]
    assert narrow[:, 0].tolist() == [133] * 128 + [6]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_scan_squeeze_of_a_dynamic_slice(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def scan(x, bits, sizes, branches, plain):
        for t in hl.tile(x.size(0)):
            v = x[t, :]
            bits[t, :] = hl.associative_scan(_or_with_size_read, v, 1)
            a, b = hl.associative_scan(_add_length_and_branch, (v, v), 1)
            sizes[t, :] = a
            branches[t, :] = b
            plain[t, :] = hl.associative_scan(_add_explicit_lengths, v, 1)
        return bits, sizes, branches, plain

    # A dynamic length need not be enumerable. The shape read can cancel,
    # contribute a value, or control a branch in the Python callback.
    x = torch.tensor([[256, 1]] * 257, dtype=torch.int32)
    args = (x, *(torch.empty_like(x) for _ in range(4)))
    bits, sizes, branches, plain = _run_lane_kernel(
        scan, args, tmp_path, monkeypatch, helion.Config(block_sizes=[128])
    )
    assert bits[:, 1].tolist() == [257] * 256 + [1]
    assert sizes[:, 1].tolist() == [385] * 256 + [258]
    assert branches[:, 1].tolist() == [264] * 256 + [266]
    assert plain[:, 1].tolist() == [513] * 256 + [259]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_scan_squeeze_of_a_derived_slice(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scan(flags, out):
        for i in hl.grid(flags.size(0)):
            v = hl.full([33], 1.0)
            if flags[i] != 0:
                v = hl.full([64], 1.0)
            w = hl.full([2, v.size(0) + 1], 1.0)
            result = hl.associative_scan(_add_slice_length, w, 0)
            out[i] = result.amax(0).amax(0)
        return out

    # The backing is 128 lanes, but there are only two possible lengths.
    args = (torch.arange(2), torch.empty(2))
    assert _run_lane_kernel(scan, args, tmp_path, monkeypatch).tolist() == [36, 67]


def _signed_scan(a, b):
    s = a.squeeze(0)
    return torch.copysign(s * b, -0.0 if s.ndim else 0.0)


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
@pytest.mark.parametrize("static", [True, False])
def test_scan_squeeze_observes_the_actual_slice_size(tmp_path, monkeypatch, static):
    @helion.kernel(static_shapes=static, autotune_effort="none")
    def scan(x, out):
        for t in hl.tile(x.size(0)):
            out[t, :] = hl.associative_scan(_size_sensitive_scan, x[t, :], 1)
        return out

    # Both the full tile and its tail survive squeeze(0), but the
    # callback takes a different branch on the last two rows.
    x = torch.tensor([[2, 3]] * 10, dtype=torch.int32)
    out = _run_lane_kernel(
        scan,
        (x, torch.empty_like(x)),
        tmp_path,
        monkeypatch,
        helion.Config(block_sizes=[4]),
    )
    assert out[:, 1].tolist() == [6] * 8 + [7] * 2


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_scan_squeeze_observes_an_explicit_block_wider_than_the_input(
    tmp_path, monkeypatch
):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scan(out):
        for t in hl.tile(out.size(0)):
            v = hl.full([t.block_size, 2], 2, out.dtype)
            out[t, :] = hl.associative_scan(_add_slice_length, v, 1)
        return out

    # The block can exceed the autotuner's maximum for six rows.
    out = _run_lane_kernel(
        scan,
        (torch.empty(6, 2, dtype=torch.int32),),
        tmp_path,
        monkeypatch,
        helion.Config(block_sizes=[16]),
    )
    assert out[:, 1].tolist() == [20] * 6


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_scan_squeeze_distinguishes_signed_zero(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scan(x, out):
        for t in hl.tile(x.size(0), block_size=2):
            out[t, :] = hl.associative_scan(_signed_scan, x[t, :], 1)
        return out

    x = torch.tensor([[2.0, 3.0]] * 3)
    out = _run_lane_kernel(
        scan, (x, torch.empty_like(x)), tmp_path, monkeypatch, libdevice=True
    )
    assert out[:, 1].tolist() == [-6, -6, 6]


def _two_slice_axes(a, b):
    return a + b + (a.squeeze(0).ndim + 3 * b.squeeze(-1).ndim)


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_scan_squeezes_only_singleton_slice_axes(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scan(x, rows, tiles):
        for i in hl.tile(x.size(0), block_size=2):
            rows[i, :, :] = hl.associative_scan(_rank_sensitive_scan, x[i, :, :], 2)
        for i, j in hl.tile([x.size(0), x.size(1)], block_size=[2, 2]):
            tiles[i, j, :] = hl.associative_scan(_two_slice_axes, x[i, j, :], -1)
        return rows, tiles

    x = torch.tensor([2, 3], dtype=torch.int32).repeat(3, 3, 1)
    args = (x, torch.empty_like(x), torch.empty_like(x))
    rows, tiles = _run_lane_kernel(scan, args, tmp_path, monkeypatch)
    # On the last row, squeeze(0) leaves a vector. The other scan
    # distinguishes all four shapes of a slice at the two tile tails.
    assert rows[..., 1].tolist() == [[8] * 3, [8] * 3, [7] * 3]
    assert tiles[..., 1].tolist() == [[13, 13, 10], [13, 13, 10], [12, 12, 9]]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_branch_selects_block_or_live_tile(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(x, flags, out, counts, suffix, hits):
        for t in hl.tile(5, block_size=4):
            for r in hl.grid(flags.size(0)):
                ones = torch.ones([t.block_size], dtype=x.dtype, device=x.device)
                p = hl.cumsum(ones, 0, dtype=torch.int32)
                idx = hl.full([t.block_size], 0, x.dtype)
                if flags[r] != 0:
                    p = x[t]
                    idx = x[t]
                out[r, t.id, hl.arange(4)] = p
                hl.atomic_add(counts, [r, t.id, p], 1)
                # Broadcast the tail only if the address stayed wide.
                hl.atomic_add(hits, [r, t.id, idx], x[t] + 1)
                suffix[r, t.id, hl.arange(4)] = hl.cumsum(
                    p + 1, 0, reverse=True, dtype=torch.int32
                )
        return out, counts, suffix, hits

    x = torch.arange(5, dtype=torch.int32)
    args = (
        x,
        torch.arange(2),
        x.new_empty(2, 2, 4),
        x.new_zeros(2, 2, 5),
        x.new_empty(2, 2, 4),
        x.new_zeros(2, 2, 5),
    )
    out, counts, suffix, hits = _run_lane_kernel(update, args, tmp_path, monkeypatch)
    assert out[:, 1].tolist() == [[1, 2, 3, 4], [4] * 4]
    assert counts[:, 1].tolist() == [[0, 1, 1, 1, 1], [0, 0, 0, 0, 1]]
    assert hits[:, 1].tolist() == [[20, 0, 0, 0, 0], [0, 0, 0, 0, 5]]
    assert suffix[:, 1].tolist() == [[14, 12, 9, 5], [5] * 4]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_derived_index_needs_every_input_lane(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(x, flags, direct, merged, values):
        for t in hl.tile(x.size(0), block_size=4):
            for r in hl.grid(flags.size(0)):
                a = hl.full([t.block_size], 0, x.dtype)
                b = hl.full([t.block_size], 1, x.dtype)
                if flags[r] % 2 != 0:
                    a = x[t]
                if flags[r] >= 2:
                    b = x[t]
                hl.atomic_add(direct, [r, t.id, a + x[t]], 1)
                ones = hl.full([t.block_size], 1, x.dtype)
                values[r, t.id, hl.arange(4)] = ones + a
                idx = a + b
                if flags[r] == 4:
                    idx = x[t]
                hl.atomic_add(merged, [r, t.id, idx], x[t] + 1)
        return direct, merged, values

    x = torch.arange(5, dtype=torch.int32)
    args = (
        x,
        torch.arange(5),
        x.new_zeros(5, 2, 9),
        x.new_zeros(5, 2, 9),
        x.new_empty(5, 2, 4),
    )
    direct, merged, values = _run_lane_kernel(update, args, tmp_path, monkeypatch)
    # ref_mode.live_indices clips an address as soon as one input is
    # live. Only the two full factories together reach all four lanes.
    expected = torch.eye(9, dtype=x.dtype)
    torch.testing.assert_close(direct[:, 1], expected[[4, 8, 4, 8, 4]])
    torch.testing.assert_close(
        merged[:, 1],
        expected[[1, 5, 4, 8, 4]] * x.new_tensor([20, 5, 5, 5, 5])[:, None],
    )
    # As a value stored through an independent range, a pointwise sum
    # with a whole block still has all four computed words.
    assert values[1, 1].tolist() == [5, 1, 1, 1]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_loop_selects_block_or_live_tile(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(x, steps, out, counts, reverse):
        for t in hl.tile(5, block_size=4):
            for r in hl.grid(steps.size(0)):
                p = hl.cumsum(
                    hl.full([t.block_size], 1, torch.int32), 0, dtype=torch.int32
                )
                q = x[t]
                for i in hl.grid(steps[r]):
                    hl.atomic_add(counts, [r, t.id, i, p], 1)
                    p = x[t]
                    ones = torch.full([t.block_size], 1, device=x.device, dtype=x.dtype)
                    q = hl.cumsum(ones, 0, dtype=torch.int32)
                out[r, t.id, hl.arange(4)] = p
                reverse[r, t.id, hl.arange(4)] = q
        return out, counts, reverse

    x = torch.arange(5, dtype=torch.int32)
    args = (
        x,
        torch.tensor([0, 2]),
        x.new_empty(2, 2, 4),
        x.new_zeros(2, 2, 2, 5),
        x.new_empty(2, 2, 4),
    )
    out, counts, reverse = _run_lane_kernel(update, args, tmp_path, monkeypatch)
    assert out[:, 1].tolist() == [[1, 2, 3, 4], [4] * 4]
    assert reverse[:, 1].tolist() == [[4] * 4, [1, 2, 3, 4]]
    assert counts[1, 1].tolist() == [[0, 1, 1, 1, 1], [0, 0, 0, 0, 1]]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("compiles generated Gluon code")
@helion._testing.skipIfTileIR("requires native Gluon compilation")
def test_gluon_loop_carries_a_scan_replaced_by_a_tile(tmp_path):
    if not gluon_api_available() or not compiles_for_nvidia():
        pytest.skip("requires Gluon and an offline NVIDIA compiler")

    @helion.kernel(backend="gluon", static_shapes=True, autotune_effort="none")
    def update(x, steps, out):
        for t in hl.tile(5, block_size=4):
            p = hl.cumsum(hl.full([t.block_size], 1, torch.int32), 0, dtype=torch.int32)
            i = hl.full([], 0, torch.int32)
            while i < steps[t.id]:
                p = x[t]
                i = i + 1
            out[t.id, hl.arange(4)] = p
        return out

    # The scan already has a blocked layout. The small load needs the
    # same layout when it becomes the next iteration's value.
    x = torch.arange(5, dtype=torch.int32)
    args = (x, torch.tensor([1, 0]), x.new_empty(2, 4))
    with gluon_cpu_codegen():
        bound = cpu_bind(update, args)
        code = bound.to_code(bound.config_spec.default_config())
        compile_ttgir(code, args, tmp_path / "gluon_scan_carry.py")


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_sizes_propagate_across_loop_steps(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def sizes(steps, out):
        for r in hl.grid(out.size(0)):
            a = hl.full([5], 1, torch.int32)
            b = hl.full([5], 1, torch.int32)
            c = hl.full([5], 1, torch.int32)
            for i in hl.grid(steps[r]):
                out[r, i] = a.numel()
                a = b + 1
                b = c + 1
                c = hl.full([8], 1, torch.int32)
        return out

    args = (torch.tensor([4, 2]), torch.zeros(2, 4, dtype=torch.int32))
    out = _run_lane_kernel(sizes, args, tmp_path, monkeypatch)
    assert out.tolist() == [[5, 5, 5, 8], [5, 5, 0, 0]]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_factory_takes_a_selected_length(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def sizes(flags, out):
        for r in hl.grid(flags.size(0)):
            v = hl.full([5], 1.0, torch.float32)
            if flags[r] != 0:
                v = hl.full([8], 2.0, torch.float32)
            other = hl.full([v.size(0)], 2.0, torch.float32)
            out[r, 0] = other.sum()
            out[r, 1] = other.mean()
            out[r, 2] = other.numel()
            filled = torch.full((v.size(0),), 2.0, device=v.device)
            out[r, 3] = filled.sum()
            out[r, 4] = filled.mean()
            out[r, 5] = filled.numel()
            out[r, 6] = (v.new_zeros(v.shape) + 1).sum()
            out[r, 7] = torch.empty(v.shape, device=v.device).numel()
        return out

    args = (torch.arange(2), torch.zeros(2, 8))
    out = _run_lane_kernel(sizes, args, tmp_path, monkeypatch)
    assert out.tolist() == [[10, 2, 5, 10, 2, 5, 5, 5], [16, 2, 8, 16, 2, 8, 8, 8]]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_factory_takes_an_expression_of_a_selected_length(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def sizes(flags, out):
        for r in hl.grid(flags.size(0)):
            v = hl.full([2, 5], 1.0, torch.float32)
            if flags[r] != 0:
                v = hl.full([2, 8], 2.0, torch.float32)
            flat = torch.full((v.numel(),), 2.0, device=v.device)
            longer = hl.full([v.size(1) + 1], 2.0, torch.float32)
            rest = v.new_ones((16 - v.size(1),))
            out[r, 0] = flat.sum()
            out[r, 1] = flat.mean()
            out[r, 2] = flat.numel()
            out[r, 3] = longer.sum()
            out[r, 4] = longer.mean()
            out[r, 5] = longer.numel()
            out[r, 6] = rest.sum()
            small = hl.full([v.size(1) // 4], 1.0, torch.float32)
            if flags[r] != 0:
                small = hl.full([2], 2.0, torch.float32)
            out[r, 7] = small.sum()
            scanned = hl.associative_scan(_add_slice_length, v, dim=0)
            out[r, 8] = scanned.sum(1).sum(0)
            out[r, 9] = hl.full([32 // v.size(1)], 1.0, torch.float32).sum()
        return out

    args = (torch.arange(2), torch.zeros(2, 10))
    out = _run_lane_kernel(sizes, args, tmp_path, monkeypatch)
    assert out.tolist() == [
        [20, 2, 10, 12, 2, 6, 11, 1, 40, 6],
        [32, 2, 16, 18, 2, 9, 8, 4, 112, 4],
    ]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_selected_singleton_broadcasts_before_reduction(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def sizes(flags, out, counts):
        for r in hl.grid(flags.size(0)):
            x = hl.full([5], 1.0)
            y = hl.full([5], 1.0)
            if flags[r, 0] != 0:
                x = hl.full([8], 1.0)
            if flags[r, 1] != 0:
                y = hl.full([8], 1.0)
            a = hl.full([x.size(0) // 4], 1.0)
            b = torch.full((y.size(0) // 4,), 2.0, device=y.device)
            both = hl.full([2], 1.0)
            out[r, 0] = (a + both).sum()
            out[r, 1] = (both + a).numel()
            out[r, 2] = (a + 1).sum()
            out[r, 3] = (a + b).numel()
            # The second physical word of a scan is different. Extending
            # only the result mask would use it on a singleton path.
            prefix = hl.cumsum(a, 0)
            out[r, 4] = (prefix + b).sum()
            out[r, 5] = (hl.cumsum(b, 0) + a).sum()
            hl.atomic_add(counts, [r, hl.full([2], 0, torch.int32)], prefix)
        return out, counts

    flags = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    args = (flags, torch.empty(4, 6), torch.zeros(4, 1))
    out, counts = _run_lane_kernel(sizes, args, tmp_path, monkeypatch)
    assert out.tolist() == [
        [4, 2, 2, 1, 3, 3],
        [4, 2, 2, 2, 6, 8],
        [4, 2, 4, 2, 7, 6],
        [4, 2, 4, 2, 7, 8],
    ]
    assert counts[:, 0].tolist() == [2, 2, 3, 3]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_selected_singletons_in_broadcast_indices(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(flags, table, repeated, counts, out):
        for r in hl.grid(flags.size(0)):
            x = hl.full([5], 1.0)
            y = hl.full([5], 1.0)
            if flags[r, 0] != 0:
                x = hl.full([8], 1.0)
            if flags[r, 1] != 0:
                y = hl.full([8], 1.0)
            a = hl.full([x.size(0) // 4, 1], 0, torch.int32)
            b = hl.full([2, 1], 0, torch.int32)
            old = hl.atomic_add(repeated, [r, a, b], 1)
            # Lane one physically holds 1 even when the only index is 0.
            i = hl.cumsum(a + 1, 0, dtype=torch.int32) - 1
            c = hl.full([y.size(0) // 4, 1], 1, torch.int32)
            j = hl.cumsum(c, 0, dtype=torch.int32) - 1
            pair = hl.atomic_add(counts, [r, i, j], 1)
            selected = hl.load(table, [i, j])
            out[r, 0] = old.numel()
            out[r, 1] = old.sum(0).sum(0)
            out[r, 2] = hl.load(table, [b, i]).sum(0).sum(0)
            out[r, 3] = pair.numel()
            out[r, 4] = selected.sum(0).sum(0)
            out[r, 5] = hl.full([selected.size(0)], 3, torch.int32).sum()
        return repeated, counts, out

    flags = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    table = torch.tensor([[3, 4], [5, 6]], dtype=torch.int32)
    args = (
        flags,
        table,
        table.new_zeros(4, 1, 1),
        table.new_zeros(4, 2, 2),
        table.new_empty(4, 6),
    )
    reference = helion.kernel(update.fn, ref_mode=helion.RefMode.EAGER)
    expected = reference(*(arg.clone() for arg in args))
    result = _run_lane_kernel(update, args, tmp_path, monkeypatch)
    torch.testing.assert_close(result, expected)
    assert result[0].flatten().tolist() == [2, 2, 2, 2]
    assert result[2][:, 3].tolist() == [1, 2, 2, 2]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_selected_index_shares_a_padded_axis(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def store(flags, out):
        for r in hl.grid(flags.size(0)):
            x = hl.full([5], 1.0)
            if flags[r] != 0:
                x = hl.full([7], 1.0)
            a = hl.full([1, x.size(0) - 4], 1, torch.int32)
            rows = hl.cumsum(a, 1, dtype=torch.int32) - 1
            hl.store(out, [r, rows, hl.arange(3)], 1)
        return out

    # The shorter index broadcasts from the right. Neither index can
    # authorize a write through the fourth, padded lane.
    args = (torch.arange(2), torch.zeros(2, 4, 4, dtype=torch.int32))
    out = _run_lane_kernel(store, args, tmp_path, monkeypatch)
    expected = torch.zeros_like(out)
    expected[0, 0, :3] = 1
    expected[1, :3, :3] = torch.eye(3)
    torch.testing.assert_close(out, expected)


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_broadcast_indices_with_a_selected_block_width(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(flags, counts, table, sizes):
        for t in hl.tile(13, block_size=4):
            x = hl.full([5], 1.0)
            y = hl.full([5], 1.0)
            if flags[t.id, 0] != 0:
                x = hl.full([8], 1.0)
            if flags[t.id, 1] != 0:
                y = hl.full([8], 1.0)
            a = hl.full([t.block_size + 5 - x.size(0), 1], 0, torch.int32)
            # Same backing as a after the block has been resolved.
            b = hl.full([9 - y.size(0), 1], 0, torch.int32)
            old = hl.atomic_add(counts, [t.id, a, b], 1)
            sizes[t.id, 0] = old.size(0)
            sizes[t.id, 1] = old.sum(0).sum(0)
            sizes[t.id, 2] = table[b, a].sum(0).sum(0)
            # On the last tile b supplies four lanes. Only an index
            # whose own length equals the block owns a reduction mask.
            c = hl.full([t.block_size + 5 - y.size(0), 1], 0, torch.int32)
            sizes[t.id, 3] = table[b, c].sum(0).sum(0)
        return counts, sizes

    flags = torch.tensor([[0, 0], [0, 1], [1, 1], [1, 0]])
    args = (
        flags,
        flags.new_zeros(4, 1, 1),
        flags.new_ones(2, 2),
        flags.new_empty(4, 4),
    )
    reference = helion.kernel(update.fn, ref_mode=helion.RefMode.EAGER)
    expected = reference(*(arg.clone() for arg in args))
    counts, sizes = _run_lane_kernel(update, args, tmp_path, monkeypatch)
    torch.testing.assert_close((counts, sizes), expected)
    assert counts.flatten().tolist() == [4, 4, 1, 4]
    assert sizes[-1].tolist() == [4, 6, 4, 1]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_selected_indices_with_different_backing_widths(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(flags, table, counts, stored, added, sizes):
        for r in hl.grid(flags.size(0)):
            v = hl.full([5], 1.0)
            if flags[r] != 0:
                v = hl.full([8], 1.0)
            n = v.size(0)
            # The live lengths are (1, 2) and (4, 1). The backings
            # are always 4 and 2, in either order of the indices.
            a = hl.full([n - 4, 1], 0, torch.int32)
            b = hl.full([3 - n // 4, 1], 0, torch.int32)
            hl.atomic_add(counts, [r, a, b], 1)
            i = hl.cumsum(a + 1, 0, dtype=torch.int32) - 1
            j = hl.cumsum(b + 1, 0, dtype=torch.int32) - 1
            keep = j == 0
            previous = hl.atomic_add(added, [r, j, i], j + 1, extra_mask=keep)
            hl.store(stored, [r, i, j], j + 2, extra_mask=keep)
            selected = hl.load(table, [j, i], extra_mask=keep)
            sizes[r, 0] = previous.numel()
            sizes[r, 1] = selected.sum(0).sum(0)
            sizes[r, 2] = (table[i, j] + 1).sum(0).sum(0)
        return counts, stored, added, sizes

    table = torch.arange(1, 17, dtype=torch.int32).view(4, 4)
    args = (
        torch.arange(2),
        table,
        table.new_zeros(2, 2, 2),
        table.new_zeros(2, 4, 4),
        table.new_zeros(2, 4, 4),
        table.new_empty(2, 3),
    )
    reference = helion.kernel(update.fn, ref_mode=helion.RefMode.EAGER)
    expected = reference(*(arg.clone() for arg in args))
    result = _run_lane_kernel(update, args, tmp_path, monkeypatch)
    torch.testing.assert_close(result, expected)
    assert result[0][:, 0, 0].tolist() == [2, 4]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_selected_index_broadcast_can_exceed_the_configured_block(
    tmp_path, monkeypatch
):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(flags, counts, sizes, block: hl.constexpr):
        for t in hl.tile(4, block_size=block):
            v = hl.full([5], 1.0)
            if flags[t.id] != 0:
                v = hl.full([8], 1.0)
            a = hl.full([v.size(0) - 4, 1], 1, torch.int32)
            b = hl.full([t.block_size + 1 - v.size(0) // 4, 1], 1, torch.int32)
            i = hl.cumsum(a, 0, dtype=torch.int32) - 1
            j = hl.cumsum(b, 0, dtype=torch.int32) - 1
            old = hl.atomic_add(counts, [t.id, j, i], 1)
            sizes[t.id] = (old + 1).sum(0).sum(0)
        return counts, sizes

    flags = torch.arange(2, dtype=torch.int32)
    args = flags, flags.new_zeros(2, 2, 4), flags.new_empty(2)
    reference = helion.kernel(update.fn, ref_mode=helion.RefMode.EAGER)
    expected = reference(*(arg.clone() for arg in args), 2)
    # The old config has only the tile's block size. A wider backing
    # doesn't introduce a rollable axis.
    saved = helion.Config(block_sizes=[2])
    result = _run_lane_kernel(update, (*args, None), tmp_path, monkeypatch, saved)
    torch.testing.assert_close(result, expected)
    assert result[1].tolist() == [2, 4]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_selected_index_broadcast_with_a_smaller_fixed_peer(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(flags, table, stored, out):
        for r in hl.grid(flags.size(0)):
            v = hl.full([5], 1.0)
            if flags[r] != 0:
                v = hl.full([6], 1.0)
            # n - 4 is one or two on a four-lane backing. The fixed
            # index, predicate and data each have just two lanes.
            a = hl.full([v.size(0) - 4, 1], 1, torch.int32)
            i = hl.cumsum(a, 0, dtype=torch.int32) - 1
            j = hl.arange(2)[:, None]
            hl.store(stored, [r, i, j], j + 1, extra_mask=j == 1)
            selected = hl.load(table, [j, i], extra_mask=j == 0)
            out[r, 0] = selected.numel()
            out[r, 1] = (selected + 1).sum(0).sum(0)
        return stored, out

    table = torch.arange(1, 5, dtype=torch.int32).view(2, 2)
    args = torch.arange(2), table, table.new_zeros(2, 2, 2), table.new_empty(2, 2)
    reference = helion.kernel(update.fn, ref_mode=helion.RefMode.EAGER)
    expected = reference(*(arg.clone() for arg in args))
    result = _run_lane_kernel(update, args, tmp_path, monkeypatch)
    torch.testing.assert_close(result, expected)


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_configured_index_with_a_smaller_literal(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(flags, table, counts, stored, out, block: hl.constexpr):
        for t in hl.tile(5, block_size=block):
            v = hl.full([5], 1.0)
            if flags[t.id] != 0:
                v = hl.full([6], 1.0)
            n = v.size(0)
            # One or two elements on BLOCK lanes, beside two on two.
            a = hl.full([t.block_size + n - 8, 1], 0, torch.int32)
            b = hl.full([2, 1], 0, torch.int32)
            old = hl.atomic_add(counts, [t.id, a, b], 1)
            out[t.id, 0] = old.numel()
            out[t.id, 1] = (old + 1).sum(0).sum(0)
            # One or three on BLOCK + 3 rounded to eight lanes. The
            # fixed index and its predicate have four physical lanes.
            c = hl.full([t.block_size + 2 * n - 13, 1], 1, torch.int32)
            i = hl.cumsum(c, 0, dtype=torch.int32) - 1
            d = hl.full([3, 1], 1, torch.int32)
            j = hl.cumsum(d, 0, dtype=torch.int32) - 1
            hl.store(stored, [t.id, i, j], j + 1, extra_mask=j != 1)
            values = hl.load(table, [j, i], extra_mask=j != 0)
            out[t.id, 2] = values.numel()
            out[t.id, 3] = (values + 1).sum(0).sum(0)
        return counts, stored, out

    table = torch.arange(1, 10, dtype=torch.int32).view(3, 3)
    args = (
        torch.arange(2),
        table,
        table.new_zeros(2, 2, 2),
        table.new_zeros(2, 3, 3),
        table.new_empty(2, 4),
    )
    reference = helion.kernel(update.fn, ref_mode=helion.RefMode.EAGER)
    expected = reference(*(arg.clone() for arg in args), 4)
    saved = helion.Config(block_sizes=[4])
    result = _run_lane_kernel(update, (*args, None), tmp_path, monkeypatch, saved)
    torch.testing.assert_close(result, expected)
    assert result[0][:, 0, 0].tolist() == [2, 2]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_single_selected_index_resizes_values_and_predicates(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(flags, table, counts, stored, out):
        for r in hl.grid(flags.size(0)):
            a = hl.full([5], 1.0)
            b = hl.full([5], 1.0)
            if flags[r, 0] != 0:
                a = hl.full([8], 1.0)
            if flags[r, 1] != 0:
                b = hl.full([6], 1.0)
            n = a.size(0)
            idx = hl.full([(n + 1) % 3 + 2], 0, torch.int32)
            hl.atomic_add(counts, [r, idx], hl.arange(2))
            # Both 5 and 6 give two indices. The backing uses the
            # upper bound 8 // 4 + 1, rounded to four lanes.
            words = hl.full([b.size(0) // 4 + 1], 1, torch.int32)
            i = hl.cumsum(words, 0, dtype=torch.int32) - 1
            j = hl.arange(2)
            hl.atomic_add(counts, [r, i], j + 1, extra_mask=j == 1)
            # The leading singleton comes off after resizing the lanes.
            row = j[None, :]
            hl.store(stored, [r, i], row + 2, extra_mask=row == 0)
            out[r] = hl.load(table, [i], extra_mask=j == 1).sum()
        return counts, stored, out

    flags = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=torch.int32)
    args = (
        flags,
        torch.tensor([5, 7], dtype=torch.int32),
        torch.zeros_like(flags),
        torch.zeros_like(flags),
        flags.new_empty(4),
    )
    reference = helion.kernel(update.fn, ref_mode=helion.RefMode.EAGER)
    expected = reference(*(arg.clone() for arg in args))
    result = _run_lane_kernel(update, args, tmp_path, monkeypatch)
    torch.testing.assert_close(result, expected)
    assert result[0].tolist() == [[1, 2]] * 4


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
@pytest.mark.parametrize("literal_first", [True, False])
@pytest.mark.parametrize(
    "reassign, kind",
    [(False, "literal"), (True, "literal"), (True, "singleton"), (True, "expand")],
)
def test_selected_index_keeps_saved_reduction_slot(
    tmp_path, monkeypatch, literal_first, reassign, kind
):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(
        flags,
        counts,
        out,
        block: hl.constexpr,
        first: hl.constexpr,
        branch: hl.constexpr,
        index_kind: hl.constexpr,
    ):
        for t in hl.tile(3, block_size=block):
            v = hl.full([7], 1.0)
            if flags[t.id] != 0:
                v = hl.full([8], 1.0)
            i = hl.full([t.block_size + v.size(0) - 8, 1], 0, torch.int32)
            # The old size read returned eight. A leading 9 - 8 let
            # i supply the axis even though j now needs two lanes.
            j = hl.full(
                [2 if index_kind == "literal" else 9 - v.size(0), 1], 0, torch.int32
            )
            if index_kind == "expand":
                # Expanding the old singleton supplied its own axis.
                # The backing now has two lanes before the expand too.
                j = j.expand(2, 1)
            a = hl.atomic_add(counts, [t.id, 0, j, i], 1)
            b = hl.atomic_add(counts, [t.id, 1, i, j], 1)
            if branch:
                if flags[t.id] != 0:
                    a = a + 1
                    b = b + 1
            if first:
                out[t.id] = (a + 1).sum(0).sum(0)
            else:
                out[t.id] = (b + 1).sum(0).sum(0)
        return counts, out

    flags = torch.arange(2, dtype=torch.int32)
    args = flags, flags.new_zeros(2, 2, 2, 2), flags.new_empty(2)
    reference = helion.kernel(update.fn, ref_mode=helion.RefMode.EAGER)
    options = literal_first, reassign, kind
    expected = reference(*(arg.clone() for arg in args), 2, *options)
    slots = [None] if literal_first and kind != "singleton" else []
    saved = helion.Config(block_sizes=[2], reduction_loops=slots)
    inputs = (*args, None, *options)
    with cpu_render_target():
        assert len(cpu_bind(update, inputs).config_spec.reduction_loops) == len(slots)
    result = _run_lane_kernel(update, inputs, tmp_path, monkeypatch, saved)
    torch.testing.assert_close(result, expected)


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
@pytest.mark.parametrize("width", [2, 3])
def test_expand_a_selected_singleton(tmp_path, monkeypatch, width):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def expand(flags, counts, out, n: hl.constexpr):
        for r in hl.grid(flags.size(0)):
            v = hl.full([9 - n], 1.0)
            if flags[r] != 0:
                v = hl.full([8], 1.0)
            ones = hl.full([9 - v.size(0)], 1, torch.int32)
            # Inactive scan lanes hold different values. Unmasking
            # them without repeating the first word changes the index.
            a = hl.cumsum(ones, 0, dtype=torch.int32)
            j = a.expand(n)
            hl.atomic_add(counts, [r, j], 1)
            out[r, 0] = j.numel()
            out[r, 1] = j.sum()
            out[r, 2] = a.expand(2, -1).numel()
            if flags[r] != 0:
                # Only the singleton reaches this larger expansion.
                out[r, 3] = a.expand(8).sum()
            # expand_as receives the backing at dispatch, even when
            # the requested length is one or a padded literal.
            out[r, 4] = a.expand_as(ones).sum()
            out[r, 5] = hl.full([1], 2).expand_as(v).numel()
        return counts, out

    flags = torch.arange(2, dtype=torch.int32)
    args = flags, flags.new_zeros(2, width + 1), flags.new_zeros(2, 6)
    reference = helion.kernel(expand.fn, ref_mode=helion.RefMode.EAGER)
    expected = reference(*(arg.clone() for arg in args), width)
    result = _run_lane_kernel(expand, (*args, width), tmp_path, monkeypatch)
    torch.testing.assert_close(result, expected)
    assert result[0][1, 1].item() == width


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_nested_index_keeps_the_inner_broadcast_axis(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(flags, table, counts, out, block: hl.constexpr):
        for t in hl.tile(3, block_size=block):
            v = hl.full([7], 1.0)
            if flags[t.id] != 0:
                v = hl.full([8], 1.0)
            i = hl.full([t.block_size + v.size(0) - 8, 1], 0, torch.int32)
            j = hl.full([9 - v.size(0), 1], 0, torch.int32)
            k = hl.full([2, 1], 0, torch.int32)
            # Both lookups originally had i's axis, even though the
            # second lookup now has a constant logical length of two.
            a = hl.atomic_add(counts, [t.id, 0, table[i, j], j], 1)
            b = hl.atomic_add(counts, [t.id, 1, table[i, k], k], 1)
            out[t.id, 0] = (a + 1).sum(0).sum(0)
            out[t.id, 1] = (b + 1).sum(0).sum(0)
        return counts, out

    flags = torch.arange(2, dtype=torch.int32)
    args = (
        flags,
        flags.new_zeros(2, 2),
        flags.new_zeros(2, 2, 2, 2),
        flags.new_empty(2, 2),
    )
    reference = helion.kernel(update.fn, ref_mode=helion.RefMode.EAGER)
    expected = reference(*(arg.clone() for arg in args), 2)
    inputs = (*args, None)
    with cpu_render_target():
        assert not cpu_bind(update, inputs).config_spec.reduction_loops
    result = _run_lane_kernel(
        update, inputs, tmp_path, monkeypatch, helion.Config(block_sizes=[2])
    )
    torch.testing.assert_close(result, expected)


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_constant_selected_offset_keeps_its_reduction_slot(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(flags, counts, out, block: hl.constexpr):
        for t in hl.tile(13, block_size=block):
            v = hl.full([5], 1.0)
            w = hl.full([5], 1.0)
            if flags[t.id, 0] != 0:
                v = hl.full([8], 1.0)
            if flags[t.id, 1] != 0:
                w = hl.full([8], 1.0)
            # All four paths give BLOCK - 2, the original reduction dim.
            offset = (v.size(0) + w.size(0) + 2) % 3 - 2
            idx = hl.full([t.block_size + offset], 0, torch.int32)
            old = hl.atomic_add(counts, [t.id, idx], hl.full([2], 1, torch.int32))
            out[t.id] = (old + 1).sum()
        return counts, out

    flags = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=torch.int32)
    args = flags, flags.new_zeros(4, 2), flags.new_empty(4)
    reference = helion.kernel(update.fn, ref_mode=helion.RefMode.EAGER)
    expected = reference(*(arg.clone() for arg in args), 4)
    saved = helion.Config(block_sizes=[4], reduction_loops=[None])
    result = _run_lane_kernel(update, (*args, None), tmp_path, monkeypatch, saved)
    torch.testing.assert_close(result, expected)


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
@pytest.mark.parametrize("offset, gather", [(8, False), (6, False), (6, True)])
def test_decreasing_factory_preserves_saved_reduction_slots(
    tmp_path, monkeypatch, offset, gather
):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def sizes(
        flags,
        out,
        rows,
        sums,
        x,
        indices,
        aux,
        block: hl.constexpr,
        c: hl.constexpr,
        use_gather: hl.constexpr,
    ):
        for t in hl.tile(5, block_size=block):
            v = hl.full([5 if c == 8 else 6], 1.0)
            if flags[t.id] != 0:
                v = hl.full([8], 1.0)
            a = hl.full([t.block_size + c - v.size(0)], 1.0)
            out[t.id] = a.sum()
            if use_gather:
                # Gathering along BLOCK never prevented a loop over BLOCK - 2.
                aux[t] = torch.gather(x[t], 0, indices[t])
        for r in hl.grid(rows.size(0)):
            sums[r] = rows[r, :].sum()
        return out, sums, aux

    rows = torch.arange(512, dtype=torch.float32).reshape(2, 256)
    x = torch.arange(5, dtype=torch.float32)
    args = (
        torch.arange(2),
        rows.new_empty(2),
        rows,
        rows.new_empty(2),
        x,
        torch.zeros(5, dtype=torch.long),
        torch.zeros_like(x),
        None,
        offset,
        gather,
    )
    # The factory used to read v's backing width of eight. BLOCK had
    # no slot and BLOCK - 2 had one after the full slice of rows.
    slots = [32] if offset == 8 else [32, None]
    saved = helion.Config(block_sizes=[4], reduction_loops=slots)
    with cpu_render_target():
        spec = cpu_bind(sizes, args).config_spec
        assert len(spec.reduction_loops) == len(slots)
        assert spec.normalized_config(saved).reduction_loops == slots
    out, sums, aux = _run_lane_kernel(sizes, args, tmp_path, monkeypatch, saved)
    assert out.tolist() == ([7, 1] if offset == 8 else [4, 2])
    torch.testing.assert_close(sums, rows.sum(1))
    if gather:
        assert aux.tolist() == [0, 0, 0, 0, 4]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_gather_reduces_the_index_extent_without_a_scan(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def sizes(x, indices, out, counts):
        for t in hl.tile(5, block_size=4):
            idx = hl.full([t.block_size], 0, torch.int64)
            wide = torch.gather(x[t], 0, idx)
            live = torch.gather(x[t], 0, indices[t])
            out[t.id, 0] = wide.sum()
            out[t.id, 1] = live.sum()
            out[t.id, 2] = (wide + live).sum()
            j = hl.full([1], 0, torch.int64)
            out[t.id, 3] = torch.gather(x[t], 0, j.expand(t.block_size)).sum()
            out[t.id, 4] = torch.gather(x[t], 0, j.expand_as(indices[t])).sum()
            k = hl.arange(t.block_size).long() * 0
            out[t.id, 5] = torch.gather(x[t], 0, k).sum()
            hl.atomic_add(counts, [t.id, torch.gather(indices[t], 0, k)], 1)
            for r in hl.grid(2):
                chosen = wide
                if r == 1:
                    chosen = live
                out[t.id, 6 + r] = chosen.sum()
        return out, counts

    args = (
        torch.ones(5),
        torch.zeros(5, dtype=torch.long),
        torch.empty(2, 8),
        torch.zeros(2, 1, dtype=torch.int32),
    )
    reference = helion.kernel(sizes.fn, ref_mode=helion.RefMode.EAGER)
    expected = reference(*(arg.clone() for arg in args))
    result = _run_lane_kernel(sizes, args, tmp_path, monkeypatch)
    torch.testing.assert_close(result, expected)
    assert result[0][1].tolist() == [4, 1, 8, 4, 1, 4, 4, 1]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_gather_keeps_the_selected_index_length_and_slot(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def sizes(flags, x, out, block: hl.constexpr):
        for t in hl.tile(5, block_size=block):
            v = hl.full([6], 1.0)
            if flags[t.id] != 0:
                v = hl.full([8], 1.0)
            idx = hl.full([t.block_size + 6 - v.size(0)], 0, torch.int64)
            values = torch.gather(x[t], 0, idx)
            out[t.id, 0] = values.sum()
            out[t.id, 1] = values.numel()
        return out

    # The last tile has one input word and four indices reading that word.
    args = torch.tensor([1, 0]), torch.ones(5), torch.empty(2, 2), None
    saved = helion.Config(block_sizes=[4], reduction_loops=[None])
    out = _run_lane_kernel(sizes, args, tmp_path, monkeypatch, saved)
    assert out.tolist() == [[2, 2], [4, 4]]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_selected_factory_with_a_shared_backing_keeps_its_slot(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def sizes(flags, out, block: hl.constexpr):
        for t in hl.tile(5, block_size=block):
            v = hl.full([5], 1.0)
            if flags[t.id] != 0:
                v = hl.full([8], 1.0)
            # Both upper bounds are BLOCK + 4. Only b had this width
            # before the change. The other was the tile itself.
            n = v.size(0)
            a = hl.full([t.block_size + 4 * ((8 - n) // 3)], 1.0)
            b = hl.full([t.block_size + 4 * ((n - 5) // 3)], 1.0)
            out[t.id, 0] = a.sum()
            out[t.id, 1] = b.sum()
        return out

    args = torch.arange(2), torch.empty(2, 2), None
    saved = helion.Config(block_sizes=[4], reduction_loops=[None])
    out = _run_lane_kernel(sizes, args, tmp_path, monkeypatch, saved)
    assert out.tolist() == [[8, 4], [1, 8]]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_fixed_factory_on_a_shared_rounded_backing(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def sizes(flags, out, counts, block: hl.constexpr):
        for t in hl.tile(5, block_size=block):
            # Both factory APIs use the same eight-lane allocation width,
            # even for a factory traced before the selected size.
            b = torch.ones([t.block_size + 3], device=flags.device)
            v = hl.full([5], 1.0)
            if flags[t.id] != 0:
                v = hl.full([8], 1.0)
            a = hl.full([t.block_size + 8 - v.size(0)], 1.0)
            fixed = hl.full([t.block_size + 3], 1.0)
            out[t.id, 0] = a.sum()
            out[t.id, 1] = fixed.sum()
            out[t.id, 2] = b.mean()
            out[t.id, 3] = hl.cumsum(fixed, 0).sum()
            idx = hl.full([t.block_size + 3], 0, torch.int32)
            hl.atomic_add(counts, [t.id, idx], 1)
        return out, counts

    args = (
        torch.arange(2),
        torch.empty(2, 4),
        torch.zeros(2, 1, dtype=torch.int32),
        None,
    )
    out, counts = _run_lane_kernel(
        sizes, args, tmp_path, monkeypatch, helion.Config(block_sizes=[4])
    )
    assert out.tolist() == [[7, 7, 1, 28], [1, 7, 1, 28]]
    assert counts.tolist() == [[7], [7]]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_configured_sum_rounds_the_factory_and_mask_together(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def sizes(x, flags, out):
        for t in hl.tile(x.size(0)):
            v = hl.full([5], 1.0)
            if flags[t.id] != 0:
                v = hl.full([8], 1.0)
            w = hl.full([12 + t.block_size - v.size(0)], 2.0)
            out[t.id, 0] = w.mean()
            out[t.id, 1] = w.sum()
            out[t.id, 2] = w.numel()
            # Here the upper bound simplifies to the block symbol. The
            # actual size can still be one, even in a complete tile.
            a = hl.full([5 + t.block_size - v.size(0)], 1.0)
            b = hl.full([t.block_size], 1.0)
            out[t.id, 3] = a.sum()
            out[t.id, 4] = (a + b).numel()
            widened = hl.cumsum(a, 0) + b
            out[t.id, 5] = widened.sum()
            rows = hl.full([5 + t.block_size - v.size(0), 2], 1.0)
            scan = hl.associative_scan(_add_slice_length, rows, 1)
            out[t.id, 6] = scan.amax(1).amax(0)
            out[t.id, 7] = widened.mean()
            out[t.id, 8] = (hl.cumsum(hl.full([1], 1.0), 0) + b).sum()
        return out

    args = (torch.arange(9), torch.tensor([0, 1, 1]), torch.empty(3, 9))
    out = _run_lane_kernel(
        sizes, args, tmp_path, monkeypatch, helion.Config(block_sizes=[4])
    )
    assert out.tolist() == [
        [2, 22, 11, 4, 4, 14, 6, 3.5, 8],
        [2, 16, 8, 1, 4, 8, 3, 2, 8],
        [2, 16, 8, 1, 4, 2, 3, 2, 2],
    ]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_selected_block_and_scan_have_distinct_reduction_masks(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def stats(x, flags, out):
        for i in hl.tile(x.size(0), block_size=4):
            for j in hl.grid(flags.size(0)):
                v = hl.full([8], 1.0)
                if flags[j] != 0:
                    v = hl.full([6], 1.0)
                a = hl.full([i.block_size + 6 - v.size(0)], 1.0)
                b = hl.cumsum(a, 0)
                out[i.id, j, 0] = a.sum()
                out[i.id, j, 1] = a.mean()
                out[i.id, j, 2] = b.sum()
                out[i.id, j, 3] = b.mean()
                out[i.id, j, 4] = b.var(correction=0)
        return out

    args = (torch.arange(5), torch.arange(2), torch.empty(2, 2, 5))
    result = _run_lane_kernel(stats, args, tmp_path, monkeypatch)
    # A reduction clips the original block on the tail. A two-element
    # factory owns an independent axis, as does the result of the scan.
    assert result.tolist() == [
        [[2, 1, 3, 1.5, 0.25], [4, 1, 10, 2.5, 1.25]],
        [[2, 1, 3, 1.5, 0.25], [1, 1, 10, 2.5, 1.25]],
    ]
    reference = helion.kernel(stats.fn, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(result, reference(*args[:2], torch.empty_like(result)))


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_branch_selects_scan_reduction_mask(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def stats(x, flags, out):
        for t in hl.tile(5, block_size=4):
            for r in hl.grid(flags.size(0)):
                p = hl.cumsum(hl.full([t.block_size], 1.0), 0)
                total = p.sum()
                q = hl.cumsum(hl.full([t.block_size], 2.0), 0)
                live = hl.cumsum(x[t], 0, reverse=True)
                if flags[r] != 0:
                    p = hl.full([t.block_size], 2.0)
                    q = x[t]
                    live = hl.full([t], 3.0)
                # Both arms of p have block width. Only the original
                # factory takes the tile mask. q also changes width.
                out[t.id, r, 0] = p.sum() - total
                out[t.id, r, 1] = p.mean()
                out[t.id, r, 2] = p.var(correction=0)
                out[t.id, r, 3] = hl.reduce(torch.add, p, 0, other=0.0)
                out[t.id, r, 4] = q.sum()
                out[t.id, r, 5] = q.mean()
                out[t.id, r, 6] = (p + x[t]).sum()
                out[t.id, r, 7] = (p * x[t]).sum()
                # The short scan broadcasts. A live factory already
                # has values in all its lanes and keeps its mask.
                out[t.id, r, 8] = (p + live).sum()
                out[t.id, r, 9] = (p * live).sum()
        return out

    args = (
        torch.arange(1, 6, dtype=torch.float32),
        torch.arange(2),
        torch.empty(2, 2, 10),
    )
    reference = helion.kernel(stats.fn, ref_mode=helion.RefMode.EAGER)
    expected = reference(*(arg.clone() for arg in args))
    result = _run_lane_kernel(stats, args, tmp_path, monkeypatch)
    torch.testing.assert_close(result, expected)
    assert result[1, :, 0].tolist() == [0, -8]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_selected_load_beside_a_scan_in_an_index(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(x, flags, counts, table, out):
        for t in hl.tile(5, block_size=4):
            for r in hl.grid(flags.size(0)):
                p = hl.cumsum(
                    hl.full([t.block_size], 1, torch.int32), 0, dtype=torch.int32
                )
                q = hl.full([t.block_size], 0, torch.int32)
                if flags[r, 0] != 0:
                    q = x[t]
                hl.atomic_add(counts, [t.id, r, 0, p + q], 1)
                hl.atomic_add(counts, [t.id, r, 1, p + q], x[t] + 1)
                # A factory keeps its own reduction mask. A live scan
                # broadcasts its singleton and has no tile origin.
                if flags[r, 1] == 1:
                    p = hl.full([t.block_size], 2, torch.int32)
                elif flags[r, 1] == 2:
                    p = hl.cumsum(x[t], 0, dtype=torch.int32)
                idx = p + q
                if flags[r, 2] != 0:
                    idx = p * q
                hl.atomic_add(counts, [t.id, r, 2, idx], 1)
                out[t.id, r] = table[idx].sum()
        return counts, out

    flags = torch.tensor(
        [[1, 0, 0], [1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 2, 1], [1, 2, 0]],
        dtype=torch.int32,
    )
    args = (
        flags.new_ones(5),
        flags,
        flags.new_zeros(2, 6, 3, 6),
        torch.arange(6, dtype=torch.int32),
        flags.new_empty(2, 6),
    )
    reference = helion.kernel(update.fn, ref_mode=helion.RefMode.EAGER)
    expected = reference(*(arg.clone() for arg in args))
    result = _run_lane_kernel(update, args, tmp_path, monkeypatch)
    torch.testing.assert_close(result, expected)
    assert result[0][1, 0, 0].tolist() == [0, 0, 2, 1, 1, 0]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_loop_carries_scan_mask_into_indirect_loads(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def stats(x, flags, table, out):
        for t in hl.tile(x.size(0), block_size=4):
            p = hl.cumsum(hl.full([t.block_size], 1, torch.int32), 0, dtype=torch.int32)
            for r in hl.grid(flags.size(0)):
                out[t.id, r, 0] = p.sum()
                if flags[r] == 1:
                    p = hl.full([t.block_size], 2, torch.int32)
                elif flags[r] == 2:
                    p = hl.cumsum(
                        hl.full([t.block_size], 1, torch.int32), 0, dtype=torch.int32
                    )
                # p always addresses a block. The sum can clip the
                # result, and p + x[t] can clip the address too.
                out[t.id, r, 1] = table[p].sum()
                out[t.id, r, 2] = table[p + x[t]].sum()
                out[t.id, r, 3] = table[p * x[t]].sum()
            out[t.id, 0, 4] = p.sum()
        return out

    x = torch.ones(5, dtype=torch.int32)
    args = x, torch.tensor([0, 1, 0, 2]), torch.arange(6), x.new_zeros(2, 4, 5)
    reference = helion.kernel(stats.fn, ref_mode=helion.RefMode.EAGER)
    expected = reference(*(arg.clone() for arg in args))
    result = _run_lane_kernel(stats, args, tmp_path, monkeypatch)
    torch.testing.assert_close(result, expected)
    assert result[1, :, 0].tolist() == [10, 10, 2, 2]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_captured_block_scan_reduces_all_lanes(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def stats(x, out):
        for t in hl.tile(5, block_size=4):
            block = hl.full([t.block_size], 1.0)
            p = hl.cumsum(block, 0)
            live = hl.cumsum(x[t], 0)
            carry = p
            total = p.sum()
            for j in hl.grid(2):
                out[t.id, j, 0] = (p + j).sum() - total
                out[t.id, j, 1] = (p + j).mean()
                out[t.id, j, 2] = (p + j).var(correction=0)
                out[t.id, j, 3] = (live + j).sum()
                out[t.id, j, 4] = (p * block + j).sum()
                if j == 1:
                    out[t.id, j, 5] = p.sum()
                # A literal of the same width has no tile mask.
                out[t.id, j, 6] = (p * hl.full([4], 1.0) + j).sum()
                out[t.id, j, 7] = carry.sum()
                carry = carry + 1
            out[t.id, 0, 8] = carry.sum()
        return out

    args = (torch.ones(5), torch.zeros(2, 2, 9))
    reference = helion.kernel(stats.fn, ref_mode=helion.RefMode.EAGER)
    expected = reference(args[0], torch.zeros_like(args[1]))
    result = _run_lane_kernel(stats, args, tmp_path, monkeypatch)
    torch.testing.assert_close(result, expected)
    assert result[1, :, 0].tolist() == [0, 4]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_block_scan_combined_with_a_live_tile(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def stats(x, table, out):
        for t in hl.tile(x.size(0), block_size=4):
            p = hl.cumsum(hl.full([t.block_size], 1.0), 0)
            b = x[t]
            q = hl.cumsum(b, 0)
            out[t.id, 0] = (p + b).sum()
            out[t.id, 1] = (p + b).sum() - p.sum()
            out[t.id, 2] = (p * b).sum()
            out[t.id, 3] = (p + q).sum()
            out[t.id, 4] = (q * p).sum()
            out[t.id, 5] = (b + p).mean()
            out[t.id, 6] = (b + p).var(correction=0)
            out[t.id, 7] = (p + (b + 1)).sum()
            # A reverse scan has different words outside the prefix.
            suffix = hl.cumsum(b, 0, reverse=True)
            out[t.id, 8] = (suffix + p).sum()
            for j in hl.grid(2):
                out[t.id, 9 + j] = ((suffix + j) * p).mean()
            # A factory retains its values in the hidden lanes even
            # when scanning the same live view would use just one.
            ones = hl.full([t], 1.0)
            out[t.id, 11] = (p + (ones + b)).sum()
            out[t.id, 12] = (p * hl.cumsum(ones, 0, reverse=True)).sum()
            out[t.id, 13] = table[(p + b).int()].sum()
            out[t.id, 14] = table[(p * b).int()].sum()
            out[t.id, 15] = table[(p * q).int()].sum()
        return out

    args = (torch.ones(5), torch.arange(17, dtype=torch.float32), torch.empty(2, 16))
    reference = helion.kernel(stats.fn, ref_mode=helion.RefMode.EAGER)
    expected = reference(*args[:2], torch.empty_like(args[2]))
    result = _run_lane_kernel(stats, args, tmp_path, monkeypatch)
    torch.testing.assert_close(result, expected)
    # The load supplies a zero in each missing lane. Its scan stacks
    # a fresh singleton axis and broadcasts instead.
    assert result[-1, :5].tolist() == [11, 1, 1, 14, 10]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_block_scan_keeps_the_axes_of_its_slices(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def stats(x, out):
        for i, j in hl.tile(x.size(), block_size=[4, 4]):
            p = hl.cumsum(hl.full([i.block_size, j.block_size], 1.0), 0)
            b = x[i, j]
            q = hl.cumsum(b, 0, reverse=True)
            out[i.id, j.id, 0] = (p + b).sum(0).sum(0)
            out[i.id, j.id, 1] = (p * b).sum(0).sum(0)
            out[i.id, j.id, 2] = (p + q).sum(0).sum(0)
            out[i.id, j.id, 3] = (p * q).sum(0).sum(0)
            out[i.id, j.id, 4] = (p + b).mean(0).sum(0)
            out[i.id, j.id, 5] = (p + b).var(0, correction=0).sum(0)
        return out

    args = (torch.ones(5, 5), torch.empty(2, 2, 6))
    reference = helion.kernel(stats.fn, ref_mode=helion.RefMode.EAGER)
    expected = reference(args[0], torch.empty_like(args[1]))
    result = _run_lane_kernel(stats, args, tmp_path, monkeypatch)
    torch.testing.assert_close(result, expected)


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_factory_takes_a_selected_length_times_a_block(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def sizes(x, flags, out):
        for t in hl.tile(x.size(0), block_size=4):
            v = hl.full([5], 1.0, torch.float32)
            if flags[t.id] != 0:
                v = hl.full([8], 2.0, torch.float32)
            w = hl.full([v.size(0) * t.block_size], 2.0, torch.float32)
            out[t.id, 0] = w.sum()
            out[t.id, 1] = w.mean()
            out[t.id, 2] = w.numel()
            extra = torch.ones((v.size(0) + 2 * t.block_size,), device=v.device)
            out[t.id, 3] = extra.numel()
        return out

    args = (torch.arange(8), torch.arange(2), torch.zeros(2, 4))
    # Older configs rolled the reduction by default. Keep its slot,
    # with the same normalization as a literal padded range.
    saved = helion.Config(reduction_loops=[4096], reduction_fusion=False)
    out = _run_lane_kernel(sizes, args, tmp_path, monkeypatch, saved)
    assert out.tolist() == [[40, 2, 20, 13], [64, 2, 32, 16]]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_flattened_live_width_reduction(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def reduce(x, flags, custom, total, mean, short):
        for i, j in hl.tile([x.size(0), x.size(1)]):
            for r in hl.grid(flags.size(0)):
                v = hl.full([5], 1.0, torch.float32)
                if flags[r] != 0:
                    v = hl.full([8], 2.0, torch.float32)
                row = x[i, j, :] * v[None, None, :]
                custom[r, i, j] = hl.reduce(torch.add, row, dim=-1, other=0.0)
                total[r, i, j] = row.sum(-1)
                mean[r, i, j] = row.mean(-1)
            fixed = hl.full([5], 1.0, torch.float32)
            short[i, j] = (x[i, j, :] * fixed[None, None, :]).sum(-1)
        return custom, total, mean, short

    # Broadcast one column against both logical widths. The two tile
    # axes share one physical dimension in all four reductions.
    x = torch.arange(16.0).reshape(4, 4, 1)
    args = (
        x,
        torch.arange(2),
        *(torch.empty(2, 4, 4) for _ in range(3)),
        torch.empty(4, 4),
    )
    custom, total, mean, short = _run_lane_kernel(
        reduce, args, tmp_path, monkeypatch, _FLATTENED
    )
    rows = x.squeeze(-1)
    expected = torch.stack([rows * 5, rows * 16])
    torch.testing.assert_close(custom, expected)
    torch.testing.assert_close(total, expected)
    torch.testing.assert_close(mean, torch.stack([rows, rows * 2]))
    torch.testing.assert_close(short, rows * 5)


def _narrow_after_or(a, b):
    v = a | b
    # This second byte cast aliases on a singleton slice only.
    return (v.byte() | v.squeeze(0)).byte().int()


def _or_with_squeezed_int(a, b):
    v = a | b
    return (v.byte() | v.squeeze(0)).int()


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
@pytest.mark.parametrize("rows", [1, 3])
def test_scan_squeeze_promotes_by_live_slice(tmp_path, monkeypatch, rows):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scan(x, y, z, narrow):
        for i in hl.tile(x.size(0), block_size=2):
            v = x[i, :]
            y[i, :] = hl.associative_scan(_or_with_squeezed_int, v, 1)
            z[i, :] = hl.associative_scan(_where_with_vector_int, v, 1)
            narrow[i, :] = hl.associative_scan(_narrow_after_or, v, 1)
        return y, z, narrow

    x = torch.tensor([[256, 1]] * rows, dtype=torch.int32)
    args = (x, *(torch.empty_like(x) for _ in range(3)))
    y, z, narrow = _run_lane_kernel(scan, args, tmp_path, monkeypatch)
    expected = [[256, 257]] * (rows - 1) + [[256, 1]]
    assert y.tolist() == z.tolist() == expected
    assert narrow.tolist() == x.tolist()


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_singleton_tail_broadcasts_to_indexed_writes(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(x, counts, old_sizes, data, partial):
        for t in hl.tile(5, block_size=4):
            idx = hl.full([4], 0, torch.int32)
            values = x[t] + 1
            old = hl.atomic_add(counts, [idx], values)
            old_sizes[t.id] = old.numel()
            hl.atomic_add(counts, [idx + 1], values, extra_mask=hl.arange(4) % 2 == 0)
            hl.atomic_add(counts, [idx + 2], values, extra_mask=x[t] > 0)
            hl.store(data, [t.id, hl.arange(4)], values)
            block = hl.full([t.block_size], 3, torch.int32)
            hl.atomic_add(counts, [block], values)
            hl.atomic_add(partial, [t], values)
        return counts, old_sizes, data, partial

    x = torch.tensor([0, 0, 0, 0, 7], dtype=torch.int32)
    args = (
        x,
        x.new_zeros(4),
        x.new_zeros(2),
        x.new_zeros(2, 4),
        x.new_zeros(5),
    )
    counts, sizes, data, partial = _run_lane_kernel(update, args, tmp_path, monkeypatch)
    assert counts.tolist() == [36, 18, 32, 36]
    assert sizes.tolist() == [4, 4]
    assert data.tolist() == [[1] * 4, [8] * 4]
    torch.testing.assert_close(partial, x + 1)


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_factory_and_stack_indexed_effects(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(x, counts, table, out):
        for r in hl.grid(x.size(0)):
            idx = hl.full([3], 0, torch.int32)
            old = hl.atomic_add(counts, [r, idx], 1)
            v = x[r]
            derived = idx + v
            hl.atomic_add(counts, [r, derived + 1], 1)
            i = torch.stack((v, v, v))
            _unused = hl.atomic_add(counts, [r, i + 2], 1)
            hl.atomic_add(counts, [r, i + 3], 1)
            prev = hl.atomic_add(counts, [r, i + 4], 0)
            if old.numel() == 3:
                out[r, 0] = old.numel()
            else:
                out[r, 0] = -1
            out[r, 1] = old.size(0) - derived.numel()
            out[r, 2] = prev.amin()
            out[r, 3] = (old.reshape(old.numel()) + 1).sum()
            out[r, 4] = hl.load(table, [r, i]).sum()
            hl.store(table, [r, i], 7)
            for _ in hl.grid(1):
                out[r, 5] = prev.shape[0]
                out[r, 6] = len(derived)
            out[r, 7] = old.view(1, old.size(0)).squeeze(0).amin()
        return counts, table, out

    args = (
        torch.zeros(2, dtype=torch.int32),
        torch.full((2, 5), 7, dtype=torch.int32),
        torch.full((2, 1), 5, dtype=torch.int32),
        torch.zeros(2, 8, dtype=torch.int32),
    )
    counts, table, out = _run_lane_kernel(update, args, tmp_path, monkeypatch)
    assert counts.tolist() == [[10, 10, 10, 10, 7]] * 2
    assert table.tolist() == [[7]] * 2
    assert out.tolist() == [[3, 0, 7, 27, 15, 3, 3, 7]] * 2


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_multidimensional_atomic_keeps_surviving_axes(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(counts, out):
        for r in hl.grid(counts.size(0)):
            index = torch.zeros([3, 5], device=counts.device, dtype=torch.int32)
            old = hl.atomic_add(counts, [r, index], 1)
            out[r, 0] = old.numel()
            out[r, 1] = old.amin(1).amin(0)
            out[r, 2] = old.sum(1).sum(0)
        return counts, out

    args = (
        torch.full((2, 2), 7, dtype=torch.int32),
        torch.zeros(2, 3, dtype=torch.int32),
    )
    counts, out = _run_lane_kernel(update, args, tmp_path, monkeypatch)
    assert counts.tolist() == [[22, 7]] * 2
    assert out.tolist() == [[15, 7, sum(range(7, 22))]] * 2


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_statistics_count_the_lanes_of_the_taken_branch(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def stats(x, out):
        for r in hl.grid(x.size(0)):
            v = hl.full([5], 2.0, torch.float32)
            if x[r, 0] == 0:
                v = hl.full([8], 3.0, torch.float32)
            out[r, 0] = v.mean()
            variance, mean = torch.var_mean(v)
            out[r, 1] = mean
            out[r, 2] = variance
            out[r, 3] = hl.reduce(torch.add, v, dim=0, other=0.0)
            out[r, 4] = v.view(v.size(0), -1).numel() - 8
        return out

    args = (torch.tensor([[1.0], [0.0]]), torch.empty(2, 5))
    out = _run_lane_kernel(stats, args, tmp_path, monkeypatch)
    torch.testing.assert_close(
        out, torch.tensor([[2.0, 2.0, 0.0, 10.0, -3.0], [3.0, 3.0, 0.0, 24.0, 0.0]])
    )


def _factory_counts(v):
    return v.nelement() + v.shape[0] + len(v) + int(v.numel())


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_factory_size_spellings(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def sizes(x, out):
        for r in hl.grid(x.size(0)):
            v = hl.zeros([3], dtype=x.dtype)
            # The type pass can fold these tests before device tracing.
            if v.nelement() == 3:
                out[r, 0] = getattr(v, "shape")[0]  # noqa: B009
            else:
                out[r, 0] = -1
            if getattr(v, "shape", ())[0] == 3:
                out[r, 1] = v.nelement()
            else:
                out[r, 1] = -1

            # Both lengths use four lanes. A concrete ATen size query
            # must not specialize the symbol shared by the other reads.
            if x[r] != 0:
                v = hl.zeros([4], dtype=x.dtype)
            count = getattr(v, "nelement", None)
            out[r, 2] = count()
            out[r, 3] = torch.Tensor.nelement(v)
            out[r, 4] = torch.numel(input=v)
            out[r, 5] = getattr(v, "size")(0)  # noqa: B009
            out[r, 6] = v.__len__()
            out[r, 7] = v.nbytes
            out[r, 8] = torch.ops.aten.size.int(self=v, dim=0)
            out[r, 9] = torch.ops.aten.numel.default(v)
            out[r, 10] = _factory_counts(v)
        return out

    x = torch.arange(2, dtype=torch.int32)
    out = _run_lane_kernel(sizes, (x, x.new_zeros(2, 11)), tmp_path, monkeypatch)
    assert out.tolist() == [[3, 3, *([n] * 5), 4 * n, n, n, 4 * n] for n in (3, 4)]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_a_view_of_a_factory_has_its_declared_shape_at_both_passes(
    tmp_path, monkeypatch
):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def sizes(out):
        for r in hl.grid(out.size(0)):
            v = hl.zeros([3], dtype=torch.float32)
            if v[:, None].size(0) == 3:
                out[r, 0] = 1
            else:
                out[r, 0] = 2
            u = hl.zeros([1, 5], dtype=torch.float32)
            out[r, 1] = u.expand(3, -1).numel()
            out[r, 2] = v.unsqueeze(0).permute(1, 0).size(0)
            out[r, 3] = torch.stack((v, v), dim=1).numel()
            out[r, 4] = v.view(v.size(0), -1).numel()
            out[r, 5] = (u.expand(3, -1) + 1).mean(0).sum()
            out[r, 6] = (v.reshape(-1, v.size(0)) + 1).sum(1).sum(0)
        return out

    out = _run_lane_kernel(sizes, (torch.empty(2, 7),), tmp_path, monkeypatch)
    torch.testing.assert_close(
        out, torch.tensor([[1.0, 15.0, 3.0, 6.0, 3.0, 5.0, 3.0]] * 2)
    )


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_expanded_index_masks_the_new_axis(tmp_path, monkeypatch):
    # No reduction over 3 here. Its reduction block would hide a missing mask.
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(counts, sizes):
        for r in hl.grid(counts.size(0)):
            idx = hl.full([1], 0, torch.int32).expand(3)
            old = hl.atomic_add(counts, [r, idx], 1)
            sizes[r] = old.numel()
        return counts, sizes

    args = (torch.zeros(2, 2, dtype=torch.int32), torch.zeros(2, dtype=torch.int32))
    counts, sizes = _run_lane_kernel(update, args, tmp_path, monkeypatch)
    assert counts.tolist() == [[3, 0]] * 2
    assert sizes.tolist() == [3, 3]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_full_block_scan_and_tile_range_on_a_singleton_tail(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scan(x, out, partial):
        for t in hl.tile(x.size(0), block_size=4):
            ones = hl.full([t.block_size], 1, torch.int32)
            hl.store(out, [t.id, hl.arange(4)], hl.cumsum(ones, 0))
            # As an index this range still takes the tile's mask.
            idx = t.begin + hl.arange(t.block_size)
            hl.store(partial, [0, idx], x[t] + 1)
            hl.store(partial, [1, idx + ones - 1], x[t] + 1)
        return out, partial

    args = (
        torch.arange(5),
        torch.empty(2, 4, dtype=torch.int64),
        torch.full((2, 8), -7),
    )
    out, partial = _run_lane_kernel(scan, args, tmp_path, monkeypatch)
    assert out.tolist() == [[1, 2, 3, 4]] * 2
    assert partial.tolist() == [[1, 2, 3, 4, 5, -7, -7, -7]] * 2


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
@pytest.mark.parametrize("columns", [1, 6])
def test_a_whole_singleton_tile_stores_to_every_column(tmp_path, monkeypatch, columns):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def store(r, v, simple, indexed, repeated):
        for t in hl.tile(r.size(0), block_size=8):
            c = r[t]
            a = hl.arange(simple.size(1))
            hl.store(simple, [0, a], v[t])
            hl.store(indexed, [c, a], v[t])
            hl.store(repeated, [c, c, a], v[t])
        return simple, indexed, repeated

    args = (
        torch.tensor([0]),
        torch.tensor([7.0]),
        torch.zeros(1, columns),
        torch.zeros(1, columns),
        torch.zeros(1, 1, columns),
    )
    for out in _run_lane_kernel(store, args, tmp_path, monkeypatch):
        torch.testing.assert_close(out, torch.full_like(out, 7.0))


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_reductions_keep_the_remaining_logical_shape(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def stats(out):
        for r in hl.grid(out.size(0)):
            v = hl.full([3, 5], 1.0, torch.float32)
            if v.sum(1).numel() == 3:
                out[r, 0] = v.sum(1).numel()
            else:
                out[r, 0] = -1
            out[r, 1] = v.mean(-1).sum()
            out[r, 2] = v.sum(1, keepdim=True).size(0)
            out[r, 3] = hl.reduce(torch.add, v, dim=1, other=0.0).numel()
            out[r, 4] = torch.var_mean(v, dim=1)[1].sum()
            out[r, 5] = v.reshape(-1, v.size(1)).numel()
        return out

    out = _run_lane_kernel(stats, (torch.empty(2, 6),), tmp_path, monkeypatch)
    assert out.tolist() == [[3.0, 3.0, 3.0, 3.0, 3.0, 15.0]] * 2


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_multiple_branch_outputs_feed_a_scan_and_an_index(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(x, out, counts):
        for r in hl.grid(x.size(0)):
            a = hl.full([5], 1, torch.int32)
            b = hl.full([5], 2, torch.int32)
            if x[r] == 0:
                a = hl.full([8], 2, torch.int32)
                b = hl.full([8], 3, torch.int32)
            v = a + b
            suffix = hl.cumsum(v, 0, reverse=True, dtype=torch.int32)
            old = hl.atomic_add(counts, [r, v], 1)
            out[r, 0] = suffix.sum()
            if old.numel() == 5:
                out[r, 1] = -old.numel()
            else:
                out[r, 1] = old.numel()
            for _ in hl.grid(1):
                out[r, 2] = v.numel()
                out[r, 3] = v.sum()
                out[r, 4] = v.float().mean()
        return out, counts

    args = (torch.arange(2), torch.zeros(2, 5), torch.zeros(2, 6, dtype=torch.int32))
    out, counts = _run_lane_kernel(update, args, tmp_path, monkeypatch)
    assert out.tolist() == [[180.0, 8.0, 8.0, 40.0, 5.0], [45.0, -5.0, 5.0, 15.0, 3.0]]
    assert counts.tolist() == [[0, 0, 0, 0, 0, 8], [0, 0, 0, 5, 0, 0]]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_a_loop_carries_the_live_size_even_with_zero_trips(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def sizes(steps, out):
        for r in hl.grid(steps.size(0)):
            v = hl.full([5], 1, torch.int32)
            for i in hl.grid(steps[r]):
                out[r, i, 0] = v.view(v.numel(), -1).numel()
                out[r, i, 1] = v.sum()
                out[r, i, 2] = v.float().mean()
                v = hl.full([8], 2, torch.int32)
            out[r, 2, 0] = v.size(0)
            out[r, 2, 1] = v.sum()
            out[r, 2, 2] = v.float().mean()
            other = torch.zeros((3, v.size(0)), device=v.device)
            out[r, 3, 0] = other.numel()
            out[r, 3, 1] = (other + 1).sum(1).sum(0)
            out[r, 3, 2] = other.size(1)
        return out

    args = (torch.arange(3), torch.zeros(3, 4, 3))
    out = _run_lane_kernel(sizes, args, tmp_path, monkeypatch)
    empty, short, full = [0.0, 0.0, 0.0], [5.0, 5.0, 1.0], [8.0, 16.0, 2.0]
    assert out.tolist() == [
        [empty, empty, short, [15, 15, 5]],
        [short, empty, full, [24, 24, 8]],
        [short, full, full, [24, 24, 8]],
    ]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets compiled Triton helpers")
def test_a_while_loop_carries_two_branch_selected_sizes(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def sizes(steps, out):
        for r in hl.grid(steps.size(0)):
            a = hl.full([5], 1.0, torch.float32)
            b = hl.full([5], 2.0, torch.float32)
            i = hl.full([], 0, torch.int32)
            while i < 3:
                v = a + b
                out[r, i, 0] = v.numel()
                out[r, i, 1] = v.sum()
                out[r, i, 2] = v.mean()
                if i == steps[r]:
                    a = hl.full([8], 2.0, torch.float32)
                    b = hl.full([8], 3.0, torch.float32)
                i = i + 1
        return out

    args = (torch.arange(2), torch.zeros(2, 3, 3))
    out = _run_lane_kernel(sizes, args, tmp_path, monkeypatch)
    short, full = [5.0, 15.0, 3.0], [8.0, 40.0, 5.0]
    assert out.tolist() == [[short, full, full], [short, short, full]]


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("inspects generated code")
@pytest.mark.parametrize("backend", ["tileir", "gluon"])
def test_shared_triton_codegen_preserves_index_and_value_widths(monkeypatch, backend):
    if backend == "gluon" and not gluon_api_available():
        pytest.skip("Gluon requires Triton >= 3.8")
    if backend == "tileir":
        monkeypatch.setenv("ENABLE_TILE", "1")

    @helion.kernel(backend=backend, static_shapes=True, autotune_effort="none")
    def update(x, counts):
        for t in hl.tile(x.size(0), block_size=4):
            idx = hl.full([3], 0, torch.int32)
            hl.atomic_add(counts, [idx], 1)
            hl.atomic_add(counts, [hl.full([4], 1, torch.int32)], x[t] + 1)
        return counts

    args = (torch.arange(5, dtype=torch.int32), torch.zeros(2, dtype=torch.int32))
    with gluon_cpu_codegen() if backend == "gluon" else cpu_render_target():
        bound = cpu_bind(update, args)
        code = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    assert "tl.arange(0, 4) < 3" in code
    assert "tl.gather(" in code


@onlyBackends(["triton"])
@helion._testing.skipIfRefEager("interprets implicit tile placement")
def test_implicit_tile_axis_precedes_a_repeated_size(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def rows(x, bias, out):
        for i, j in hl.tile(x.size(), block_size=[4, 4]):
            out[i, j] = x[i, j] + bias[i]
        return out

    x = torch.ones(4, 4)
    bias = torch.arange(4.0)
    out = _run_lane_kernel(rows, (x, bias, torch.empty_like(x)), tmp_path, monkeypatch)
    torch.testing.assert_close(out, x + bias[:, None])
