"""CPU codegen coverage for CuTe vector loads with a gathered row coordinate,
and for gathers of computed values across the lanes of a warp."""

from __future__ import annotations

import ast
import functools
import math
from types import ModuleType
from typing import cast

import numpy as np
import pytest
import torch

import helion
from helion._compiler.cute.handler_ops import may_be_signed_integer_extremum
from helion._compiler.cute.lane_functions import MAX_GRID_POINTS
from helion._testing import DEVICE
from helion._testing import import_example
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_thread_simulator import execute_pointwise_thread_program
import helion.language as hl

pytestmark = pytest.mark.cpu_only

embedding = import_example("embedding").embedding


def _generate(kernel: object, args: tuple[object, ...], **config: object) -> str:
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        return bound.to_code(helion.Config.from_dict(config))


def _device_function(module: ast.Module) -> ast.FunctionDef:
    """The innermost generated function that owns the vectorized lane loop."""
    found = None
    for node in ast.walk(module):
        if isinstance(node, ast.FunctionDef) and any(
            isinstance(child, ast.For)
            and isinstance(child.target, ast.Name)
            and child.target.id.startswith("vec_lane_")
            for child in ast.walk(node)
        ):
            found = node
    assert found is not None, ast.unparse(module)
    return found


def _vector_loop(function: ast.FunctionDef) -> ast.For:
    """The constexpr V-loop of the vectorized lane."""
    loops = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id.startswith("vec_lane_")
        and isinstance(node.iter, ast.Call)
        and ast.unparse(node.iter.func) == "cutlass.range_constexpr"
    ]
    assert len(loops) == 1, ast.unparse(function)
    return loops[0]


def _statements_above(function: ast.FunctionDef, vloop: ast.For) -> list[ast.stmt]:
    """Statements that run before the V-loop, from the kernel body inwards.

    The gathered index is bound wherever the lane-loop placement leaves it:
    before the outer lane loop when it does not depend on the lane, or inside
    that loop above the V-loop.
    """

    def walk(body: list[ast.stmt]) -> list[ast.stmt] | None:
        for index, stmt in enumerate(body):
            if stmt is vloop:
                return list(body[:index])
            if isinstance(stmt, ast.For):
                inner = walk(stmt.body)
                if inner is not None:
                    return [*body[:index], *inner]
        return None

    above = walk(function.body)
    assert above is not None, "the V-loop has no enclosing lane loop"
    return above


def _load_calls(node: ast.AST) -> list[ast.Call]:
    return [
        call
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and (
            (isinstance(call.func, ast.Attribute) and call.func.attr == "load")
            or ast.unparse(call.func) == "cute.arch.load"
        )
    ]


def _packet_loads(node: ast.AST) -> list[ast.Call]:
    return [
        call
        for call in _load_calls(node)
        if ast.unparse(call.func) == "cute.arch.load"
        and len(call.args) > 1
        and "ir.VectorType.get(" in ast.unparse(call.args[1])
    ]


@pytest.mark.parametrize(
    ("dtype", "vec_width", "carrier", "zero"),
    [
        (torch.float32, 4, "cutlass.Uint32", "cutlass.Float32(0)"),
        (torch.bfloat16, 8, "cutlass.Uint16", "cutlass.BFloat16(0)"),
    ],
)
@skipUnlessBackends(["cute"])
def test_gathered_row_load_is_one_packet_per_row(
    dtype: torch.dtype, vec_width: int, carrier: str, zero: str
) -> None:
    kernel = helion.kernel(
        embedding.fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    # 35 lookups in 4-row tiles leave a partial row tile (an outer row mask)
    # on top of the gathered index bound; 256 columns over 256 // V threads
    # give every thread exactly one V-wide packet.
    code = _generate(
        kernel,
        (torch.zeros((7, 5), dtype=torch.int32), torch.empty((48, 256), dtype=dtype)),
        block_sizes=[4, 256],
        num_threads=[0, 256 // vec_width],
        cute_vector_widths=[1, vec_width],
    )
    function = _device_function(ast.parse(code))
    vloop = _vector_loop(function)
    assert ast.unparse(vloop.iter) == f"cutlass.range_constexpr({vec_width})"
    above = _statements_above(function, vloop)
    # Exactly one packet load of the gathered row sits above the V-loop ...
    packets = [call for stmt in above for call in _packet_loads(stmt)]
    assert len(packets) == 1, code
    (packet,) = packets
    assert (
        ast.unparse(packet.args[1])
        == f"ir.VectorType.get([{vec_width}], {carrier}.mlir_type)"
    )
    pointer = packet.args[0]
    assert "weight.iterator" in ast.unparse(pointer)
    # ... fed by the gathered index, which is loaded once per row (also above
    # the V-loop) rather than once per element.
    index_loads = [
        stmt
        for stmt in above
        if isinstance(stmt, ast.Assign)
        and any(call is not packet for call in _load_calls(stmt))
    ]
    assert len(index_loads) == 1, code
    (index_stmt,) = index_loads
    assert isinstance(index_stmt.targets[0], ast.Name)
    index_name = index_stmt.targets[0].id
    # The packet pointer is guarded: the row bound and the row-tile mask select
    # an in-bounds anchor for masked threads instead of reading out of range,
    # and the gathered row is part of the loaded address.
    assert isinstance(pointer, ast.IfExp), ast.unparse(pointer)
    assert index_name in ast.unparse(pointer.body)
    assert index_name in ast.unparse(pointer.test)
    assert "mask_0" in ast.unparse(pointer.test)
    assert "weight.iterator" in ast.unparse(pointer.orelse)
    # The V-loop only extracts lanes: no scalar weight or index loads remain,
    # and the per-element mask gate still zeroes masked values.
    assert not _load_calls(vloop), ast.unparse(vloop)
    assert f"else {zero}" in ast.unparse(vloop)
    assert "weight.iterator" not in ast.unparse(vloop)
    assert ast.unparse(function).count("weight.iterator") == 2


@skipUnlessBackends(["cute"])
def test_lane_varying_gather_keeps_scalar_loads() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def gather_along_lanes(perm: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        rows, cols = weight.size()
        out = torch.empty_like(weight)
        for tile_r, tile_c in hl.tile([rows, cols]):
            out[tile_r, tile_c] = weight[tile_r, perm[tile_c]]
        return out

    code = _generate(
        gather_along_lanes,
        (torch.zeros((256,), dtype=torch.int32), torch.empty((32, 256))),
        block_sizes=[4, 256],
        num_threads=[0, 64],
        cute_vector_widths=[1, 4],
    )
    function = _device_function(ast.parse(code))
    vloop = _vector_loop(function)
    # A gather along the contiguous lane dimension is not one contiguous
    # packet: the weight load stays a per-element scalar load inside the
    # V-loop while the contiguous store keeps its packet.
    assert not any(
        "weight.iterator" in ast.unparse(call) for call in _packet_loads(function)
    )
    weight_loads = [
        call for call in _load_calls(vloop) if "weight.iterator" in ast.unparse(call)
    ]
    assert len(weight_loads) == 1, code
    assert "_cute_store_u32_vec(" in ast.unparse(function)


@skipUnlessBackends(["cute"])
def test_row_mask_predicates_the_whole_packet() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def scale_rows(x: torch.Tensor) -> torch.Tensor:
        rows, cols = x.size()
        out = torch.empty_like(x)
        for tile_r, tile_c in hl.tile([rows, cols]):
            out[tile_r, tile_c] = x[tile_r, tile_c] * 2.0
        return out

    # 35 rows in 4-row tiles: the row mask is uniform across the V lanes, so
    # it guards the packet pointer rather than forcing scalar loads.
    code = _generate(
        scale_rows,
        (torch.empty((35, 256)),),
        block_sizes=[4, 256],
        num_threads=[0, 64],
        cute_vector_widths=[1, 4],
    )
    function = _device_function(ast.parse(code))
    vloop = _vector_loop(function)
    packets = [
        call for call in _packet_loads(function) if "x.iterator" in ast.unparse(call)
    ]
    assert len(packets) == 1, code
    pointer = packets[0].args[0]
    assert isinstance(pointer, ast.IfExp), ast.unparse(pointer)
    assert "mask_0" in ast.unparse(pointer.test)
    assert not _load_calls(vloop), ast.unparse(vloop)
    # The product only reaches the store, guarded by the same row mask: a
    # masked-off lane is never written, so it needs no zero
    # (``store_only_loads``).
    assert "else cutlass.Float32(0)" not in ast.unparse(vloop)


@skipUnlessBackends(["cute"])
def test_row_mask_keeps_the_packet_zero_for_an_atomic() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def scale_and_add_rows(
        x: torch.Tensor, acc: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, cols = x.size()
        out = torch.empty_like(x)
        for tile_r, tile_c in hl.tile([rows, cols]):
            scaled = x[tile_r, tile_c] * 2.0
            out[tile_r, tile_c] = scaled
            hl.atomic_add(acc, [tile_r, tile_c], scaled)
        return out, acc

    # ``scale_rows`` with the product also added atomically, a consumer
    # ``store_only_loads`` does not model: the packet's masked-off lanes keep
    # their zero.
    code = _generate(
        scale_and_add_rows,
        (torch.empty((35, 256)), torch.zeros((35, 256))),
        block_sizes=[4, 256],
        num_threads=[0, 64],
        cute_vector_widths=[1, 4],
    )
    function = _device_function(ast.parse(code))
    vloop = _vector_loop(function)
    packets = [
        call for call in _packet_loads(function) if "x.iterator" in ast.unparse(call)
    ]
    assert len(packets) == 1, code
    pointer = packets[0].args[0]
    assert isinstance(pointer, ast.IfExp), ast.unparse(pointer)
    assert "mask_0" in ast.unparse(pointer.test)
    assert "else cutlass.Float32(0)" in ast.unparse(vloop)


@pytest.mark.parametrize(
    ("leading", "shape"),
    [
        pytest.param(True, (4, 4, 8), id="leading"),
        pytest.param(False, (4, 8, 2), id="trailing"),
        pytest.param(False, (4, 8, 1), id="out-of-bounds-singleton"),
    ],
)
@skipIfRefEager("checks the generated CuTe gather")
@skipUnlessBackends(["cute"])
def test_gather_rejects_direct_scalar_source_index(
    leading: bool, shape: tuple[int, int, int]
) -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def gather_plane(
        x: torch.Tensor, ids: torch.Tensor, plane: torch.Tensor, leading: hl.constexpr
    ) -> torch.Tensor:
        out = torch.empty_like(ids, dtype=x.dtype)
        for tm, tn in hl.tile(ids.shape):
            if leading:
                source = x[plane, tm, tn]
            else:
                source = x[tm, tn, plane]
            out[tm, tn] = torch.gather(source, 0, ids[tm, tn])
        return out

    ids = torch.zeros((4, 8), dtype=torch.long)
    args = torch.ones(shape), ids, torch.tensor(1), leading
    with pytest.raises(
        helion.exc.BackendUnsupported, match="unmasked rectangular load"
    ):
        _generate(gather_plane, args, block_sizes=[4, 8])


@pytest.mark.parametrize(("dim", "plane"), [(0, False), (-1, True)])
@skipIfRefEager("executes the generated CUDA thread program on CPU")
@skipUnlessBackends(["cute"])
def test_gather_addresses_the_selected_lane_of_each_rectangular_tile(
    dim: int, plane: bool
) -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def gather(x, ids, dim: hl.constexpr, plane: hl.constexpr):
        out = torch.empty_like(ids, dtype=x.dtype)
        for m, n in hl.tile(ids.shape):
            if plane:
                tile = x[1, m, n]
            else:
                tile = x[m, n]
            out[m, n] = torch.gather(tile, dim, ids[m, n])
        return out

    # Four tiles with distinct origins. The last row and column tiles have
    # masked lanes; a valid index within the loaded tile can select one.
    source = 1 + torch.arange(77, dtype=torch.float32).reshape(7, 11)
    x = torch.stack((source + 1000, source)) if plane else source
    ids = torch.empty_like(source, dtype=torch.long)
    expected = torch.empty_like(source)
    bm, bn = 4, 8
    for m in range(0, 7, bm):
        for n in range(0, 11, bn):
            part = source[m : m + bm, n : n + bn]
            h, w = part.shape
            padded = torch.zeros(bm, bn)
            padded[:h, :w] = part
            selected = (torch.arange(h * w).view(h, w) * 3 + 1) % padded.shape[dim]
            ids[m : m + bm, n : n + bn] = selected
            expected[m : m + bm, n : n + bn] = torch.gather(padded, dim, selected)
    args = (x, ids, dim, plane)
    code = _generate(gather, args, block_sizes=[bm, bn])
    got, _ = execute_pointwise_thread_program(code, args)
    torch.testing.assert_close(got, expected)


@pytest.mark.parametrize(
    "form",
    ["scalar_alias", "loaded_singleton", "explicit_mask", "correlated", "shifted"],
)
@skipIfRefEager("checks the CuTe source replay contract")
@skipUnlessBackends(["cute"])
def test_gather_rejects_sources_without_rectangular_coordinates(form: str) -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def gather(x, ids, plane, form: hl.constexpr):
        out = torch.empty_like(ids, dtype=x.dtype)
        for m, n in hl.tile(ids.shape):
            if form == "scalar_alias":
                p = plane
                tile = x[m, n, p]
            elif form == "loaded_singleton":
                tile = x[m, n, plane[()]]
            elif form == "explicit_mask":
                tile = hl.load(x, [m, n], extra_mask=m.index[:, None] >= 2)
            elif form == "correlated":
                idx = ids[m, n] + 1
                tile = x[idx, idx]
            else:
                tile = x[m.index + 1, n]
            out[m, n] = torch.gather(tile, 0, ids[m, n])
        return out

    shape = (4, 8, 1) if form in ("scalar_alias", "loaded_singleton") else (8, 8)
    args = (
        torch.ones(shape),
        torch.zeros((4, 8), dtype=torch.int64),
        torch.tensor(1),
        form,
    )
    with pytest.raises(
        helion.exc.BackendUnsupported, match="unmasked rectangular load"
    ):
        _generate(gather, args, block_sizes=[4, 8])


@skipIfRefEager("checks CuTe gathers from full slices")
@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("form", ["grid_plane", "full_other_axis", "two_full_slices"])
def test_gather_preserves_grid_planes_and_other_full_axes(form: str) -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def grid_plane(x, ids):
        out = torch.empty_like(x)
        for i in hl.grid(x.size(0)):
            out[i, :] = torch.gather(x[i, :], -1, ids[i, :])
        return out

    @helion.kernel(backend="cute", static_shapes=True)
    def full_other_axis(x, ids):
        out = torch.empty_like(x)
        for m in hl.tile(ids.size(0), block_size=2):
            out[m, :] = torch.gather(x[m, :], 0, ids[m, :])
        return out

    @helion.kernel(backend="cute", static_shapes=True)
    def two_full_slices(x, ids):
        out = torch.empty_like(x)
        for m in hl.tile(ids.size(0)):
            out[m, :, :] = torch.gather(x[m, :, :], 2, ids[m, :, :])
        return out

    kernel, shape, blocks = {
        "grid_plane": (grid_plane, (2, 4), []),
        "full_other_axis": (full_other_axis, (2, 4), []),
        "two_full_slices": (two_full_slices, (2, 4, 8), [2]),
    }[form]
    x = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    ids = torch.zeros_like(x, dtype=torch.int64)
    code = _generate(kernel, (x, ids), block_sizes=blocks)
    got, _ = execute_pointwise_thread_program(code, (x, ids))
    torch.testing.assert_close(
        got, torch.gather(x, 0 if form == "full_other_axis" else -1, ids)
    )


@skipIfRefEager("executes the ordinary CuTe gather fallback")
@skipUnlessBackends(["cute"])
def test_gather_from_a_full_iota_keeps_its_grid_plane() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def gather(x, ids):
        out = torch.empty_like(x)
        for row in hl.grid(x.size(0)):
            lane = hl.arange(x.size(1))
            out[row, lane] = torch.gather(x[row, lane], 0, ids[row, lane])
        return out

    x = torch.arange(130, dtype=torch.int32).reshape(2, 65)
    ids = (torch.arange(130).reshape(2, 65) * 3 + 5) % 65
    code = _generate(
        gather, (x, ids), block_sizes=[], cute_fragment_bounded_gather=False
    )
    got, _ = execute_pointwise_thread_program(code, (x, ids))
    torch.testing.assert_close(got, x.gather(1, ids))


@pytest.mark.parametrize("form", ["masked", "shifted"])
@skipIfRefEager("checks the CuTe source replay contract")
@skipUnlessBackends(["cute"])
def test_gather_requires_one_full_unmasked_iota(form: str) -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def gather(x, ids, form: hl.constexpr):
        out = torch.empty_like(ids, dtype=x.dtype)
        for row in hl.grid(out.size(0)):
            lane = hl.arange(out.size(1))
            if form == "masked":
                source = hl.load(x, [row, lane], extra_mask=lane != 1)
            else:
                source = x[row, lane + 1]
            out[row, lane] = torch.gather(source, 0, ids[row, lane])
        return out

    x = torch.ones(8, 8)
    ids = torch.zeros((2, 8), dtype=torch.int64)
    with pytest.raises(
        helion.exc.BackendUnsupported, match="unmasked rectangular load"
    ):
        _generate(
            gather, (x, ids, form), block_sizes=[], cute_fragment_bounded_gather=False
        )


@pytest.mark.parametrize("form", ["literal", "configured", "dynamic"])
@skipIfRefEager("executes the ordinary CuTe gather fallback")
@skipUnlessBackends(["cute"])
def test_gather_bounds_a_prefix_iota(form: str) -> None:
    @helion.kernel(backend="cute", static_shapes=False)
    def configured(x, ids):
        out = torch.empty_like(ids, dtype=x.dtype)
        for tile in hl.tile(ids.size(0)):
            lane = hl.arange(tile.block_size)
            out[tile] = torch.gather(x[lane], 0, ids[tile])
        return out

    @helion.kernel(backend="cute", static_shapes=False)
    def gather(x, ids, form: hl.constexpr):
        out = torch.empty_like(ids, dtype=x.dtype)
        for _row in hl.grid(1):
            if form == "literal":
                lane = hl.arange(4)
            else:
                lane = hl.arange(ids[:].size(0))
            out[lane] = torch.gather(x[lane], 0, ids[lane])
        return out

    x = 10 + torch.arange(8, dtype=torch.int32)
    ids = (
        torch.tensor([3, 0, 4, -1, 2])
        if form == "dynamic"
        else torch.tensor([3, 0, 4, -1])
    )
    width = ids.numel()
    if form == "dynamic":
        ids[1] = width  # Below the physical storage size and the padded block size.
    args = (x, ids) if form == "configured" else (x, ids, form)
    code = _generate(
        configured if form == "configured" else gather,
        args,
        block_sizes=[4] if form == "configured" else [],
        cute_fragment_bounded_gather=False,
    )
    got, _ = execute_pointwise_thread_program(code, args)
    torch.testing.assert_close(got, torch.where((ids >= 0) & (ids < width), x[ids], 0))


@skipIfRefEager("checks the CuTe source replay contract")
@skipUnlessBackends(["cute"])
def test_gather_rejects_correlated_identity_iotas() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def gather(x, ids):
        out = torch.empty_like(x)
        for _row in hl.grid(1):
            lane = hl.arange(8)
            out[:, :] = torch.gather(x[lane, lane], 0, ids[:, :])
        return out

    args = torch.ones(8, 8), torch.zeros(8, 8, dtype=torch.int64)
    with pytest.raises(helion.exc.BackendUnsupported):
        _generate(gather, args, block_sizes=[], cute_fragment_bounded_gather=False)


@skipIfRefEager("executes a CuTe gather on a nonzero tile")
@skipUnlessBackends(["cute"])
def test_gather_keeps_a_singleton_slice_separate_from_its_tile() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def gather(x, ids):
        out = torch.empty((1,), device=x.device, dtype=x.dtype)
        for col in hl.tile(4, 5, block_size=4):
            value = torch.gather(x[:, col], 1, ids[:, col])
            out[col.index - 4] = value.squeeze(0)
        return out

    x = torch.arange(5, dtype=torch.float32).reshape(1, 5)
    args = (x, torch.zeros_like(x, dtype=torch.int64))
    code = _generate(gather, args, block_sizes=[])
    got, _ = execute_pointwise_thread_program(code, args)
    torch.testing.assert_close(got, x[0, 4:])


@skipIfRefEager("checks CuTe gather replay of per-row masks")
@skipUnlessBackends(["cute"])
def test_gather_rejects_jagged_source() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def gather(x, lengths, ids):
        out = torch.empty_like(x)
        for m in hl.tile(lengths.size(0)):
            row_length = lengths[m]
            for n in hl.jagged_tile(row_length):
                out[m, n] = torch.gather(x[m, n], 1, ids[m, n])
        return out

    args = (
        torch.ones(2, 4),
        torch.tensor([1, 4]),
        torch.full((2, 4), 3, dtype=torch.int64),
    )
    with pytest.raises(
        helion.exc.BackendUnsupported, match="unmasked rectangular load"
    ):
        _generate(gather, args, block_sizes=[2, 4])


@skipIfRefEager("executes the generated gather with literal tile bounds")
@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("lo", [2**63 - 4, -8, -2])
def test_gather_compares_the_literal_tile_stop_without_wrapping(lo: int) -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def gather(x, ids, out, lo: hl.constexpr, hi: hl.constexpr):
        for tile in hl.tile(lo, hi, block_size=4):
            value = torch.gather(x[tile], 0, ids[tile])
            out[tile.index - tile.begin] = value
        return out

    class SignedCarrier(np.int64):
        def ir_value(self) -> np.int64:
            return self

    args = (torch.tensor([7.0]), torch.tensor([3]), torch.full((4,), -1.0), lo, lo + 4)
    code = _generate(gather, args, block_sizes=[])
    # Python's integers are unbounded, but CuTe coerces a plain RHS of 2**63
    # to signed INT64_MIN. Do not let CPU replay hide that native comparison.
    assert not any(
        isinstance(node, ast.Compare)
        and any(
            isinstance(rhs, ast.Constant) and rhs.value == 2**63
            for rhs in node.comparators
        )
        for node in ast.walk(ast.parse(code))
    )
    with np.errstate(over="ignore"):
        out, _ = execute_pointwise_thread_program(code, args, int64=SignedCarrier)
    torch.testing.assert_close(out, torch.full((4,), 7.0))


@pytest.mark.parametrize(
    ("size", "dtype", "constant"),
    [
        (1, torch.int32, False),
        (4, torch.int32, False),
        (4, torch.int32, True),
        (1, torch.uint32, False),
    ],
)
@skipIfRefEager("checks the generated gather's physical bounds")
@skipUnlessBackends(["cute"])
def test_gather_negative_origin_masks_the_selected_lane(size, dtype, constant):
    @helion.kernel(backend="cute", index_dtype=dtype)
    def gather(x, ids, lower, upper, out, literal: hl.constexpr):
        for row in hl.grid(1):
            lo = -1 if literal else lower[0]
            hi = 1 if literal else upper[0]
            for tile in hl.tile(lo, hi, block_size=4):
                lane = tile.index - tile.begin
                out[row, lane] = torch.gather(x[tile], 0, ids[lane])
        return out

    # Give the original x[tile] load backing at -1, distinct from the values
    # the gather can reach. ID 1 selects x[0]; ID 3 is outside this tile,
    # even when broadcasting x[0] or when its absolute index 2 fits in x.
    x = torch.arange(6, 7 + size, dtype=torch.int32)[1:]
    out = torch.full((1, 4), -73, dtype=torch.int32)
    # With unsigned index storage both saved bounds can carry negative bits.
    bounds = torch.tensor((-3, -1) if dtype == torch.uint32 else (-1, 1))
    bounds = bounds.to(torch.int32)
    args = (x, torch.tensor([1, 3, 0, 0]), bounds[:1], bounds[1:], out, constant)
    source = _generate(gather, args, block_sizes=[])
    with np.errstate(over="ignore"):
        result, _ = execute_pointwise_thread_program(
            source, args, int32=np.int32, int64=np.int64, expected_writes=2
        )
    assert result.tolist() == [[7, 0, -73, -73]]


@skipIfRefEager("executes the generated gather with signed 64-bit arithmetic")
@skipUnlessBackends(["cute"])
def test_gather_padded_lane_does_not_wrap_on_a_broadcast_source() -> None:
    @helion.kernel(backend="cute")
    def gather(x, ids, lo, hi):
        out = torch.empty_like(x)
        for tile in hl.tile(lo, hi, block_size=4):
            value = torch.gather(x[tile], 0, ids[tile])
            out[tile.index - tile.begin] = value
        return out

    args = (torch.tensor([7.0]), torch.tensor([0]), 2**63 - 2, 2**63 - 1)
    code = _generate(gather, args, block_sizes=[])
    # Lane 0 is live. Lane 2 is padding, and its absolute coordinate would
    # wrap to INT64_MIN before the broadcast rewrites the address to zero.
    for lane, expected in ((0, 7.0), (2, 0.0)):
        args[1].fill_(lane)
        with np.errstate(over="ignore"):
            out, _ = execute_pointwise_thread_program(code, args, int64=np.int64)
        assert out.item() == expected


@skipIfRefEager("checks the native nested device-loop counter")
@skipUnlessBackends(["cute"])
def test_nested_gather_requires_representable_absolute_bounds() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def gather(x, ids, out, lo: hl.constexpr, hi: hl.constexpr):
        for row in hl.grid(2):
            for tile in hl.tile(lo, hi, block_size=4):
                out[row, tile.index - tile.begin] = torch.gather(
                    x[row, tile], 0, ids[row, tile]
                )
        return out

    tensors = (torch.tensor([[7.0], [9.0]]), torch.tensor([[0], [3]]))
    for lo in (2**63 - 4, 2**31 - 4, -(2**31) - 6):
        args = (*tensors, torch.full((2, 4), -1.0), lo, lo + 4)
        with pytest.raises(
            helion.exc.BackendUnsupported, match="must fit signed Int32"
        ):
            _generate(gather, args, block_sizes=[])

    for lo in (-8, 8):
        args = (*tensors, torch.full((2, 4), -1.0), lo, lo + 4)
        code = _generate(gather, args, block_sizes=[])
        assert "trap;" not in code
        result, _ = execute_pointwise_thread_program(code, args)
        torch.testing.assert_close(result, tensors[0].expand(2, 4))


@skipIfRefEager("checks a dynamic range before the native device loop")
@skipUnlessBackends(["cute"])
def test_nested_gather_checks_dynamic_bounds_before_the_loop() -> None:
    @helion.kernel(backend="cute")
    def gather(x, ids, out, lo, hi):
        for row in hl.grid(2):
            for tile in hl.tile(lo, hi, block_size=4):
                out[row, tile.index - tile.begin] = torch.gather(
                    x[tile, row], 0, ids[tile, row]
                )
        return out

    x = (10 + torch.arange(16, dtype=torch.float32)).reshape(8, 2)
    ids = torch.tensor([[3, 0], [1, 2], [2, 1], [0, 3]] * 2)
    out = torch.empty((2, 4))
    code = _generate(gather, (x, ids, out, 0, 4), block_sizes=[])
    for lo in (0, 4):
        got, _ = execute_pointwise_thread_program(code, (x, ids, out, lo, lo + 4))
        torch.testing.assert_close(
            got, torch.gather(x[lo : lo + 4], 0, ids[lo : lo + 4]).T
        )

    # A narrowed exclusive end can make range empty: the trap must run before it.
    device = next(
        node for node in ast.parse(code).body if isinstance(node, ast.FunctionDef)
    )
    guard = next(
        node
        for node in device.body
        if isinstance(node, ast.If) and "trap;" in ast.unparse(node)
    )
    loop = next(node for node in device.body if isinstance(node, ast.For))
    assert guard.lineno < loop.lineno
    predicate = compile(ast.Expression(guard.test), "<nested-range>", "eval")
    for lo, hi in ((2**31 - 4, 2**31), (-(2**31) - 4, -(2**31))):
        assert eval(predicate, {"lo": lo, "hi": hi})


@skipIfRefEager("checks the narrowed step of a nested grid")
@skipUnlessBackends(["cute"])
def test_nested_grid_rejects_an_unrepresentable_step() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def stepped(out, step: hl.constexpr):
        for row in hl.grid(2):
            for col in hl.grid(0, 4, step=step):
                out[row, col] = 1
        return out

    with pytest.raises(helion.exc.BackendUnsupported, match="must fit signed Int32"):
        _generate(stepped, (torch.empty(2, 4), 2**32 + 1), block_sizes=[])


def _embedding_rows_and_sums(
    ids: torch.Tensor, table: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty(
        [ids.size(0), table.size(1)], dtype=table.dtype, device=table.device
    )
    sums = torch.empty([ids.size(0)], dtype=torch.float32, device=table.device)
    for tile_b in hl.tile(ids.size(0)):
        rows = table[ids[tile_b], :]
        out[tile_b, :] = rows
        sums[tile_b] = rows.to(torch.float32).sum(-1)
    return out, sums


@skipUnlessBackends(["cute"])
def test_gathered_rows_stored_beside_their_sum_store_a_lane_each() -> None:
    # The rows a lookup gathers, stored whole beside a sum over them (GPT-2's
    # embeddings returned beside the LayerNorm of their sum): the sum's
    # threads hold the row, and each stores its own elements. Copying the
    # whole row in every lane repeated the copy once per element.
    kernel = helion.kernel(
        _embedding_rows_and_sums,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    ids = torch.randint(0, 100, (35,), dtype=torch.int64)
    table = torch.randn(100, 256, dtype=torch.bfloat16)
    code = _generate(kernel, (ids, table), block_sizes=[2])
    assert "slice_idx" not in code, code


@pytest.mark.cuda
@skipUnlessBackends(["cute"])
@skipIfNotCUDA()
def test_cuda_gathered_rows_stored_beside_their_sum_match_eager() -> None:
    kernel = helion.kernel(
        _embedding_rows_and_sums,
        backend="cute",
        static_shapes=True,
        config=helion.Config(block_sizes=[2]),
    )
    ids = torch.randint(0, 100, (35,), dtype=torch.int64, device=DEVICE)
    table = torch.randn(100, 256, dtype=torch.bfloat16, device=DEVICE)
    out, sums = kernel(ids, table)
    torch.testing.assert_close(out, table[ids])
    torch.testing.assert_close(sums, table[ids].float().sum(-1), rtol=1e-4, atol=1e-3)


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ref_mode=helion.RefMode.OFF,
)
def _gather_computed_warp(
    x: torch.Tensor, row_width: hl.constexpr, mode: hl.constexpr
) -> torch.Tensor:
    out = torch.empty((x.size(0), x.size(1)), dtype=x.dtype, device=x.device)
    begin = 32 if mode == "offset" else 0
    width = cast("int", row_width)
    for lane, row in hl.tile(
        [begin, 0], [begin + width, x.size(0)], block_size=[width, None]
    ):
        v = x[row, lane.index - begin] ^ 0x12345678
        if mode == "unbounded":
            ix = v.to(torch.int64)
        else:
            hop = 32 if mode == "out_of_range" else 13
            ix = ((lane.index ^ hop)[None, :]).expand_as(v).to(torch.int64)
        if mode == "nested":
            if (row.begin // 4) % 2 == 0:
                shuffled = torch.gather(v, 1, ix)
            else:
                shuffled = v
        else:
            shuffled = torch.gather(v, 1, ix)
        if mode == "masked_consumer":
            shuffled = torch.where(v > 0, shuffled, 0)
        if mode == "broadcast":
            # The singleton result takes lane zero's selected bit pattern.
            ix0 = hl.zeros([row, 1], dtype=torch.int64)
            shuffled = torch.gather(shuffled + 0, 1, ix0).expand_as(shuffled)
        out[row, lane.index - begin] = shuffled
    return out


@pytest.mark.parametrize("rows", [1, 4])
def test_computed_warp_gather_uses_per_lane_registers(rows: int) -> None:
    x = torch.empty(9, 32, dtype=torch.int32)
    code = _generate(_gather_computed_warp, (x, 32, "broadcast"), block_sizes=[rows])
    assert code.count("cute.arch.shuffle_sync(") == 2
    assert "mask_and_clamp=31" in code


@pytest.mark.parametrize(
    ("width", "mode"),
    [
        (16, "permutation"),
        (32, "offset"),
        (32, "unbounded"),
        (32, "out_of_range"),
        (32, "nested"),
    ],
)
def test_unproved_computed_register_gather_is_refused(width: int, mode: str) -> None:
    with pytest.raises(helion.exc.BackendUnsupported, match="torch.gather input"):
        _generate(
            _gather_computed_warp,
            (torch.empty(9, width, dtype=torch.int32), width, mode),
            block_sizes=[4],
        )


def test_register_gather_requires_a_lane_tile_from_zero() -> None:
    # Over [32, 64) the lane's tile index is no position in the 32 lanes.
    @helion.kernel(backend="cute", static_shapes=True, ref_mode=helion.RefMode.OFF)
    def upper_half(x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        for lane, row in hl.tile([32, 0], [64, x.size(0)], block_size=[32, 4]):
            v = x[row, lane] ^ 0x12345678
            ix = (lane.index ^ 13)[None, :].expand_as(v).to(torch.int64)
            out[row, lane] = torch.gather(v, 1, ix)
        return out

    with pytest.raises(helion.exc.BackendUnsupported, match="torch.gather input"):
        _generate(upper_half, (torch.empty(9, 64, dtype=torch.int32),))


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ref_mode=helion.RefMode.OFF,
)
def _gather_fp32_by_lane_index(x: torch.Tensor, form: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    # Two tiles of 32 let the lane's index be expanded along either dim.
    for lane, row in hl.tile([32, x.size(0)], block_size=[32, 32]):
        v = x[row, lane] * 2.0
        index = lane.index.to(torch.int64)
        if form == "lane":
            ix = index[None, :]
        elif form == "row_subscript":
            ix = index[:, None]
        elif form == "row_on_the_lane_dim":
            ix = row.index.to(torch.int64)[None, :]
        elif form == "constant_row_block":
            ix = hl.full([1, row.block_size], 3, dtype=torch.int64)
        elif form == "constant_lane_tile":
            ix = hl.full([lane, 1], 3, dtype=torch.int64)
        else:
            ix = index.unsqueeze(-1)
        out[row, lane] = torch.gather(v, 1, ix.expand_as(v))
    return out


@pytest.mark.parametrize(
    "form", ["lane", "row_subscript", "row_unsqueeze", "row_on_the_lane_dim"]
)
def test_computed_fp32_gather_follows_the_dim_of_the_lane_index(form: str) -> None:
    # Expanded along the row dim, the lane's index selects v[r, r] for row r
    # in eager; a shuffle by the lane's own index would read v[r, c].  The
    # row's index along the lane's dim selects v[r, c] in eager, and a
    # shuffle by each thread's row index would read v[r, r].
    x = torch.empty(32, 32, dtype=torch.float32)
    if form != "lane":
        with pytest.raises(helion.exc.BackendUnsupported, match="torch.gather input"):
            _generate(_gather_fp32_by_lane_index, (x, form))
        return
    code = _generate(_gather_fp32_by_lane_index, (x, form))
    assert code.count("cute.arch.shuffle_sync(") == 1


@pytest.mark.parametrize("form", ["constant_row_block", "constant_lane_tile"])
def test_constant_gather_index_of_a_tile_sized_dim_still_compiles(form: str) -> None:
    # A constant varies along none of its dims, even one whose size is a
    # tile's: each index was one shuffle before lane functions were
    # evaluated, and still is.
    x = torch.arange(32 * 32, dtype=torch.float32).reshape(32, 32)
    code = _generate(_gather_fp32_by_lane_index, (x, form))
    assert code.count("cute.arch.shuffle_sync(") == 1
    out, _ = execute_pointwise_thread_program(code, (x, form))
    assert torch.equal(out, (x * 2.0)[:, 3:4].expand(32, 32))


def test_register_gather_requires_one_element_per_physical_x_lane() -> None:
    @helion.kernel(backend="cute", static_shapes=True, ref_mode=helion.RefMode.OFF)
    def split_warp(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x.size(0), 32), device=x.device, dtype=x.dtype)
        width = hl.register_block_size(1, 32)
        for lane, row in hl.tile([32, x.size(0)], block_size=[width, 4]):
            v = x[row, lane] ^ 0x12345678
            ix = (lane.index ^ 13)[None, :].expand_as(v).to(torch.int64)
            out[row, lane] = torch.gather(v, 1, ix)
        return out

    with pytest.raises(helion.exc.BackendUnsupported, match="torch.gather input"):
        _generate(
            split_warp,
            (torch.empty(9, 32, dtype=torch.int32),),
            block_sizes=[32],
            num_threads=[16],
        )


def test_register_gather_declines_warp_uniform_writes() -> None:
    @helion.kernel(backend="cute", static_shapes=True, ref_mode=helion.RefMode.OFF)
    def repeated_row(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for lane, row in hl.tile([32, x.size(0)], block_size=[32, 4]):
            v = x[row][:, None] + hl.full([row, lane], 1, dtype=torch.int32)
            ix = hl.zeros([row, 1], dtype=torch.int64)
            chosen = torch.gather(v, 1, ix)
            out[row] = chosen.reshape(row.block_size)
        return out

    with pytest.raises(helion.exc.BackendUnsupported, match="torch.gather input"):
        _generate(repeated_row, (torch.empty(12, dtype=torch.int32),), block_sizes=[])


def test_register_gather_declines_a_warp_uniform_atomic() -> None:
    @helion.kernel(backend="cute", static_shapes=True, ref_mode=helion.RefMode.OFF)
    def count_rows(x: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for lane, row in hl.tile([32, x.size(0)], block_size=[32, 4]):
            v = x[row, lane] ^ 0x12345678
            ix = (lane.index ^ 3)[None, :].expand_as(v).to(torch.int64)
            out[row, lane] = torch.gather(v, 1, ix)
            hl.atomic_add(counts, [row], 1)
        return out

    with pytest.raises(helion.exc.BackendUnsupported, match="torch.gather input"):
        _generate(
            count_rows,
            (
                torch.empty(12, 32, dtype=torch.int32),
                torch.zeros(12, dtype=torch.int32),
            ),
            block_sizes=[],
        )


def _gather_wide(x: torch.Tensor) -> torch.Tensor:
    table = torch.arange(4 * 512, dtype=torch.int32, device=x.device).reshape(4, 512)
    out = torch.empty((4, 32), dtype=x.dtype, device=x.device)
    for lane, row in hl.tile([32, 4], block_size=[32, 4]):
        v = table[row, lane.index * 16] + 1
        ix = (lane.index ^ 13)[None, :].expand_as(v).to(torch.int64)
        out[row, lane] = torch.gather(v, 1, ix)
    return out


@functools.cache
def _render_gather_wide(index_dtype: torch.dtype) -> str:
    kernel = helion.kernel(
        _gather_wide,
        backend="cute",
        static_shapes=True,
        ref_mode=helion.RefMode.OFF,
        index_dtype=index_dtype,
    )
    args = (torch.empty(1, 32, dtype=torch.int32),)
    return _generate(kernel, args, block_sizes=[])


@pytest.mark.parametrize(
    "dtype",
    [
        torch.int32,
        torch.int64,
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.uint16,
        torch.uint32,
        torch.uint64,
    ],
    ids=str,
)
def test_computed_register_gather_refuses_an_unsigned_32_or_64_bit_index_type(
    dtype: torch.dtype,
) -> None:
    # The gathered values come from the column lane * 16 of a table that the
    # kernel allocates, wider than its input. An 8- or 16-bit index type
    # gives that column an Int32 coordinate, as int32 does, and the kernel
    # compiles to its int32 code. Under uint32 and uint64 the coordinates
    # are unsigned, and the kernel keeps the refusal it had before this
    # gather existed.
    if dtype in (torch.uint32, torch.uint64):
        with pytest.raises(helion.exc.BackendUnsupported, match="torch.gather input"):
            _render_gather_wide(dtype)
        return
    code = _render_gather_wide(dtype)
    assert code.count("cute.arch.shuffle_sync(") == 1
    if dtype not in (torch.int32, torch.int64):
        assert code == _render_gather_wide(torch.int32)


def test_computed_warp_gather_precedes_a_masked_consumer() -> None:
    x = torch.empty(9, 32, dtype=torch.int32)
    source = _generate(
        _gather_computed_warp, (x, 32, "masked_consumer"), block_sizes=[4]
    )
    device = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    # A partially masked consumer must not predicate participation in shfl.sync.
    calls = [
        stmt
        for stmt in device.body
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.value, ast.Call)
        and ast.unparse(stmt.value.func) == "cute.arch.shuffle_sync"
    ]
    assert len(calls) == 1


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ref_mode=helion.RefMode.OFF,
)
def _warp_gather_beside_an_integer_extremum(
    x: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    out = torch.empty_like(x)
    for lane, row in hl.tile([32, x.size(0)], block_size=[32, None]):
        v = x[row, lane]
        ix = (lane.index ^ 13)[None, :].expand_as(v).to(torch.int64)
        if form == "unkeyed_chain":
            # Form 2 of KNOWN_GAPS.md, ptxas-signed-extrema-chains.
            inner = torch.maximum(-v, -(v * 2))
            moved = inner + (v - v)
            out[row, lane] = torch.gather(torch.maximum(moved, -(v + 1)), 1, ix)
        else:
            # The peak of a block scale, combined with another lane's peak.
            peak = v & 32767
            out[row, lane] = torch.maximum(peak, torch.gather(peak, 1, ix))
    return out


@pytest.mark.parametrize("form", ["unkeyed_chain", "lane_peak"])
def test_computed_warp_gather_compiles_beside_a_signed_integer_extremum(
    form: str,
) -> None:
    """Unlike the bounded gathers that a tile's index makes provable
    (``fragment_context._fragment_logical_shape``), a gather from warp
    registers is not refused in a kernel that may take a signed-integer
    extremum: ported kernels combine Int32 maxima across lanes with it
    ("lane_peak").  It also compiles the gather of a chain that the backend
    does not key ("unkeyed_chain"), which reads the chain's wrong elements
    (KNOWN_GAPS.md, ptxas-signed-extrema-chains)."""
    x = torch.empty(9, 32, dtype=torch.int32)
    with mock_cuda_unavailable():
        bound = cpu_bind(_warp_gather_beside_an_integer_extremum, (x, form))
        assert any(
            may_be_signed_integer_extremum(node)
            for graph in bound.host_function.device_ir.graphs
            for node in graph.graph.nodes
        )
        code = bound.to_code(helion.Config(block_sizes=[4]))
    assert code.count("cute.arch.shuffle_sync(") == 1


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("mode", ["permutation", "broadcast"])
def test_computed_warp_gather_keeps_row_lane_and_bits(mode: str) -> None:
    # Distinct Int32 words, so that each gathered word names its source lane
    # and row (INT32_MIN and a NaN pattern among the inputs; the kernel XORs
    # them before the shuffle). There are two full four-row blocks and a
    # final block with one live row.
    x = torch.arange(9 * 32, device=DEVICE, dtype=torch.int32).reshape(9, 32)
    x[1, 3] = -2147483648
    x[8, 11] = 0x7FC12345
    indices = torch.arange(32, device=DEVICE) ^ 13
    wanted = (x ^ 0x12345678)[:, indices]
    if mode == "broadcast":
        wanted = wanted[:, :1].expand_as(wanted)
    bound = _gather_computed_warp.bind((x, 32, mode))
    config = helion.Config(block_sizes=[4])
    assert "cute.arch.shuffle_sync(" in bound.to_code(config)
    bound.set_config(config)
    assert torch.equal(bound(x, 32, mode), wanted)


def _gather_by_lane_function(x: torch.Tensor, form: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    for lane, row in hl.tile([32, x.size(0)], block_size=[32, None]):
        c = lane.index
        r = row.index
        v = x[row, lane] ^ 0x12345678
        if form == "octet":
            ix = (c % 8)[None, :]
        elif form == "leader":
            ix = (c - c % 8)[None, :]
        elif form == "row_pairs":
            # A warp-uniform term of the row beside a function of the lane.
            ix = 2 * (r % 16)[:, None] + ((c % 8) // 4)[None, :]
        elif form == "negative_remainder":
            # PyTorch's remainder takes the divisor's sign: 24 for lane 0.
            ix = ((c - 8) % 32)[None, :]
        elif form == "negative_floor":
            # Floor division gives -1 at every lane, so this is the lane;
            # truncating division would give lane + 1, past the warp.
            ix = (c + (c - 32) // 32 + 1)[None, :]
        elif form == "logical":
            # Logical operations of integer operands: 0, 8, 16 or 24.
            ix = (
                torch.logical_and(c, c - 3).to(torch.int64) * 16
                + torch.logical_or(c % 4, c % 8).to(torch.int64) * 8
            )[None, :]
        elif form == "truth":
            # A negation of integers and a conversion to bool: 8 to 23. The
            # opposite of either would leave the warp.
            ix = (
                c
                + 16 * torch.logical_not(c // 24).to(torch.int64)
                - 16 * (c // 8).to(torch.bool).to(torch.int64)
            )[None, :]
        elif form == "reversed":
            ix = (31 - c)[None, :]
        elif form == "past_the_warp":
            ix = (c + 1)[None, :]
        elif form == "doubled":
            ix = (c * 2)[None, :]
        elif form == "below_zero":
            ix = (c - 1)[None, :]
        elif form == "row_past_the_warp":
            ix = (r % 64)[:, None] + 0 * c[None, :]
        elif form == "data":
            ix = v & 31
        elif form == "narrow_wrap":
            # Inside the coordinates, but the int8 product wraps from lane 16
            # on, where eager reads lane // 2 + 16.
            ix = (c.to(torch.int8) * 8 // 16 % 32)[None, :]
        elif form == "narrow_number":
            # Eager divides by int8(200) == -56: lane 1 reads lane -55.
            ix = (c.to(torch.int8) % 200)[None, :]
        elif form == "narrow_zero_dim":
            # A 0-d tensor converts to the int8 of the other operand too.
            ix = (c.to(torch.int8) % hl.full([], 200, dtype=torch.int32))[None, :]
        elif form == "bool_fill":
            # True filled into int64 is 1, so eager reads lane - 2.
            ix = (~hl.full([1, 32], True, dtype=torch.int64)).to(torch.int32)
            ix = ix + c[None, :]
        elif form == "outside_int64_mask":
            ix = (c & 0xFFFFFFFFFFFFFFFF)[None, :]
        elif form == "outside_int64_bound":
            ix = (c < 2**63).to(torch.int64)[None, :]
        elif form == "wide_number":
            # With int64 coordinates the number fits them but not the
            # int32 compare: eager compares with 5, from lane 5 on 40 + c.
            ix = ((c.to(torch.int32) >= 2**32 + 5).to(torch.int64) * 40 + c)[None, :]
        elif form.startswith("int64_min"):
            # INT64_MIN // -1 overflows int64 (the CuTe code's
            # `arith.floordivsi` is undefined there), and so does
            # -INT64_MIN: an operand of magnitude 2**63 is refused.  So it is
            # for `%`, conservatively: INT64_MIN % -1 is 0 in eager and in
            # the CuTe code's `python_mod`.
            low = hl.full([1, 32], -(2**63), dtype=torch.int64)
            if form == "int64_min":
                ix = ((-(2**63) + 0 * c.to(torch.int64)) // -1 % 32 + c)[None, :]
            elif form == "int64_min_remainder":
                ix = low % -1 + c[None, :]
            else:
                ix = ((-low) < 0).to(torch.int64) * c[None, :]
        # Forms the gather admitted before it evaluated lane functions:
        # constants of a shape that no tile has, a dim kept by an expand.
        elif form == "constant_row":
            ix = hl.full([1, 32], 3, dtype=torch.int64)
        elif form == "zeros_row":
            ix = hl.zeros([1, 32], dtype=torch.int64)
        elif form == "constant_vector":
            ix = (hl.full([32], 7, dtype=torch.int32) ^ 5)[None, :]
        elif form == "constant_widened":
            ix = hl.full([1, 1], 9, dtype=torch.int64).expand(1, 32)
        elif form == "kept_dims":
            ix = (c ^ 3)[None, :].expand(-1, -1)
        else:
            # Exactly the lane, but the Int32 product wraps (to -2**31 at
            # lane 1) in eager and in the CuTe code alike, giving -1 there.
            ix = (c * 65536 * 32768 // 32768 // 65536)[None, :]
        out[row, lane] = torch.gather(v, 1, ix.expand_as(v).to(torch.int64))
    return out


_lane_function_gather = helion.kernel(
    _gather_by_lane_function,
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ref_mode=helion.RefMode.OFF,
)
_LANE_FUNCTION_FORMS = [
    "octet",
    "leader",
    "row_pairs",
    "negative_remainder",
    "negative_floor",
    "logical",
    "truth",
    "reversed",
]


def _distinct_words(rows: int, device: object = "cpu") -> torch.Tensor:
    """Int32 words that name their row and lane, INT32_MIN and a NaN pattern
    among them."""
    x = torch.arange(rows * 32, device=device, dtype=torch.int32).reshape(rows, 32)
    x = x * 40503 - 2**30
    x[1, 3] = -(2**31)
    x[rows - 1, 11] = 0x7FC12345
    return x


def _shuffles(code: str) -> list[ast.Call]:
    device = next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    return [
        node
        for node in ast.walk(device)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "cute.arch.shuffle_sync"
    ]


@functools.cache
def _render_lane_function_gather(form: str, rows: int) -> str:
    x = torch.empty(rows, 32, dtype=torch.int32)
    return _generate(_lane_function_gather, (x, form), block_sizes=[4])


@pytest.mark.parametrize("form", _LANE_FUNCTION_FORMS)
def test_lane_function_gather_is_one_shuffle(form: str) -> None:
    shuffles = _shuffles(_render_lane_function_gather(form, 9))
    assert len(shuffles) == 1
    # The lane each thread reads is the index it computes, not a constant.
    (index,) = shuffles[0].args[1:]
    assert isinstance(index, ast.Call) and isinstance(index.args[0], ast.Name)


@pytest.mark.parametrize("form", _LANE_FUNCTION_FORMS)
def test_lane_function_gather_matches_eager_on_the_thread_model(form: str) -> None:
    # The CuTe code, run warp by warp on the CPU with its shuffles, against
    # the kernel's Python run by reference mode.  The thread model computes
    # `%` (`_cute_python_mod`) and `//` with Python's floor semantics, which
    # the device code's correction of `remsi` and `arith.floordivsi` give;
    # test_cuda_lane_function_gather_matches_eager covers that lowering.
    x = _distinct_words(9)
    reference = helion.kernel(
        _gather_by_lane_function,
        backend="cute",
        static_shapes=True,
        ref_mode=helion.RefMode.EAGER,
    )
    out, launches = execute_pointwise_thread_program(
        _render_lane_function_gather(form, 9), (x, form)
    )
    assert launches == [(32, 4, 1)]
    assert torch.equal(out, reference(x, form))


# Each form pins its own refusal: an index outside [0, 32) found by the
# lane bounds (past the warp, doubled, below zero) or only at later rows (the
# row's term); an operand with no value (a loaded value); a wrap of an Int32
# or an int8 intermediate, of a Python number or a 0-d tensor converted to
# the operation's dtype, or of a bool fill; an integer past int64 in a mask
# and in a bound.
@pytest.mark.parametrize(
    "form",
    [
        "past_the_warp",
        "doubled",
        "below_zero",
        "row_past_the_warp",
        "data",
        "wrapped",
        "narrow_wrap",
        "narrow_number",
        "narrow_zero_dim",
        "bool_fill",
        "outside_int64_mask",
        "outside_int64_bound",
    ],
)
def test_lane_function_gather_is_refused_outside_the_warp_or_without_value(
    form: str,
) -> None:
    # 64 rows: the row's remainder by 64 reaches lanes past 31.
    with pytest.raises(helion.exc.BackendUnsupported, match="torch.gather input"):
        _render_lane_function_gather(form, 64)


_SHUFFLES_IN_BRANCHES = """
def _helion_shuffles(out, divergent):
    x, _, _ = cute.arch.thread_idx()
    if divergent and x % 2 == 1:
        v = cute.arch.shuffle_sync(x, 1, mask=4294967295, mask_and_clamp=31)
    else:
        v = cute.arch.shuffle_sync(x, 31, mask=4294967295, mask_and_clamp=31)
    (out.iterator + x).store(v)


def shuffles(out, divergent):
    _default_cute_launcher(_helion_shuffles, (1,), out, divergent, block=(32, 1, 1))
    return out
"""


@pytest.mark.parametrize("divergent", [False, True])
def test_thread_model_requires_every_lane_at_the_same_shuffle(divergent: bool) -> None:
    # Odd and even lanes at two shuffles of the source reach neither
    # together; the thread model does not pair them as one.
    out = torch.zeros(32, dtype=torch.int64)
    if divergent:
        with pytest.raises(AssertionError, match="not every lane of a complete warp"):
            execute_pointwise_thread_program(_SHUFFLES_IN_BRANCHES, (out, True))
        return
    got, launches = execute_pointwise_thread_program(
        _SHUFFLES_IN_BRANCHES, (out, False)
    )
    assert launches == [(32, 1, 1)]
    assert torch.equal(got, torch.full((32,), 31, dtype=torch.int64))


_KEPT_INDEX_FORMS = [
    "constant_row",
    "zeros_row",
    "constant_vector",
    "constant_widened",
    "kept_dims",
]


@pytest.mark.parametrize("form", _KEPT_INDEX_FORMS)
def test_constant_and_kept_gather_indices_still_compile(form: str) -> None:
    # A constant varies along none of its dims, of whatever size, and an
    # expand that keeps a dim (-1) keeps its tile; each was one shuffle
    # before lane functions were evaluated, and still is.
    code = _render_lane_function_gather(form, 9)
    assert len(_shuffles(code)) == 1
    x = _distinct_words(9)
    reference = helion.kernel(
        _gather_by_lane_function,
        backend="cute",
        static_shapes=True,
        ref_mode=helion.RefMode.EAGER,
    )
    out, _ = execute_pointwise_thread_program(code, (x, form))
    assert torch.equal(out, reference(x, form))


@pytest.mark.parametrize(
    "form", ["int64_min", "int64_min_remainder", "int64_min_negated", "wide_number"]
)
def test_gather_index_beyond_int64_or_its_dtype_is_refused(form: str) -> None:
    # With int64 coordinates, INT64_MIN fits the coordinate type; its
    # magnitude does not fit int64, and the evaluation refuses it.  So does
    # a number that fits the coordinates but not its operation's int32.
    kernel = helion.kernel(
        _gather_by_lane_function,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ref_mode=helion.RefMode.OFF,
        index_dtype=torch.int64,
    )
    x = torch.empty(9, 32, dtype=torch.int32)
    with pytest.raises(helion.exc.BackendUnsupported, match="torch.gather input"):
        _generate(kernel, (x, form), block_sizes=[4])


def test_row_dependent_gather_index_is_refused_past_the_evaluated_rows() -> None:
    # The row's terms are evaluated at every row of the row tile (at most
    # 65,536 rows); an index of the lane alone needs no row.
    rows = MAX_GRID_POINTS // 32 + 1
    assert _render_lane_function_gather("leader", rows).count("shuffle_sync(") == 1
    with pytest.raises(helion.exc.BackendUnsupported, match="torch.gather input"):
        _render_lane_function_gather("row_pairs", rows)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("form", _LANE_FUNCTION_FORMS)
def test_cuda_lane_function_gather_matches_eager(form: str) -> None:
    x = _distinct_words(9, DEVICE)
    lanes = torch.arange(32, device=DEVICE)
    rows = torch.arange(9, device=DEVICE)[:, None]
    wanted_index = {
        "octet": lanes % 8,
        "leader": lanes - lanes % 8,
        "row_pairs": 2 * (rows % 16) + (lanes % 8) // 4,
        "negative_remainder": (lanes - 8) % 32,
        "negative_floor": lanes,
        "logical": ((lanes != 0) & (lanes != 3)) * 16 + (lanes % 8 != 0) * 8,
        "truth": lanes + 16 * (lanes // 24 == 0) - 16 * (lanes // 8 != 0),
        "reversed": 31 - lanes,
    }[form]
    wanted = torch.gather(x ^ 0x12345678, 1, wanted_index.expand(9, 32))
    bound = _lane_function_gather.bind((x, form))
    config = helion.Config(block_sizes=[4])
    assert bound.to_code(config).count("cute.arch.shuffle_sync(") == 1
    bound.set_config(config)
    assert torch.equal(bound(x, form), wanted)


def _lane_chosen_stores(x: torch.Tensor, form: hl.constexpr) -> torch.Tensor:
    rows = x.size(0)
    one_column = ("row_scalars", "leaders", "shared_leader", "constant_column")
    if form == "row_pairs":
        size = ((rows + 1) // 2, 32)
    elif form in ("two_stores", "matrix_overlap"):
        size = (rows, 64)
    elif form == "tile_twice":
        size = (4 * rows, 32)
    elif form in ("constant_dim", "cartesian"):
        size = (rows, 32, 1)
    else:
        size = (4 * rows, 1 if form in one_column else 8)
    out = torch.empty(size, dtype=x.dtype, device=x.device)
    halves = out.view(torch.int16) if form == "two_element_sizes" else out
    for lane, row in hl.tile([32, rows], block_size=[32, None]):
        c = lane.index
        r = row.index[:, None]
        v = x[row, lane] ^ 0x12345678
        w = torch.gather(v, 1, (c ^ 5)[None, :].expand_as(v).to(torch.int64))
        group = (c // 8)[None, :]
        slot = (c % 8)[None, :]
        if form == "slots":
            # One lane per (row, slot): four rows of eight slots per warp.
            hl.store(out, [r + group * rows, slot], w)
        elif form == "row_scalars":
            hl.store(out, [r + c[None, :] * rows, 0], w, extra_mask=c[None, :] < 4)
        elif form == "leaders":
            hl.store(out, [r + group * rows, 0], w, extra_mask=slot == 0)
        elif form == "row_pairs":
            # An exact mask of the row makes the halved rows one-to-one.
            hl.store(out, [r // 2, c[None, :]], w, extra_mask=r % 2 == 0)
        elif form == "two_stores":
            out[row, lane] = v
            hl.store(out, [r, 32 + (c ^ 3)[None, :]], w)
        elif form == "constant_column":
            # A constant's dim of 32 elements broadcasts beside the lane's.
            zeros = hl.zeros([1, 32], dtype=torch.int64)
            hl.store(out, [r + group * rows, zeros], w, extra_mask=slot == 0)
        elif form == "constant_dim":
            # ... and alone it follows no tile.
            zeros = hl.zeros([1, 1, 32], dtype=torch.int64)
            hl.store(out, [r[:, :, None], c[None, :, None], zeros], w[:, :, None])
        elif form == "cartesian":
            # Two 1-D index tensors run along a dim each: the mask stands at
            # the constant's dim, and every column of the lane's is written.
            zeros = hl.zeros([32], dtype=torch.int64)
            hl.store(out, [row, c ^ 3, zeros], w[:, :, None], extra_mask=c == 0)
        elif form == "scalar_index":
            zero = hl.zeros([], dtype=torch.int64)
            hl.store(out, [r + group * rows, zero], w, extra_mask=slot == 0)
        elif form == "sliced":
            out[r + group * rows, :] = w[:, :, None].expand(-1, -1, 8)
        elif form == "transposed_mask":
            # Under 32 rows per block, the mask's lane dim stands at the row's.
            hl.store(out, [r + group * rows, slot], w, extra_mask=(c < 4)[:, None])
        elif form == "tile_twice":
            hl.store(out, [r + group * rows, lane], w)
        elif form == "folded_rows":
            hl.store(out, [r + group, slot], w)
        elif form == "neighbor_blocks":
            # Rows r and r + 4 meet in different blocks of four rows.
            hl.store(out, [r + group * 4, slot], w)
        elif form == "shared_leader":
            hl.store(out, [r + group * rows, 0], w)
        elif form == "data_mask":
            hl.store(out, [r + group * rows, 0 * slot], w, extra_mask=w > 0)
        elif form == "overlapping_stores":
            # Each store alone has one lane per element; lane l + 1 of the
            # first and lane l of the second write the same one.
            hl.store(out, [r + group * rows, slot], w)
            hl.store(
                out, [r + 0 * group, (c + 1)[None, :] % 8], v, extra_mask=group == 0
            )
        elif form == "matrix_overlap":
            # The matrix store writes [r, l] from lane l, the other one
            # [r, l ^ 3]: lanes l and l ^ 3 meet.
            out[row, lane] = v
            hl.store(out, [r, (c ^ 3)[None, :]], w)
        elif form == "read_back":
            # Lane l reads the element lane l % 8 wrote.
            hl.store(out, [r + group * rows, slot], w)
            again = hl.load(out, [r + 0 * group, slot])
            hl.store(out, [r + group * rows, slot], again + 1)
        elif form == "two_element_sizes":
            # Int16 element 16 * k + 1 is half of int32 element 8 * k.
            hl.store(out, [r + group * rows, 0], w, extra_mask=slot == 0)
            hl.store(
                halves,
                [r + group * rows, 1],
                w.to(torch.int16),
                extra_mask=slot == 1,
            )
        elif form == "below_zero":
            hl.store(out, [r - 1 + group * rows, slot], w)
        elif form == "past_the_end":
            hl.store(out, [r + group * rows + rows, slot], w)
        else:
            hl.store(out, [r + (v & 3) * rows, slot], w)
    return out


_lane_chosen = helion.kernel(
    _lane_chosen_stores,
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ref_mode=helion.RefMode.OFF,
)
_LANE_CHOSEN_FORMS = [
    "slots",
    "row_scalars",
    "leaders",
    "row_pairs",
    "two_stores",
    "constant_column",
]


@functools.cache
def _render_lane_chosen(form: str, rows_per_block: int = 4) -> str:
    x = torch.empty(9, 32, dtype=torch.int32)
    return _generate(_lane_chosen, (x, form), block_sizes=[rows_per_block])


def _stores(code: str) -> tuple[list[ast.Call], list[ast.If]]:
    """The device function's stores, and the ifs that guard one."""
    device = next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    calls = [
        node
        for node in ast.walk(device)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "store"
    ]
    guards = [
        node
        for node in ast.walk(device)
        if isinstance(node, ast.If)
        and len(node.body) == 1
        and isinstance(node.body[0], ast.Expr)
        and node.body[0].value in calls
    ]
    return calls, guards


@pytest.mark.parametrize("form", _LANE_CHOSEN_FORMS)
def test_lane_chosen_store_is_a_guarded_store_beside_one_shuffle(form: str) -> None:
    code = _render_lane_chosen(form)
    assert len(_shuffles(code)) == 1
    calls, guards = _stores(code)
    assert len(calls) == len(guards) == (2 if form == "two_stores" else 1)


@pytest.mark.parametrize("form", _LANE_CHOSEN_FORMS)
def test_lane_chosen_store_matches_eager_on_the_thread_model(form: str) -> None:
    # Every output element is written once (the thread model checks that),
    # with the value reference mode stores there.
    x = _distinct_words(9)
    reference = helion.kernel(
        _lane_chosen_stores,
        backend="cute",
        static_shapes=True,
        ref_mode=helion.RefMode.EAGER,
    )
    out, launches = execute_pointwise_thread_program(
        _render_lane_chosen(form), (x, form)
    )
    assert launches == [(32, 4, 1)]
    assert torch.equal(out, reference(x, form))


# One case per rule of the proof: rows of two warps that meet (in a block of
# rows and across blocks), lanes that share an element without a mask or
# behind a data mask, two stores whose elements meet (both at lane-chosen
# rows, or a matrix store and one, or through views of two element sizes),
# a read of a written tensor, an index below zero or past the tensor, and a
# row read from data.
@pytest.mark.parametrize(
    "form",
    [
        "folded_rows",
        "neighbor_blocks",
        "shared_leader",
        "data_mask",
        "overlapping_stores",
        "matrix_overlap",
        "two_element_sizes",
        "read_back",
        "below_zero",
        "past_the_end",
        "data_row",
    ],
)
def test_lane_chosen_store_without_one_owner_per_element_is_refused(
    form: str,
) -> None:
    with pytest.raises(helion.exc.BackendUnsupported, match="torch.gather input"):
        _render_lane_chosen(form)


# One case per rule of the subscript's layout: a dim that follows no tile
# has one element (a constant's dim of 32 elements alone, also beside a 1-D
# index tensor, each of which runs along a dim of its own), a 0-d index
# tensor and a slice have no evaluation, and, under 32 rows per block,
# where tracing accepts both, an exact mask's dims follow the subscript's
# and no tile takes two dims of the subscript.  The CuTe store lowering
# refuses the last two as well, with its own messages.
@pytest.mark.parametrize(
    ("form", "rows_per_block"),
    [
        ("constant_dim", 4),
        ("cartesian", 4),
        ("scalar_index", 4),
        ("sliced", 4),
        ("transposed_mask", 32),
        ("tile_twice", 32),
    ],
)
def test_lane_chosen_store_outside_the_subscript_layout_is_refused(
    form: str, rows_per_block: int
) -> None:
    with pytest.raises(helion.exc.BackendUnsupported, match="torch.gather input"):
        _render_lane_chosen(form, rows_per_block)


def _pick_by_storage_offset(
    x: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    """A helper that host code calls opaquely: traced, it returns `b`'s view."""
    return (a if x.storage_offset() else b).view_as(a)


def _view_or_copy(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Traced (a fake drops `requires_grad`), a copy of `b`; called with a
    tensor that requires grad, a view of `a`."""
    return a.view_as(a) if x.requires_grad else b.clone()


def _zeros_like(x: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(x)


def _stores_beside_a_host_selection(
    x: torch.Tensor, select: int, form: hl.constexpr
) -> torch.Tensor:
    rows = x.size(0)
    a = torch.zeros_like(x)
    b = torch.zeros_like(x)
    seen = torch.zeros_like(x)
    if form == "by_offset":
        picked = a if x.storage_offset() else b
    elif form == "opaque_selection":
        picked = _pick_by_storage_offset(x, a, b)
    elif form == "opaque_copy":
        picked = _view_or_copy(x, a, b)
    elif form == "opaque_allocations":
        # Storages that helpers make: the tracker knows neither, so the
        # selection by an opaque call discards no fact about them.
        a = _zeros_like(x)
        picked = _pick_by_storage_offset(x, a, _zeros_like(x))
    elif select > 0:
        picked = a
    else:
        picked = b
    for lane, row in hl.tile([32, rows], block_size=[32, None]):
        c = lane.index
        r = row.index[:, None]
        v = x[row, lane] ^ 0x12345678
        w = torch.gather(v, 1, (c ^ 5)[None, :].expand_as(v).to(torch.int64))
        # When the host picks `a`, the warp of row r ^ 1 reads what lane l
        # of row r writes.
        if form == "selected_load":
            hl.store(a, [r ^ 1, c[None, :]], w)
            seen[row, lane] = picked[row, lane]
        else:
            hl.store(picked, [r ^ 1, c[None, :]], w)
            seen[row, lane] = a[row, lane]
    return seen


@pytest.mark.parametrize(
    "form",
    [
        "selected_store",
        "selected_load",
        "by_offset",
        "opaque_selection",
        "opaque_copy",
        "opaque_allocations",
    ],
)
def test_lane_chosen_store_beside_a_host_selection_is_refused(form: str) -> None:
    # A tensor that the host code selects can have each of its storages at a
    # launch: a store through one has no known addresses, and a load
    # through one may read a written storage.  An opaque host call may
    # return a view of any storage it can reach, so a store goes only into
    # an argument's or a host allocation's storage whose provenance no such
    # call discarded: not into what one returned (a view, a copy, or a
    # selection among storages that helpers made).
    kernel = helion.kernel(
        _stores_beside_a_host_selection,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ref_mode=helion.RefMode.OFF,
    )
    x = torch.empty(4, 32, dtype=torch.int32)
    with pytest.raises(helion.exc.BackendUnsupported, match="torch.gather input"):
        _generate(kernel, (x, 1, form), block_sizes=[4])


_selection = ModuleType("selection")


@pytest.mark.parametrize("bounded", [False, True])
def test_lane_chosen_store_checks_untraced_load_owners(
    monkeypatch, bounded: bool
) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def gather(x: torch.Tensor, fixed_choices: hl.constexpr) -> torch.Tensor:
        a = torch.zeros_like(x)
        b = torch.zeros_like(x)
        if fixed_choices:
            picked = (b, x)[_selection.index]
        else:
            picked = b
            if _selection.index:
                picked = a
        seen = torch.zeros_like(x)
        for lane, row in hl.tile([32, x.size(0)], block_size=[32, None]):
            c = lane.index
            r = row.index[:, None]
            v = x[row, lane] ^ 0x12345678
            w = torch.gather(v, 1, (c ^ 5)[None, :].expand_as(v).to(torch.int64))
            hl.store(a, [r ^ 1, c[None, :]], w)
            seen[row, lane] = picked[row, lane]
        return seen

    # Both traces read b. Only the skipped assignment can make one warp
    # read a row written by another on reuse.
    monkeypatch.setattr(_selection, "index", 0, raising=False)
    args = torch.empty(4, 32, dtype=torch.int32), bounded
    if bounded:
        assert len(_shuffles(_generate(gather, args, block_sizes=[4]))) == 1
    else:
        with pytest.raises(helion.exc.BackendUnsupported, match="torch.gather input"):
            _generate(gather, args, block_sizes=[4])


def _stores_into_views(
    x: torch.Tensor, buf: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    rows = x.size(0)
    fresh = torch.zeros_like(buf)
    view = buf.as_strided((rows, 32), (32, 1), rows * 32)
    alias = fresh
    if form == "opaque_alias":
        # Traced, `fresh`'s view; at a launch with `x` at an offset, `buf`'s.
        alias = _pick_by_storage_offset(x, buf, fresh)
    # Placed by a host value read at the trace: at storage offset 0 there,
    # at rows * 32 for `x` passed at that offset.
    placed = fresh.as_strided((rows, 32), (32, 1), x.storage_offset())
    for lane, row in hl.tile([32, rows], block_size=[32, None]):
        c = lane.index
        r = row.index[:, None]
        v = x[row, lane] ^ 0x12345678
        w = torch.gather(v, 1, (c ^ 5)[None, :].expand_as(v).to(torch.int64))
        if form == "argument_views":
            # Traced at storage offset 0, `buf`'s first rows and the view
            # look disjoint; passed at offset rows * 32 they are the same.
            buf[row, lane] = v
            hl.store(view, [rows - 1 - r, c[None, :]], w)
        elif form == "allocation_views":
            hl.store(fresh, [r + rows, c[None, :]], v)
            hl.store(placed, [rows - 1 - r, c[None, :]], w)
        elif form == "opaque_alias":
            # The warp of row rows - 1 - r reads, through the alias, what
            # the warp of row r writes into the argument.
            hl.store(buf, [rows - 1 - r, c[None, :]], w + alias[row, lane])
        else:
            buf[row, lane] = v
            hl.store(buf, [2 * rows - 1 - r, c[None, :]], w)
    return buf


@pytest.mark.parametrize(
    "form", ["argument_views", "allocation_views", "opaque_alias", "one_tensor"]
)
def test_lane_chosen_store_writes_a_storage_through_one_tensor(form: str) -> None:
    # The traced storage offset of an argument need not be its launch's, and
    # a view of an allocation may be placed by a value read at the trace:
    # two views of one storage have no known placement, one tensor does.
    # After an opaque host call, which may have returned a view of the
    # argument, the argument has no known provenance either.
    kernel = helion.kernel(
        _stores_into_views,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ref_mode=helion.RefMode.OFF,
    )
    x = torch.empty(4, 32, dtype=torch.int32)

    def argument() -> torch.Tensor:
        return torch.zeros(12, 32, dtype=torch.int32)[4:]

    if form != "one_tensor":
        with pytest.raises(helion.exc.BackendUnsupported, match="torch.gather input"):
            _generate(kernel, (x, argument(), form), block_sizes=[4])
        return
    code = _generate(kernel, (x, argument(), form), block_sizes=[4])
    assert len(_shuffles(code)) == 1


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("form", _LANE_CHOSEN_FORMS)
def test_cuda_lane_chosen_store_matches_eager(form: str) -> None:
    x = _distinct_words(9, DEVICE)
    reference = helion.kernel(
        _lane_chosen_stores,
        backend="cute",
        static_shapes=True,
        ref_mode=helion.RefMode.EAGER,
    )
    wanted = reference(x, form)
    bound = _lane_chosen.bind((x, form))
    config = helion.Config(block_sizes=[4])
    assert len(_shuffles(bound.to_code(config))) == 1
    bound.set_config(config)
    assert torch.equal(bound(x, form), wanted)
