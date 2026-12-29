"""GPU-free codegen coverage for CuTe vector loads under ``hl.load(extra_mask=...)``.

A tile-vector load site used to fall back to V scalar masked loads as soon as
an ``extra_mask`` was present.  A mask term that reads the per-element lane
index is now proven uniform across the V-aligned packet when it compares the
index (plus a constant shift) against a bound that is a multiple of V, and the
packet is guarded by that term evaluated at the lane base.  A lane coordinate
``tile.index + k`` places the packet at ``lane_base + k`` when ``k`` is a
multiple of V.  Masks that can change inside a packet keep the scalar loads.
"""

from __future__ import annotations

import ast
import re

import pytest
import torch

import helion
from helion._compiler.compile_environment import HELION_STATIC_DIMS_ATTR
from helion._compiler.cute.memory_ops import (
    _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY,
)
from helion._compiler.cute.memory_ops import runtime_tensor_has_specialized_alignment
from helion._compiler.cute.standalone import _input_specializations
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion.autotuner.aot_structural_export import export_runtime_guards
import helion.language as hl

concat2d_dim1 = import_example("concatenate").concat2d_dim1

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


def _generate(kernel: object, args: tuple[torch.Tensor, ...], **config: object) -> str:
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        return bound.to_code(helion.Config.from_dict(config))


def _vector_loop(code: str) -> ast.For:
    """The single constexpr V-loop of the generated kernel."""
    loops = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id.startswith("vec_lane_")
        and ast.unparse(node.iter).startswith("cutlass.range_constexpr(")
    ]
    assert len(loops) == 1, code
    return loops[0]


def _lane_body(code: str, vloop: ast.For) -> list[ast.stmt]:
    """Statements of the outer lane loop that own the V-loop."""
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.For) and any(
            ast.unparse(stmt) == ast.unparse(vloop) for stmt in node.body
        ):
            return node.body
    raise AssertionError(code)


def _packet_loads(statements: list[ast.stmt]) -> list[ast.Assign]:
    """Hoisted ``_tile_unroll_vec_* = <16-byte load>`` assignments."""
    return [
        stmt
        for stmt in statements
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id.startswith("_tile_unroll_vec_")
    ]


def _scalar_loads(node: ast.AST) -> list[ast.Call]:
    return [
        call
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "load"
    ]


def _concat_kernel() -> object:
    return helion.kernel(
        concat2d_dim1.fn, backend="cute", static_shapes=True, autotune_effort="none"
    )


def _concat_code(n1: int, n2: int, dtype: torch.dtype, vec_width: int) -> str:
    kernel = _concat_kernel()
    args = (torch.empty((8, n1), dtype=dtype), torch.empty((8, n2), dtype=dtype))
    return _generate(
        kernel,
        args,
        block_sizes=[1, 2048],
        num_threads=[0, 2048 // vec_width],
        cute_vector_widths=[1, vec_width],
    )


@pytest.mark.parametrize(
    ("dtype", "vec_width", "carrier"),
    [(torch.float32, 4, "cutlass.Uint32"), (torch.bfloat16, 8, "cutlass.Uint16")],
)
def test_concat_masked_loads_hoist_as_guarded_packets(
    dtype: torch.dtype, vec_width: int, carrier: str
) -> None:
    # 512 and 768 are multiples of V, so ``tile1.index < 512`` and
    # ``tile1.index >= 512`` cannot change inside an aligned packet, and the
    # ``tile1.index - 512`` coordinate of ``y`` keeps its packet aligned.
    code = _concat_code(512, 768, dtype, vec_width)
    vloop = _vector_loop(code)
    packets = _packet_loads(_lane_body(code, vloop))
    assert len(packets) == 2, code
    x_packet, y_packet = (ast.unparse(packet.value) for packet in packets)
    vector_type = f"ir.VectorType.get([{vec_width}], {carrier}.mlir_type)"
    assert vector_type in x_packet and vector_type in y_packet
    # The extra mask guards the packet pointer at the lane base, not per lane.
    assert "operator.lt(lane_base_1, 512)" in x_packet, x_packet
    assert "operator.ge(lane_base_1, 512)" in y_packet, y_packet
    assert "cutlass.Int32(lane_base_1 - 512) < 768" in y_packet, y_packet
    # The y packet is placed at the shifted lane base.
    assert "cutlass.Int32(lane_base_1 - 512)) * cutlass.Int32(y.layout.stride[1])" in (
        y_packet
    ), y_packet
    # No per-element scalar loads remain inside the V-loop.
    assert not _scalar_loads(vloop), ast.unparse(vloop)


def test_bound_not_a_multiple_of_vector_width_stays_scalar() -> None:
    # A packet starting at 500 spans 500..503: ``tile1.index < 502`` differs
    # inside it, and ``tile1.index - 502`` is a misaligned coordinate.
    code = _concat_code(502, 300, torch.float32, 4)
    vloop = _vector_loop(code)
    assert not _packet_loads(_lane_body(code, vloop)), code
    assert len(_scalar_loads(vloop)) == 2, ast.unparse(vloop)


def test_bound_multiple_of_vector_width_but_not_of_eight() -> None:
    # 500 is a multiple of 4 but not of 8: only the narrower packet is uniform.
    code = _concat_code(500, 512, torch.float32, 4)
    assert len(_packet_loads(_lane_body(code, _vector_loop(code)))) == 2, code
    code = _concat_code(500, 512, torch.bfloat16, 8)
    assert not _packet_loads(_lane_body(code, _vector_loop(code))), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _keep_even_columns(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile0, tile1 in hl.tile(out.size()):
        out[tile0, tile1] = hl.load(
            x, [tile0, tile1], extra_mask=(tile1.index % 2 == 0)[None, :]
        )
    return out


def test_lane_varying_extra_mask_stays_scalar() -> None:
    args = (torch.empty((8, 1024)),)
    code = _generate(
        _keep_even_columns,
        args,
        block_sizes=[1, 1024],
        num_threads=[0, 256],
        cute_vector_widths=[1, 4],
    )
    vloop = _vector_loop(code)
    assert not _packet_loads(_lane_body(code, vloop)), code
    assert len(_scalar_loads(vloop)) == 1, ast.unparse(vloop)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _prefix_columns(x: torch.Tensor, last: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile0, tile1 in hl.tile(out.size()):
        out[tile0, tile1] = hl.load(
            x, [tile0, tile1], extra_mask=(tile1.index <= last)[None, :]
        )
    return out


@pytest.mark.parametrize(("last", "packets"), [(511, 1), (512, 0)])
def test_inclusive_bound_uniformity(last: int, packets: int) -> None:
    # ``index <= 511`` is ``index < 512``: uniform across aligned packets of 4.
    # ``index <= 512`` splits the packet 512..515.
    args = (torch.empty((8, 1024)), last)
    code = _generate(
        _prefix_columns,
        args,
        block_sizes=[1, 1024],
        num_threads=[0, 256],
        cute_vector_widths=[1, 4],
    )
    vloop = _vector_loop(code)
    assert len(_packet_loads(_lane_body(code, vloop))) == packets, code
    assert len(_scalar_loads(vloop)) == 1 - packets, ast.unparse(vloop)


_ROW_CONFIG = {
    "block_sizes": [1, 1024],
    "num_threads": [0, 256],
    "cute_vector_widths": [1, 4],
}


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _window_columns(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile0, tile1 in hl.tile(out.size()):
        out[tile0, tile1] = hl.load(
            x,
            [tile0, tile1],
            extra_mask=((tile1.index >= 256) & (tile1.index < 512))[None, :],
        )
    return out


def test_bitwise_and_of_uniform_terms_hoists_as_a_packet() -> None:
    # ``&`` lowers to a bitwise ``BinOp``; both bounds are multiples of 4.
    code = _generate(_window_columns, (torch.empty((8, 1024)),), **_ROW_CONFIG)
    vloop = _vector_loop(code)
    (packet,) = _packet_loads(_lane_body(code, vloop))
    guard = ast.unparse(packet.value)
    assert "operator.ge(lane_base_1, 256) & operator.lt(lane_base_1, 512)" in guard
    assert not _scalar_loads(vloop), ast.unparse(vloop)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_flag_columns(x: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile0, tile1 in hl.tile(out.size()):
        f = flags[tile0]
        out[tile0, tile1] = hl.load(
            x,
            [tile0, tile1],
            extra_mask=torch.logical_and(
                (f > 0)[:, None], (tile1.index < 512)[None, :]
            ),
        )
    return out


def test_loaded_flag_in_the_mask_is_relocated_not_inlined() -> None:
    # The flag comparison is uniform (it does not read the lane index) and
    # the loaded flag stays a name: its load runs once, before the packet,
    # instead of being duplicated into the guard.
    args = (torch.empty((8, 1024)), torch.zeros((8,), dtype=torch.int32))
    code = _generate(_row_flag_columns, args, **_ROW_CONFIG)
    vloop = _vector_loop(code)
    (packet,) = _packet_loads(_lane_body(code, vloop))
    guard = ast.unparse(packet.value)
    assert "operator.gt(f, 0) & operator.lt(lane_base_1, 512)" in guard, guard
    assert "flags.iterator" not in guard
    assert code.count("flags.iterator") == 1, code
    assert code.index("flags.iterator") < code.index("_tile_unroll_vec_1_0 =")
    assert not _scalar_loads(vloop), ast.unparse(vloop)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomic_flag_columns(x: torch.Tensor, counter: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile0, tile1 in hl.tile(out.size()):
        # One atomic per element: a leader-issued atomic's result is not
        # shared with the other threads, so a per-row one could not feed the
        # mask of every column.
        old = hl.atomic_add(counter, [tile0, tile1], 1)
        out[tile0, tile1] = hl.load(
            x,
            [tile0, tile1],
            extra_mask=(old >= 0) & (tile1.index < 512)[None, :],
        )
    return out


def test_atomic_result_in_the_mask_keeps_scalar_loads() -> None:
    # An atomic's result cannot move above the V-loop and is never inlined
    # into a guard: the site keeps its scalar loads and the single atomic.
    args = (torch.empty((8, 1024)), torch.zeros((8, 1024), dtype=torch.int32))
    code = _generate(_atomic_flag_columns, args, **_ROW_CONFIG)
    vloop = _vector_loop(code)
    assert not _packet_loads(_lane_body(code, vloop)), code
    assert len(_scalar_loads(vloop)) == 1, ast.unparse(vloop)
    assert code.count("cute.arch.atomic_add(") == 1, code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _prefix_columns_device_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile0 in hl.tile(x.size(0)):
        for tile1 in hl.tile(x.size(1)):
            out[tile0, tile1] = hl.load(
                x, [tile0, tile1], extra_mask=(tile1.index < 512)[None, :]
            )
    return out


def test_device_loop_extra_mask_hoists_as_a_packet() -> None:
    # A device loop defines the per-element index in the V-loop body; the
    # proof still sees it and the (pipelined) packet is guarded at the base.
    code = _generate(
        _prefix_columns_device_loop,
        (torch.empty((8, 1024)),),
        block_sizes=[1, 128],
        num_threads=[0, 32],
        cute_vector_widths=[1, 4],
    )
    vloop = _vector_loop(code)
    assert not _scalar_loads(vloop), ast.unparse(vloop)
    packets = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "cute.arch.load"
    ]
    assert packets, code
    for packet in packets:
        pointer = packet.args[0]
        assert isinstance(pointer, ast.IfExp), ast.unparse(packet)
        assert ", 512)" in ast.unparse(pointer.test), ast.unparse(pointer.test)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mask_from_a_loop(x: torch.Tensor, last: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
        keep = tile_c.index < 512
        for _step in range(3):
            keep = tile_c.index >= 512
        out[tile_r, tile_c] = hl.load(x, [tile_r, tile_c], extra_mask=keep[None, :])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mask_from_a_branch(x: torch.Tensor, last: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
        keep = tile_c.index < 512
        if last > 0:
            keep = tile_c.index >= 512
        out[tile_r, tile_c] = hl.load(x, [tile_r, tile_c], extra_mask=keep[None, :])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_from_a_loop(x: torch.Tensor, last: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
        row = tile_r.index + 0
        for _step in range(3):
            row = last - row
        out[tile_r, tile_c] = x[row, tile_c]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_from_a_loop_in_the_lanes(x: torch.Tensor, last: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_r in hl.tile(x.size(0)):
        for tile_c in hl.tile(x.size(1)):
            row = tile_r.index + 0
            for _step in range(3):
                row = last - row
            out[tile_r, tile_c] = x[row, tile_c]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_changed_behind_the_load(x: torch.Tensor, last: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
        row = tile_r.index + 0
        value = x[row, tile_c]
        for _step in range(3):
            row = last - row
        out[tile_r, tile_c] = value + row[:, None]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_read_between_its_changes(x: torch.Tensor, last: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
        row = tile_r.index + 0
        for _step in range(3):
            row = last - row
        upper = row < 4
        if last > 0:
            row = last - row
        out[tile_r, tile_c] = x[row, tile_c] + upper[:, None]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_computed_ahead_of_a_change(x: torch.Tensor, last: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
        row = tile_r.index + 0
        value = x[row, tile_c]
        mirrored = last - row
        for _step in range(3):
            row = (row + 1) % 8
        out[tile_r, tile_c] = value - x[mirrored, tile_c] + row[:, None]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_changed_behind_the_load_in_the_lanes(
    x: torch.Tensor, last: int
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_r in hl.tile(x.size(0)):
        for tile_c in hl.tile(x.size(1)):
            row = tile_r.index + 0
            value = x[row, tile_c]
            for _step in range(3):
                row = last - row
            out[tile_r, tile_c] = value + row[:, None]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rows_on_both_sides_of_a_change_in_the_lanes(
    x: torch.Tensor, last: int
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_r in hl.tile(x.size(0)):
        for tile_c in hl.tile(x.size(1)):
            row = tile_r.index + 0
            mirrored = x[last - row, tile_c]
            for _step in range(3):
                row = (row + 1) % 8
            out[tile_r, tile_c] = mirrored * 16 + x[row, tile_c]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_and_its_operand_changed_in_the_lanes(
    x: torch.Tensor, last: int
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_r in hl.tile(x.size(0)):
        for tile_c in hl.tile(x.size(1)):
            seed = tile_r.index + 0
            row = last - seed
            for _step in range(3):
                seed = last - seed
            value = x[row, tile_c]
            for _step in range(3):
                row = last - row
            out[tile_r, tile_c] = value + (row + seed)[:, None]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mask_changed_behind_the_load_in_the_lanes(
    x: torch.Tensor, last: int
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_r in hl.tile(x.size(0)):
        for tile_c in hl.tile(x.size(1)):
            value = x[tile_r, tile_c]
            keep = (tile_r.index < 4)[:, None].expand_as(value)
            masked = hl.load(x, [tile_r, tile_c], extra_mask=keep)
            if last > 0:
                keep = (tile_c.index < 512)[None, :].expand_as(value)
            out[tile_r, tile_c] = torch.where(keep, masked, value + 1)
    return out


# The kernels, with their packet loads, the scalar loads of a lane and the values
# that each lane starts from again: what a packet read and the lanes assign behind
# it.  The mask of the first two differs from lane to lane, and nothing but the
# lanes knows it.  ``_rows_on_both_sides_of_a_change_in_the_lanes`` has one scalar
# load: its packet would take the later row above the lanes, where the packet of
# ``last - row`` has taken the first one.
_ASSIGNED_AGAIN = {
    _mask_from_a_loop: (0, 1, 0),
    _mask_from_a_branch: (0, 1, 0),
    _row_from_a_loop: (1, 0, 0),
    _row_from_a_loop_in_the_lanes: (1, 0, 0),
    _row_read_between_its_changes: (1, 0, 0),
    _row_computed_ahead_of_a_change: (2, 0, 1),
    _row_changed_behind_the_load: (1, 0, 1),
    _rows_on_both_sides_of_a_change_in_the_lanes: (1, 1, 1),
    _row_changed_behind_the_load_in_the_lanes: (1, 0, 1),
    _row_and_its_operand_changed_in_the_lanes: (1, 0, 2),
    _mask_changed_behind_the_load_in_the_lanes: (2, 0, 1),
}


@pytest.mark.parametrize(
    ("kernel", "packets", "scalars", "restored"),
    [(kernel, *counts) for kernel, counts in _ASSIGNED_AGAIN.items()],
    ids=[kernel.name.lstrip("_") for kernel in _ASSIGNED_AGAIN],
)
def test_a_packet_reads_the_row_and_the_mask_of_its_load(
    kernel: helion.Kernel, packets: int, scalars: int, restored: int
) -> None:
    code = _generate(
        kernel,
        (torch.empty((8, 1024), dtype=torch.bfloat16), 7),
        block_sizes=[1, 1024],
        num_threads=[0, 128],
        cute_vector_widths=[1, 8],
    )
    vloop = _vector_loop(code)
    above = _lane_body(code, vloop)
    assert len(_packet_loads(above)) == packets, code
    assert len(_scalar_loads(vloop)) == scalars, code
    kept = re.findall(r"(\w+_first) = (\w+)\n", code)
    assert len(kept) == restored, code
    in_lanes = [ast.unparse(statement) for statement in vloop.body]
    for first, variable in kept:
        # Or a lane would go on from what the lane before it assigned.
        assigned = [text for text in in_lanes if text.startswith(f"{variable} = ")]
        assert assigned[0] == f"{variable} = {first}", code
    if packets and not restored:
        assert code.index("for tile_offset_2 in") < code.index("cute.arch.load("), code


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    "kernel",
    _ASSIGNED_AGAIN,
    ids=[kernel.name.lstrip("_") for kernel in _ASSIGNED_AGAIN],
)
def test_rows_and_masks_that_change_match_eager(kernel: helion.Kernel) -> None:
    x = (torch.arange(8 * 1024, device=DEVICE).view(8, 1024) % 13).to(torch.bfloat16)
    expected = helion.kernel(kernel.fn, ref_mode=helion.RefMode.EAGER)(x, 7)
    config = helion.Config(
        block_sizes=[1, 1024], num_threads=[0, 128], cute_vector_widths=[1, 8]
    )
    out = kernel.bind((x, 7)).compile_config(config)(x, 7)
    assert torch.equal(out, expected)


def _listed_rows(w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``w[idx]`` for an index list padded with the table's row count: the
    load masks the padding off itself, so those rows read as zeros.  The row
    length is specialized, so its packets are proved with dynamic shapes
    too."""
    M = w.size(0)
    K = hl.specialize(w.size(1))
    N = idx.size(0)
    out = torch.empty([N, K], dtype=w.dtype, device=w.device)
    for tile_n, tile_k in hl.tile([N, K]):
        rows = idx[tile_n]
        out[tile_n, tile_k] = hl.load(w, [rows, tile_k], extra_mask=(rows < M)[:, None])
    return out


def _listed_rows_kernel(static_shapes: bool) -> object:
    return helion.kernel(
        _listed_rows,
        backend="cute",
        static_shapes=static_shapes,
        autotune_effort="none",
    )


_LISTED_ROWS_CONFIG: dict[str, object] = {
    "block_sizes": [1, 2048],
    "num_threads": [0, 512],
    "cute_vector_widths": [1, 4],
}


@pytest.mark.parametrize("static_shapes", [True, False])
@pytest.mark.parametrize("rows", [300, 320, 0])
def test_a_tensor_without_elements_takes_no_packet(
    rows: int, static_shapes: bool
) -> None:
    # A packet whose mask fails reads its tensor from the anchor instead (the
    # first element, under a row mask) and discards the bytes.  A table
    # without rows has no element, and a valid program loads from it with
    # every row masked off: its loads stay scalar, behind their predicate.
    # With dynamic shapes the binding says which table it serves: one
    # without rows binds apart from the ones of 320 rows, whose size
    # residues it shares (a guard fact on the table's row count).
    code = _generate(
        _listed_rows_kernel(static_shapes),
        (torch.empty((rows, 2048)), torch.zeros(64, dtype=torch.int32)),
        **_LISTED_ROWS_CONFIG,
    )
    vloop = _vector_loop(code)
    packets = [
        ast.unparse(packet.value) for packet in _packet_loads(_lane_body(code, vloop))
    ]
    scalar = [ast.unparse(load) for load in _scalar_loads(vloop)]
    bound = str(rows) if static_shapes else "w_size_0"
    if rows:
        assert len(packets) == 1 and not scalar, code
        pointer, anchor = packets[0].split(" else ")
        assert pointer.endswith(f"if v_1 and cutlass.Int32(rows) < {bound}"), packets
        assert anchor.startswith("w.iterator + cutlass.Int32(0) * "), packets
    else:
        assert not packets, code
        assert len(scalar) == 1 and scalar[0].startswith("(w.iterator + "), code
        assert (
            f"if v_1 and cutlass.Int32(rows) < {bound} else cutlass.Float32(0)" in code
        )


def _copied_rows(w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(w)
    for tile in hl.tile(w.size()):
        out[tile] = w[tile]
    return out


def test_an_empty_input_binds_apart_where_a_load_is_masked() -> None:
    # The size residues of the packet specialization do not tell a table
    # without rows from one of 320.  A kernel with a load under an
    # ``extra_mask`` keys which extents of that load's tensor are zero, as
    # guard facts of the binding: with dynamic shapes that is what keeps a
    # call with an empty table off the code of the tables that hold rows.
    # A kernel without such a load reads no tensor that a valid program
    # leaves empty: it keys no such fact and keeps one binding for both.
    index = torch.zeros(64, dtype=torch.int32)
    tables = {rows: torch.empty((rows, 2048)) for rows in (320, 640, 0)}
    with cpu_render_target():
        masked = _listed_rows_kernel(False)
        listed = {rows: masked.bind((table, index)) for rows, table in tables.items()}
        plain = helion.kernel(
            _copied_rows, backend="cute", static_shapes=False, autotune_effort="none"
        )
        copied = {rows: plain.bind((table,)) for rows, table in tables.items()}
    assert listed[320] is listed[640]
    assert listed[0] is not listed[320]
    packets = listed[320].env.runtime_input_specializations[
        _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY
    ]
    classes = [packets.classifier((table, index)) for table in tables.values()]
    assert classes[0] == classes[1] == classes[2]
    # The row count alone: the row length is specialized, and the index
    # list is no tensor of a masked load.
    for bound in (listed[320], listed[0]):
        (fact,) = bound._guarded_input_facts()
        assert {rows: fact((table, index)) for rows, table in tables.items()} == {
            320: False,
            640: False,
            0: True,
        }
    assert copied[0] is copied[320] is copied[640]
    assert not copied[320]._guarded_input_facts()
    assert not copied[320].env.keyed_size_equalities
    # The extents of zero are no runtime input specialization: the kernel
    # with the masked load registers the packet specialization alone.
    assert set(listed[320].env.runtime_input_specializations) == {
        _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY
    }


def _kept_or_all_elements(
    x: torch.Tensor, keep: torch.Tensor, masked: hl.constexpr, index: int
) -> torch.Tensor:
    """A copy of ``x`` whose load is under an ``extra_mask`` in one of the
    kernel's two specializations."""
    use_mask = masked[hl.specialize(index)]
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if use_mask:
            out[tile] = hl.load(x, [tile], extra_mask=keep[tile])
        else:
            out[tile] = x[tile]
    return out


@pytest.mark.parametrize("static_shapes", [True, False])
@pytest.mark.parametrize("first", [0, 1])
def test_specializations_that_differ_in_a_masked_load_keep_their_bindings(
    static_shapes: bool, first: int
) -> None:
    # ``hl.specialize`` selects the masked load here, so only one of the
    # kernel's two specializations keys which of its input's extents are
    # zero.  They share the descriptors that the kernel has published, and
    # the runtime binds a specialization whose descriptor differs from the
    # published one afresh at every call.  The packet specialization is
    # therefore the same for both, and the extents of zero are guard facts:
    # the binding of the specialization without the load is keyed on them
    # where it is when the other one publishes them.  Each specialization
    # is bound once, whichever comes first.
    x = torch.empty(320, dtype=torch.float16)
    keep = torch.ones(320, dtype=torch.bool)
    other = 1 - first
    with cpu_render_target():
        kernel = helion.kernel(
            _kept_or_all_elements,
            backend="cute",
            static_shapes=static_shapes,
            autotune_effort="none",
        )
        bounds = [
            kernel.bind((x, keep, (False, True), index))
            for index in (first, other, other, first, first, other)
        ]
        empty = kernel.bind((x[:0], keep[:0], (False, True), 0))
    assert not any(bound.env.requires_fresh_binding for bound in bounds)
    assert bounds[0] is bounds[3] is bounds[4]
    assert bounds[1] is bounds[2] is bounds[5]
    assert bounds[0] is not bounds[1]
    for index, bound in ((first, bounds[0]), (other, bounds[1])):
        # Static extents are in the key already.
        keyed = index == 1 and not static_shapes
        assert bool(bound.env.keyed_size_equalities) is keyed
        assert bool(bound._guarded_input_facts()) is keyed
    assert set(bounds[0].env.runtime_input_specializations) == set(
        bounds[1].env.runtime_input_specializations
    )
    assert (
        bounds[1]
        .env.runtime_input_specializations[_PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY]
        .same_binding_semantics(
            bounds[0].env.runtime_input_specializations[
                _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY
            ]
        )
    )
    # The published fact keys the specialization without the load as well:
    # its call with an empty input binds apart from then on.
    plain = bounds[0] if first == 0 else bounds[1]
    assert empty is not plain
    assert not empty.env.requires_fresh_binding


def test_a_masked_kernel_keeps_the_alignment_proof_of_a_live_input() -> None:
    # The direct affine lowering and the rank-1 recurrences compare a live
    # example input with the packet signature that the binding recorded.
    # The extents of zero that a masked kernel keys are guard facts and no
    # part of that signature: the unchanged input proves its alignment, and
    # one whose data moved off the alignment after binding does not.
    table = torch.empty((320, 2048))
    index = torch.zeros(64, dtype=torch.int32)
    with mock_cuda_unavailable():
        bound = cpu_bind(_listed_rows_kernel(False), (table, index))
    env = bound.env
    assert env.keyed_size_equalities
    traced = bound.fake_args[0]
    with env.use_runtime_arg_values({"w": table, "idx": index}):
        assert runtime_tensor_has_specialized_alignment(env, traced, 16)
    moved = torch.empty(320 * 2048 + 1)[1:].view(320, 2048)
    assert moved.data_ptr() % 16 == 4
    with env.use_runtime_arg_values({"w": moved, "idx": index}):
        assert not runtime_tensor_has_specialized_alignment(env, traced, 16)


@pytest.mark.parametrize("static_shapes", [True, False])
def test_a_masked_kernel_exports_what_a_plain_one_does(static_shapes: bool) -> None:
    # The exports that relocate a binding's runtime input specializations
    # know the packet specialization and decline any they do not know: the
    # dependency-free CuTe export stops, and the structural AOT export has
    # no way to relocate a classifier of its own.  The extents of zero are
    # guard facts and add no specialization, so a kernel with a masked load
    # exports the packet specialization alone, as it does on a tree without
    # them.
    args = (torch.empty((320, 2048)), torch.zeros(64, dtype=torch.int32))
    with mock_cuda_unavailable():
        bound = cpu_bind(_listed_rows_kernel(static_shapes), args)
    assert bool(bound.env.keyed_size_equalities) is not static_shapes
    guards, _key = export_runtime_guards(bound, args)
    assert [guard[0] for guard in guards] == [
        _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY
    ]
    _residues, statements = _input_specializations(bound)
    assert len(statements) == 1


def _graph_static(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` as Inductor's lowering binds an input whose every dim its
    graph keeps static (``lower_helion_kernel``)."""
    setattr(tensor, HELION_STATIC_DIMS_ATTR, frozenset(range(tensor.dim())))
    return tensor


@pytest.mark.parametrize(
    ("static_shapes", "graph_static"),
    [(True, False), (False, False), (False, True)],
    ids=["static", "dynamic", "graph-static"],
)
def test_a_masked_packet_needs_a_table_that_holds_it(
    static_shapes: bool, graph_static: bool
) -> None:
    # Where its mask fails, the packet of ``_listed_rows`` reads the table's
    # first elements.  The binding's own launches come with a table that has
    # rows, by its extents or, with dynamic shapes, by its key, and keep the
    # packet.  Code that runs without the binding's dispatch guards
    # (Inductor's render of a dynamic-shape graph) serves calls that the
    # key does not describe: nothing shows there that the table holds the
    # packet, whatever its traced extents are, and its loads stay scalar.
    # That includes a table whose dims the graph keeps static, which the
    # binding traces as literals: the wrapper can have resized it in place.
    table = torch.empty((320, 2048))
    with mock_cuda_unavailable():
        bound = cpu_bind(
            _listed_rows_kernel(static_shapes),
            (
                _graph_static(table) if graph_static else table,
                torch.zeros(64, dtype=torch.int32),
            ),
        )
        config = helion.Config.from_dict(_LISTED_ROWS_CONFIG)
        own = bound.to_code(config)
        with bound.env.without_dispatch_guards():
            unguarded = bound.to_code(config)

    def loads(code: str) -> tuple[int, int]:
        vloop = _vector_loop(code)
        return len(_packet_loads(_lane_body(code, vloop))), len(_scalar_loads(vloop))

    assert loads(own) == (1, 0), own
    assert loads(unguarded) == (0, 1), unguarded


def _flagged_rows(table: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
    """``table`` in each row that ``flags`` names and zeros in the others.
    The table's length is specialized, which is all that sizes it."""
    K = hl.specialize(table.size(0))
    N = flags.size(0)
    out = torch.empty([N, K], dtype=table.dtype, device=table.device)
    for tile_n, tile_k in hl.tile([N, K]):
        keep = flags[tile_n]
        out[tile_n, tile_k] = hl.load(
            table, [None, tile_k], extra_mask=(keep > 0)[:, None]
        )
    return out


def _flagged_rows_of_two(table: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
    """``_flagged_rows`` over the table twice in a row, which the wrapper
    concatenates: the extent of the copy is a literal that comes from the
    specialized length."""
    K = hl.specialize(table.size(0))
    doubled = torch.cat((table, table))
    N = flags.size(0)
    out = torch.empty([N, K], dtype=table.dtype, device=table.device)
    for tile_n, tile_k in hl.tile([N, K]):
        keep = flags[tile_n]
        out[tile_n, tile_k] = hl.load(
            doubled, [None, tile_k], extra_mask=(keep > 0)[:, None]
        )
    return out


def _sorted_flagged_rows(table: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
    """``_flagged_rows`` with each tile of a row sorted: a sort takes the
    load's packet from its anchor."""
    K = hl.specialize(table.size(0))
    N = flags.size(0)
    out = torch.empty([N, K], dtype=table.dtype, device=table.device)
    for tile_n, tile_k in hl.tile([N, K]):
        keep = flags[tile_n]
        kept = hl.load(table, [None, tile_k], extra_mask=(keep > 0)[:, None])
        out[tile_n, tile_k] = torch.sort(kept, dim=-1).values
    return out


_LANES_OF_FOUR: dict[str, object] = {
    "block_sizes": [1, 64],
    "num_threads": [0, 4],
    "cute_vector_widths": [1, 4],
}
_LANES_OF_EIGHT: dict[str, object] = {**_LANES_OF_FOUR, "cute_vector_widths": [1, 8]}
_SORTED_LANES_OF_SIXTEEN: dict[str, object] = {
    "block_sizes": [4, 64],
    "num_threads": [4, 4],
    "cute_vector_widths": [1, 16],
}


@pytest.mark.parametrize(
    ("fn", "dtype", "config"),
    [
        (_flagged_rows, torch.float16, _LANES_OF_FOUR),
        (_flagged_rows, torch.int8, _LANES_OF_EIGHT),
        (_flagged_rows_of_two, torch.float16, _LANES_OF_FOUR),
    ],
    ids=["half", "packed-bytes", "half-twice"],
)
def test_a_specialized_extent_holds_no_packet_without_dispatch_guards(
    fn: object, dtype: torch.dtype, config: dict[str, object]
) -> None:
    # The table holds its packet by its specialized length alone.  The
    # binding's own launches come with that length: the cache key fixes it.
    # The graph that Inductor renders the kernel into guards no specialized
    # size, so that code serves a shorter table too, and a packet at the
    # anchor would read past its end: the loads stay scalar.  So do those of
    # a copy that the wrapper makes, whose extent is a literal that comes
    # from the specialized length.  That holds for the packed integer of
    # eight bytes as well.
    with mock_cuda_unavailable():
        bound = cpu_bind(
            helion.kernel(
                fn,
                backend="cute",
                static_shapes=False,
                autotune_effort="none",
                ignore_warnings=[helion.exc.TensorOperationInWrapper],
            ),
            (torch.zeros(64, dtype=dtype), torch.zeros(8, dtype=torch.int32)),
        )
        own = bound.to_code(helion.Config.from_dict(config))
        with bound.env.without_dispatch_guards():
            unguarded = bound.to_code(helion.Config.from_dict(config))

    def anchored(code: str) -> int:
        return sum(
            code.count(f" else {name}.iterator + cutlass.Int32(0) * ")
            for name in ("table", "doubled")
        )

    assert anchored(own) == 1, own
    assert anchored(unguarded) == 0, unguarded
    assert ".load() if v_1 else cutlass." in unguarded, unguarded


@pytest.mark.parametrize("static_shapes", [True, False], ids=["static", "dynamic"])
def test_sixteen_bytes_under_an_extra_mask_load_behind_it(static_shapes: bool) -> None:
    # A sort takes its load's packet from the anchor: where the mask fails,
    # the packet is read at the table's first element.  Sixteen bytes loaded
    # one at a time behind the mask before the packet of four words, and
    # under an ``extra_mask`` they still do, with static shapes and without:
    # the word packet adds no read at a first element.
    with mock_cuda_unavailable():
        bound = cpu_bind(
            helion.kernel(
                _sorted_flagged_rows,
                backend="cute",
                static_shapes=static_shapes,
                autotune_effort="none",
            ),
            (torch.zeros(64, dtype=torch.int8), torch.zeros(8, dtype=torch.int32)),
        )
        config = helion.Config.from_dict(_SORTED_LANES_OF_SIXTEEN)
        own = bound.to_code(config)
        with bound.env.without_dispatch_guards():
            unguarded = bound.to_code(config)

    for code in (own, unguarded):
        assert " else table.iterator + cutlass.Int32(0) * " not in code, code
        assert "cutlass.Uint32.mlir_type" not in code, code
        assert ".load() if v_1 else cutlass." in code, code


def _sorted_rows_of_a_table_sized_by_a_number(
    flags: torch.Tensor, n: int
) -> torch.Tensor:
    """``_sorted_flagged_rows`` over a table that the wrapper sizes by a
    number argument: ``min(n, 64)`` is the literal 64 in the trace of a
    larger ``n``."""
    table = torch.zeros([min(n, 64)], dtype=torch.int8, device=flags.device)
    N = flags.size(0)
    out = torch.empty([N, 64], dtype=torch.int8, device=flags.device)
    for tile_n, tile_k in hl.tile([N, 64]):
        keep = flags[tile_n]
        kept = hl.load(table, [None, tile_k], extra_mask=(keep > 0)[:, None])
        out[tile_n, tile_k] = torch.sort(kept, dim=-1).values
    return out


def _sorted_rows_of_a_table_sized_by_an_offset(flags: torch.Tensor) -> torch.Tensor:
    """``_sorted_flagged_rows`` over a table that the wrapper sizes by the
    storage offset of its input, which the trace has as the constant 0."""
    table = torch.zeros(
        [64 - flags.storage_offset()], dtype=torch.int8, device=flags.device
    )
    N = flags.size(0)
    out = torch.empty([N, 64], dtype=torch.int8, device=flags.device)
    for tile_n, tile_k in hl.tile([N, 64]):
        keep = flags[tile_n]
        kept = hl.load(table, [None, tile_k], extra_mask=(keep > 0)[:, None])
        out[tile_n, tile_k] = torch.sort(kept, dim=-1).values
    return out


@pytest.mark.parametrize("sized_by", ["number", "number-under-profiler", "offset"])
def test_sixteen_masked_bytes_read_nothing_where_a_literal_extent_is_not_the_tables(
    sized_by: str,
) -> None:
    # What shows that a tensor holds a packet goes by the extents of the
    # trace, and with static shapes too those are not the tensor's in every
    # call that the binding serves.  The table has the literal extent 64 in
    # the trace of a call that sizes it by the number 128 (under a guard on
    # the number, or under none where a profiler runs: the trace then
    # suppresses its guards) and in the trace of a view at offset 0 of its
    # storage.  The key holds a plain number by its type and an offset not
    # at all, so the call that makes the table empty shares the binding
    # (KNOWN_GAPS.md, dispatch-does-not-key-guarded-values).  Sixteen bytes
    # under an ``extra_mask`` load behind the mask whatever the trace
    # recorded, so that call reads nothing of its table.
    backing = torch.zeros(128, dtype=torch.int32)
    args: tuple[object, ...]
    empty_table: tuple[object, ...]
    if sized_by == "offset":
        fn = _sorted_rows_of_a_table_sized_by_an_offset
        args, empty_table = (backing[:8],), (backing[64:72],)
    else:
        fn = _sorted_rows_of_a_table_sized_by_a_number
        args, empty_table = (backing[:8], 128), (backing[:8], 0)
    kernel = helion.kernel(
        fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    with cpu_render_target():
        if sized_by == "number-under-profiler":
            activities = [torch.profiler.ProfilerActivity.CPU]
            with torch.profiler.profile(activities=activities):
                bound = kernel.bind(args)
        else:
            bound = kernel.bind(args)
        assert kernel.bind(empty_table) is bound
        own = bound.to_code(helion.Config.from_dict(_SORTED_LANES_OF_SIXTEEN))

    assert " else table.iterator + cutlass.Int32(0) * " not in own, own
    assert "cutlass.Uint32.mlir_type" not in own, own
    assert ".load() if v_1 else cutlass." in own, own


def _flagged_rows_of_one_row(table: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
    """``_flagged_rows`` over the only row of a table, twice in a row: the
    wrapper's reshape holds for a table of one row, so a guard of the trace
    fixes the row count at 1, and the extent of the copy is a literal that
    comes from it."""
    K = hl.specialize(table.size(1))
    row = table.view(K)
    doubled = torch.cat((row, row))
    N = flags.size(0)
    out = torch.empty([N, K], dtype=table.dtype, device=table.device)
    for tile_n, tile_k in hl.tile([N, K]):
        keep = flags[tile_n]
        out[tile_n, tile_k] = hl.load(
            doubled, [None, tile_k], extra_mask=(keep > 0)[:, None]
        )
    return out


def test_a_guard_fixed_extent_holds_no_packet_without_guard_facts() -> None:
    # The copy holds its packet by an extent that comes from a size that a
    # guard of the trace fixed: the table has one row.  The binding keys the
    # guard, so its own launches come with it.  The dispatcher of an AOT
    # dynamic-shape export keys no guard fact: the code of a binding that an
    # AOT cache holds is generated without them, and there nothing shows
    # that a tensor holds a packet: not a size that a guard fixed, not a
    # zero extent that the binding keys, and not a literal extent that comes
    # from a specialized size either.
    with mock_cuda_unavailable():
        kernel = helion.kernel(
            _flagged_rows_of_one_row,
            backend="cute",
            static_shapes=False,
            autotune_effort="none",
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
        )
        bound = cpu_bind(
            kernel,
            (
                torch.zeros(1, 64, dtype=torch.float16),
                torch.zeros(8, dtype=torch.int32),
            ),
        )
        specialized = cpu_bind(
            helion.kernel(
                _flagged_rows_of_two,
                backend="cute",
                static_shapes=False,
                autotune_effort="none",
                ignore_warnings=[helion.exc.TensorOperationInWrapper],
            ),
            (torch.zeros(64, dtype=torch.float16), torch.zeros(8, dtype=torch.int32)),
        )
        config = helion.Config.from_dict(_LANES_OF_FOUR)
        own = bound.to_code(config)
        own_specialized = specialized.to_code(config)
        # As an AOT cache holds a dynamic-shape binding.
        bound.env.guard_facts_enforced = False
        specialized.env.guard_facts_enforced = False
        exported = bound.to_code(config)
        exported_specialized = specialized.to_code(config)

    anchor = " else doubled.iterator + cutlass.Int32(0) * "
    assert own.count(anchor) == 1, own
    assert anchor not in exported, exported
    assert ".load() if v_1 else cutlass." in exported, exported
    assert own_specialized.count(anchor) == 1, own_specialized
    assert anchor not in exported_specialized, exported_specialized


def _flagged_rows_of_a_bounded_table(
    table: torch.Tensor, flags: torch.Tensor
) -> torch.Tensor:
    """``_flagged_rows`` over the first 32 elements of a table, twice in a
    row.  No size is specialized: ``narrow`` holds for a table of 32
    elements or more, so a guard of the trace bounds the table's length,
    and the extent of the copy is a literal that comes from it."""
    head = table.narrow(0, 0, 32)
    doubled = torch.cat((head, head))
    N = flags.size(0)
    out = torch.empty([N, 64], dtype=table.dtype, device=table.device)
    for tile_n, tile_k in hl.tile([N, 64]):
        keep = flags[tile_n]
        out[tile_n, tile_k] = hl.load(
            doubled, [None, tile_k], extra_mask=(keep > 0)[:, None]
        )
    return out


@pytest.mark.parametrize(
    ("fn", "dtype", "config"),
    [
        (_flagged_rows_of_a_bounded_table, torch.float16, _LANES_OF_FOUR),
    ],
    ids=["half"],
)
def test_a_guard_bounded_extent_holds_no_packet_without_the_guards(
    fn: object, dtype: torch.dtype, config: dict[str, object]
) -> None:
    # The copy holds its packet by a literal extent that comes from a size
    # which a guard of the trace bounds without fixing it: no size is
    # specialized and no symbol is replaced, so nothing in the trace marks
    # the literal.  The binding's own launches keep the packet (a shorter
    # table stops in the wrapper's ``narrow``).  Code that is generated
    # without the dispatch guards, or without the guard facts, has no proof
    # that any tensor holds a packet, and loads behind the mask.
    with mock_cuda_unavailable():
        bound = cpu_bind(
            helion.kernel(
                fn,
                backend="cute",
                static_shapes=False,
                autotune_effort="none",
                ignore_warnings=[helion.exc.TensorOperationInWrapper],
            ),
            (torch.zeros(64, dtype=dtype), torch.zeros(8, dtype=torch.int32)),
        )
        env = bound.env
        assert not env.specialized_vars
        assert not env.shape_env.replacements
        own = bound.to_code(helion.Config.from_dict(config))
        with env.without_dispatch_guards():
            unguarded = bound.to_code(helion.Config.from_dict(config))
        env.guard_facts_enforced = False
        exported = bound.to_code(helion.Config.from_dict(config))

    anchor = " else doubled.iterator + cutlass.Int32(0) * "
    assert own.count(anchor) == 1, own
    for code in (unguarded, exported):
        assert anchor not in code, code
        assert ".load() if v_1 else cutlass." in code, code


def _listed_rows_of_two(
    w: torch.Tensor, w2: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    """``_listed_rows`` over two tables that the wrapper concatenates."""
    K = hl.specialize(w.size(1))
    table = torch.cat([w, w2])
    M = table.size(0)
    N = idx.size(0)
    out = torch.empty([N, K], dtype=w.dtype, device=w.device)
    for tile_n, tile_k in hl.tile([N, K]):
        rows = idx[tile_n]
        out[tile_n, tile_k] = hl.load(
            table, [rows, tile_k], extra_mask=(rows < M)[:, None]
        )
    return out


def _listed_rows_of_a_scratch(
    w: torch.Tensor, idx: torch.Tensor, n: int
) -> torch.Tensor:
    """``_listed_rows`` over a table of ``n`` rows that the wrapper makes."""
    K = hl.specialize(w.size(1))
    table = torch.zeros([n, K], dtype=w.dtype, device=w.device)
    N = idx.size(0)
    out = torch.empty([N, K], dtype=w.dtype, device=w.device)
    for tile_n, tile_k in hl.tile([N, K]):
        rows = idx[tile_n]
        out[tile_n, tile_k] = hl.load(
            table, [rows, tile_k], extra_mask=(rows < n)[:, None]
        )
    return out


def _wrapper_table_loads(
    fn: object, static_shapes: bool, *args: object
) -> tuple[int, int]:
    """The packet and the scalar loads of the wrapper's table."""
    code = _generate(
        helion.kernel(
            fn,
            backend="cute",
            static_shapes=static_shapes,
            autotune_effort="none",
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
        ),
        args,
        **_LISTED_ROWS_CONFIG,
    )
    vloop = _vector_loop(code)
    return len(_packet_loads(_lane_body(code, vloop))), len(_scalar_loads(vloop))


@pytest.mark.parametrize(
    ("rows", "loads"), [((320, 320), (1, 0)), ((0, 320), (1, 0)), ((0, 0), (0, 1))]
)
def test_a_concatenation_holds_elements_where_an_input_does(
    rows: tuple[int, int], loads: tuple[int, int]
) -> None:
    # The wrapper's table has the rows of both inputs.  Its extent is the sum
    # of theirs, which the binding's key settles with dynamic shapes: the
    # table keeps its packet unless both inputs come without rows.
    args = (
        torch.empty((rows[0], 2048)),
        torch.empty((rows[1], 2048)),
        torch.zeros(64, dtype=torch.int32),
    )
    assert _wrapper_table_loads(_listed_rows_of_two, False, *args) == loads


@pytest.mark.parametrize("static_shapes", [True, False])
def test_a_table_sized_by_an_argument_keeps_scalar_loads(static_shapes: bool) -> None:
    # The table has ``n`` rows, and ``n`` is an argument that the binding's
    # key does not hold: a call may pass zero, and a packet would then read
    # the first element of a table without rows.  Its loads stay scalar.
    args = (torch.empty((320, 2048)), torch.zeros(64, dtype=torch.int32), 320)
    loads = _wrapper_table_loads(_listed_rows_of_a_scratch, static_shapes, *args)
    assert loads == (0, 1)


def test_dynamic_shapes_keep_scalar_loads() -> None:
    # Without static shapes the mask bounds are symbolic: the uniformity
    # proof needs literal bounds and the site keeps its scalar loads.
    kernel = helion.kernel(
        concat2d_dim1.fn, backend="cute", static_shapes=False, autotune_effort="none"
    )
    args = (torch.empty((8, 512)), torch.empty((8, 768)))
    code = _generate(
        kernel,
        args,
        block_sizes=[1, 2048],
        num_threads=[0, 512],
        cute_vector_widths=[1, 4],
    )
    vloop = _vector_loop(code)
    assert not _packet_loads(_lane_body(code, vloop)), code
    assert len(_scalar_loads(vloop)) == 2, ast.unparse(vloop)


# GPU numerics for CuTe vector loads under ``hl.load(extra_mask=...)``.
#
# Companion to ``test_cute_extra_mask_vector_loads.py``: the masked concatenation
# example runs with a vectorized column tile where its ``extra_mask`` terms are
# lane-uniform (packets) and where they are not (scalar fallback), and a kernel
# whose mask changes inside every packet.


CUDA_DEVICE = "cuda"


def _run(kernel: object, args: tuple[object, ...], **config: object) -> torch.Tensor:
    bound = kernel.bind(args)  # pyrefly: ignore [missing-attribute]
    return bound.compile_config(helion.Config.from_dict(config))(*args)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("n1", "n2", "dtype", "vec_width"),
    [
        (512, 768, torch.float32, 4),  # both loads vectorize
        (500, 512, torch.float32, 4),  # 500 % 4 == 0: both loads vectorize
        (512, 768, torch.bfloat16, 8),  # 16-byte bf16 packets
        (502, 300, torch.float32, 4),  # misaligned bound: scalar fallback
        (500, 512, torch.bfloat16, 8),  # 500 % 8 != 0: scalar fallback
    ],
)
def test_concat_masked_matches_torch_cat(
    n1: int, n2: int, dtype: torch.dtype, vec_width: int
) -> None:
    kernel = helion.kernel(
        concat2d_dim1.fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    x = torch.randn((37, n1), dtype=dtype, device=CUDA_DEVICE)
    y = torch.randn((37, n2), dtype=dtype, device=CUDA_DEVICE)
    out = _run(
        kernel,
        (x, y),
        block_sizes=[1, 2048],
        num_threads=[0, 2048 // vec_width],
        cute_vector_widths=[1, vec_width],
    )
    torch.testing.assert_close(out, torch.cat([x, y], dim=1), rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_lane_varying_extra_mask_matches_reference() -> None:
    x = torch.randn((5, 1000), device=CUDA_DEVICE)
    out = _run(
        _keep_even_columns,
        (x,),
        block_sizes=[1, 1024],
        num_threads=[0, 256],
        cute_vector_widths=[1, 4],
    )
    keep = (torch.arange(1000, device=CUDA_DEVICE) % 2 == 0)[None, :]
    torch.testing.assert_close(out, torch.where(keep, x, 0.0), rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("last", [511, 512])
def test_inclusive_bound_matches_reference(last: int) -> None:
    x = torch.randn((3, 1024), device=CUDA_DEVICE)
    out = _run(
        _prefix_columns,
        (x, last),
        block_sizes=[1, 1024],
        num_threads=[0, 256],
        cute_vector_widths=[1, 4],
    )
    keep = (torch.arange(1024, device=CUDA_DEVICE) <= last)[None, :]
    torch.testing.assert_close(out, torch.where(keep, x, 0.0), rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_bitwise_and_mask_matches_reference() -> None:
    x = torch.randn((5, 1024), device=CUDA_DEVICE)
    out = _run(_window_columns, (x,), **_ROW_CONFIG)
    columns = torch.arange(1024, device=CUDA_DEVICE)
    keep = ((columns >= 256) & (columns < 512))[None, :]
    torch.testing.assert_close(out, torch.where(keep, x, 0.0), rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_loaded_flag_mask_matches_reference() -> None:
    x = torch.randn((8, 1024), device=CUDA_DEVICE)
    flags = torch.randint(-1, 2, (8,), dtype=torch.int32, device=CUDA_DEVICE)
    out = _run(_row_flag_columns, (x, flags), **_ROW_CONFIG)
    columns = torch.arange(1024, device=CUDA_DEVICE)
    keep = (flags > 0)[:, None] & (columns < 512)[None, :]
    torch.testing.assert_close(out, torch.where(keep, x, 0.0), rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_atomic_result_mask_matches_reference() -> None:
    x = torch.randn((8, 1024), device=CUDA_DEVICE)
    counter = torch.zeros((8, 1024), dtype=torch.int32, device=CUDA_DEVICE)
    out = _run(_atomic_flag_columns, (x, counter), **_ROW_CONFIG)
    keep = (torch.arange(1024, device=CUDA_DEVICE) < 512)[None, :]
    torch.testing.assert_close(out, torch.where(keep, x, 0.0), rtol=0, atol=0)
    assert bool((counter == 1).all())


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_device_loop_extra_mask_matches_reference() -> None:
    x = torch.randn((8, 1024), device=CUDA_DEVICE)
    out = _run(
        _prefix_columns_device_loop,
        (x,),
        block_sizes=[1, 128],
        num_threads=[0, 32],
        cute_vector_widths=[1, 4],
    )
    keep = (torch.arange(1024, device=CUDA_DEVICE) < 512)[None, :]
    torch.testing.assert_close(out, torch.where(keep, x, 0.0), rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("static_shapes", [True, False])
def test_listed_rows_of_a_table_match_reference(static_shapes: bool) -> None:
    # Every other listed row is padding; with a table that has no rows all
    # of them are, and the kernel reads nothing from it (its packet read the
    # first element of the empty table: an illegal address).  One kernel
    # serves the three tables: with dynamic shapes the table without rows
    # comes after one of 320, whose size residues it shares.
    torch.manual_seed(0)
    kernel = helion.kernel(
        _listed_rows,
        backend="cute",
        static_shapes=static_shapes,
        config=helion.Config.from_dict(_LISTED_ROWS_CONFIG),
    )
    for rows in (300, 320, 0):
        w = torch.randn(rows, 2048, device=CUDA_DEVICE)
        idx = torch.full((64,), rows, device=CUDA_DEVICE, dtype=torch.int32)
        expected = torch.zeros(64, 2048, device=CUDA_DEVICE)
        if rows:
            idx[0::2] = torch.randint(
                0, rows, (32,), device=CUDA_DEVICE, dtype=torch.int32
            )
            expected[0::2] = w[idx[0::2].long()]
        assert torch.equal(kernel(w, idx), expected), rows
