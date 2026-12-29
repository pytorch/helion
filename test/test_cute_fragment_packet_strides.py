"""Nonnegative coordinates and guarded packet strides on computed-fragment inputs."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.compile_environment import tensor_input_sources
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_render_target
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import tcgen05_target as _target
from helion._testing.cute_fragment_index_domains import _masked_wide_window
from helion._testing.cute_fragment_index_domains import nested_windowed_cumsum
from helion._testing.cute_fragment_index_domains import windowed_cumsum
from helion._testing.cute_fragment_kernels import shifted_matrix_io
from helion._testing.cute_fragment_kernels import sibling_gathers
from helion._testing.cute_fragment_simulator import simulate_independent_fragment
from helion._testing.cute_phase_liveness import grouped_selection_after_producer
from helion._testing.cute_phase_liveness import routed_phase_config
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.cpu_only


def _simulated_call(
    source: str, tmp_path: Path, name: str, *args: object
) -> tuple[object, list[dict[str, int]]]:
    """Call the generated host function, replaying each launch in the
    fragment simulator; return its result and each launch's packet counts."""
    path = tmp_path / f"{name}.py"
    path.write_text(source)
    fn = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.decorator_list
    )
    names = [a.arg for a in fn.args.args]
    counts: list[dict[str, int]] = []

    def launch(
        kernel: object, grid: tuple[int, ...], *launched: object, **_: object
    ) -> None:
        counts.append(
            simulate_independent_fragment(
                source, dict(zip(names, launched, strict=True)), {}, grid[0]
            )
        )

    result = getattr(load_generated_module(path), name)(*args, _launcher=launch)
    return result, counts


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_one_register_packet_for_contiguous_sibling_gathers(dtype: torch.dtype) -> None:
    width = 16 // dtype.itemsize
    x = torch.empty(5, 32 * width, dtype=dtype)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(sibling_gathers, (x, width, width, "plain"))
        config = helion.Config(block_sizes=[4], cute_fragment_packet_loads=True)
        code = bound.to_code(config)
        assert "fragment_sibling_packet = cute.make_rmem_tensor" in code
        assert code.count("num_bits_per_copy=128") == 1
        assert code.index("fragment_sibling_packet.fill(") < code.index("cute.copy(")
        for lane in range(width):
            assert f"fragment_sibling_packet[{lane}]" in code
        # The last block has just one live row. Follow the actual copy's
        # predicate back to the row bound, not merely to a guarded load.
        tree = ast.parse(code)
        (guard,) = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.If)
            and any(
                "fragment_sibling_packet)" in ast.unparse(stmt) for stmt in node.body
            )
        ]
        assignments = {
            stmt.targets[0].id: stmt.value
            for stmt in ast.walk(tree)
            if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name)
        }

        def requires_row_bound(term: ast.expr) -> bool:
            if isinstance(term, ast.Name) and term.id in assignments:
                return requires_row_bound(assignments[term.id])
            if isinstance(term, ast.BoolOp) and isinstance(term.op, ast.And):
                return any(requires_row_bound(child) for child in term.values)
            return (
                isinstance(term, ast.Compare)
                and isinstance(term.ops[0], ast.Lt)
                and isinstance(term.comparators[0], ast.Constant)
                and term.comparators[0].value == x.size(0)
            )

        assert requires_row_bound(guard.test)
        assert "fragment_sibling_packet" not in bound.to_code(
            helion.Config(block_sizes=[4])
        )


@pytest.mark.parametrize(
    "reason",
    [
        "partial_set",
        "mask",
        "alias",
        "offset",
        "row_stride",
        "partial_row",
        "aot",
        "aot_stage",
    ],
)
def test_unproved_sibling_gathers_keep_the_existing_load(reason: str) -> None:
    offset = int(reason == "offset")
    stride = 256 + int(reason == "row_stride")
    x = torch.empty(5 * stride + offset, dtype=torch.bfloat16).as_strided(
        (5, 255 if reason == "partial_row" else 256), (stride, 1), offset
    )
    args = (
        x,
        8,
        7 if reason == "partial_set" else 8,
        reason,
    )
    config = helion.Config(block_sizes=[4], cute_fragment_packet_loads=True)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(sibling_gathers, args)
        if reason == "aot":
            bound.config_spec.unversioned_aot_owner = True
        if reason == "aot_stage":
            # A stage of a kernel that an unversioned bundle holds: its own
            # config spec does not say so, the waiting kernel's does.
            assert "fragment_sibling_packet" in bound.to_code(config)
            held = cpu_bind(sibling_gathers, args)
            held.config_spec.unversioned_aot_owner = True
            with held.env, held.env.suspend():
                code = bound.to_code(config)
        else:
            code = bound.to_code(config)
    assert "fragment_sibling_packet" not in code


def test_sibling_packet_uses_the_launched_matrix_layout() -> None:
    # The call pointer is aligned; the generated wrapper moves the input
    # itself to offset 1, which is only four-byte aligned at the launch.
    x = torch.arange(648, dtype=torch.float32)[4:644].view(5, 128)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(sibling_gathers, (x, 4, 4, "move_input"))
        code = bound.to_code(
            helion.Config(block_sizes=[4], cute_fragment_packet_loads=True)
        )
    assert "cutlass.const_expr(x.iterator.alignment >= 16)" in code
    assert "if not fragment_sibling_layout:" in code
    assert ".load()" in code.split("if not fragment_sibling_layout:", 1)[1]


def test_sibling_packet_alignment_follows_the_view_not_its_allocation() -> None:
    # The clone is aligned, but the generated host wrapper computes the
    # view's offset from the runtime input. Its trace can see a zero offset.
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def shifted_gather(src: torch.Tensor) -> torch.Tensor:
        matrix = src.clone().as_strided((5, 128), (128, 1), src.storage_offset())
        out = torch.empty((5, 16), dtype=src.dtype, device=src.device)
        for row in hl.tile(5):
            lane = hl.arange(32)
            subtotal = hl.zeros([row, 32], dtype=torch.float32)
            for j in hl.static_range(4):
                subtotal = (
                    subtotal + matrix[row.index[:, None], (4 * lane + j)[None, :]]
                )
            out[row, :] = subtotal.reshape(subtotal.size(0), 2, 16).sum(1)
        return out

    x = torch.arange(649, dtype=torch.float32)[1:]
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(shifted_gather, (x,))
        code = bound.to_code(
            helion.Config(block_sizes=[4], cute_fragment_packet_loads=True)
        )
    assert "fragment_sibling_packet" not in code


@pytest.mark.parametrize(
    ("scope", "begin", "end", "packets"),
    [
        ("grid", 0, 61, False),
        ("grid", 1, 64, False),
        ("grid", 4, 60, True),
        ("inner", 0, 61, False),
        ("inner", 1, 64, False),
        ("inner", 4, 60, True),
        ("runtime-end", 0, 60, False),
    ],
)
def test_tile_packets_require_aligned_start_and_limit(
    scope: str, begin: int, end: int, packets: bool
) -> None:
    x = torch.empty(2, 16, 64)
    args = (x, torch.empty_like(x), begin, end)
    with cpu_render_target(fake_device_sm_count=148):
        bound = (
            cpu_bind(windowed_cumsum, args)
            if scope == "grid"
            else cpu_bind(nested_windowed_cumsum, (*args, scope != "runtime-end"))
        )
        config = helion.Config.from_dict(
            dict(bound.config_spec.default_config()) | {"cute_fragment_vector_io": True}
        )
        source = bound.to_code(config)
    tree = ast.parse(source)
    if scope == "runtime-end":
        # The trip count may use a named, clipped end. Follow the bound
        # into the actual device loop instead of requiring a counter spelling.
        device = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
        )
        dynamic_end = {"end"}
        for stmt in device.body:
            if isinstance(stmt, ast.Assign):
                targets = {t.id for t in stmt.targets if isinstance(t, ast.Name)}
                reads_end = any(
                    isinstance(n, ast.Name) and n.id in dynamic_end
                    for n in ast.walk(stmt.value)
                )
                dynamic_end.difference_update(targets)
                if reads_end:
                    dynamic_end.update(targets)
            if (
                isinstance(stmt, ast.For)
                and any(
                    isinstance(n, ast.Name) and n.id in dynamic_end
                    for n in ast.walk(stmt.iter)
                )
                and any(
                    isinstance(n, ast.Attribute)
                    and n.attr == "iterator"
                    and isinstance(n.value, ast.Name)
                    and n.value.id == "out"
                    for child in stmt.body
                    for n in ast.walk(child)
                )
            ):
                break
        else:
            pytest.fail("the device loop does not depend on the runtime end")
    # Match the actual global load and store separately: a register or shared
    # copy elsewhere does not establish that this host window uses a packet.
    packet_homes = {
        attr.value.id
        for call in ast.walk(tree)
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "cute.copy"
        for attr in ast.walk(call)
        if isinstance(attr, ast.Attribute)
        and attr.attr == "iterator"
        and isinstance(attr.value, ast.Name)
    }
    assert {"x", "out"} & packet_homes == ({"x", "out"} if packets else set())


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _overlapping_gram(x: torch.Tensor) -> torch.Tensor:
    ready = x.clone()
    batches, _, width = x.shape
    out = torch.empty((batches, 16, 16), dtype=torch.float32, device=x.device)
    for batch in hl.tile(batches, block_size=1):
        rows = hl.arange(16)
        cols = hl.arange(16)
        features = hl.arange(width)
        a = ready[batch, rows, features]
        b = ready[batch, 16 + rows, features]
        out[batch, rows, cols] = hl.dot(a.float() * 2, b.float().transpose(-2, -1))
    return out


@pytest.mark.parametrize("slab", [False, True])
def test_cloned_input_packets_require_guarded_strides(slab: bool) -> None:
    x = torch.empty(2, 32, 16, dtype=torch.bfloat16)
    # A graph of the same shape can pass a transposed dense input: clone
    # preserves its layout and the consecutive feature addresses are no
    # longer consecutive elements. Both inputs have aligned storage.
    transposed = torch.empty(2, 16, 32, dtype=x.dtype).transpose(1, 2)
    assert x.shape == transposed.shape and transposed.clone().stride(-1) == 32

    def has_input_packets(source: str) -> bool:
        return any(
            isinstance(call, ast.Call)
            and ast.unparse(call.func) == "cute.copy"
            and len(call.args) > 1
            and "ready.iterator" in ast.unparse(call.args[1])
            for call in ast.walk(ast.parse(source))
        )

    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(_overlapping_gram, (x,))
        config = helion.Config.from_dict(
            dict(bound.config_spec.default_config())
            | {"cute_fragment_vector_io": True, "cute_fragment_slab_loads": slab}
        )
        with bound.env.without_dispatch_guards():
            assert has_input_packets(bound.to_code(config))
        with bound.env.without_dispatch_guards(
            symbolic_strides=tensor_input_sources({"x": x}, [x])
        ):
            assert not has_input_packets(bound.to_code(config))


def test_arange_and_positive_offset_do_not_normalize_negative_indices() -> None:
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(
            _overlapping_gram, (torch.empty(2, 32, 16, dtype=torch.bfloat16),)
        )
        source = bound.to_code(bound.config_spec.default_config())
    assert "fragment_tensor_index" in source and "ready.iterator" in source
    assert "fragment_wrapped_index" not in source


def test_out_of_bounds_tensor_gathers_keep_their_guards() -> None:
    # A negative tensor lane is not a source-level scalar subscript.
    args = (
        torch.empty(307, 62, dtype=torch.int32),
        torch.empty(62, dtype=torch.int32),
        torch.empty(307, 2, 4, dtype=torch.int32),
        "negative_gather",
    )
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(grouped_selection_after_producer, args)
        source = bound.to_code(routed_phase_config(8, warp=False))
    assert "fragment_tensor_index" in source
    assert "fragment_wrapped_index" not in source


def test_slab_declines_an_int32_window_wrapped_by_a_folded_displacement() -> None:
    x = torch.ones(1, 16, 8)
    out = torch.empty(1, 8, 8)
    args = (
        x,
        torch.tensor([-(2**31)], dtype=torch.int32),
        torch.tensor([16], dtype=torch.int32),
        out,
        torch.int32,
        2**31 - 1,
        True,
    )
    with mock_cuda_unavailable(), _target(), forbid_native_compile():
        bound = cpu_bind(_masked_wide_window, args)
        assert not bound.config_spec.cute_fragment_slab_loads_root_ids
        source = bound.to_code(bound.config_spec.default_config())
        assert "fragment_slab_scalar" not in source


@pytest.mark.parametrize("offset,move", [(0, False), (1, False), (4, True)])
def test_row_packet_view_of_owned_storage_checks_its_actual_pointer(
    offset: int, move: bool, tmp_path
) -> None:

    x = torch.arange(648 + offset, dtype=torch.float32)[offset:]
    if move:
        x = x[:640].view(5, 128)
    view = (
        x.clone().as_strided((5, 128), (128, 1), x.storage_offset())
        if not move
        else x.as_strided((5, 128), (128, 1), 1)
    )
    config = (
        helion.Config(block_sizes=[4], cute_fragment_packet_loads=True)
        if move
        else helion.Config(block_sizes=[4], cute_fragment_vector_io=True)
    )
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(shifted_matrix_io, (x, move))
        source = bound.to_code(config)
    assert "num_bits_per_copy=128" in source
    (out, sums), (counts,) = _simulated_call(
        source, tmp_path, "shifted_matrix_io", x, move
    )
    if offset == 0:
        assert counts["host_vector_reads"] > 0 and counts["host_vector_writes"] > 0
    else:
        assert counts["host_vector_reads"] == 0
    assert torch.equal(out, view)
    assert torch.equal(sums, view.reshape(5, 32, 4).sum(2).reshape(5, 2, 16).sum(1))


@pytest.mark.parametrize("kind", ["Int32", "Uint32"])
def test_simulated_four_word_integer_packet(kind: str) -> None:
    source = f"""
@cute.kernel
def _helion_integer_packet(x, out):
    layout = cute.make_layout((4,))
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.{kind}, num_bits_per_copy=128)
    packet = cute.make_rmem_tensor(layout, cutlass.{kind})
    scratch = cutlass.utils.SmemAllocator().allocate_tensor(cutlass.{kind}, (8,), byte_alignment=16)
    row = cute.make_tensor(scratch.iterator + 4, layout)
    cute.copy(atom, cute.make_tensor(x.iterator, layout), packet)
    packet[0] = cutlass.{kind}(packet[0])
    cute.copy(atom, packet, row)
    cute.copy(atom, row, packet)
    cute.copy(atom, packet, cute.make_tensor(out.iterator, layout))
"""
    x = (
        torch.tensor([-5, 0, 2**30, 2**31 - 1], dtype=torch.int32)
        if kind == "Int32"
        else torch.tensor([2**32 - 1, 0, 4, 2**31], dtype=torch.uint32)
    )
    out = torch.zeros_like(x)
    packets = simulate_independent_fragment(source, {"x": x}, {"out": out}, 1)
    assert torch.equal(out, x)
    assert packets["host_vector_reads"] == packets["host_vector_writes"] == 1


def test_simulated_int32_scratch_offset_is_four_bytes_per_word() -> None:
    source = """
@cute.kernel
def _helion_bad_alignment():
    scratch = cutlass.utils.SmemAllocator().allocate_tensor(cutlass.Int32, (8,), byte_alignment=16)
    (scratch.iterator + 2).align(16)
"""
    with pytest.raises(AssertionError):
        simulate_independent_fragment(source, {}, {}, 1)


def test_simulator_refuses_a_lane_register_read_for_every_element(tmp_path) -> None:
    # Each thread's sibling packet holds its own row's columns. The serial
    # walk visits every thread's element on one thread, so it refuses the
    # packet instead of publishing thread 0's lanes everywhere.
    x = torch.arange(640, dtype=torch.float32).reshape(5, 128)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(sibling_gathers, (x, 4, 4, "plain"))
        source = bound.to_code(
            helion.Config(block_sizes=[4], cute_fragment_packet_loads=True)
        )
    with pytest.raises(NotImplementedError, match="fragment_sibling_packet"):
        _simulated_call(source, tmp_path, "sibling_gathers", x, 4, 4, "plain")


def test_simulator_refuses_an_unrolled_walk_over_one_threads_slots() -> None:
    # The walk visits the simulated thread's slots alone; with stores kept
    # on their thread (per_thread_stores) that is the intended replay.
    source = """
@cute.kernel
def _helion_unrolled(out):
    fragment_thread = cute.arch.thread_idx()[0]
    for fragment_slot in cutlass.range_constexpr(2):
        fragment_index = fragment_thread + fragment_slot * 4
        (out.iterator + fragment_index).store(cutlass.Float32(1))
"""
    out = torch.zeros(8)
    with pytest.raises(NotImplementedError, match="fragment_slot"):
        simulate_independent_fragment(source, {}, {"out": out}, 1)
    simulate_independent_fragment(source, {}, {"out": out}, 1, per_thread_stores=True)
    assert out.tolist() == [1, 0, 0, 0, 1, 0, 0, 0]
