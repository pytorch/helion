"""Device loops that share a registered block size share one tile strategy.

Two ``hl.tile`` loops over one ``hl.register_block_size`` have the same block
ids, and codegen runs both on the strategy it finds by them, the last one
built.  An earlier strategy left in ``TileStrategyDispatch.strategies`` kept
the block's configured threads after codegen demoted the block past the
third launch axis, and the thread-extent queries read it: the reductions over
the demoted block combined each thread's lanes, which already cover the
block, across 32 lanes of unrelated rows, and the lane-merged carry check let
a carry fold the demoted block's lanes.  Only loops over the same block-id
tuple share a strategy.  Device loops of several roots over one registered
block size run on one strategy, which each root's body lays out after its
own grid's axes, and the launch takes it there in each root.
"""

from __future__ import annotations

import functools
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import load_generated_module
from helion._testing.shared_block_kernels import device_loops_of_two_roots
from helion._testing.shared_block_kernels import root_beside_a_device_loop
from helion._testing.shared_block_kernels import shared_block_softmax
from helion.autotuner.aot_compile import generate_standalone_file
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

    from helion.runtime.kernel import BoundKernel

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.cpu_render(reduction_smem_budget_bytes=232448),
]


def shared_block_decay(x: torch.Tensor) -> torch.Tensor:
    batch, heads, rows, n = x.shape
    out = torch.empty_like(x)
    block_n = hl.register_block_size(n)
    for tile_b, tile_h, tile_r in hl.tile([batch, heads, rows]):
        acc = hl.zeros([tile_b, tile_h, tile_r, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            acc = acc * 0.5 + x[tile_b, tile_h, tile_r, tile_n]
        total = acc.sum(-1)
        for tile_n in hl.tile(n, block_size=block_n):
            out[tile_b, tile_h, tile_r, tile_n] = (
                x[tile_b, tile_h, tile_r, tile_n] - total[:, :, :, None]
            )
    return out


def shared_block_two_roots(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    block = hl.register_block_size(x.size(0))
    rows = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device)
    cols = torch.zeros([x.size(1)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0), block_size=block):
        rows[tile] = x[tile, :].to(torch.float32).sum(-1)
    for tile in hl.tile(x.size(1), block_size=block):
        cols[tile] = x[:, tile].to(torch.float32).sum(0)
    return rows, cols


@functools.cache
def _bound(fn: object) -> BoundKernel:
    """Each kernel bound once for the module; its configs share the binding."""
    kernel = helion.kernel(fn, backend="cute", static_shapes=True)
    return cpu_bind(kernel, (torch.empty(2, 2, 2, 64),))


def _code(fn: object, num_threads: list[int]) -> str:
    return _bound(fn).to_code(
        helion.Config(block_sizes=[32, 2, 2, 2], num_threads=num_threads)
    )


def test_block_demoted_past_the_third_axis_reduces_within_each_thread() -> None:
    # The grid's three blocks take the launch axes, so the shared block's 32
    # threads are demoted to one thread walking it in a lane loop: its
    # reductions fold that lane loop and combine nothing across threads.
    code = _code(shared_block_softmax, [32, 2, 2, 2])
    assert "block=(2, 2, 2)" in code
    assert "for lane_0 in range(32)" in code
    assert "warp_reduction" not in code
    assert "_cute_grouped_reduce" not in code


def test_block_on_a_thread_axis_reduces_across_its_threads() -> None:
    # With a one-thread grid block the shared block keeps its 32 threads, on
    # the axis above the other two blocks' 4 threads.
    code = _code(shared_block_softmax, [32, 2, 2, 1])
    assert "block=(2, 2, 32)" in code
    assert code.count("pre=4, group_span=128, group_count=1)") == 2


def test_carry_on_a_demoted_block_folds_its_lanes() -> None:
    # Demoted, the block's 32 lanes would fold into one carried scalar per
    # thread, which only a zero-initialized sum survives (not acc * 0.5).
    with pytest.raises(helion.exc.BackendUnsupported, match="one carried scalar"):
        _code(shared_block_decay, [32, 2, 2, 2])
    # On its own thread axis, each thread carries one element of the block.
    assert "block=(2, 2, 32)" in _code(shared_block_decay, [32, 2, 2, 1])


def test_root_loops_sharing_a_block_keep_a_grid_each() -> None:
    # Both roots run on the second root's strategy, which also takes the
    # first one's place in the dispatcher's list: the list's first two
    # entries stay the roots' grids, which the root ranges index.
    kernel = helion.kernel(shared_block_two_roots, backend="cute", static_shapes=True)
    bound = cpu_bind(kernel, (torch.empty(64, 32, dtype=torch.bfloat16),))
    assert "block=(32, 32, 1)" in bound.to_code(bound.config_spec.default_config())


def test_a_device_loop_takes_no_root_grids_place() -> None:
    # The second root's device loop runs on the strategy codegen finds by
    # the shared block ids, and the first root on its own grid, which the
    # list keeps: the root ranges lay that root out on its own axis instead
    # of on the device loop's, where the body does not place it.
    kernel = helion.kernel(
        root_beside_a_device_loop, backend="cute", static_shapes=True
    )
    bound = cpu_bind(kernel, (torch.empty(64), torch.empty(8, 64)))
    assert "block=(32, 32, 1)" in bound.to_code(bound.config_spec.default_config())


@helion.kernel(backend="cute", static_shapes=True)
def _steps(
    p: torch.Tensor, m: torch.Tensor, q: torch.Tensor, n: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(r)
    block = hl.register_block_size(p.size(0))
    for i in hl.tile(p.size(0), block_size=block):
        new = m[i] * 0.5 + 1
        m[i] = new
        p[i] = p[i] - new
    for j in hl.tile(q.size(0), block_size=block):
        new = n[j] * 0.5 + 1
        n[j] = new
        q[j] = q[j] - new
    for k in hl.tile(r.size(0), block_size=block):
        out[k] = r[k] + 1
    return out


_PACKETS = helion.Config(block_sizes=[128], num_threads=[32], cute_vector_widths=[4])


@pytest.mark.parametrize("sizes", [(256, 132, 64), (255, 131, 63)])
def test_every_root_loop_has_packets(sizes: tuple[int, int, int]) -> None:
    first, second, third = sizes
    args = (
        torch.empty(n, dtype=torch.bfloat16)
        for n in (first, first, second, second, third)
    )
    code = cpu_bind(_steps, tuple(args)).to_code(_PACKETS)
    for name in "pmqnr":
        assert f"cute.arch.load({name}.iterator" in code, name
    for name in ("p", "m", "q", "n", "out"):
        assert f"_cute_store_u16_vec({name}.iterator" in code, name


def test_code_for_any_address_keeps_its_single_elements(tmp_path: Path) -> None:
    # An AOT bundle without versions runs the code for inputs at any address.
    args = (torch.empty(n, dtype=torch.bfloat16) for n in (256, 256, 132, 132, 64))
    bound = cpu_bind(_steps, tuple(args))
    bound.config_spec.unversioned_aot_owner = True
    code = bound.to_code(_PACKETS)
    assert "cute.arch.load(" not in code
    assert "_cute_store_u16_vec" not in code
    generate_standalone_file("_steps", [code], "", tmp_path)


@helion.kernel(
    backend="cute",
    static_shapes=True,
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _placed_steps(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, ...]:
    p = x.clone().as_strided((255,), (1,), x.storage_offset())
    q = y.clone().as_strided((131,), (1,), y.storage_offset())
    a, b = torch.empty_like(p), torch.empty_like(q)
    block = hl.register_block_size(255)
    for i in hl.tile(255, block_size=block):
        new = p[i] + 1
        p[i] = new
        a[i] = new
    for j in hl.tile(131, block_size=block):
        b[j] = q[j] + 2
    return p, a, b


def test_a_tensor_that_the_wrapper_places_keeps_its_single_elements() -> None:
    # The trace has p and q at the storage offset 0, and a call can have another one:
    # a packet of p would stop the GPU (cudaErrorMisalignedAddress).
    args = (torch.empty(n, dtype=torch.bfloat16) for n in (300, 200))
    code = cpu_bind(_placed_steps, tuple(args)).to_code(_PACKETS)
    assert "cute.arch.load(" not in code
    assert "_cute_store_u16_vec" not in code


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("offset", [0, 1, 4])
def test_cuda_a_tensor_at_any_offset_matches_eager(offset: int) -> None:
    x, y = (
        torch.randint(-8, 9, (n + offset,), device=DEVICE).to(torch.bfloat16)[offset:]
        for n in (300, 200)
    )
    p, a, b = _placed_steps.bind((x, y)).compile_config(_PACKETS)(x, y)
    # The view starts offset elements into the clone, which starts at x.
    p0, q0 = x[offset : offset + 255], y[offset : offset + 131]
    for found, exact in ((p, p0 + 1), (a, p0 + 1), (b, q0 + 2)):
        torch.testing.assert_close(found, exact, rtol=0, atol=0)


_ROWS = """
import sys
import types

import helion
import helion.language as hl
import torch

limits = types.ModuleType("limits")
limits.padding = 0
limits.dtype = torch.float32


@helion.kernel(backend="cute", static_shapes=True)
def doubled(x: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
    {}
    block = hl.register_block_size(61)
    for i in hl.tile(8):
        steps[i] = steps[i] + 1
    for i, j in hl.tile([8, 61], block_size=[None, block]):
        rows[i, j] = x[i, j] * 2
    return rows
"""
_ROW_PACKETS = helion.Config(
    block_sizes=[64, 8, 8], num_threads=[16, 1, 8], cute_vector_widths=[4, 1, 1]
)


def _with_rows(allocation: str, path: Path) -> ModuleType:
    file = path / "rows_of_a_wrapper.py"
    file.write_text(_ROWS.format(allocation))
    return load_generated_module(file)


@pytest.mark.parametrize(
    ("allocation", "is_packed"),
    [
        ("rows = torch.empty_like(x)", True),
        ("n = helion.cdiv(x.size(1), 2) * 2; rows = x.new_empty((8, n))", True),
        ("s = x.shape; rows = x.new_empty(s)", True),
        # A method with a name of its own does not say whose it is.
        ("new = x.new_empty; rows = new((8, 64))", True),
        ("size = x.size; rows = x.new_empty((8, size(1)))", False),
        # Neither the number of rows nor a value in them changes where they start.
        ("rows = x.new_full((8 + limits.padding, 64), limits.padding)", True),
        ("rows = x.new_empty((8, 64 + limits.padding))", False),
        ("n = 64 + limits.padding; rows = x.new_empty((8, n))", False),
        ("i = x.device.index or 0; n = 64 + i; rows = x.new_empty((8, n))", False),
        ("rows = x.new_empty((8, 64 + x.requires_grad))", False),
        # Of a library only the types stay as they are.
        ("n = 16 * x.dtype.itemsize; rows = x.new_empty((8, n))", True),
        (
            "y = x.new_ones((8, 64), dtype=torch.float32); rows = y.new_empty(y.shape)",
            True,
        ),
        ("rows = x.new_empty((8, 64 + torch.backends.cudnn.benchmark))", False),
        ("rows = x.new_empty((8, 64 + 0 * len(sys.path)))", False),
        ("rows = x.new_empty((8, 16 * limits.dtype.itemsize))", False),
        ("s = (8, 64 + limits.padding); rows = x.new_empty((*s,))", False),
        ("y = x.new_empty((8, 64 + limits.padding)); rows = torch.ones_like(y)", False),
    ],
)
def test_rows_of_a_length_that_can_change_keep_their_single_elements(
    allocation: str, is_packed: bool, tmp_path: Path
) -> None:
    # The key of the binding holds the sizes of x, but not the padding, the index of the
    # device or requires_grad. With 65 values in a row, a packet of the second row stops
    # the GPU (cudaErrorMisalignedAddress).
    kernel = _with_rows(allocation, tmp_path).doubled
    code = cpu_bind(kernel, (torch.empty(8, 64), torch.empty(8))).to_code(_ROW_PACKETS)
    assert ("_cute_store_u32_vec(rows.iterator" in code) == is_packed, code


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_rows_of_another_length_match_eager(tmp_path: Path) -> None:
    module = _with_rows("rows = x.new_empty((8, 64 + limits.padding))", tmp_path)
    x = torch.arange(512, device=DEVICE).view(8, 64).to(torch.float32)
    steps = torch.zeros(8, device=DEVICE)
    bound = module.doubled.bind((x, steps))
    run = bound.compile_config(_ROW_PACKETS)
    for padding in (0, 1):
        module.limits.padding = padding
        assert module.doubled.bind((x, steps)) is bound
        rows = run(x, steps)
        assert rows.shape == (8, 64 + padding)
        torch.testing.assert_close(rows[:, :61], x[:, :61] * 2, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("sizes", [(256, 132, 64), (255, 131, 63)])
def test_cuda_packets_of_every_root_loop_match_eager(
    sizes: tuple[int, int, int],
) -> None:
    def draw(n: int) -> torch.Tensor:
        return torch.randint(-8, 9, (n,), device=DEVICE).to(torch.bfloat16)

    first, second, third = sizes
    p, m, q, n, r = map(draw, (first, first, second, second, third))
    new_m, new_n = m * 0.5 + 1, n * 0.5 + 1
    expected = p - new_m, new_m, q - new_n, new_n, r + 1
    out = _steps.bind((p, m, q, n, r)).compile_config(_PACKETS)(p, m, q, n, r)
    for found, exact in zip((p, m, q, n, out), expected, strict=True):
        torch.testing.assert_close(found, exact, rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True)
def _four_updates(p: torch.Tensor) -> None:
    rows, columns = hl.register_block_size(4), hl.register_block_size(256)
    for i in hl.tile(4, block_size=rows):
        for j in hl.tile(256, block_size=columns):
            row, column = i.index[:, None], (j.index - j.begin)[None, :]
            p[row, column] = p[row, column] * 2 + 1


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("guarded", [False, True])
def test_cuda_each_trip_loads_what_the_one_before_it_stored(guarded: bool) -> None:
    # Each of the four trips over j updates the same 64 columns, one packet a thread.
    # A packet that is loaded a trip ahead (_pipe_load) would miss the store before it.
    p = torch.randint(-8, 9, (4, 64), device=DEVICE).float()
    config = helion.Config(
        block_sizes=[4, 64],
        num_threads=[4, 16],
        cute_vector_widths=[1, 4],
        cute_guarded_lanes=guarded,
    )
    bound = _four_updates.bind((p,))
    code = bound.to_code(config)
    assert "cute.arch.load(p.iterator" in code
    assert "_cute_store_u32_vec(p.iterator" in code
    assert "_pipe_load" not in code
    expected = p * 16 + 15
    bound.compile_config(config)(p)
    torch.testing.assert_close(p, expected, rtol=0, atol=0)


_TWO_ROOT_LOOPS = helion.Config(block_sizes=[16, 8, 4, 4], num_threads=[4, 8, 4, 4])


def test_device_loops_of_two_roots_follow_their_own_grids() -> None:
    # The two roots' device loops over block_n run on one strategy, which
    # each body lays out after its own grid's axes: axis 1 after the 1-D
    # grid, axis 2 after the 2-D one.  One branch's axis for both roots made
    # the launch-layout check refuse the other root.
    kernel = helion.kernel(
        device_loops_of_two_roots, backend="cute", static_shapes=True
    )
    bound = cpu_bind(kernel, (torch.empty(64, 64), torch.empty(16, 16, 64)))
    code = bound.to_code(_TWO_ROOT_LOOPS)
    assert "block=(8, 4, 4)" in code
    axes = re.findall(r"cute\.arch\.thread_idx\(\)\[(\d)\]\) \* 4 \+", code)
    assert axes == ["1", "2"], code


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_device_loops_of_two_roots_match_eager() -> None:
    x = torch.randn(64, 64, device=DEVICE)
    y = torch.randn(16, 16, 64, device=DEVICE)
    kernel = helion.kernel(
        device_loops_of_two_roots, backend="cute", static_shapes=True
    )
    shifted, doubled = kernel.bind((x, y)).compile_config(_TWO_ROOT_LOOPS)(x, y)
    torch.testing.assert_close(shifted, x + 1)
    torch.testing.assert_close(doubled, y * 2)
