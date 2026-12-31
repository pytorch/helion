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
from typing import Any

import pytest
import torch

import helion
from helion._compiler.cute import promote_output_axis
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
    p: torch.Tensor,
    m: torch.Tensor,
    q: torch.Tensor,
    n: torch.Tensor,
    r: torch.Tensor,
    out: torch.Tensor,
) -> None:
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


_PACKETS = helion.Config(block_sizes=[128], num_threads=[32], cute_vector_widths=[4])


@pytest.mark.parametrize("sizes", [(256, 132, 64), (255, 131, 63)])
def test_every_root_loop_has_packets(sizes: tuple[int, int, int]) -> None:
    first, second, third = sizes
    args = (
        torch.empty(n, dtype=torch.bfloat16)
        for n in (first, first, second, second, third, third)
    )
    code = cpu_bind(_steps, tuple(args)).to_code(_PACKETS)
    for name in "pmqnr":
        assert f"cute.arch.load({name}.iterator" in code, name
    for name in ("p", "m", "q", "n", "out"):
        assert f"_cute_store_u16_vec({name}.iterator" in code, name


def test_code_for_any_address_keeps_its_single_elements(tmp_path: Path) -> None:
    # An AOT bundle without versions runs the code for inputs at any address.
    sizes = (256, 256, 132, 132, 64, 64)
    args = tuple(torch.empty(n, dtype=torch.bfloat16) for n in sizes)
    bound = cpu_bind(_steps, args)
    bound.config_spec.unversioned_aot_owner = True
    code = bound.to_code(_PACKETS)
    assert "cute.arch.load(" not in code
    assert "_cute_store_u16_vec" not in code
    generate_standalone_file("_steps", [code], "", tmp_path)
    # A stage of that kernel is a binding of its own, rendered while the kernel's
    # environment waits: its config spec does not carry the flag, the kernel's does.
    stage = cpu_bind(_steps, args)
    assert not stage.config_spec.unversioned_aot_code
    with bound.env, bound.env.suspend():
        assert stage.to_code(_PACKETS) == code
    assert "cute.arch.load(" in stage.to_code(_PACKETS)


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


# The wrapper reads ``limits`` at each call, and the trace has it as literals.  Of the
# number ``n`` the key of the binding holds the type.
_ROWS = """
import types

import helion
import helion.language as hl
import torch
from helion.autotuner import PowerOfTwoFragment as Powers

limits = types.ModuleType("limits")
limits.which = 0
limits.empty_like = torch.empty_like
limits.dtype = torch.float32
limits.specialize, limits.tile = hl.specialize, hl.tile
limits.fragment = lambda *sizes: Powers(*sizes)
s = torch.empty(8, 64)
size = 8


@helion.kernel(backend="cute", static_shapes={})
def store(
    x: torch.Tensor,
    y: torch.Tensor,
    steps: torch.Tensor,
    rows: torch.Tensor,
    out: torch.Tensor,
    n: int,
    tensors: list[torch.Tensor],
    width: hl.constexpr = 64,
) -> torch.Tensor:
    {}
    {}
        out[i, j] = x[i, j] + 1
    return rows
"""
# A root loop behind the first one, an update in place, and a product that rounds on its
# own.  Each row has 61 of 64 values, so its last packet is partial.
_LOOPS = {
    "later": """for i in hl.tile(8):
        steps[i] = steps[i] + 1
    for i, j in hl.tile([8, 61]):
        rows[i, j] = x[i, j] * 2""",
    "update": """for i, j in hl.tile([8, 61]):
        rows[i, j] = rows[i, j] + x[i, j]""",
    "rounded": """for i, j in hl.tile([8, 61]):
        rows[i, j] = hl._mul_rn(x[i, j], y[i, j]) + x[i, j]""",
}


def _with_rows(
    before: str, loop: str, path: Path, rows: str = "rows", static_shapes: bool = True
) -> ModuleType:
    # (A name of its own for each: code that is compiled for a source is shared.)
    file = path / f"{path.name}_{len(list(path.iterdir()))}.py"
    body = _LOOPS[loop].replace("rows", rows)
    file.write_text(_ROWS.format(static_shapes, before, body))
    return load_generated_module(file)


def _row_packets(loop: str) -> helion.Config:
    first = [8] if loop == "later" else []
    return helion.Config(
        block_sizes=[*first, 1, 64],
        num_threads=[*(1 for _ in first), 0, 16],
        cute_vector_widths=[*(1 for _ in first), 1, 4],
    )


def _bind_rows(
    before: str, loop: str, path: Path, rows: str = "rows", static_shapes: bool = True
) -> BoundKernel:
    args = (*(torch.empty(8, 64) for _ in "xy"), torch.empty(8), torch.empty(8, 64))
    kernel = _with_rows(before, loop, path, rows, static_shapes).store
    return cpu_bind(kernel, (*args, torch.empty(8, 64), 16, [torch.empty(8, 64)]))


def _made(
    before: str, path: Path, static_shapes: bool = True
) -> list[tuple[int, ...]] | None:
    bound = _bind_rows(before, "update", path, static_shapes=static_shapes)
    with bound.env, bound.host_function:
        tensors = promote_output_axis._made_tensors(bound.host_function)
    return None if tensors is None else [tuple(tensor.shape) for tensor in tensors]


@pytest.mark.parametrize("loop", _LOOPS)
def test_a_tensor_that_can_change_has_no_packets_in(loop: str, tmp_path: Path) -> None:
    for before, rows, is_packed in (
        ("m = 8", "rows", True),
        ("rows = x.new_zeros((8, 64))", "rows", True),
        ("rows = rows[:8].view(8, 64)", "rows", True),
        ("m = 8", "tensors[0]", False),
        ("m = 8", "s", False),
        ("rows = x.new_zeros((8, 64 + (n > 64)))", "rows", False),
        # Python skips the message of an assertion that holds.
        ("assert n > 2, (rows := x)", "rows", False),
        # A launch may have x under that name, or the argument with other strides, from
        # resize_ in the place of view.
        ("rows = x if limits.which else rows", "rows", False),
        ("v = (rows.view, rows.resize_)[limits.which]((8, 64))", "rows", False),
    ):
        code = _bind_rows(before, loop, tmp_path, rows).to_code(_row_packets(loop))
        for name in ("rows", "out"):
            is_stored = f"_cute_store_u32_vec({name}.iterator" in code
            assert is_stored == is_packed, (before, rows, name, code)
        assert is_packed or "_cute_store_u32_vec(" not in code, (before, rows, code)


def test_what_a_wrapper_may_have_beside_its_root_loops(tmp_path: Path) -> None:
    for before in (
        "m = 8",
        "a, b = x.shape; m = a * b // 2 - n",
        "a = x.shape; m = a[0]",
        "m: int = -x.size(0) * x.shape[1:][0]; k = (m, [n, x.ndim]); d = x.dtype",
        "a, b = hl.specialize(x.shape); assert a == 8 and x.device",
        "m = hl.register_block_size(8); t = hl.register_tunable('t', Powers(1, 8))",
        "m = x.numel() + x.dim() + x.stride(0) * x.element_size(); c = x.is_contiguous()",
        "assert n > 2, f'{n} of {x.shape[0]:d}'",
        "for i in hl.grid(x.size(0)): steps[i] = n\n    hl.barrier()",
        "m = helion.cdiv(n, 3)",
    ):
        assert _made(before, tmp_path) == [], before
    for before, shape in (
        ("v = torch.empty([3, 1500], dtype=torch.float32, device=x.device)", (3, 1500)),
        ("v = torch.zeros(*x.shape, dtype=x.dtype)", (8, 64)),
        ("a, b = x.shape; v = torch.ones([a, b + 1], dtype=x.dtype)", (8, 65)),
        ("v: torch.Tensor = torch.full((8, 2), -1.0, dtype=x.dtype)", (8, 2)),
        ("v = x.new_empty([*x.shape[:-1], helion.cdiv(x.size(1), 7)])", (8, 10)),
        ("v = x.new_full([x.shape[-1] * 2], 0.0)", (128,)),
        ("v = torch.empty_like(x)", (8, 64)),
        ("v = torch.zeros_like(x, dtype=torch.int32)", (8, 64)),
        ("v = torch.full_like(x[2:4], 1.0)", (2, 64)),
        ("v = x[:-4]", (4, 64)),
        ("v = x[:4].view(2, 2, -1)", (2, 2, 64)),
        ("v = x.view(x.size(0) // 2, 128)", (4, 128)),
        ("v = x.new_empty((8, hl.specialize(x.size(1)) + width))", (8, 128)),
    ):
        assert _made(before, tmp_path) == [shape], (before, _made(before, tmp_path))
    for before in (
        "v = x.new_empty(3); w = v.view(1, 3)",
        "v, w = x[3:4], torch.empty_like(y)",
    ):
        shapes = _made(before, tmp_path)
        assert shapes is not None and len(shapes) == 2, before
    # Nothing else is let through, be it harmless or not.
    for before in (
        "v = rows",
        "v = rows.reshape((8, 64))",
        "v = rows[0]",
        "v = rows[n:]",
        "v = rows.t()",
        "v = limits.empty_like(x)",
        "v = (torch, limits)[limits.which].empty_like(x)",
        "v = torch.empty_like(s)",
        "v = hl.zeros((8, 64), dtype=x.dtype)",
        "v = torch.empty_like(x, dtype=limits.dtype)",
        "v = torch.empty((8, 64))",
        "v = torch.empty((8, 64), dtype=None)",
        "v = torch.empty((8, 64), dtype=x.dtype, out=rows)",
        "v = torch.empty((8, limits.which), dtype=x.dtype)",
        # The trace has 64 for each, and a call with n = 17 or 65 the same binding.
        "v = x.new_empty((8, 64 + (n > 64)))",
        "m = 3 + (n == 16); v = x.new_empty((8, n + 48))",
        "v = x.view(n // 2, -1)",
        "t = x.new_empty((n // 2, 64)); v = t.view(8, -1)",
        "b = hl.register_block_size(8); v = x.new_empty((8, b))",
        "t = x.new_empty((8, n + 48)); v = torch.empty_like(t)",
        "v = x.new_empty((8, 64 + (not n)))",
        "w = n > 64; v = x.new_empty((8, 64 + w))",
        "v = x.new_empty((8, 64 + x.is_contiguous()))",
        "v = x.new_empty((8, x.stride(0)))",
        "v = x.new_empty((8, helion.cdiv(64 + (n > 64), 1)))",
        "v = x.new_empty((8, x.shape[n - 15]))",
        "v = x.new_empty((8, (64 + (n > 64), 2)[0]))",
        "v = x.new_empty((8, *[64 + (n > 64)]))",
        "m = 8; m = 64 + (n > 64); v = x.new_empty((8, m))",
        "torch.empty_like(x)",
        "m = x.is_cuda",
        "m = x.size(limits.which)",
        "m = limits.which",
        "m = size",
        "m = s.shape",
        "m = tensors",
        "m = tensors[0].shape",
        "m = max(n, 2)",
        "m = [i for i in (8, 64)]",
        "m = 8 if n > 2 else 9",
        "m = hl.constexpr(8)",
        "m = hl.specialize(rows.reshape(8, 64).shape)",
        "m = limits.specialize(n)",
        "m = (hl, limits)[limits.which].specialize(n)",
        "m = hl.register_tunable('m', limits.fragment(1, 8))",
        "m = hl.register_tunable('m', Powers(1, len(x.shape)))",
        "assert limits.which < 1",
        "assert n > 2, limits.which",
        "assert n > 2, f'{n} of {limits.which}'",
        "steps[0] = 1",
        "if n > 2: m = 8",
        "for i in limits.tile(8): steps[i] = n",
        "for i in hl.tile(limits.which + 8): steps[i] = n",
        "return rows.view(8, 64)",
    ):
        assert _made(before, tmp_path) is None, before


def test_what_a_wrapper_may_make_of_tensors_with_dynamic_shapes(tmp_path: Path) -> None:
    # The key does not hold the strides that a view gets, or a copy of the layout of x.
    # (For ``empty_like`` the trace has symbols where it cannot tell.)
    for before, is_let_through in (
        ("v = x.new_empty(x.shape)", True),
        ("v = torch.empty([x.size(0), 65], dtype=x.dtype)", True),
        ("a, b = x.shape; v = x.new_empty((8, -b * 2 % 7 + b // a - 1))", True),
        # Each is 64 for 64 columns and 65 for 72, and the trace has 64 for some of them.
        ("v = x.new_empty((8, 64 + (x.size(1) > 64)))", False),
        ("v = x.new_empty((8, 64 + (not x.size(1) - 72)))", False),
        ("v = x.new_empty((8, 56 + (x.size(1) >> 3)))", False),
        ("v = x.new_empty((8, 63 + helion.next_power_of_2(n=x.size(1) // 36)))", False),
        ("v = x.new_empty((8, ((65,) * (x.size(1) // 36) + (64,))[1]))", False),
        ("v = x.new_empty((8, (64, 65, 66)[x.size(1) // 36 - 1]))", False),
        (
            "t = x.new_empty((64, 65)); v = x.new_empty(t.size(dim=x.size(1) // 72))",
            False,
        ),
        # (The trace has 8192 for a quotient of its own that compares equal to it.)
        (
            "p = helion.cdiv(x.size(1), 36); m = 3 + (p == 8192); v = x.new_empty((8, p))",
            False,
        ),
        ("v = torch.empty_like(x)", True),
        ("v = torch.zeros_like(x)", False),
        ("v = x[:4]", False),
        ("v = x.view(x.size(0), -1)", False),
    ):
        shapes = _made(before, tmp_path, static_shapes=False)
        assert (shapes is not None) == is_let_through, before


def test_a_tensor_like_one_with_symbolic_strides_can_change(tmp_path: Path) -> None:
    # A graph with symbolic strides launches the code for a transposed x, too, and with it
    # ``v`` is transposed.
    bound = _bind_rows("v = torch.empty_like(x)", "update", tmp_path)
    env, host = bound.env, bound.host_function
    x = host.params.arguments["x"]
    with env, host:
        (v,) = promote_output_axis._made_tensors(host)
        assert promote_output_axis.traced_tensor_test()(v)
        with env.without_dispatch_guards([env.input_sources[x]]):
            assert not promote_output_axis.traced_tensor_test()(v)


def test_a_tensor_with_another_name_is_no_argument(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The launch passes the tensor of ``y`` as ``rows``.
    bound = _bind_rows("rows = y; y = 0", "later", tmp_path)
    monkeypatch.setattr(promote_output_axis, "_made_tensors", lambda host: [])
    with bound.env, bound.host_function:
        arguments = bound.host_function.params.arguments
        is_traced = promote_output_axis.traced_tensor_test()
        names = [name for name in ("x", "y", "out") if is_traced(arguments[name])]
    assert names == ["x", "out"]


_RESIZED = (
    "shape = x.new_empty((8, 64 + limits.which)).shape; "
    "v = (rows.view, rows.resize_)[limits.which](shape)"
)


# Each loop has packets of its own kind, and each way to change a tensor between two calls
# is one that the key of the binding does not hold.  With 65 values in a row, or 2 bytes a
# value, a packet of the second row stops the GPU (cudaErrorMisalignedAddress).  A packet
# of int32 has the bits of floats.  And a packet of x that is loaded ahead of the stores
# has old values where ``rows`` is x.
@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("loop", _LOOPS)
@pytest.mark.parametrize(
    ("before", "changed", "width"),
    [
        ("rows = x.new_zeros((8, max(n, 64)))", {"n": 65}, 65),
        ("rows = x.new_zeros((8, 64 + (n > 64)))", {"n": 65}, 65),
        ("m = 3 + (n == 16); rows = x.new_zeros((8, n + 48))", {"n": 17}, 65),
        (
            "rows = x.new_zeros((8, 64), dtype=limits.dtype)",
            {"dtype": torch.bfloat16},
            64,
        ),
        ("rows = x.new_zeros((8, 64), dtype=limits.dtype)", {"dtype": torch.int32}, 64),
        ("rows = (x.new_zeros((8, 64)), x)[limits.which]", {"which": 1}, 64),
        ("rows = x if limits.which else x.new_zeros((8, 64))", {"which": 1}, 64),
        (_RESIZED, {"which": 1}, 65),
    ],
)
def test_cuda_a_tensor_that_changes_between_calls_matches_eager(
    before: str, changed: dict[str, Any], width: int, loop: str, tmp_path: Path
) -> None:
    if loop == "update" and "dtype" in changed:
        pytest.skip("CuTe refuses to compile the kernel for another dtype")
    module = _with_rows(before, loop, tmp_path)
    steps, out = torch.zeros(8, device=DEVICE), torch.zeros(8, 64, device=DEVICE)
    y = (torch.arange(512.0, device=DEVICE) % 7).view(8, 64)
    run = bound = None
    for now in ({}, changed):
        x = (torch.arange(512.0, device=DEVICE) % 113).view(8, 64)
        rows = torch.zeros(1024, device=DEVICE)[:512].view(8, 64)
        args = (x, y, steps, rows, out, now.get("n", 16), [y])
        module.limits.which = now.get("which", 0)
        module.limits.dtype = now.get("dtype", torch.float32)
        if run is None or bound is None:
            bound = module.store.bind(args)
            run = bound.compile_config(_row_packets(loop))
        assert module.store.bind(args) is bound
        is_x = "which" in now and width == 64
        stored = x * (2 if loop == "later" else 1 if loop == "update" else y + 1)
        expected = stored + (x if loop == "update" and is_x else 0)
        added = (expected if is_x else x) + 1
        found = run(*args)
        assert (found is x) == is_x
        assert found.shape == (8, width if now else 64)
        assert found.dtype == now.get("dtype", torch.float32)
        assert torch.equal(found[:, :61], expected[:, :61].to(found.dtype))
        assert torch.equal(out[:, :61], added[:, :61])


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("loop", "before", "static_shapes"),
    [
        *((loop, "rows = x.new_zeros(x.shape)", True) for loop in _LOOPS),
        *((loop, "rows = x.new_zeros(x.shape)", False) for loop in _LOOPS),
        ("later", "base = x.new_zeros((9, 64)); rows = base[1:]", True),
        ("later", "base = x.new_zeros(512); rows = base.view(8, -1)", True),
    ],
)
def test_cuda_packets_into_tensors_that_the_wrapper_makes_match_eager(
    loop: str, before: str, static_shapes: bool, tmp_path: Path
) -> None:
    kernel = _with_rows(before, loop, tmp_path, static_shapes=static_shapes).store
    run = bound = None
    # (With dynamic shapes a call with 8 more values in a row runs the same code.)
    for width in (64,) if static_shapes else (64, 72):
        x = (torch.arange(8.0 * width, device=DEVICE) % 113).view(8, width)
        y = (torch.arange(8.0 * width, device=DEVICE) % 7).view(8, width)
        steps, out = torch.zeros(8, device=DEVICE), torch.zeros_like(x)
        args = (x, y, steps, torch.zeros_like(x), out, 16, [steps + 1])
        if run is None or bound is None:
            bound = kernel.bind(args)
            config = _row_packets(loop)
            assert "_cute_store_u32_vec(rows.iterator" in bound.to_code(config)
            run = bound.compile_config(config)
        assert kernel.bind(args) is bound
        expected = x * (2 if loop == "later" else 1 if loop == "update" else y + 1)
        found = run(*args)
        assert found.shape == x.shape
        assert torch.equal(found[:, :61], expected[:, :61])
        assert torch.equal(out[:, :61], (x + 1)[:, :61])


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
    args = (p, m, q, n, r, torch.empty_like(r))
    _steps.bind(args).compile_config(_PACKETS)(*args)
    for found, exact in zip((p, m, q, n, args[-1]), expected, strict=True):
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
