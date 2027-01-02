"""A barrier among the lanes of a packet, run once for all of them
(``helion/_compiler/cute/split_lanes_at_barriers.py``)."""

from __future__ import annotations

import ast
import collections
import functools
import re
import textwrap
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple

import pytest
import torch

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute.split_lanes_at_barriers import split_lanes_at_barriers
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import codes_not_held_to_the_storage_facts
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    import types

    from helion.runtime.kernel import Kernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


def _run(source: str, *, apart: bool = True) -> str:
    body = ast.parse(textwrap.dedent(source)).body
    counts = collections.Counter[str]()

    def new_var(name: str) -> str:
        counts[name] += 1
        return name if counts[name] == 1 else f"{name}_{counts[name] - 2}"

    split_lanes_at_barriers(
        body, frozenset({"x", "y"}), stores_are_apart=lambda: apart, new_var=new_var
    )
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def _same(source: str) -> str:
    return ast.unparse(ast.parse(textwrap.dedent(source)))


@pytest.mark.parametrize("lane", ["vec_lane_1", "reduction_vec_lane_1"])
def test_all_lanes_load_ahead_of_one_barrier(lane: str) -> None:
    # The sum reads what the lanes have loaded, and only behind the barrier, so that it
    # goes from lane to lane in one loop as before.  (The second name is that of a packet
    # of a whole row.)
    def of_the_lane(source: str) -> str:
        return source.replace("vec_lane_1", lane)

    source = of_the_lane("""
        for vec_lane_1 in cutlass.range_constexpr(4):
            at = base + vec_lane_1
            v = cutlass.Float32((x.iterator + at + 1).load())
            cute.arch.sync_threads()
            if mask:
                (x.iterator + at).store(cutlass.BFloat16(v))
            acc = acc + v
    """)
    assert _run(source) == _same(
        of_the_lane("""
        at_by_lane = []
        v_by_lane = []
        for vec_lane_1 in cutlass.range_constexpr(4):
            at = base + vec_lane_1
            v = cutlass.Float32((x.iterator + at + 1).load())
            at_by_lane.append(at)
            v_by_lane.append(v)
        cute.arch.sync_threads()
        for vec_lane_1 in cutlass.range_constexpr(4):
            at = at_by_lane[vec_lane_1]
            v = v_by_lane[vec_lane_1]
            if mask:
                (x.iterator + at).store(cutlass.BFloat16(v))
            acc = acc + v
        """)
    )


def test_a_loop_is_cut_at_each_of_its_barriers() -> None:
    # One that opens the loop, two in a row, and one that closes it.
    assert _run("""
        for vec_lane_1 in cutlass.range_constexpr(4):
            cute.arch.sync_threads()
            old = cute.arch.atomic_add((x.iterator + vec_lane_1).llvm_ptr, val=one, sem='acq_rel')
            cute.arch.sync_threads()
            cute.arch.sync_threads()
            values.append(old)
            cute.arch.sync_threads()
    """) == _same("""
        cute.arch.sync_threads()
        old_by_lane = []
        for vec_lane_1 in cutlass.range_constexpr(4):
            old = cute.arch.atomic_add((x.iterator + vec_lane_1).llvm_ptr, val=one, sem='acq_rel')
            old_by_lane.append(old)
        cute.arch.sync_threads()
        for vec_lane_1 in cutlass.range_constexpr(4):
            old = old_by_lane[vec_lane_1]
            values.append(old)
        cute.arch.sync_threads()
    """)


def test_a_masked_atomic_keeps_the_value_of_its_own_lane() -> None:
    # Each lane binds ``old`` first, so that none reads what another one got.
    assert _run("""
        for vec_lane_1 in cutlass.range_constexpr(2):
            (x.iterator + vec_lane_1).store(one)
            old = cutlass.Int32(0)
            cute.arch.sync_threads()
            if mask:
                old = cute.arch.atomic_add((x.iterator + 9).llvm_ptr, val=one, sem='relaxed')
            values.append(old)
    """) == _same("""
        old_by_lane = []
        for vec_lane_1 in cutlass.range_constexpr(2):
            (x.iterator + vec_lane_1).store(one)
            old = cutlass.Int32(0)
            old_by_lane.append(old)
        cute.arch.sync_threads()
        for vec_lane_1 in cutlass.range_constexpr(2):
            old = old_by_lane[vec_lane_1]
            if mask:
                old = cute.arch.atomic_add((x.iterator + 9).llvm_ptr, val=one, sem='relaxed')
            values.append(old)
    """)


def test_the_lanes_store_together_what_they_have_loaded() -> None:
    # No lane loads behind the store of the one before it, in front of the barrier or
    # behind it.  A store of what waits for no load stays where it is.
    assert _run("""
        for vec_lane_1 in cutlass.range_constexpr(4):
            at = base + vec_lane_1
            (y.iterator + at + 9).store(one)
            v = cutlass.Float32(_cute_element_fill_load_if(x.iterator + at, mask, cutlass.Float16, 0))
            w = v + one
            (y.iterator + at).store(w)
            cute.arch.sync_threads()
            old = cute.arch.atomic_add((y.iterator + at + 1).llvm_ptr, val=one, sem='relaxed')
            if mask:
                (x.iterator + at).store(old)
            (x.iterator + at + 9).store(old)
    """) == _same("""
        at_by_lane = []
        w_by_lane = []
        for vec_lane_1 in cutlass.range_constexpr(4):
            at = base + vec_lane_1
            (y.iterator + at + 9).store(one)
            v = cutlass.Float32(_cute_element_fill_load_if(x.iterator + at, mask, cutlass.Float16, 0))
            w = v + one
            at_by_lane.append(at)
            w_by_lane.append(w)
        for vec_lane_1 in cutlass.range_constexpr(4):
            at = at_by_lane[vec_lane_1]
            w = w_by_lane[vec_lane_1]
            (y.iterator + at).store(w)
        cute.arch.sync_threads()
        old_by_lane = []
        for vec_lane_1 in cutlass.range_constexpr(4):
            at = at_by_lane[vec_lane_1]
            old = cute.arch.atomic_add((y.iterator + at + 1).llvm_ptr, val=one, sem='relaxed')
            old_by_lane.append(old)
        for vec_lane_1 in cutlass.range_constexpr(4):
            at = at_by_lane[vec_lane_1]
            old = old_by_lane[vec_lane_1]
            if mask:
                (x.iterator + at).store(old)
            (x.iterator + at + 9).store(old)
    """)


def test_a_store_stays_beside_a_sum_that_a_later_lane_stores() -> None:
    # The barrier parts the lanes all the same.
    assert _run("""
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = (x.iterator + vec_lane_1).load()
            (y.iterator + vec_lane_1).store(acc + v)
            acc = acc + v
            cute.arch.sync_threads()
            values.append(v)
    """) == _same("""
        v_by_lane = []
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = (x.iterator + vec_lane_1).load()
            v_by_lane.append(v)
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = v_by_lane[vec_lane_1]
            (y.iterator + vec_lane_1).store(acc + v)
            acc = acc + v
        cute.arch.sync_threads()
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = v_by_lane[vec_lane_1]
            values.append(v)
    """)


@pytest.mark.parametrize(
    ("ahead", "behind"),
    [
        # The next lane stores the sum that this lane has added to, or what it may leave.
        ("(x.iterator + vec_lane_1).store(acc)", "acc = acc + one"),
        ("acc = acc + one", "acc = acc * v"),
        ("(x.iterator + vec_lane_1).store(last)", "if mask:\n        last = v"),
        # The entries of two statements alternate.
        ("values.append(one)", "values.append(v)"),
        # Each lane fills the one shared buffer for the other threads.
        ("totals[warp] = v", "v = totals[0]"),
        ("rows[vec_lane_1] = v", "(x.iterator + vec_lane_1).store(rows[0])"),
        # A loop, and calls that nothing is known of.
        ("v = one", "for step in range(n):\n        v = v + one"),
        ("v = one", "v = _cute_inline_asm_elementwise('st.b32', is_pure=False)"),
        ("v = one", "v = _helper(v)"),
        ("v = one", "if _helper(v):\n        v = one + one"),
    ],
)
def test_a_loop_stays_where_its_lanes_depend_on_their_order(
    ahead: str, behind: str
) -> None:
    source = f"""
for vec_lane_1 in cutlass.range_constexpr(4):
    (y.iterator + vec_lane_1).store(one)
    {ahead}
    cute.arch.sync_threads()
    {behind}
"""
    assert _run(source) == _same(source)


def test_a_loop_stays_where_no_lane_accesses_memory_ahead_of_a_barrier() -> None:
    # The loads stand ahead of the loop (``unroll_lane_loads``).
    source = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            load = _lane_unroll_loads_0[vec_lane_1]
            cute.arch.sync_threads()
            (x.iterator + vec_lane_1).store(load)
    """
    assert _run(source) == _same(source)


def test_a_loop_is_cut_where_a_gather_loads_ahead_of_its_barrier() -> None:
    # Its load is a subscript.
    assert _run("""
        for vec_lane_1 in cutlass.range_constexpr(2):
            v = x[picked, vec_lane_1] if picked < 64 else 0
            cute.arch.sync_threads()
            (x.iterator + vec_lane_1).store(v)
    """) == _same("""
        v_by_lane = []
        for vec_lane_1 in cutlass.range_constexpr(2):
            v = x[picked, vec_lane_1] if picked < 64 else 0
            v_by_lane.append(v)
        cute.arch.sync_threads()
        for vec_lane_1 in cutlass.range_constexpr(2):
            v = v_by_lane[vec_lane_1]
            (x.iterator + vec_lane_1).store(v)
    """)


def test_a_list_takes_no_name_that_the_kernel_has() -> None:
    # (Here a pass has made the two names without asking for them.)
    lanes = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = cutlass.Float32((x.iterator + vec_lane_1 + 1).load())
            cute.arch.sync_threads()
            (x.iterator + vec_lane_1).store(v)
    """
    assert "v_by_lane = []" in _run(lanes)
    taken = "v_by_lane = 0\nv_by_lane_0 = 0\n" + textwrap.dedent(lanes)
    assert "v_by_lane_1 = []" in _run(taken)


def test_a_loop_stays_where_two_tensors_may_share_memory() -> None:
    # The first lane's barrier parts its store to ``x`` from the second lane's to ``y``,
    # which may be the same element.
    source = """
        for vec_lane_1 in cutlass.range_constexpr(2):
            (x.iterator + vec_lane_1).store(one)
            (y.iterator + vec_lane_1).store(two)
            cute.arch.sync_threads()
            cute.arch.atomic_add((x.iterator + 9).llvm_ptr, val=one, sem='release')
    """
    assert _run(source, apart=False) == _same(source)
    assert _run(source) != _same(source)


def test_only_the_lanes_of_a_packet_are_cut() -> None:
    # A device loop that the trace unrolls is run step by step.
    source = """
        for step in cutlass.range_constexpr(4):
            v = cutlass.Float32((x.iterator + step).load())
            cute.arch.sync_threads()
            (x.iterator + step + 1).store(v)
    """
    assert _run(source) == _same(source)


def _shift_columns(x: torch.Tensor) -> None:
    n, columns = x.shape
    for tile in hl.tile(columns - 1):
        for tile_r in hl.tile(n):
            x[tile_r, tile] = x[tile_r, tile.index + 1] * 2


def _shift_and_sum_columns(x: torch.Tensor, out: torch.Tensor) -> None:
    n, columns = x.shape
    for tile in hl.tile(columns - 1):
        acc = hl.zeros([tile], dtype=torch.float32)
        for tile_r in hl.tile(n):
            v = x[tile_r, tile.index + 1].to(torch.float32)
            x[tile_r, tile] = v.to(x.dtype)
            acc = acc + torch.sum(v, 0)
        out[tile] = acc


def _store_twice_and_release(
    x: torch.Tensor, y: torch.Tensor, done: torch.Tensor
) -> None:
    for i in hl.tile(x.size(0)):
        x[i] = 1
        y[i] = 2
        hl.atomic_add(done, [i], 1, sem="release")


# Packets of eight along the second dim, two to a tile.
_CONFIG = {
    "block_sizes": [64, 16],
    "num_threads": [64, 2],
    "cute_vector_widths": [1, 8],
}


def _kernel(fn: Callable[..., object], *, static_shapes: bool = True) -> Kernel:
    return helion.kernel(
        fn,
        backend="cute",
        static_shapes=static_shapes,
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )


@pytest.mark.parametrize("fn", [_shift_columns, _shift_and_sum_columns])
def test_an_update_in_place_has_one_barrier_a_packet(fn: Callable[..., None]) -> None:
    args = (torch.empty(4096, 65, dtype=torch.bfloat16), torch.empty(64))
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(_kernel(fn), args[: fn.__code__.co_argcount])
        code = bound.to_code(bound.config_spec.normalized_config(_CONFIG))
    (body,) = [
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    ]
    lanes = [
        ast.unparse(node)
        for node in ast.walk(body)
        if isinstance(node, ast.For) and ast.unparse(node.target) == "vec_lane_1"
    ]
    assert [(".load()" in loop, ".store(" in loop) for loop in lanes] == [
        (True, False),
        (False, True),
    ]
    assert not any("sync_threads" in loop for loop in lanes)
    assert ast.unparse(body).count("cute.arch.sync_threads()") == 1


def test_a_packet_loop_of_two_views_of_one_buffer_stays_whole() -> None:
    buffer, done = (torch.empty(size, dtype=torch.int32) for size in (510, 128))
    apart = (torch.empty(128, dtype=torch.int32), torch.empty(128, dtype=torch.int32))
    lanes = []
    for x, y in ((buffer[254::2], buffer[:256:2]), apart):
        with mock_cuda_unavailable(), cpu_render_target():
            bound = cpu_bind(_kernel(_store_twice_and_release), (x, y, done))
            config = {
                "block_sizes": [128],
                "num_threads": [64],
                "cute_vector_widths": [2],
            }
            code = bound.to_code(bound.config_spec.normalized_config(config))
        lanes.append(code.count("for vec_lane_0 in "))
    assert lanes == [1, 2]


def _store_two_rows_and_release(x: torch.Tensor, done: torch.Tensor) -> None:
    for i in hl.tile(x.size(1)):
        x[1, i] = 1
        x[0, i] = 2
        hl.atomic_add(done, [i], 1, sem="release")


def test_a_packet_loop_stays_whole_where_rows_overlap() -> None:
    # ``x[1, 0]`` and ``x[0, 127]`` are one element of the first tensor.
    done = torch.empty(128, dtype=torch.int32)
    buffer = torch.empty(512, dtype=torch.int32)
    lanes = []
    for stride in (254, 256):
        x = buffer.as_strided((2, 128), (stride, 2))
        with mock_cuda_unavailable(), cpu_render_target():
            bound = cpu_bind(_kernel(_store_two_rows_and_release), (x, done))
            config = {
                "block_sizes": [128],
                "num_threads": [64],
                "cute_vector_widths": [2],
            }
            code = bound.to_code(bound.config_spec.normalized_config(config))
        lanes.append(code.count("for vec_lane_0 in "))
    assert lanes == [1, 2]


def _store_two_windows_and_release(
    x: torch.Tensor, z: torch.Tensor, done: torch.Tensor, step: int
) -> None:
    windows = x.unfold(1, 128, step)
    for tile_b, tile in hl.tile([z.size(0), 128]):
        windows[tile_b, 1, tile] = z[tile_b, tile]
        windows[tile_b, 0, tile] = 2
        hl.atomic_add(done, [tile_b, tile], 1, sem="release")


def _store_two_windows_of_a_result_and_release(
    x: torch.Tensor, z: torch.Tensor, done: torch.Tensor, step: int
) -> torch.Tensor:
    out = torch.empty([1024, 512], dtype=torch.int32, device=x.device)
    windows = out.unfold(1, 128, step)
    for tile_b, tile in hl.tile([z.size(0), 128]):
        windows[tile_b, 1, tile] = z[tile_b, tile]
        windows[tile_b, 0, tile] = 2
        hl.atomic_add(done, [tile_b, tile], 1, sem="release")
    return out


def _store_two_windows_of_a_choice_and_release(
    x: torch.Tensor, z: torch.Tensor, done: torch.Tensor, step: int
) -> None:
    windows = x.unfold(1, 128, step) if step < 129 else x.view(1024, 4, 128)
    for tile_b, tile in hl.tile([z.size(0), 128]):
        windows[tile_b, 1, tile] = z[tile_b, tile]
        windows[tile_b, 0, tile] = 2
        hl.atomic_add(done, [tile_b, tile], 1, sem="release")


@pytest.mark.parametrize("static_shapes", [True, False])
@pytest.mark.parametrize(
    "fn",
    [
        _store_two_windows_and_release,
        _store_two_windows_of_a_result_and_release,
        _store_two_windows_of_a_choice_and_release,
    ],
)
def test_a_packet_loop_stays_whole_where_the_host_code_gives_strides(
    fn: Callable[..., object], static_shapes: bool
) -> None:
    # Windows 0 and 1 are apart in this call and share an element in one with a step of
    # 127, which has the same binding: the barrier of the first lane orders their stores.
    ints = functools.partial(torch.empty, dtype=torch.int32)
    args = (ints(1024, 512), ints(1024, 128), ints(1024, 128), 128)
    config = {
        "block_sizes": [1, 128],
        "num_threads": [1, 64],
        "cute_vector_widths": [1, 2],
    }
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(_kernel(fn, static_shapes=static_shapes), args)
        code = bound.to_code(bound.config_spec.normalized_config(config))
    assert code.count("for vec_lane_1 in ") == 1


def _store_two_rows_of_a_restrided_alias_and_release(
    x: torch.Tensor, done: torch.Tensor, alias: torch.Tensor
) -> None:
    alias.as_strided_((2, 128), (254, 2))
    for i in hl.tile(x.size(1)):
        x[1, i] = 1
        x[0, i] = 2
        hl.atomic_add(done, [i], 1, sem="release")


def test_a_packet_loop_stays_whole_where_an_alias_gets_strides_in_place() -> None:
    # The call gives one tensor twice.  With static shapes the trace has two, and the
    # rows of ``x`` overlap at the launch.
    x = torch.empty(512, dtype=torch.int32).as_strided((2, 128), (256, 2))
    args = (x, torch.empty(128, dtype=torch.int32), x)
    config = {"block_sizes": [128], "num_threads": [64], "cute_vector_widths": [2]}
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(
            _kernel(_store_two_rows_of_a_restrided_alias_and_release), args
        )
        code = bound.to_code(bound.config_spec.normalized_config(config))
    assert code.count("for vec_lane_0 in ") == 1


# What a program keeps in its module, and may change between two calls.
_ROWS = torch.empty(4, 4, 128, dtype=torch.int32)
_LAYOUT = "rows"


def _store_two_rows(x: torch.Tensor, number: int) -> None:
    for tile_b, tile in hl.tile([4, 128]):
        x[tile_b, 1, tile] = 1
        x[tile_b, 0, tile] = 2
        hl.atomic_add(x, [tile_b, 3, tile], 1, sem="release")


def _store_two_rows_of_the_module(x: torch.Tensor, number: int) -> None:
    for tile_b, tile in hl.tile([4, 128]):
        _ROWS[tile_b, 1, tile] = 1
        _ROWS[tile_b, 0, tile] = 2
        hl.atomic_add(_ROWS, [tile_b, 3, tile], 1, sem="release")


def _rows_or_windows(x: torch.Tensor, number: int) -> torch.Tensor:
    return x.view(4, 4, 128) if number > 3 else x.view(4, 512).unfold(1, 128, 127)


def _store_two_rows_of_a_helpers_tensor(x: torch.Tensor, number: int) -> None:
    rows = _rows_or_windows(x, number)
    for tile_b, tile in hl.tile([4, 128]):
        rows[tile_b, 1, tile] = 1
        rows[tile_b, 0, tile] = 2
        hl.atomic_add(rows, [tile_b, 3, tile], 1, sem="release")


def _store_two_rows_of_a_branchs_tensor(x: torch.Tensor, number: int) -> None:
    if _LAYOUT == "rows":
        rows = x.view(4, 4, 128)
    else:
        rows = x.view(4, 512).unfold(1, 128, 127)
    for tile_b, tile in hl.tile([4, 128]):
        rows[tile_b, 1, tile] = 1
        rows[tile_b, 0, tile] = 2
        hl.atomic_add(rows, [tile_b, 3, tile], 1, sem="release")


@pytest.mark.parametrize("static_shapes", [True, False])
@pytest.mark.parametrize(
    ("fn", "lanes"),
    [
        (_store_two_rows, 2),
        (_store_two_rows_of_the_module, 1),
        (_store_two_rows_of_a_helpers_tensor, 1),
        (_store_two_rows_of_a_branchs_tensor, 1),
    ],
)
def test_a_packet_loop_stays_whole_where_a_launch_may_have_another_tensor(
    fn: Callable[..., None], lanes: int, static_shapes: bool
) -> None:
    # An argument whose rows overlap has a binding of its own.  A call with the number 2,
    # or behind a change of the module, has the binding of this one.
    config = {
        "block_sizes": [1, 128],
        "num_threads": [1, 64],
        "cute_vector_widths": [1, 2],
    }
    args = (torch.empty_like(_ROWS), 4)
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(_kernel(fn, static_shapes=static_shapes), args)
        code = bound.to_code(bound.config_spec.normalized_config(config))
    assert code.count("for vec_lane_1 in ") == lanes


class _Selected(NamedTuple):
    """Writes to the tensor that a flag names, which the key does not hold."""

    second: bool
    rows: tuple[torch.Tensor, torch.Tensor]

    @property
    def fn(self) -> Callable[..., None]:
        rows = self.rows[self.second]

        def write(tile_b: Any, tile: Any) -> None:
            hl.store(rows, [tile_b, 1, tile], 1)
            hl.store(rows, [tile_b, 0, tile], 2)
            hl.atomic_add(rows, [tile_b, 3, tile], 1, sem="release")

        return write

    def __call__(self, tile_b: Any, tile: Any) -> None:
        self.fn(tile_b, tile)

    @property
    def __closure__(self) -> tuple[types.CellType, ...] | None:
        return self.fn.__closure__


def _call_in_each_tile(x: torch.Tensor, write: _Selected) -> None:
    for tile_b, tile in hl.tile([4, 128]):
        write(tile_b, tile)


def test_a_packet_loop_stays_whole_where_a_record_hands_out_the_tensor() -> None:
    config = {
        "block_sizes": [1, 128],
        "num_threads": [1, 64],
        "cute_vector_widths": [1, 2],
    }
    buffer = torch.empty(2048, dtype=torch.int32)
    rows = tuple(buffer.as_strided((4, 4, 128), (512, s, 1)) for s in (128, 127))
    with mock_cuda_unavailable(), cpu_render_target():
        args = (torch.empty_like(_ROWS), _Selected(False, rows))
        bound = cpu_bind(_kernel(_call_in_each_tile), args)
        code = bound.to_code(bound.config_spec.normalized_config(config))
    assert code.count("for vec_lane_1 in ") == 1


def test_a_stage_keeps_its_loops_whole() -> None:
    # A stage is bound on its own, and rendered while the kernel's environment waits
    # (``CompileEnvironment.owners``).  The kernel launches it, with tensors that its host
    # code may have changed.
    args = (torch.empty(4096, 65, dtype=torch.bfloat16),)
    with mock_cuda_unavailable(), cpu_render_target():
        stage, kernel = (cpu_bind(_kernel(_shift_columns), args) for _ in range(2))
        config = stage.config_spec.normalized_config(_CONFIG)
        loops = [stage.to_code(config).count("for vec_lane_1 in ")]
        with kernel.env, kernel.env.suspend():
            assert CompileEnvironment.owners() == (kernel.env,)
            loops.append(stage.to_code(config).count("for vec_lane_1 in "))
    assert loops == [2, 1]


@pytest.mark.parametrize("static_shapes", [True, False])
def test_an_open_stride_keeps_the_loop_in_code_without_the_bindings_key(
    static_shapes: bool,
) -> None:
    # With dynamic shapes a tensor whose rows overlap has a binding of its own.  An
    # exported module, with a policy or without, and a graph have no such key.
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(
            _kernel(_shift_columns, static_shapes=static_shapes),
            (torch.empty(4096, 65, dtype=torch.bfloat16),),
        )
        config = bound.config_spec.normalized_config(_CONFIG)

        def loops() -> int:
            return bound.to_code(config).count("for vec_lane_1 in ")

        cut, whole = 2, 1
        assert loops() == cut
        without_a_key = {
            "a module exported under a policy": bound.env.without_per_call_facts,
            **codes_not_held_to_the_storage_facts(bound),
        }
        for name, context in without_a_key.items():
            with context():
                assert loops() == (cut if static_shapes else whole), name
        assert loops() == cut
        # An unversioned bundle launches its code for inputs at any address, and no tensor
        # passes ``traced_tensor_test`` there, also where the export's key has the strides.
        bound.config_spec.unversioned_aot_owner = True
        assert loops() == whole


def test_the_lanes_lists_have_names_of_their_own() -> None:
    def shift(load_by_lane: torch.Tensor) -> None:
        n, columns = load_by_lane.shape
        for tile in hl.tile(columns - 1):
            for tile_r in hl.tile(n):
                load_by_lane[tile_r, tile] = load_by_lane[tile_r, tile.index + 1]

    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(_kernel(shift), (torch.empty(4096, 65, dtype=torch.bfloat16),))
        code = bound.to_code(bound.config_spec.normalized_config(_CONFIG))
    lists = re.findall(r"(\w+) = \[\]\n", code)
    assert len(lists) == 2 and "load_by_lane" not in lists, code


@pytest.mark.cuda
@skipIfNotCUDA()
def test_an_update_in_place_takes_what_the_next_column_held() -> None:
    x = torch.randn(4096, 65, device=DEVICE).bfloat16()
    moved = x.clone()
    bound = _kernel(_shift_columns).bind((moved,))
    bound.compile_config(bound.config_spec.normalized_config(_CONFIG))(moved)
    torch.testing.assert_close(moved[:, :64], x[:, 1:] * 2, rtol=0, atol=0)
