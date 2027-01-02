"""A SIMT launch must retain the threads required by root and inner tiles."""

from __future__ import annotations

import ast
import contextlib
import itertools
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.backend import _reject_launch_unfit_for_shared_reductions
from helion._compiler.cute.reduce_call import runtime_lane_expr
from helion._compiler.cute.reduction_threads import _joined_by
from helion._compiler.cute.reduction_threads import _refuse_parted_reductions
from helion._compiler.cute.reduction_threads import _size_shared_reductions
from helion._compiler.cute.state import WarpReduction
from helion._testing import default_cute_mma_support
from helion._testing import patch_cute_mma_support
from helion._testing import patch_target_facts
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_collective import collective_config
from helion._testing.cute_collective import collective_kernel
from helion._testing.cute_collective import jagged_inputs
from helion._testing.cute_sibling_roots import BATCHED_PRODUCTS
from helion._testing.cute_sibling_roots import ONE_GROUP_CONFIG
from helion._testing.cute_sibling_roots import sum_of_zeros_ahead_of_a_range
from helion._testing.cute_sibling_roots import two_transposed_gemm_roots
from helion._testing.cute_thread_model import execute_thread_program
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

CPU_DEVICE = "cpu"

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel


@pytest.fixture(autouse=True)
def _cpu_b200() -> Iterator[None]:
    with cpu_target():
        yield


def _selected_config() -> helion.Config:
    # Full-search winner whose root N axis was omitted from the launch guard.
    return helion.Config(
        block_sizes=[1, 1024, 32, 64],
        num_threads=[1, 1024, 0, 0],
        loop_orders=[[0, 1]],
        load_eviction_policies=["l2_last", "streaming", "", "l2_last", "l2_last"],
        cute_vector_widths=[2, 4, 1, 2],
        cute_lane_layouts=["blocked", "strided", "strided", "strided"],
        cute_collective_mma=False,
        cute_collective_compute="warp",
        cute_collective_native_seeded=True,
        cute_collective_stages=4,
        cute_collective_copy="scalar",
        cute_gathered_mma_n=256,
        cute_gathered_mma_stages=3,
    )


def _launch_shape(source: str) -> tuple[int, int, int]:
    shapes = [
        ast.literal_eval(keyword.value)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == "block"
    ]
    assert len(shapes) == 1
    return shapes[0]


def test_selected_jagged_config_cannot_drop_1024_row_threads() -> None:
    inputs = jagged_inputs(batch=256, rows=30856, k=128, n=128)
    bound = collective_kernel(static_shapes=True)._bind_isolated(inputs)
    config = _selected_config()
    before = config.to_json()
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match=r"under-dimension required_thread_block_dims=\(32, 1024, 1\)",
    ):
        bound.to_code(config)
    assert config.to_json() == before


@pytest.mark.parametrize("static_shapes", [False, True])
@pytest.mark.parametrize(
    ("schedule", "static_launch", "dynamic_launch"),
    [
        ("reference", (16, 1, 1), (1, 1, 1)),
        ("serial_n", (1024, 1, 1), (1024, 1, 1)),
        ("auto_n", (32, 32, 1), (32, 1, 1)),
        ("lane_rows", (32, 4, 1), (4, 32, 1)),
    ],
)
def test_jagged_simt_schedules_keep_row_coverage(
    static_shapes: bool,
    schedule: str,
    static_launch: tuple[int, int, int],
    dynamic_launch: tuple[int, int, int],
) -> None:
    inputs = jagged_inputs(batch=256, rows=30856, k=128, n=128)
    bound = collective_kernel(static_shapes=static_shapes)._bind_isolated(inputs)
    if schedule == "reference":
        config = bound.config_spec.autotune_reference_config()
    else:
        settings = _selected_config().config
        settings["num_threads"] = {
            "serial_n": [1, 1024, 1, 1],
            "auto_n": [1, 32, 0, 0],
            "lane_rows": [1, 4, 32, 1],
        }[schedule]
        if schedule == "lane_rows":
            settings["block_sizes"] = [1, 64, 32, 64]
        if not static_shapes:
            # A dynamic N extent stays inside the row loop, so this binding
            # has no root-axis permutation to configure.
            settings.pop("loop_orders")
        config = helion.Config.from_dict(settings)
    source = bound.to_code(config)
    assert _launch_shape(source) == (static_launch if static_shapes else dynamic_launch)
    assert "cute.gemm(" not in source
    if schedule == "serial_n":
        assert f"for lane_2 in range({32 if static_shapes else 8})" in source
        assert (
            "indices_1 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[0])"
            in source
        )
    else:
        assert "for lane_1" in source


@pytest.mark.parametrize("static_shapes", [False, True])
@pytest.mark.parametrize("compute", ["warp", "tcgen05"])
def test_collective_matmul_keeps_its_cooperative_launch(
    static_shapes: bool, compute: str
) -> None:
    inputs = (torch.empty((3, 130, 78)), torch.empty((3, 78, 70)))
    kernel = collective_kernel(batched=True, static_shapes=static_shapes)
    source = kernel._bind_isolated(inputs).to_code(collective_config(compute=compute))
    assert _launch_shape(source) == (4, 32, 1)
    assert "cute.gemm(" in source
    if compute == "tcgen05":
        assert "tcgen05.CtaGroup.ONE" in source
    else:
        assert "warp.MmaTF32Op((16, 8, 8))" in source


def _add_one_per_row(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for row in hl.grid(x.size(0)):
        for a, b, c in hl.tile([x.size(1), x.size(2), x.size(3)]):
            out[row, a, b, c] = x[row, a, b, c] + 1
    return out


@pytest.mark.parametrize(
    "lane_layouts",
    [["blocked", "strided", "strided", "blocked"], ["blocked"] * 4],
    ids=["strided", "blocked"],
)
def test_lane_loop_thread_indices_count_toward_the_launch(
    lane_layouts: list[str],
) -> None:
    """A device loop's nest (its header, the lane loops around its body and
    their setup) is emitted once the loop is closed, but its thread indices
    count on the loop's own axes, whatever the lane layout: two packed tiles
    of 4 x 256 threads need 2048, so the launch, which fell back to the
    packed axis alone, is refused; one tile per CTA still launches its 1024."""
    inputs = (torch.empty((4, 64, 64, 256), dtype=torch.bfloat16, device=CPU_DEVICE),)
    kernel = helion.kernel(
        _add_one_per_row, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = kernel._bind_isolated(inputs)

    def config(tiles_per_block: int) -> helion.Config:
        return helion.Config(
            block_sizes=[32, 1, 256],
            num_threads=[4, 0, 256],
            loop_orders=[[2, 1, 0]],
            flatten_loops=[True],
            cute_vector_widths=[4, 8, 4, 4],
            cute_lane_layouts=lane_layouts,
            cute_tiles_per_block=tiles_per_block,
        )

    with pytest.raises(
        helion.exc.BackendUnsupported,
        match=r"required_thread_block_dims=\(2, 256, 4\)",
    ):
        bound.to_code(config(2))
    assert "block=(256, 4, 1)" in bound.to_code(config(1))


def _nested_copy(x: torch.Tensor) -> torch.Tensor:
    rows, columns = x.shape
    output = torch.empty_like(x)
    for column in hl.tile(columns):
        for row in hl.tile(rows):
            output[row, column] = x[row, column]
    return output


def test_plain_nested_simt_loop_cannot_drop_an_explicit_inner_axis() -> None:
    inputs = (torch.empty((1536, 128), device=CPU_DEVICE),)
    kernel = helion.kernel(
        _nested_copy, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = kernel._bind_isolated(inputs)
    with pytest.raises(helion.exc.BackendUnsupported):
        bound.to_code(helion.Config(block_sizes=[32, 1024], num_threads=[0, 1024]))


def _outer_masked_running_max(x: torch.Tensor) -> torch.Tensor:
    s, r, c = x.shape
    out = torch.empty([s, c], dtype=x.dtype, device=x.device)
    block_r = hl.register_block_size(r)
    for tile_s, tile_c in hl.tile([s, c]):
        acc = hl.full([tile_s, block_r, tile_c], float("-inf"), dtype=x.dtype)
        for tile_r in hl.tile(r, block_size=block_r):
            # ``tile_s.index[:, None]`` keeps tile_s's block: no reduction
            # block is allocated for it.
            flat = tile_s.index[:, None] * r + tile_r.index[None, :]
            valid = (flat < s * r)[:, :, None]
            acc = torch.where(valid, torch.maximum(acc, x[tile_s, tile_r, tile_c]), acc)
        out[tile_s, tile_c] = torch.amax(acc, dim=1)
    return out


def _running_max_beside_dead_sum(x: torch.Tensor) -> torch.Tensor:
    s, r, c = x.shape
    out = torch.empty([s, c], dtype=x.dtype, device=x.device)
    block_r = hl.register_block_size(r)
    for tile_s, tile_c in hl.tile([s, c]):
        acc = hl.full([tile_s, block_r, tile_c], float("-inf"), dtype=x.dtype)
        for tile_r in hl.tile(r, block_size=block_r):
            acc = torch.maximum(acc, x[tile_s, tile_r, tile_c])
        result = torch.amax(acc, dim=1)
        if block_r > 64:
            # A full-slice sum on the side this config never takes.
            result = result + x[tile_s, :, tile_c].sum(1)
        out[tile_s, tile_c] = result
    return out


def test_reduction_without_strategy_reserves_no_axis() -> None:
    # The full-slice sum on the side of the branch this config never takes
    # gets no strategy.  Reserving the leading thread axis for it left the row
    # loop's block none: a lane loop folds the running max into one carried
    # scalar per thread, so it was refused.
    kernel = helion.kernel(
        _running_max_beside_dead_sum,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    bound = kernel._bind_isolated((torch.empty((4, 200, 16), device=CPU_DEVICE),))
    # The amax after the loop combines across threads through shared memory.
    with patch_target_facts(reduction_smem_budget_bytes=232448):
        source = bound.to_code(helion.Config(block_sizes=[16, 4, 16]))
    assert _launch_shape(source) == (4, 16, 16)
    assert "for lane_" not in source


def test_tile_index_slice_beside_a_running_max_reserves_no_axis() -> None:
    # ``tile_s.index[:, None]`` keeps tile_s's block, so it allocates no
    # reduction block and no thread axis is reserved for one: the row loop's
    # block keeps its 16 threads.  Left none, a lane loop would fold the
    # running max into one carried scalar per thread, which is refused.
    kernel = helion.kernel(
        _outer_masked_running_max,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    bound = kernel._bind_isolated((torch.empty((4, 200, 16), device=CPU_DEVICE),))
    assert not any(block.reduction for block in bound.env.block_sizes)
    with patch_target_facts(reduction_smem_budget_bytes=232448):
        source = bound.to_code(helion.Config(block_sizes=[16, 4, 16]))
    assert _launch_shape(source) == (4, 16, 16)
    assert "for lane_" not in source


def _four_full_slices(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out_a, out_b = torch.empty_like(a), torch.empty_like(b)
    out_c, out_d = torch.empty_like(c), torch.empty_like(d)
    for tile_m in hl.tile(a.size(0)):
        out_a[tile_m, :] = a[tile_m, :] * 2
        out_b[tile_m, :] = b[tile_m, :] * 2
        out_c[tile_m, :] = c[tile_m, :] * 2
        out_d[tile_m, :] = d[tile_m, :] * 2
    return out_a, out_b, out_c, out_d


def test_single_thread_reductions_claim_no_thread_axis() -> None:
    # Four full slices, 256, 128, 64 and 32 wide, are four reduction blocks.
    # The widest takes 256 threads and the 4-row tile the rest of the CTA, so
    # the other three are left one live thread each: they walk their extent
    # in a lane loop from the constant 0 and claim no thread axis
    # (``ReductionStrategy._claims_thread_axis``).  Had each claimed one, the
    # launch would have planned the tile on a fifth axis.
    kernel = helion.kernel(
        _four_full_slices, backend="cute", static_shapes=True, autotune_effort="none"
    )
    inputs = tuple(
        torch.empty((64, width), device=CPU_DEVICE) for width in (256, 128, 64, 32)
    )
    source = kernel._bind_isolated(inputs).to_code(helion.Config(block_sizes=[4]))
    assert _launch_shape(source) == (256, 4, 1)
    assert "thread_idx()[3]" not in source
    assert source.count("= cutlass.Int32(0) + cutlass.Int32(synthetic_lane_") == 3


def _outer_masked_row_sums(x: torch.Tensor) -> torch.Tensor:
    s, r, c = x.shape
    out = torch.empty([s, c], dtype=x.dtype, device=x.device)
    block_r = hl.register_block_size(r)
    for tile_s, tile_c in hl.tile([s, c]):
        acc = hl.zeros([tile_s, tile_c], dtype=x.dtype)
        for tile_r in hl.tile(r, block_size=block_r):
            flat = tile_s.index[:, None] * r + tile_r.index[None, :]
            valid = (flat < s * r)[:, :, None]
            acc = acc + torch.where(valid, x[tile_s, tile_r, tile_c], 0.0).sum(1)
        out[tile_s, tile_c] = acc
    return out


def _row_masked_row_sums(x: torch.Tensor) -> torch.Tensor:
    s, r, c = x.shape
    out = torch.empty([s, c], dtype=x.dtype, device=x.device)
    block_r = hl.register_block_size(r)
    for tile_s, tile_c in hl.tile([s, c]):
        acc = hl.zeros([tile_s, tile_c], dtype=x.dtype)
        for tile_r in hl.tile(r, block_size=block_r):
            valid = (tile_r.index < r)[None, :, None]
            acc = acc + torch.where(valid, x[tile_s, tile_r, tile_c], 0.0).sum(1)
        out[tile_s, tile_c] = acc
    return out


def _wide_row_source(fn: Callable[[torch.Tensor], torch.Tensor]) -> str:
    kernel = helion.kernel(
        fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = kernel._bind_isolated((torch.empty((2, 200, 2), device=CPU_DEVICE),))
    with patch_target_facts(reduction_smem_budget_bytes=232448):
        return bound.to_code(helion.Config(block_sizes=[128, 2, 2]))


@pytest.mark.parametrize("fn", [_outer_masked_row_sums, _row_masked_row_sums])
def test_row_tile_wider_than_z_keeps_64_threads(
    fn: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    # Beside the two grid axes the row loop's tile lands on z, which takes 64
    # threads.  Its 128 automatic threads launched an invalid
    # block=(2, 2, 128).  The tile keeps 64 threads, each walking two lanes,
    # whether its mask reads the outer tile's index (``tile_s.index``, the
    # same on every lane) or its own (``tile_r.index``, which each lane
    # offsets).
    source = _wide_row_source(fn)
    assert _launch_shape(source) == (2, 2, 64)
    assert "for lane_0 in range(2)" in source


def test_row_tile_wider_than_z_refuses_a_carry_over_its_lanes() -> None:
    # The running max carries the row tile's dim: with two lanes per thread
    # it would fold both into one carried scalar, so it is refused.
    with pytest.raises(helion.exc.BackendUnsupported, match="own loop's block"):
        _wide_row_source(_outer_masked_running_max)


def _nested_row_sums(x: torch.Tensor) -> torch.Tensor:
    m, n, _ = x.shape
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = x[tile_m, tile_n, :].sum(-1)
    return out


def _running_max_beside_row_sum(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    s, r = x.shape
    block_r = hl.register_block_size(r)
    out = torch.empty([s], dtype=x.dtype, device=x.device)
    for tile_s in hl.tile(s):
        bias = y[tile_s, :].sum(1)
        acc = hl.full([tile_s, block_r], float("-inf"), dtype=x.dtype)
        for tile_r in hl.tile(r, block_size=block_r):
            acc = torch.maximum(acc, x[tile_s, tile_r])
        out[tile_s] = acc.amax(1) + bias
    return out


def _sibling_loops_beside_row_sum(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        scale = y[tile_m, :].sum(-1)
        for tile_a in hl.tile(n):
            out[tile_m, tile_a] = x[tile_m, tile_a] * scale[:, None]
        for tile_b in hl.tile(n):
            out[tile_m, tile_b] = out[tile_m, tile_b] + 1.0
    return out


def _row_sums_beside_unread_grid_tile(x: torch.Tensor) -> torch.Tensor:
    s, r = x.shape
    block_r = hl.register_block_size(r)
    out = torch.zeros([s], dtype=x.dtype, device=x.device)
    for tile_s, _tile_c in hl.tile([s, 4]):
        acc = hl.zeros([tile_s], dtype=x.dtype)
        for tile_r in hl.tile(r, block_size=block_r):
            acc = acc + x[tile_s, tile_r].sum(1)
        out[tile_s] = acc
    return out


def _sibling_maxes_over_one_block(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    s, r = x.shape
    block_r = hl.register_block_size(r)
    out = torch.empty([s], dtype=x.dtype, device=x.device)
    for tile_s in hl.tile(s):
        bias = y[tile_s, :].sum(1)
        m1 = hl.full([tile_s, block_r], float("-inf"), dtype=x.dtype)
        for tile_r in hl.tile(r, block_size=block_r):
            m1 = torch.maximum(m1, x[tile_s, tile_r])
        m2 = hl.full([tile_s, block_r], float("-inf"), dtype=x.dtype)
        for tile_r in hl.tile(r, block_size=block_r):
            m2 = torch.maximum(m2, x[tile_s, tile_r] * 2)
        out[tile_s] = m1.amax(1) + m2.amax(1) + bias
    return out


@pytest.mark.parametrize(
    ("fn", "shapes", "config", "launch"),
    [
        # The tiles take the whole CTA, which leaves the sum one thread.
        (_nested_row_sums, [(64, 256, 32)], {"block_sizes": [8, 128]}, (8, 128, 1)),
        (_nested_row_sums, [(64, 256, 32)], {"block_sizes": [4, 256]}, (4, 256, 1)),
        (_nested_row_sums, [(64, 256, 32)], {"block_sizes": [2, 512]}, (2, 512, 1)),
        # The config gives the sum one thread.
        (
            _nested_row_sums,
            [(64, 256, 32)],
            {"block_sizes": [2, 128], "num_threads": [2, 0, 1]},
            (2, 128, 1),
        ),
        (
            _running_max_beside_row_sum,
            [(2, 200), (2, 2)],
            {"block_sizes": [128, 2], "num_threads": [0, 0, 1], "reduction_loops": [2]},
            (2, 128, 1),
        ),
        # The launch widens the 2-wide sibling loop to the other's 128 threads
        # before the sum takes its share, which leaves it one thread.
        (
            _sibling_loops_beside_row_sum,
            [(64, 256), (64, 32)],
            {"block_sizes": [2, 2, 128]},
            (2, 128, 1),
        ),
        # No graph reads the second grid tile, which takes no thread axis.
        (
            _row_sums_beside_unread_grid_tile,
            [(8, 256)],
            {"block_sizes": [128, 2, 2]},
            (2, 128, 1),
        ),
        # The two loops over one registered block run on one strategy, which
        # the launch lists once per loop: the sum's share of the CTA counts
        # its 128 threads twice and leaves it one thread.
        (
            _sibling_maxes_over_one_block,
            [(64, 256), (64, 32)],
            {"block_sizes": [128, 2]},
            (2, 128, 1),
        ),
    ],
)
def test_loop_tile_on_y_keeps_its_threads(
    fn: Callable[..., torch.Tensor],
    shapes: list[tuple[int, ...]],
    config: dict[str, list[int]],
    launch: tuple[int, int, int],
) -> None:
    # Each inner loop's tile launches on y, which takes 1024 threads.  Counted
    # one axis higher, on z, it was capped at 64 threads with a lane loop over
    # the rest: needless beside the sibling loops and the unread grid tile,
    # and refused for the nested sum (its reduction marker in that lane loop)
    # and the running max (a carry over the loop's lanes).
    kernel = helion.kernel(
        fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    inputs = tuple(torch.empty(shape, device=CPU_DEVICE) for shape in shapes)
    # The amax after the loop combines across threads through shared memory.
    with patch_target_facts(reduction_smem_budget_bytes=232448):
        source = kernel._bind_isolated(inputs).to_code(helion.Config(**config))
    assert _launch_shape(source) == launch
    assert "for lane_" not in source


def _three_level_copy(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_s in hl.tile(x.size(0)):
        for tile_n in hl.tile(x.size(1)):
            for tile_m in hl.tile(x.size(2)):
                out[tile_s, tile_n, tile_m] = x[tile_s, tile_n, tile_m]
    return out


def test_tile_below_an_enclosing_loop_keeps_64_threads_on_z() -> None:
    # The innermost loop's tile lands on z, above the grid tile's axis and
    # the enclosing loop's, each two threads wide.  Counted without the
    # enclosing loop it looked to land on y and kept its 128 automatic
    # threads: an invalid block=(2, 2, 128).
    kernel = helion.kernel(
        _three_level_copy, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = kernel._bind_isolated((torch.empty((4, 64, 256), device=CPU_DEVICE),))
    source = bound.to_code(helion.Config(block_sizes=[2, 2, 128]))
    assert _launch_shape(source) == (2, 2, 64)
    assert "for lane_2 in range(2)" in source


def _root_copy(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_s, tile_n, tile_m in hl.tile(x.size()):
        out[tile_s, tile_n, tile_m] = x[tile_s, tile_n, tile_m]
    return out


def test_root_tile_wider_than_z_keeps_64_threads() -> None:
    # A three-dimensional root tile puts its third block on z, which takes
    # 64 threads: its 128 automatic threads keep 64 and walk the rest in a
    # lane loop.  Uncapped, the root launched an invalid block=(2, 2, 128).
    kernel = helion.kernel(
        _root_copy, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = kernel._bind_isolated((torch.empty((4, 64, 256), device=CPU_DEVICE),))
    source = bound.to_code(helion.Config(block_sizes=[2, 2, 128]))
    assert _launch_shape(source) == (2, 2, 64)
    assert "for lane_2 in range(2)" in source


def _short_row_sums(x: torch.Tensor) -> torch.Tensor:
    m, n, _ = x.shape
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = x[tile_m, tile_n, :].to(torch.float32).sum(-1)
    return out


def test_tile_beside_a_reduction_keeping_threads_keeps_64_threads() -> None:
    # The sum over 32 elements rolls beside the tile's 256 threads, in a
    # chunk of 8 (the flat search space's smallest), and takes x, so the
    # [2, 128] tile lands on y and z: its 128 automatic threads keep 64 and
    # walk the rest in a lane loop.  Counted without the reduction's axis,
    # the tile looked to land on x and y: an invalid block=(4, 2, 128).
    kernel = helion.kernel(
        _short_row_sums, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = kernel._bind_isolated((torch.empty((8, 256, 32), device=CPU_DEVICE),))
    source = bound.to_code(helion.Config(block_sizes=[2, 128]))
    assert _launch_shape(source) == (8, 2, 64)


def _row_sums(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], device=x.device)
    for rows in hl.tile(x.size(0)):
        out[rows] = x[rows, :].sum(-1)
    return out


@pytest.mark.parametrize(("rows", "launch"), [(32, (32, 32, 1)), (64, (16, 64, 1))])
def test_whole_warps_halved_into_a_warp_take_a_power_of_two(
    rows: int, launch: tuple[int, int, int]
) -> None:
    # 96 threads a row, beside 32 rows, halve to 24, and to 12 beside 64.  A
    # warp's fold pairs its lanes at half the group, a quarter and so on: of 24
    # lanes it adds up 16.  The CTA has room for 32 and 16.
    x = torch.arange(64 * 288.0).view(64, 288) % 7
    source = (
        helion.kernel(_row_sums, backend="cute", static_shapes=True)
        .bind((x,))
        .to_code(
            helion.Config(
                block_sizes=[rows], num_threads=[rows, 96], reduction_loops=[128]
            )
        )
    )
    assert _launch_shape(source) == launch
    result = execute_thread_program(source, (x,)).result
    assert isinstance(result, torch.Tensor)
    torch.testing.assert_close(result, x.sum(-1), rtol=0, atol=0)


def _sums_of_two_roots(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], device=x.device)
    for rows in hl.tile(x.size(0)):
        out[0, rows] = x[rows, :].sum(-1)
    for rows in hl.tile(y.size(0)):
        out[1, rows] = y[rows, :].sum(-1)
    return out


def test_whole_warps_of_two_roots_take_a_power_of_two() -> None:
    # The planner of the launch that the roots share fits the 96 threads of a
    # row.  It gave the first row 24 and left one for the second.
    x = torch.arange(32 * 288.0).view(32, 288) % 7
    y = torch.arange(32 * 480.0).view(32, 480) % 5
    bound = helion.kernel(_sums_of_two_roots, backend="cute", static_shapes=True).bind(
        (x, y)
    )
    spec = bound.config_spec
    reduced = {*spec.reduction_block_ids}
    config = helion.Config(
        block_sizes=[32] * len(spec.block_sizes),
        num_threads=[
            96 if block_id in reduced else 32
            for block_id in spec.num_threads.valid_block_ids()
        ],
        reduction_loops=[128] * len(spec.reduction_loops),
    )
    source = bound.to_code(config)
    assert _launch_shape(source) == (32, 1, 32)
    result = execute_thread_program(source, (x, y)).result
    assert isinstance(result, torch.Tensor)
    torch.testing.assert_close(
        result, torch.stack([x.sum(-1), y.sum(-1)]), rtol=0, atol=0
    )


def _sums_and_doubled_rows(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    sums = torch.empty([x.size(0)], device=x.device)
    doubled = torch.empty_like(y)
    for rows in hl.tile(x.size(0)):
        sums[rows] = x[rows, :].sum(-1)
    for row in hl.grid(y.size(0)):
        doubled[row, :] = y[row, :] * 2
    return sums, doubled


@pytest.mark.parametrize(
    ("rows", "columns", "copy_threads", "copy_chunk", "launch"),
    [
        # The sum's 96 threads beside 32 rows give way to 32, which leave the row
        # of 16 one thread.  Beside 16 it would get two, whose columns the other
        # threads of the launch would follow, past the row's end.
        pytest.param(32, 16, 0, None, (32, 32, 1), id="whole"),
        # Beside the sum's 96 the copy keeps the six threads it is left, and with
        # them a trip of 132 of its 256 elements and a mask.  On eight its trip
        # would be 128, without a mask, and threads 8 to 95 would run past the row.
        pytest.param(1, 256, 96, 128, (96, 1, 1), id="rolled"),
    ],
)
def test_whole_warps_beside_a_copied_row_of_another_root(
    rows: int,
    columns: int,
    copy_threads: int,
    copy_chunk: int | None,
    launch: tuple[int, int, int],
) -> None:
    x = torch.arange(32 * 288.0).view(32, 288) % 7
    y = torch.arange(8.0 * columns).view(8, columns)
    source = (
        helion.kernel(_sums_and_doubled_rows, backend="cute", static_shapes=True)
        .bind((x, y))
        .to_code(
            helion.Config(
                block_sizes=[rows],
                num_threads=[rows, 96, copy_threads],
                reduction_loops=[128, copy_chunk],
            )
        )
    )
    assert _launch_shape(source) == launch
    sums, doubled = execute_thread_program(source, (x, y)).result
    torch.testing.assert_close(sums, x.sum(-1), rtol=0, atol=0)
    torch.testing.assert_close(doubled, y * 2, rtol=0, atol=0)


def _whole_rows_of_two_roots(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    first = torch.empty_like(x)
    total = torch.empty([y.size(0)], device=y.device)
    second = torch.empty_like(z)
    for rows in hl.tile(x.size(0), block_size=32):
        first[rows, :] = x[rows, :] * 2
    for row in hl.grid(y.size(0)):
        total[row] = y[row, :].sum(-1)
        second[row, :] = z[row, :] * 2
    return first, total, second


def test_whole_warps_of_a_row_that_does_not_roll_are_halved() -> None:
    # 96 threads beside 32 rows halve to 24, and the row takes 16 of them, as
    # many as the sum in the other root has elements.  On 32 the sum would walk
    # them in a lane loop, with the other row's lanes inside it, which the
    # backend refuses ("reduction marker is nested in a different lane owner").
    x = torch.arange(32 * 288.0).view(32, 288)
    y = torch.arange(2 * 16.0).view(2, 16) % 5
    z = torch.arange(2 * 48.0).view(2, 48)
    source = (
        helion.kernel(_whole_rows_of_two_roots, backend="cute", static_shapes=True)
        .bind((x, y, z))
        .to_code(helion.Config(num_threads=[96, 0, 0]))
    )
    assert _launch_shape(source) == (16, 1, 32)
    first, total, second = execute_thread_program(source, (x, y, z)).result
    torch.testing.assert_close(first, x * 2, rtol=0, atol=0)
    torch.testing.assert_close(total, y.sum(-1), rtol=0, atol=0)
    torch.testing.assert_close(second, z * 2, rtol=0, atol=0)


def _copy_rows_beside_another_root(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    out_y = torch.empty_like(y)
    for tile_s, tile_n in hl.tile([x.size(0), x.size(1)]):
        for tile_m in hl.tile(x.size(2)):
            out[tile_s, tile_n, tile_m] = x[tile_s, tile_n, tile_m]
    for tile_k in hl.tile(y.size(0)):
        out_y[tile_k] = y[tile_k] + 1
    return out, out_y


def test_tile_below_its_own_root_keeps_64_threads_on_z() -> None:
    # The inner loop's tile lands on z, above its own root's two grid axes.
    # Counted from the root with the fewest grid axes (the second root, one
    # thread wide), it looked to land on x and kept its 128 automatic
    # threads: an invalid block=(2, 2, 128).
    kernel = helion.kernel(
        _copy_rows_beside_another_root,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    bound = kernel._bind_isolated(
        (
            torch.empty((8, 8, 256), device=CPU_DEVICE),
            torch.empty((64,), device=CPU_DEVICE),
        )
    )
    source = bound.to_code(helion.Config(block_sizes=[2, 2, 128, 1]))
    assert _launch_shape(source) == (2, 2, 64)
    assert "for lane_2 in range(2)" in source


def _middle_dim_sums(x: torch.Tensor) -> torch.Tensor:
    m, _, n = x.shape
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_n, tile_m in hl.tile([n, m]):
        out[tile_m, tile_n] = x[tile_m, :, tile_n].to(torch.float32).sum(1)
    return out


def test_register_tile_reduction_lays_out_its_tiles() -> None:
    # The register-tile reduction lays the tiles out below its own axis: the
    # vectorized tile's two threads on x, the 128-row tile on y, its own two
    # threads on z.  Counted reduction-first, the row tile looked to land on
    # z and was capped at 64 threads, whose unvectorized lane loop broke the
    # register tile: block=(2, 2, 64) with lane loops instead.
    kernel = helion.kernel(
        _middle_dim_sums, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = kernel._bind_isolated((torch.empty((128, 16, 8), device=CPU_DEVICE),))
    config = helion.Config(
        block_sizes=[4, 128],
        num_threads=[2, 0, 2],
        cute_vector_widths=[1, 2, 1],
        reduction_loops=[None],
    )
    with patch_target_facts(reduction_smem_budget_bytes=232448):
        source = bound.to_code(config)
    assert _launch_shape(source) == (2, 128, 2)
    assert "_cute_grouped_reduce_shared_columns" in source
    # Only the vectorized tile's one-vector lane; the row tile walks none.
    assert "lane_1" not in source


def test_mma_sibling_cannot_drop_a_k_split_dots_lanes() -> None:
    # The first root splits K over 8 threads on z and folds its dot over the
    # kernel's 16 x 16 x 16 lanes; the second root's 4 x 4 tile runs the
    # universal MMA. 4096 threads exceed the block, and the launch fell back
    # to block=(16, 16, 1): 256 threads for a fold over 4096 lanes, with the
    # truncation check lifted by the sibling's cute.gemm. (On the tensor cores
    # both roots would have a program of their own.)
    kernel = helion.kernel(
        two_transposed_gemm_roots,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    config = helion.Config(
        block_sizes=[16, 16, 16, 4, 4, 16], num_threads=[8, 0, 8, 0, 0, 16]
    )
    with patch_cute_mma_support(default_cute_mma_support(tcgen05_f16bf16=False)):
        bound = kernel._bind_isolated(
            (
                torch.empty((64, 256), device=CPU_DEVICE, dtype=torch.bfloat16),
                torch.empty((64, 256), device=CPU_DEVICE, dtype=torch.bfloat16),
                torch.empty((16, 256), device=CPU_DEVICE, dtype=torch.bfloat16),
            )
        )
        with pytest.raises(
            helion.exc.BackendUnsupported,
            match=r"groups of 4096 lanes but the launch block \(16, 16, 1\) runs 256",
        ):
            bound.to_code(config)


def _two_products(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    ab: torch.Tensor,
    cd: torch.Tensor,
) -> None:
    """Two loops of one launch: the outputs are arguments, which may overlap."""
    for tile_m, tile_n in hl.tile(ab.shape):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        ab[tile_m, tile_n] = acc
    for tile_m, tile_n in hl.tile(cd.shape):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(c.size(1)):
            acc = torch.addmm(acc, c[tile_m, tile_k], d[tile_k, tile_n])
        cd[tile_m, tile_n] = acc


def _bind_two_products(
    first: tuple[int, int, int], second: tuple[int, int, int]
) -> BoundKernel:
    kernel = helion.kernel(
        _two_products, backend="cute", static_shapes=True, autotune_effort="none"
    )
    sizes = [size for m, n, k in (first, second) for size in ((m, k), (k, n))]
    outputs = [(m, n) for m, n, _k in (first, second)]
    return kernel._bind_isolated(
        (
            *(torch.empty(size, dtype=torch.bfloat16) for size in sizes),
            *(torch.empty(size) for size in outputs),
        )
    )


def test_a_loop_beside_an_mma_keeps_its_threads() -> None:
    # The first product runs on the MMA and launched block=(2, 64, 1). The
    # second one reads its 32 columns from the threads of axis 0,
    #     indices_4 = tile_offset_4 + thread_idx()[0]
    # so two threads left 30 of every 32 columns unwritten. The guard that
    # refuses this was off in a kernel with a cute.gemm.
    bound = _bind_two_products((96, 80, 1), (1000, 1008, 1024))
    config = helion.Config(
        block_sizes=[128, 64, 16, 32, 32, 512],
        num_threads=[2, 64, 1, 4, 32, 1],
        loop_orders=[[0, 1], [1, 0]],
    )
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match=r"launch block \(2, 64, 1\) drops threads of a root tile that reads 32",
    ):
        bound.to_code(config)


def test_a_sum_over_k_beside_an_mma_keeps_its_threads() -> None:
    # The first product splits the sum over K among 32 threads,
    #     acc = base + warp_reduction_sum(dot_acc, threads_in_group=32)
    # and the second one launched block=(16, 16, 1). Two rows of 16 threads
    # added the same half of the products.
    bound = _bind_two_products((64, 64, 64), (64, 64, 64))
    config = helion.Config(
        block_sizes=[1, 1, 64, 16, 16, 16], num_threads=[1, 1, 32, 16, 16, 16]
    )
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match=r"32 threads on axis 0 share the sum .* \(16, 16, 1\) runs 16 there",
    ):
        bound.to_code(config)


@pytest.mark.parametrize("case", BATCHED_PRODUCTS)
def test_a_batched_product_takes_the_pipeline_in_its_own_launch_alone(
    case: str,
) -> None:
    # The tcgen05 pipeline gives each of six warps a role and launches
    # block=(32, 6, 1). Three kernels put it into a launch of another shape:
    # with explicit thread counts, beside another loop, and with a batch tile
    # that an argument sizes. They launched block=(4, 6, 1) or (16, 6, 1), one
    # or three warps, whose epilogue waited forever for those of the MMA and of
    # the TMA loads.
    fn, settings, launch = BATCHED_PRODUCTS[case]
    bound = helion.kernel(
        fn, backend="cute", static_shapes=True, autotune_effort="none"
    )._bind_isolated(
        (
            torch.empty(4, 512, 256, dtype=torch.bfloat16),
            torch.empty(4, 256, 512, dtype=torch.bfloat16),
            torch.empty(4, 512, 512),
            torch.empty(4096),
            1,
        )
    )
    if case == "narrow rows":
        own = bound.to_code(helion.Config(block_sizes=[1, 128, 32, 32]))
        assert "PipelineTmaUmma.create" in own
        assert _launch_shape(own) == (32, 6, 1)
    config = helion.Config(**settings) if settings else None
    code = bound.to_code(config or bound.config_spec.default_config())
    assert "nvgpu.tcgen05" not in code
    assert _launch_shape(code) == launch


@pytest.mark.parametrize(
    ("helper", "keywords"),
    [
        ("_cute_grouped_reduce_shared_two_stage", ""),
        ("_cute_grouped_reduce_shared_two_stage_fragment", "count=4, "),
        ("_cute_grouped_reduce_shared_tree", "num_threads=128, "),
        ("_cute_grouped_reduce_shared_columns", ""),
    ],
)
def test_a_launch_must_run_whole_groups_of_a_shared_fold(
    helper: str, keywords: str
) -> None:
    # Every shared fold of the flattened thread id needs whole groups, and no
    # more of them than its scratch holds: the scalar two-stage form, the
    # fragment form the vector-loop sink writes, the shared tree and the
    # shared columns.
    call = f"{helper}(v, 'sum', 0.0, lane, {keywords}group_span=128, group_count=2)"
    statements = ast.parse(f"result = {call}").body
    for whole_groups in ((128, 1, 1), (64, 4, 1)):
        _reject_launch_unfit_for_shared_reductions(statements, whole_groups)
    for short in ((64, 1, 1), (96, 2, 1)):
        with pytest.raises(helion.exc.BackendUnsupported, match="groups of 128"):
            _reject_launch_unfit_for_shared_reductions(statements, short)
    with pytest.raises(helion.exc.BackendUnsupported, match="2 groups of 128"):
        _reject_launch_unfit_for_shared_reductions(statements, (128, 4, 1))


_LANE = "(v, 'sum', 0.0, lane, a, b, pre=4, group_span=64, group_count=16"
_WARP = "_cute_grouped_reduce_warp(v, 'sum', 0.0, lane, pre=4, group_span=16)"
_TWO_STAGE = f"_cute_grouped_reduce_shared_two_stage{_LANE})"
_FRAGMENT = (
    "_cute_grouped_reduce_shared_two_stage_fragment(v, r, 'sum', 0.0, lane, a, b, "
    "count=4, pre=4, group_span=64, group_count=16)"
)
_TREE = f"_cute_grouped_reduce_shared_tree{_LANE}, num_threads=1024)"
_COLUMNS = (
    "_cute_grouped_reduce_shared_columns(v, 'sum', 0.0, lane, a, pre=4, group_span=64, "
    "group_count=16)"
)
_PLAIN = "cute.arch.warp_reduction_sum(v, threads_in_group=16)"
_ROWS_ON_X = "cute.arch.thread_idx()[0] + cute.arch.thread_idx()[2] * 4"
_OWN_VALUES = "\n".join(f"v = v + cute.arch.thread_idx()[{axis}]" for axis in range(3))
_NUMBER_IN_THE_LAUNCH = runtime_lane_expr("cutlass.Int32")
# Other threads stand between those of a sum, or some of them are missing.
_PARTED = r"follow one another|counts on \d+ along axis \d, but the launch block"


@pytest.mark.parametrize(
    ("call", "lane", "right", "wrong"),
    [
        # Four rows on x and the elements on z.
        (_WARP, _ROWS_ON_X, [(4, 1, 4), (4, 1, 8)], [(4, 64, 4), (4, 5, 4), (4, 1, 2)]),
        # A row behind the group's threads, or a reduced axis longer than the group.
        (_WARP, "cute.arch.thread_idx()[0]", [(16, 8, 1), (32, 2, 2)], [(8, 2, 1)]),
        # A lane without an axis.
        (_WARP, "cutlass.Int32(0)", [], [(16, 1, 1), (4, 4, 1)]),
        # In shared memory each warp combines its threads first ...
        (_TWO_STAGE, _ROWS_ON_X, [(4, 1, 16), (4, 1, 64)], [(4, 8, 16), (4, 2, 16)]),
        (_FRAGMENT, _ROWS_ON_X, [(4, 1, 16)], [(4, 8, 16)]),
        (_COLUMNS[:-1] + ", fold='warp')", _ROWS_ON_X, [(4, 1, 16)], [(4, 8, 16)]),
        # ... but another axis can stand between whole warps.
        (
            _TWO_STAGE.replace("pre=4", "pre=1"),
            "cute.arch.thread_idx()[0] + cute.arch.thread_idx()[2] * 32",
            [(32, 1, 2), (32, 2, 2)],
            [(16, 2, 2)],
        ),
        # Here each value has a place in shared memory by the thread's lane.
        (_COLUMNS, _ROWS_ON_X, [(4, 1, 16), (4, 8, 16)], []),
        (
            _TWO_STAGE.replace("pre=4, group_span=64", "pre=64, group_span=128"),
            "cute.arch.thread_idx()[0] + cute.arch.thread_idx()[2] * 64",
            [(64, 1, 2), (64, 3, 2)],
            [],
        ),
    ],
)
def test_the_threads_of_a_reduction_follow_one_another(
    call: str,
    lane: str,
    right: list[tuple[int, int, int]],
    wrong: list[tuple[int, int, int]],
) -> None:
    statements = ast.parse(f"{_OWN_VALUES}\nlane = {lane}\ntotal = {call}").body
    for block in right:
        _refuse_parted_reductions(statements, (), block)
    for block in wrong:
        with pytest.raises(helion.exc.BackendUnsupported, match=_PARTED):
            _refuse_parted_reductions(statements, (), block)


# A sum of 128 threads: rows on y and four elements on z.
_FOUR_ON_Z = "cute.arch.thread_idx()[1] + cute.arch.thread_idx()[2] * 32"


@pytest.mark.parametrize(
    ("lane", "block", "error"),
    [
        pytest.param(_FOUR_ON_Z, (1, 32, 4), None, id="as codegen counted"),
        # (``size_shared_reductions`` gives the two threads places of their own.)
        pytest.param(_FOUR_ON_Z, (2, 32, 4), None, id="an axis the lane does not know"),
        # (The first 128 threads have the whole sum.  ``KNOWN_GAPS.md`` has the others.)
        pytest.param(_FOUR_ON_Z, (1, 32, 8), None, id="wider than the group"),
        pytest.param(_FOUR_ON_Z, (1, 32, 2), "has 2 there", id="too few elements"),
        # These 128 lanes follow one another.  But all are of the first element.
        pytest.param(_FOUR_ON_Z, (1, 128, 1), "has 1 there", id="more rows instead"),
        pytest.param(_FOUR_ON_Z, (1, 64, 4), "share places", id="a wider axis below"),
        # Here the elements are on x.
        pytest.param(_NUMBER_IN_THE_LAUNCH, (128, 2, 1), None, id="number: two rows"),
        pytest.param(_NUMBER_IN_THE_LAUNCH, (256, 1, 1), None, id="number: wider"),
        pytest.param(
            _NUMBER_IN_THE_LAUNCH, (64, 2, 1), "has 64 there", id="number: half a group"
        ),
        pytest.param(
            _NUMBER_IN_THE_LAUNCH,
            (192, 2, 1),
            "has 192 there",
            id="number: one and a half",
        ),
        *(
            # ``index_dtype=torch.uint32``, and so on.
            pytest.param(
                runtime_lane_expr(kind), block, error, id=f"{kind}: {block[0]}"
            )
            for kind in ("cutlass.Int64", "cutlass.Uint32", "cutlass.Uint64")
            for block, error in (((128, 2, 1), None), ((64, 2, 1), "has 64 there"))
        ),
        pytest.param(
            "lane_of(x)", (128, 1, 1), "no sum of thread", id="an unknown lane"
        ),
    ],
)
def test_which_launches_can_hold_a_sum(
    lane: str, block: tuple[int, int, int], error: str | None
) -> None:
    pre = 32 if lane == _FOUR_ON_Z else 1
    call = _TWO_STAGE.replace("pre=4, group_span=64", f"pre={pre}, group_span=128")
    statements = ast.parse(f"{_OWN_VALUES}\nlane = {lane}\ntotal = {call}").body
    refused = (
        pytest.raises(helion.exc.BackendUnsupported, match=error)
        if error
        else contextlib.nullcontext()
    )
    _size_shared_reductions(statements, block)
    with refused:
        _refuse_parted_reductions(statements, (), block)


def test_the_threads_of_a_plain_warp_reduction_follow_one_another() -> None:
    # The call does not name the axis: here y, or x and y as for tiles that a reshape
    # merges.
    kept = ast.parse(f"{_OWN_VALUES}\ntotal = {_PLAIN}").body
    on_y, on_both = (
        WarpReduction(16, strides) for strides in (((1, 1),), ((0, 1), (1, 4)))
    )
    for reduction, right, wrong in (
        (on_y, [(1, 16, 1), (1, 16, 4)], [(2, 16, 1), (1, 8, 1), (8, 1, 1)]),
        # (16 threads along x follow one another as well, but have one element on y.)
        (
            on_both,
            [(4, 4, 1), (4, 4, 8)],
            [(4, 1, 4), (8, 4, 1), (16, 1, 1), (1, 1, 1)],
        ),
    ):
        for block in right:
            _refuse_parted_reductions(kept, {reduction}, block)
        for block in wrong:
            with pytest.raises(helion.exc.BackendUnsupported, match=_PARTED):
                _refuse_parted_reductions(kept, {reduction}, block)
            # Dead code elimination dropped it.
            _refuse_parted_reductions(ast.parse("total = 0.0").body, {reduction}, block)


def test_a_sum_of_one_thread_is_right_in_any_launch() -> None:
    # (Its lane is 0 if one thread walks all tiles that a reshape merges.)
    call = "cute.arch.warp_reduction_sum(v, threads_in_group=1)"
    statements = ast.parse(f"{_OWN_VALUES}\ntotal = {call}").body
    for block in ((1, 1, 1), (4, 8, 1)):
        _refuse_parted_reductions(statements, {WarpReduction(1, ())}, block)


@pytest.mark.parametrize("value", ["1.0", "acc + row", "row if mask else 0.0"])
def test_any_threads_join_one_value(value: str) -> None:
    # ``hl.zeros([k]) + y[row]``: no thread has another value, so a group may be any 16
    # threads.  But there must be as many, for the sum.
    body = f"row = cute.arch.block_idx()[0]\nacc = 0.0\nmask = row < 3\nv = {value}\n"
    plain = ast.parse(f"{body}total = {_PLAIN}").body
    grouped = ast.parse(f"{body}lane = {_ROWS_ON_X}\ntotal = {_WARP}").body
    on_y = {WarpReduction(16, ((1, 1),))}
    for block in ((2, 16, 1), (4, 64, 4), (8, 2, 1)):
        _refuse_parted_reductions(plain, on_y, block)
        _refuse_parted_reductions(grouped, (), block)
    for statements, notes in ((plain, on_y), (grouped, ())):
        with pytest.raises(helion.exc.BackendUnsupported, match=_PARTED):
            _refuse_parted_reductions(statements, notes, (4, 1, 2))


def test_an_earlier_sum_gives_all_its_threads_one_value() -> None:
    # ``m = y[i, :].sum(-1)``, added up again over a tile of ``m.expand(16)``.  The first sum
    # joins the threads along x, in shared memory for 64, and the second any 16: all have ``m``.
    x, y = (f"cute.arch.thread_idx()[{axis}]" for axis in range(2))
    load = f"load = cute.arch.block_idx()[0] + {x}"
    plain = f"m = {_PLAIN.replace('(v', '(load')}"
    grouped, again = (
        f"{name} = _cute_grouped_reduce_warp({value}, 'sum', 0.0, {lane}, pre=1, "
        "group_span=16)"
        for name, value, lane in (("m", "load", x), ("total", "m", y))
    )
    shared = (
        f"lane = {_NUMBER_IN_THE_LAUNCH}\n"
        f"m = {_TWO_STAGE.replace('(v', '(load').replace('pre=4', 'pre=1')}"
    )
    on_x = {WarpReduction(16, ((0, 1),))}
    for first, notes, block in (
        (plain, on_x, (16, 16, 1)),
        (grouped, (), (16, 16, 1)),
        (shared, (), (64, 16, 1)),
    ):
        statements = ast.parse(f"{load}\n{first}\n{again}").body
        _refuse_parted_reductions(statements, notes, block)
        # Here the rows are on y, and each has a sum of its own.
        statements = ast.parse(f"{load} + {y}\n{first}\n{again}").body
        with pytest.raises(helion.exc.BackendUnsupported, match=_PARTED):
            _refuse_parted_reductions(statements, notes, block)


@pytest.mark.parametrize(
    "lane",
    [
        _NUMBER_IN_THE_LAUNCH,
        "cute.arch.thread_idx()[0] + 96 * cute.arch.thread_idx()[1]",
    ],
    ids=["block_dim", "numbers"],
)
def test_a_sum_over_the_end_of_a_row_depends_on_the_row(lane: str) -> None:
    # Under (96, 2, 1) the second group of 64 has the last 32 threads of one row and the
    # first 32 of the other.  So the rows get different sums ``m``, and need places of their
    # own for those of 96 threads, though ``load`` is the same in both.
    x = "cute.arch.thread_idx()[0]"
    sums = [
        _TWO_STAGE.replace("(v", f"({value}").replace("lane, a, b", places)
        for value, places in (("load", "lane, a, b"), ("m", f"{x}, c, d"))
    ]
    sizes = [
        "pre=1, group_span=64, group_count=16",
        "pre=1, group_span=96, group_count=2",
    ]
    first, second = (
        call[: call.index("pre=")] + size + ")"
        for call, size in zip(sums, sizes, strict=True)
    )
    source = f"load = {x} // 32\nlane = {lane}\nm = {first}\ntotal = {second}"
    statements = ast.parse(source).body
    _size_shared_reductions(statements, (96, 2, 1))
    assert "cute.arch.thread_idx()[1]" in ast.unparse(statements[-1])


@pytest.mark.parametrize("dims", [(96, 2, 1), (32, 6, 2), (8, 2, 3), (16, 16, 1)])
def test_a_sum_is_the_same_along_the_axes_that_it_joins(
    dims: tuple[int, int, int],
) -> None:
    # For every order in which a lane can count the threads, and every set of axes that the
    # value going in can depend on.
    threads = list(itertools.product(*map(range, dims)))
    checked = 0
    for count, span, pre in itertools.product((1, 2, 3), (32, 48, 64, 96), (1, 4)):
        for axes in itertools.permutations(range(3), count):
            strides, lanes = {}, 1
            for axis in axes:
                strides[axis] = lanes
                lanes *= dims[axis]
            lane = " + ".join(
                f"{step} * cute.arch.thread_idx()[{axis}]"
                for axis, step in strides.items()
            )
            call = ast.parse(
                f"_cute_grouped_reduce_shared_two_stage(v, 'sum', 0.0, {lane}, a, b, "
                f"pre={pre}, group_span={span}, group_count=16)",
                mode="eval",
            ).body
            assert isinstance(call, ast.Call)
            joined = _joined_by({}, (), dims)(call)
            if joined is None or lanes % span:
                continue
            checked += 1
            numbers = [sum(s * t[a] for a, s in strides.items()) for t in threads]
            for n in range(count + 1):
                for read in itertools.combinations(axes, n):
                    groups: dict[tuple[int, int], dict[int, tuple[int, ...]]] = {}
                    for number, t in zip(numbers, threads, strict=True):
                        group = groups.setdefault(
                            (number // span, number % span % pre), {}
                        )
                        group[number] = tuple(t[a] for a in read)
                    sums = {
                        key: sorted(group.values()) for key, group in groups.items()
                    }
                    alike: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
                    for number, t in zip(numbers, threads, strict=True):
                        total = sums[number // span, number % span % pre]
                        rest = tuple(t[a] for a in read if a not in joined)
                        assert alike.setdefault(rest, total) == total
    assert checked


def test_an_earlier_sum_can_have_any_value() -> None:
    # It is 8 here, and 8 of the 16 threads along y are past it.  Under (8, 16, 1) 16 threads
    # that follow one another are two rows along x, so the second sum would be 0 or 16.
    count = "cute.arch.warp_reduction_sum(cutlass.Int32(1), threads_in_group=8)"
    past = f"v = cutlass.Int32(cute.arch.thread_idx()[1] >= {count})"
    notes = {WarpReduction(8, ((0, 1),)), WarpReduction(16, ((1, 1),))}
    statements = ast.parse(f"{past}\ntotal = {_PLAIN}").body
    with pytest.raises(helion.exc.BackendUnsupported, match=_PARTED):
        _refuse_parted_reductions(statements, notes, (8, 16, 1))


def test_a_value_in_a_list_does_not_depend_on_the_others() -> None:
    fills = "v = 1.0\nvalues = []\nvalues.append(v)\nvalues.append(cute.arch.thread_idx()[1])"
    statements = ast.parse(f"{fills}\ntotal = {_PLAIN}").body
    _refuse_parted_reductions(statements, {WarpReduction(16, ((1, 1),))}, (2, 16, 1))


@pytest.mark.parametrize(
    "fills",
    [
        "values = []\nvalues.append(load)",
        "values = [0.0] * 2\nhelper(load, values)",
        "values = cutlass.Vector.zeros(2, 'float32')\nvalues.store(load)",
    ],
)
def test_a_list_or_fragment_holds_what_a_call_puts_there(fills: str) -> None:
    load = "load = cute.arch.thread_idx()[1]"
    statements = ast.parse(f"{load}\n{fills}\nv = values[0]\ntotal = {_PLAIN}").body
    with pytest.raises(helion.exc.BackendUnsupported, match=_PARTED):
        _refuse_parted_reductions(
            statements, {WarpReduction(16, ((1, 1),))}, (2, 16, 1)
        )


@pytest.mark.parametrize(
    ("call", "value", "apart"),
    [
        # The rows of a loop between two others, which knows nothing of axis 1 ...
        (_COLUMNS, "x[cute.arch.thread_idx()[2]]", False),
        # ... or stores by it.
        (_COLUMNS, "x[cute.arch.thread_idx()[2], cute.arch.thread_idx()[1]]", True),
        (_TREE, "x[cute.arch.thread_idx()[2]]", False),
        (_TREE, "x[cute.arch.thread_idx()[2], cute.arch.thread_idx()[1]]", True),
        # A test that all eight threads of axis 1 pass, and one that four pass.
        (
            _COLUMNS,
            "x[0] if cutlass.Int32(cute.arch.thread_idx()[1]) < 8 else 0.0",
            False,
        ),
        (
            _COLUMNS,
            "x[0] if cutlass.Int32(cute.arch.thread_idx()[1]) < 4 else 0.0",
            True,
        ),
        (
            _COLUMNS,
            "0.0\nm = cute.arch.thread_idx()[1] < 8 and c < n\nif m:\n    v = x[0]",
            False,
        ),
        # Elements that a list collects, and assembly that can read the thread's number.
        (_COLUMNS, "[]\nv.append(x[cute.arch.thread_idx()[1]])", True),
        (
            _COLUMNS,
            (
                "_cute_inline_asm_elementwise((), asm='mov.u32 $0, %tid.y;', "
                "constraints='=r', dtype=cutlass.Int32, is_pure=True)"
            ),
            True,
        ),
        # Assembly of its operand alone: here they are the same.
        (
            _COLUMNS,
            (
                "_cute_inline_asm_elementwise((x[0],), asm='tanh.approx.f32 $0, $1;', "
                "constraints='=f,f', dtype=cutlass.Float32, is_pure=True)"
            ),
            False,
        ),
    ],
)
def test_threads_that_hold_other_values_get_places_of_their_own(
    call: str, value: str, apart: bool
) -> None:
    one_group = call.replace("group_count=16", "group_count=1")
    one_group = one_group.replace("num_threads=1024", "num_threads=64")
    source = f"v = {value}\nlane = {_ROWS_ON_X}\ntotal = {one_group}"
    for block, more in (((4, 1, 16), False), ((4, 8, 16), apart)):
        statements = ast.parse(source).body
        _size_shared_reductions(statements, block)
        lane = _ROWS_ON_X + " + cute.arch.thread_idx()[1] * 64" * more
        assert f"lane = {lane}" in map(ast.unparse, statements)
        total = ast.unparse(statements[-1])
        assert f"group_count={8 if more else 1}" in total
        if call == _TREE:
            assert f"num_threads={512 if more else 64}" in total
        _refuse_parted_reductions(statements, (), block)


def test_two_reductions_with_one_lane_get_an_axis_once() -> None:
    """``argmax`` takes the largest value and its place with one lane, over 64 threads here.
    The values differ along two more axes, which the lane does not know."""
    call = (
        "_cute_grouped_reduce_shared_two_stage({}, 'max', 0.0, lane, a, b, pre=1, "
        "group_span=64, group_count=1)"
    )
    statements = ast.parse(
        "v = x[cute.arch.thread_idx()[1], cute.arch.thread_idx()[2]]\n"
        "lane = cutlass.Int64(cute.arch.thread_idx()[0])\n"
        f"largest = {call.format('v')}\nplace = {call.format('largest')}"
    ).body
    _size_shared_reductions(statements, (64, 3, 2))
    assert ast.unparse(statements[1]) == (
        "lane = cutlass.Int64(cute.arch.thread_idx()[0]) "
        "+ cutlass.Int64(cute.arch.thread_idx()[1]) * 64 "
        "+ cutlass.Int64(cute.arch.thread_idx()[2]) * 192"
    )
    assert all("group_count=6" in ast.unparse(call) for call in statements[2:])
    _refuse_parted_reductions(statements, (), (64, 3, 2))


_ROWS_ON_Y = "cute.arch.thread_idx()[0] + cute.arch.thread_idx()[1] * 3"
_COOPERATIVE = (
    "_cute_grouped_reduce_shared_columns([a, b], 'sum', 0.0, lane, c, pre=32, "
    "group_span=64, group_count=2, fold='cooperative')"
)
_WARPS_ON_Y = (
    "cute.arch.thread_idx()[1] + cute.arch.thread_idx()[2] * 32 "
    "+ cute.arch.thread_idx()[0] * 64"
)


@pytest.mark.parametrize(
    ("call", "lane", "right", "wrong", "reason"),
    [
        # Eight rows, where the lane has room for four, run into the next element.
        (_COLUMNS, _ROWS_ON_X, (4, 1, 16), (8, 1, 16), "share places"),
        # A row without a thread: the tree reads its places all the same.
        (
            (
                "_cute_grouped_reduce_shared_tree(v, 'sum', 0.0, lane, a, b, pre=3, "
                "group_span=6, num_threads=6, group_count=1)"
            ),
            _ROWS_ON_Y,
            (3, 2, 1),
            (2, 2, 1),
            "follow one another",
        ),
        # The cooperative fold of two columns has no shuffles between 32 rows, but each
        # thread writes results that others read.
        (_COOPERATIVE, _WARPS_ON_Y, (2, 32, 2), (2, 16, 2), "follow one another"),
        # Two rows, where the lane has room for four.
        (
            "_cute_grouped_reduce_warp(v, 'sum', 0.0, lane, pre=4, group_span=8)",
            "cute.arch.thread_idx()[0] + cute.arch.thread_idx()[1] * 4",
            (4, 2, 1),
            (2, 4, 1),
            "follow one another",
        ),
        # The blocks of a cluster exchange the sums of all their threads, and count them.
        (
            (
                "_cute_grouped_reduce_cluster(v, 'sum', 0.0, lane, buffer, barrier, "
                "group_span=128, cluster_n=2)"
            ),
            "cute.arch.thread_idx()[0]",
            (128, 1, 1),
            (128, 8, 1),
            "whole block",
        ),
        # Here two warps have the lanes of the first one.
        (
            (
                "_cute_grouped_reduce_cluster_online_pair(total, largest, lane, buffer, "
                "barrier, group_span=128, cluster_n=2, scale=None)"
            ),
            "cute.arch.thread_idx()[0]",
            (128, 1, 1),
            (64, 2, 1),
            "counts on 128 along axis 0",
        ),
        # 128 elements on y, where axis 0 had one thread: as many lanes, but one element.
        (
            (
                "_cute_grouped_reduce_block(cute.arch.thread_idx()[1], 'sum', 0.0, lane, "
                "group_span=128)"
            ),
            "cute.arch.thread_idx()[0] + cute.arch.thread_idx()[1]",
            (1, 128, 1),
            (128, 1, 1),
            "counts on 128 along axis 1",
        ),
    ],
)
def test_a_launch_has_the_lanes_that_a_reduction_was_written_for(
    call: str,
    lane: str,
    right: tuple[int, int, int],
    wrong: tuple[int, int, int],
    reason: str,
) -> None:
    statements = ast.parse(f"{_OWN_VALUES}\nlane = {lane}\ntotal = {call}").body
    _refuse_parted_reductions(statements, (), right)
    with pytest.raises(helion.exc.BackendUnsupported, match=reason):
        _refuse_parted_reductions(statements, (), wrong)


@pytest.mark.parametrize(
    ("call", "lane", "block", "sizes"),
    [
        (_COOPERATIVE, _WARPS_ON_Y, (2, 32, 2), "group_count=2"),
        (_COOPERATIVE, _WARPS_ON_Y, (4, 32, 2), "group_count=4"),
        (
            (
                "_cute_grouped_reduce_shared_tree(v, 'sum', 0.0, lane, a, b, pre=1, "
                "group_span=3, num_threads=12, group_count=4)"
            ),
            _ROWS_ON_Y,
            (3, 8, 1),
            "num_threads=24, group_count=8",
        ),
        # Another axis, whose threads hold the same values, needs none.
        (
            _TWO_STAGE.replace("group_count=16", "group_count=1"),
            _ROWS_ON_X,
            (4, 8, 16),
            "group_count=1)",
        ),
        # Nor does the number of a thread in the launch: codegen makes room for 1,024.
        (_TWO_STAGE, _NUMBER_IN_THE_LAUNCH, (64, 2, 1), "group_count=16"),
    ],
)
def test_each_group_of_the_launch_has_places_in_shared_memory(
    call: str, lane: str, block: tuple[int, int, int], sizes: str
) -> None:
    statements = ast.parse(f"lane = {lane}\ntotal = {call}").body
    _size_shared_reductions(statements, block)
    assert sizes in ast.unparse(statements[1])


def test_a_mask_that_all_threads_pass_parts_no_sum() -> None:
    # The mask names the size of the block, which the launch has as a number.
    mask = "m = cute.arch.thread_idx()[1] < _BLOCK_SIZE_0 and c < n"
    call = _COLUMNS.replace("group_count=16", "group_count=1")
    for sizes, groups in (
        ({"_BLOCK_SIZE_0": 8}, 1),
        ({"_BLOCK_SIZE_0": 4}, 8),
        ({}, 8),
    ):
        statements = ast.parse(
            f"v = 0.0\n{mask}\nif m:\n    v = x[0]\nlane = {_ROWS_ON_X}\ntotal = {call}"
        ).body
        _size_shared_reductions(statements, (4, 8, 16), None, sizes)
        assert f"group_count={groups}" in ast.unparse(statements[-1])


def _sums_whose_loads_test_the_other_axis(
    x: torch.Tensor,
    first: torch.Tensor,
    copy: torch.Tensor,
    second: torch.Tensor,
    longer: torch.Tensor,
) -> None:
    for i in hl.tile(16):
        first[i] = (x[i, hl.arange(8)] + x[i, hl.arange(8)]).sum(-1)
        columns = hl.arange(4)
        copy[i, columns] = x[i, columns] + 1
    hl.barrier()
    for i in hl.tile(16):
        second[i] = (x[i, hl.arange(32)] + x[i, hl.arange(32)]).sum(-1)
        columns = hl.arange(16)
        longer[i, columns] = x[i, columns] + 1


def test_a_sum_whose_loads_test_an_axis_that_all_threads_pass_compiles() -> None:
    # All four threads of axis 2 pass the test ``thread_idx()[2] < 4`` around the loads of
    # the second sum, so they hold one value.
    kernel = helion.kernel(
        _sums_whose_loads_test_the_other_axis,
        static_shapes=True,
        autotune_effort="none",
    )
    bound = kernel.bind(
        (
            torch.empty(16, 64),
            torch.empty(16),
            torch.empty(16, 64),
            torch.empty(16),
            torch.empty(16, 64),
        )
    )
    code, block = _launch(bound, block_sizes=[1, 1])
    assert block == (8, 32, 4)
    assert "cutlass.Int32(cute.arch.thread_idx()[2]) < 4 and" in code


def test_a_fold_over_a_list_that_is_filled_later_shuffles() -> None:
    # The list is empty where it is made, so its number of columns is unknown.
    call = _COLUMNS[:-1] + ", fold='cooperative')"
    statements = ast.parse(
        f"v = []\nv.append(a)\nlane = {_ROWS_ON_X}\ntotal = {call}"
    ).body
    _refuse_parted_reductions(statements, (), (4, 1, 16))
    with pytest.raises(helion.exc.BackendUnsupported, match=_PARTED):
        _refuse_parted_reductions(statements, (), (4, 8, 16))


def test_a_group_of_six_is_none_of_a_warp() -> None:
    statements = ast.parse(
        f"lane = {_ROWS_ON_Y}\n"
        "total = _cute_grouped_reduce_warp(v, 'sum', 0.0, lane, pre=3, group_span=6)"
    ).body
    with pytest.raises(helion.exc.BackendUnsupported, match=_PARTED):
        _refuse_parted_reductions(statements, (), (3, 2, 1))


def _sums_beside_a_range(
    u: torch.Tensor, v: torch.Tensor, w: torch.Tensor, p: torch.Tensor, y: torch.Tensor
) -> None:
    for i in hl.tile(u.size(0)):
        u[i, :] = u[i, :] * 2
    for i in hl.grid(w.size(0)):
        v[i, :] = v[i, :] * 2
        total = hl.zeros([], dtype=torch.float32)
        for k in hl.tile(w.size(1)):
            total = total + w[i, k].sum(-1)
        p[i] = total
    for i in hl.tile(y.size(0)):
        columns = hl.arange(64)
        y[i, columns] = y[i, columns] + 1


def _sums_behind_a_range(
    u: torch.Tensor, v: torch.Tensor, w: torch.Tensor, p: torch.Tensor, y: torch.Tensor
) -> None:
    for i in hl.tile(y.size(0)):
        columns = hl.arange(64)
        y[i, columns] = y[i, columns] + 1
    for i in hl.tile(u.size(0)):
        u[i, :] = u[i, :] * 2
    for i in hl.grid(w.size(0)):
        v[i, :] = v[i, :] * 2
        total = hl.zeros([], dtype=torch.float32)
        for k in hl.tile(w.size(1)):
            total = total + w[i, k].sum(-1)
        p[i] = total


def _sums_and_a_range_in_phases(
    u: torch.Tensor, v: torch.Tensor, w: torch.Tensor, p: torch.Tensor, y: torch.Tensor
) -> None:
    for i in hl.tile(u.size(0)):
        u[i, :] = u[i, :] * 2
    hl.barrier()
    for i in hl.grid(w.size(0)):
        v[i, :] = v[i, :] * 2
        total = hl.zeros([], dtype=torch.float32)
        for k in hl.tile(w.size(1)):
            total = total + w[i, k].sum(-1)
        p[i] = total
    hl.barrier()
    for i in hl.tile(y.size(0)):
        columns = hl.arange(64)
        y[i, columns] = y[i, columns] + 1


def _bound(fn: Callable[..., None], *shapes: tuple[int, ...]) -> BoundKernel:
    kernel = helion.kernel(fn, static_shapes=True, autotune_effort="none")
    return kernel.bind(tuple(torch.empty(shape) for shape in shapes))


def _launch(bound: BoundKernel, **options: object) -> tuple[str, tuple[int, int, int]]:
    config = helion.Config(**bound.config_spec.default_config().config | options)
    code = bound.to_code(bound.config_spec.normalized_config(config))
    return code, _launch_shape(code)


@pytest.mark.parametrize("fn", [_sums_beside_a_range, _sums_and_a_range_in_phases])
def test_a_later_range_does_not_part_the_threads_of_a_sum(
    fn: Callable[..., None],
) -> None:
    """The range claims the axis between a row's threads and a sum's.  With 64 threads
    there nearly all sums were wrong at the default config."""
    bound = _bound(fn, (512, 4), (700, 32), (700, 32), (700,), (8, 64))
    with pytest.raises(helion.exc.BackendUnsupported, match=_PARTED):
        _launch(bound)
    # With one thread for the tiles ``k`` there is nothing to combine.
    _launch(bound, num_threads=[0, 1, 0, 0, 0])


def test_a_sum_takes_the_threads_of_an_earlier_range_into_its_stride() -> None:
    """Codegen knows the range here.  The sum takes every 256th thread, no neighbours."""
    bound = _bound(
        _sums_behind_a_range, (512, 4), (700, 32), (700, 32), (700,), (8, 64)
    )
    code, block = _launch(bound)
    assert block == (4, 64, 4)
    assert "pre=256, group_span=1024, group_count=1)" in code


def _sums_and_a_short_range_in_phases(
    u: torch.Tensor, v: torch.Tensor, w: torch.Tensor, p: torch.Tensor, y: torch.Tensor
) -> None:
    for i in hl.tile(u.size(0)):
        u[i, :] = u[i, :] * 2
    hl.barrier()
    for i in hl.grid(w.size(0)):
        v[i, :] = v[i, :] * 2
        total = hl.zeros([], dtype=torch.float32)
        for k in hl.tile(w.size(1)):
            total = total + w[i, k].sum(-1)
        p[i] = total
    hl.barrier()
    for i in hl.tile(y.size(0)):
        columns = hl.arange(8)
        y[i, columns] = y[i, columns] + 1


def test_a_range_does_not_part_the_warps_of_a_sum_between_phases() -> None:
    """The same for a sum of 64 threads, which shared memory joins: each warp would add
    up one element eight times."""
    bound = _bound(
        _sums_and_a_short_range_in_phases,
        (512, 4),
        (700, 32),
        (700, 32),
        (700,),
        (17, 8),
    )
    with pytest.raises(helion.exc.BackendUnsupported, match=_PARTED):
        _launch(bound, block_sizes=[4, 16, 4])


def _rows_beside_a_range_in_phases(
    u: torch.Tensor, w: torch.Tensor, p: torch.Tensor
) -> None:
    for i in hl.tile(u.size(0)):
        u[i] = u[i] * 2
    hl.barrier()
    for i in hl.grid(w.size(0)):
        columns = hl.arange(8)
        total = hl.zeros([8], dtype=torch.float32)
        for k in hl.tile(w.size(1)):
            total = total + w[i, k, columns].sum(0)
        p[i, columns] = total


def _sums_behind_a_phase_with_a_range(
    y: torch.Tensor, w: torch.Tensor, p: torch.Tensor
) -> None:
    for i in hl.tile(y.size(0)):
        columns = hl.arange(8)
        y[i, columns] = y[i, columns] + 1
    hl.barrier()
    for i in hl.grid(w.size(0)):
        total = hl.zeros([], dtype=torch.float32)
        for k in hl.tile(w.size(1)):
            total = total + w[i, k].sum(0)
        p[i] = total


def test_threads_of_a_range_that_hold_one_value_share_their_places() -> None:
    """Eight threads hold each element of ``w[i, k]``.  With eight groups of places the sum
    would take a form that is slower: on a B200 a quarter of the time of such a kernel."""
    bound = _bound(_sums_behind_a_phase_with_a_range, (4, 8), (100, 64), (100,))
    code, block = _launch(bound, block_sizes=[1, 64])
    assert block == (64, 8, 1)
    assert "pre=1, group_span=64, group_count=1)" in code


def test_each_column_of_a_sum_in_shared_memory_has_places_of_its_own() -> None:
    """The eight threads of the range add up a column each, over 64 threads for ``k``.  As
    one group they wrote into one another's places, and 777 of 800 sums were wrong."""
    bound = _bound(_rows_beside_a_range_in_phases, (512,), (100, 64, 8), (100, 8))
    code, block = _launch(bound, block_sizes=[64, 64])
    assert block == (64, 8, 1)
    assert "pre=1, group_span=64, group_count=8)" in code


def _columns_beside_a_longer_range(
    u: torch.Tensor, v: torch.Tensor, w: torch.Tensor, p: torch.Tensor, y: torch.Tensor
) -> None:
    for i in hl.tile(u.size(0)):
        u[i, :] = u[i, :] * 2
    hl.barrier()
    for i in hl.grid(w.size(0)):
        v[i, :] = v[i, :] * 2
        if i == 0:
            columns = hl.arange(8)
            total = hl.zeros([8], dtype=torch.float32)
            for k in hl.tile(w.size(1)):
                total = total + w[i, k, columns].sum(0)
            p[columns] = total
        else:
            longer = hl.arange(16)
            y[i, longer] = y[i, longer] + 1


def _columns_in_a_tile_sized_by_an_argument(
    w: torch.Tensor, p: torch.Tensor, y: torch.Tensor, size: int
) -> None:
    for rows in hl.tile(w.size(0), block_size=size):
        i = rows.begin
        if i == 0:
            columns = hl.arange(8)
            total = hl.zeros([8], dtype=torch.float32)
            for k in hl.tile(w.size(1)):
                total = total + w[i, k, columns].sum(0)
            p[columns] = total
        else:
            longer = hl.arange(16)
            y[i, longer] = y[i, longer] + 1


def test_a_launch_axis_of_an_argument_that_nothing_reads_hides_no_sum() -> None:
    """The size of the rows' axis is only known at the launch.  But nothing reads it, so the
    launch is the static block, with 16 columns where the sum has room for eight."""
    kernel = helion.kernel(
        _columns_in_a_tile_sized_by_an_argument,
        static_shapes=False,
        autotune_effort="none",
    )
    bound = kernel.bind(
        (torch.empty(16, 64, 8), torch.empty(8), torch.empty(16, 16), 8)
    )
    assert _launch(bound, block_sizes=[32])[1] == (1, 32, 16)
    code, block = _launch(bound, block_sizes=[64])
    assert block == (1, 64, 16)
    assert "pre=1, group_span=64, group_count=16)" in code


_BRANCHES = ((512, 4), (16, 4), (16, 32, 8), (8,), (16, 16))


def test_another_branch_can_make_the_axis_of_a_shared_sum_longer() -> None:
    """The branches share an axis, and codegen reaches the longer range last.  Its threads 8
    to 15 hold zeros and wrote them to the places of the next ``k``: no sum was right."""
    code, block = _launch(_bound(_columns_beside_a_longer_range, *_BRANCHES))
    assert block == (4, 16, 16)
    assert "pre=4, group_span=64, group_count=16)" in code


def test_a_shared_sum_has_places_for_the_groups_of_a_later_range() -> None:
    """Codegen has one group of 128 threads when it writes the sum.  The range of the next
    phase adds seven, which stored behind the places of the first."""
    bound = _bound(sum_of_zeros_ahead_of_a_range, (16,), (16,), (4, 32), (4,))
    code, block = _launch(bound, **ONE_GROUP_CONFIG.config)
    assert block == (16, 8, 8)
    assert "pre=16, group_span=128, group_count=8)" in code
