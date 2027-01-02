"""What an elementwise kernel runs without a search on a B200 or a GB300."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import pytest
import torch

import helion
from helion._compiler.cute.loop_launch_config import CONFIGS_KEY
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import cpu_codegen_target
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion.autotuner.aot_compile import generate_standalone_file
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    import contextlib
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


def _add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i, j in hl.tile(out.shape):
        out[i, j] = x[i, j] + y[i, j]
    return out


def _add_elements(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    a, b, c = x.view(-1), y.view(-1), out.view(-1)
    for i in hl.tile(a.size(0)):
        c[i] = a[i] + b[i]
    return out


def _add_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :] = x[i, :] + y[i, :]
    return out


def _columns_in_a_row(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        for j in hl.tile(x.size(1)):
            out[i, j] = x[i, j] + y[i, j]
    return out


def _look_up(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = torch.empty(ids.shape, dtype=table.dtype, device=table.device)
    for i, j in hl.tile(ids.shape):
        out[i, j] = table[ids[i, j]]
    return out


def _look_up_rows(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    shape = [ids.size(0), table.size(1)]
    out = torch.empty(shape, dtype=table.dtype, device=table.device)
    for i in hl.tile(ids.size(0)):
        out[i, :] = table[ids[i], :]
    return out


def _remainders_below_zero(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for i in hl.tile(1, x.size(0)):
        out[i] = x[i] + torch.fmod(-60 + i.index, 8)
    return out


def _remainders_in_a_row(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for i, j in hl.tile([0, 1], [x.size(0), x.size(1)]):
        out[i, j] = x[i, j] + torch.fmod(-60 + j.index[None, :], 8)
    return out


def _quotients_by_a_negative(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for i in hl.tile(1, x.size(0)):
        out[i] = x[i] + i.index // -8
    return out


def _remainders_from_below_zero(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for i in hl.tile(-61, x.size(0) - 61):
        out[i.index + 61] = x[i.index + 61] + torch.fmod(i.index, 8)
    return out


def _remainders_by_prims(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for i in hl.tile(1, x.size(0)):
        eight = hl.full([i], 8, dtype=torch.int64)
        shifted = (-60 + i.index).to(torch.int64)
        out[i] = x[i] + torch.ops.prims.fmod.default(shifted, eight)
    return out


def _positions(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for i in hl.tile(1, x.size(0)):
        out[i] = x[i] + (-60 + i.index) % 8
    return out


def _look_up_beside_positions(
    ids: torch.Tensor, table: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for i in hl.tile(1, ids.size(0)):
        out[i] = table[ids[i]] + (-60 + i.index) % 8
    return out


def _look_up_beside_remainders(
    ids: torch.Tensor, table: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for i in hl.tile(1, ids.size(0)):
        out[i] = table[ids[i]] + torch.fmod(-60 + i.index, 8)
    return out


def _take_in_the_tile(x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i, j in hl.tile(x.shape):
        out[i, j] = torch.gather(x[i, j], 0, ids[i, j])
    return out


def _add_the_first_row(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    for i, j in hl.tile(x.shape):
        x[i, j] = x[i, j] + x[0, j]
    return x


def _add_in_place(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    for i, j in hl.tile(x.shape):
        x[i, j] = x[i, j] + y[i, j]
    return x


def _add_a_part(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    part = x.as_strided((4096, 4096), (4096, 1), 5)
    out = torch.empty_like(y)
    for i, j in hl.tile(y.shape):
        out[i, j] = part[i, j] + y[i, j]
    return out


def _two_loops_of_one_tile(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    a, b, c = x.view(-1), y.view(-1), out.view(-1)
    size = hl.register_block_size(1, 4096)
    for i in hl.tile(a.size(0), block_size=size):
        b[i] = a[i] + 1
    for i in hl.tile(a.size(0), block_size=size):
        c[i] = b[i] * 2
    return out


def _scale_rows(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :] = x[i, :] * scale[i, None]
    return out


def _scale_rows_into(
    out: torch.Tensor, x: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    for i in hl.tile(x.size(0)):
        out[i, :] = x[i, :] * scale[i, None]
    return out


def _scale_real_parts(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :, 0] = x[i, :, 0] * scale[i, None]
    return out


def _copy_rows_beside_pairs(x: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    doubled = torch.empty_like(pairs)
    for i, j in hl.tile(pairs.shape):
        out[i, j, :] = x[i, j, :]
        doubled[i, j] = pairs[i, j] * 2
    return doubled


def _add_from_the_last_axis(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for j, i in hl.tile([x.size(1), x.size(0)]):
        out[i, j] = x[i, j] + y[i, j]
    return out


def _add_from_the_second_axis(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for j, i, k in hl.tile([x.size(1), x.size(0), x.size(2)]):
        out[i, j, k] = x[i, j, k] + y[i, j, k]
    return out


def _gelu_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :] = torch.nn.functional.gelu(x[i, :])
    return out


def _join_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    n = x.size(1)
    size = [x.size(0), n + y.size(1)]
    out = torch.empty(size, dtype=x.dtype, device=x.device)
    for i in hl.tile(x.size(0)):
        out[i, :n] = x[i, :]
        out[i, n:] = y[i, :]
    return out


def _double_matrices(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :, :] = x[i, :, :] * 2
    return out


def _take_planes(x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :, :] = x[i, ids[:], :]
    return out


def _double_columns(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(1)):
        out[:, i] = x[:, i] * 2
    return out


def _split(
    elements: torch.Tensor, scale: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    x = elements.view(like.size(0), -1)
    first = like.size(1)
    left = torch.empty_like(like)
    rest = [x.size(0), x.size(1) - first]
    right = torch.empty(rest, dtype=x.dtype, device=x.device)
    for i in hl.tile(x.size(0)):
        left[i, :] = x[i, :first] * scale[i, None]
        right[i, :] = x[i, first:] * scale[i, None]
    return right


def _scale_bytes(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    for i in hl.tile(x.size(0)):
        out[i, :] = x[i, :].to(torch.float32) * 0.1
    return out


def _upper_triangle(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i, j in hl.tile(x.shape):
        out[i, j] = torch.where(j.index[None, :] >= i.index[:, None], x[i, j], 0.0)
    return out


def _rotate(q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(q)
    half = q.size(3) // 2
    for b, h, t in hl.tile(q.shape[:3]):
        left, right = q[b, h, t, :half], q[b, h, t, half:]
        # (torch records about the strides of these that the sizes of ``t`` and of a row
        # multiply to more than a row.)
        c, s = cos[t, :][None, None], sin[t, :][None, None]
        out[b, h, t, :half] = left * c - right * s
        out[b, h, t, half:] = right * c + left * s
    return out


def _rotate_within(
    q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """The second statement reads the half that the first one wrote."""
    half = q.size(2) // 2
    for b, t in hl.tile(q.shape[:2]):
        q[b, t, :half] = q[b, t, :half] * cos[t, :][None]
        q[b, t, half:] = q[b, t, half:] + q[b, t, 1 : half + 1]
    return q


def _add_by_tile_size(x: torch.Tensor) -> torch.Tensor:
    """The trace takes the comparison at its own tile, and keeps one number."""
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        out[t] = x[t] + ((t.block_size > 64) + 1)
    return out


def _double_into_longer_rows(x: torch.Tensor, n: int) -> torch.Tensor:
    """Of ``n`` the key of the binding has the type, so that the rows of ``out`` can lie
    further apart in a later call."""
    out = x.new_zeros((x.size(0), x.size(1) + (n > 64)))
    for i, j in hl.tile(x.shape):
        out[i, j] = 2 * x[i, j]
    return out


def _fill_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :] = 3.0
    return out


def _bind(
    kernel: Callable[..., torch.Tensor], *args: object, static_shapes: bool = True
):
    return helion.kernel(
        kernel, backend="cute", static_shapes=static_shapes, autotune_effort="none"
    )._bind_isolated(args)


def _runs_over_all_axes(bound: BoundKernel[Any]) -> bool:
    """Whether the loop runs untuned over tiles of all axes
    (``test_cute_memory_order_tiles.py``), and not as it is written."""
    start = bound._unsearched_default_config()
    if CONFIGS_KEY in start.config:
        return True
    assert start == bound.config_spec.default_config()
    return False


def _pair(*shape: int, dtype: torch.dtype = torch.float32) -> list[torch.Tensor]:
    return [torch.empty(shape, dtype=dtype) for _ in range(2)]


def _halves(*shape: int) -> list[torch.Tensor]:
    *_, positions, columns = shape
    shapes = (shape, (positions, columns // 2), (positions, columns // 2))
    return [torch.empty(size, dtype=torch.bfloat16) for size in shapes]


def _rows(rows: int, columns: int) -> tuple[torch.Tensor, torch.Tensor]:
    ids = torch.zeros(rows, dtype=torch.int32)
    return ids, torch.empty(4096, columns, dtype=torch.bfloat16)


@pytest.mark.parametrize(
    "target",
    [
        pytest.param(lambda: cpu_codegen_target((10, 0)), id="b200"),
        pytest.param(gb300_target, id="gb300"),
    ],
)
def test_an_elementwise_kernel_starts_in_packets(
    target: Callable[[], contextlib.AbstractContextManager[None]],
) -> None:
    """The default took one thread per element of a tile of [32, 32] and loaded one
    element at a time.  The sum and the multiple of rows run over tiles of both axes now,
    and have this default as they are written."""
    with target(), forbid_cuda_work():
        for kernel, args, blocks, threads, widths in (
            (_add, _pair(4096, 4096), [1, 2048], [0, 256], [1, 4]),
            (
                _add,
                _pair(4096, 4096, dtype=torch.bfloat16),
                [1, 4096],
                [0, 256],
                [1, 8],
            ),
            (_add_elements, _pair(4096, 4096), [2048], [256], [4]),
            (_add_rows, _pair(4096, 4096), [2], [0, 128], [4, 1]),
            (_look_up_rows, _rows(4096, 4096), [2], [0, 128], [8, 1]),
            # (The scale is contiguous along the tile. In packets of four of them every
            # thread walked whole rows.)
            (
                _scale_rows,
                (torch.empty(4096, 4096), torch.empty(4096)),
                [2],
                [0, 128],
                [4, 1],
            ),
            # Each element is read where it is written, and nowhere else.
            (_add_in_place, _pair(4096, 4096), [1, 2048], [0, 256], [1, 4]),
            # The places of the elements are no rows in memory.
            (
                _upper_triangle,
                (torch.empty(4096, 4096),),
                [1, 2048],
                [0, 256],
                [1, 4],
            ),
            # The parts of a row have the same threads: a block has 64.
            (
                _join_rows,
                (torch.empty(16384, 512), torch.empty(16384, 64)),
                [4],
                [4, 16, 16],
                [8, 8, 1],
            ),
            # Each thread walks the eight rows of a matrix.
            (
                _double_matrices,
                (torch.empty(1024, 8, 1024, dtype=torch.bfloat16),),
                [2],
                [0, 1, 128],
                [1, 8, 1],
            ),
            # Two stores, of the two halves of a row.
            (
                _rotate,
                _halves(4, 16, 4096, 64),
                [1, 1, 64],
                [0, 0, 0, 4],
                [8, 1, 1, 1],
            ),
        ):
            bound = _bind(kernel, *args)
            default = bound.config_spec.default_config()
            assert default.config["block_sizes"] == blocks
            assert default.config["num_threads"] == threads
            assert default.config["cute_vector_widths"] == widths
            assert "ir.VectorType.get(" in bound.to_code(default)
            assert _runs_over_all_axes(bound) == (kernel in (_add_rows, _scale_rows))


@pytest.mark.parametrize(
    ("columns", "dtype", "rows", "threads", "width", "rolled"),
    [
        # Two packets for each of two threads, and four for each of more.
        (32, torch.bfloat16, 128, 2, 8, None),
        (256, torch.bfloat16, 32, 8, 8, None),
        (1024, torch.int32, 4, 64, 4, None),
        # Rows that start with half a packet, and with a quarter of one.
        (500, torch.bfloat16, 8, 32, 4, None),
        (50, torch.float32, 32, 8, 2, None),
        # As many threads as hold the row at once, up to 512 of them.
        (4096, torch.float32, 2, 128, 4, None),
        (5000, torch.float32, 1, 256, 4, None),
        (65536, torch.bfloat16, 1, 512, 8, 4096),
    ],
)
def test_rows_of_any_length_start_in_packets(
    columns: int,
    dtype: torch.dtype,
    rows: int,
    threads: int,
    width: int,
    rolled: int | None,
) -> None:
    """The seeds with a packet for each thread were for rows of whole warps of them:
    16384 rows of 1000 columns of bf16 took 60.6 us to look up, one element at a time, and
    take 10.9."""
    with gb300_target(), forbid_cuda_work():
        ids = torch.zeros(2**24 // columns, dtype=torch.int32)
        bound = _bind(_look_up_rows, ids, torch.empty(4096, columns, dtype=dtype))
        config = bound._unsearched_default_config().config
        assert config["block_sizes"] == [rows]
        assert config["num_threads"] == [0, threads]
        assert config["cute_vector_widths"] == [width, 1]
        assert config["reduction_loops"] == [rolled]
        assert "ir.VectorType.get(" in bound.to_code()


def test_a_thread_takes_one_packet_at_a_time_of_a_row_that_none_can_hold() -> None:
    """No row of a gelu is held whole (``takes_slice_packets``), and in chunks of 1024
    elements for 256 threads it was moved element by element: 36.4 us, and 13.0 in chunks of
    2048."""
    with gb300_target(), forbid_cuda_work():
        bound = _bind(_gelu_rows, torch.empty(2048, 8192, dtype=torch.bfloat16))
        config = bound._unsearched_default_config().config
        assert config["num_threads"] == [0, 256]
        assert config["reduction_loops"] == [2048]
        # A load and a store.
        assert bound.to_code().count("ir.VectorType.get(") == 2


def test_a_packet_holds_whole_elements_of_every_type() -> None:
    """Rows of 1000 bytes start with half a packet of 16 bytes, which is eight elements of
    int8 and more than the four of fp32."""
    with gb300_target(), forbid_cuda_work():
        bound = _bind(_scale_bytes, torch.empty(16384, 1000, dtype=torch.int8))
        config = bound._unsearched_default_config().config
        assert config["cute_vector_widths"] == [4, 1]
        assert config["num_threads"] == [0, 64]


def test_a_kernel_that_loads_nothing_has_the_threads_of_a_row() -> None:
    """Rows of 1000 columns took 17.8 us to fill, and take 11.0."""
    with gb300_target(), forbid_cuda_work():
        bound = _bind(_fill_rows, torch.empty(16384, 1000))
        config = bound._unsearched_default_config().config
        assert config["block_sizes"] == [4]
        assert config["num_threads"] == [0, 64]


def test_the_other_elementwise_loops_as_written_keep_their_default() -> None:
    """A few elements take as long as their launch, two loops have not been timed, a
    load that waits for its address has a default of its own, and rows of 1001 columns
    of bf16, or of any number of int16, have no packets.  The packets of the last five
    would be those of the scale or of the pairs, for each of which a thread walks whole
    rows: with dynamic shapes only the launch has the length of a row, two parts of 1001
    and 999 columns have no number of threads in common, rows of every other element have
    no packets, and neither do real parts or rows of 1001 columns of fp32.  Some of these
    run untuned over tiles of all axes instead."""
    over_all_axes = (
        _add_rows,
        _scale_rows_into,
        _scale_real_parts,
        _double_columns,
        _add_from_the_last_axis,
        _add_from_the_second_axis,
        _double_matrices,
    )
    with gb300_target(), forbid_cuda_work():
        for kernel, args in (
            (_add, _pair(64, 64)),
            (_columns_in_a_row, _pair(4096, 4096)),
            (_two_loops_of_one_tile, _pair(4096, 4096)),
            (_add_rows, _pair(300, 1001, dtype=torch.bfloat16)),
            (_add_rows, _pair(4096, 4096, dtype=torch.int16)),
        ):
            bound = _bind(kernel, *args)
            default = bound.config_spec.default_config()
            assert default == bound.config_spec.autotune_reference_config()
            assert _runs_over_all_axes(bound) == (kernel in over_all_axes), kernel
        ids = torch.zeros(4096, 4096, dtype=torch.int32)
        bound = _bind(_look_up, ids, torch.empty(1024))
        assert bound.config_spec.compiler_default_config is None
        assert not _runs_over_all_axes(bound)
        rows, scale = torch.empty(4096, 4096), torch.empty(4096)
        bound = _bind(_scale_rows, rows, scale, static_shapes=False)
        assert bound.config_spec.compiler_default_config is None
        assert not _runs_over_all_axes(bound)
        shapes = (16384 * 2000,), (16384,), (16384, 1001)
        parts = [torch.empty(shape, dtype=torch.bfloat16) for shape in shapes]
        halves = [part[:, ::2] for part in _pair(8192, 8192)]
        for kernel, args in (
            (_split, parts),
            (_scale_rows_into, (*halves, torch.empty(8192))),
            (_scale_real_parts, (torch.empty(8192, 4096, 2), torch.empty(8192))),
            (_copy_rows_beside_pairs, (torch.empty(8192, 2, 1001), _pair(8192, 2)[0])),
        ):
            bound = _bind(kernel, *args)
            assert bound.config_spec.compiler_seed_configs, kernel
            assert bound.config_spec.compiler_default_config is None, kernel
            assert _runs_over_all_axes(bound) == (kernel in over_all_axes), kernel
        # Four tiles of 2048 columns took 1330 us on a GB300, and those of 32 take 16 us.
        bound = _bind(_double_columns, torch.empty(1024, 8192))
        assert bound.config_spec.default_config().config["block_sizes"] == [32]
        assert _runs_over_all_axes(bound)
        # The packets of 64 columns are those of eight threads, where no other axis can
        # join them: 134 us instead of 55.  The flat offsets of ``j, i, k`` give no packets
        # (11.7 us instead of 4.1 with a third factor), and eight packets for each of 512
        # rows, all of which a thread walks, took 295 us instead of 78.
        for kernel, args in (
            (_add_from_the_last_axis, _pair(262144, 64, dtype=torch.bfloat16)),
            (_add_from_the_second_axis, _pair(1000, 32, 8, dtype=torch.bfloat16)),
            (_double_matrices, (torch.empty(512, 512, 32),)),
            (_take_planes, (torch.empty(1024, 512, 32), ids[0, :512])),
        ):
            bound = _bind(kernel, *args)
            assert bound.config_spec.compiler_seed_configs, kernel
            assert bound.config_spec.compiler_default_config is None, kernel
            assert _runs_over_all_axes(bound) == (kernel in over_all_axes), kernel


def test_a_kernel_that_depends_on_its_tile_keeps_its_default() -> None:
    """A search compares the results of each config with those of the reference config, and
    nothing does so for the default.  ``torch.gather`` counts from the start of the tile. A
    tile of all rows has loaded the first one before it stores it, a tile of one row may not
    have, and neither may the half of a row that another statement reads one element further
    on.  Where ``as_strided`` starts depends on where its argument does, which may be at any
    element, and how far apart the rows of a new tensor are can depend on a number that is
    not in the key of the binding."""
    with gb300_target(), forbid_cuda_work():
        x, y = _pair(32, 4096)
        ids = torch.zeros(32, 4096, dtype=torch.int64)
        base = torch.empty(4096 * 4096 + 8)[3:]
        for kernel, args in (
            (_take_in_the_tile, (x, ids)),
            (_add_the_first_row, (x, y)),
            (_rotate_within, _halves(64, 4096, 64)),
            (_add_a_part, (base, torch.empty(4096, 4096))),
            (_add_by_tile_size, (torch.empty(8192),)),
            (_double_into_longer_rows, (torch.empty(32, 2048), 16)),
        ):
            bound = _bind(kernel, *args)
            assert bound.config_spec.compiler_seed_configs, kernel
            assert bound.config_spec.compiler_default_config is None, kernel


def test_quotients_of_indices_keep_single_elements() -> None:
    """A loop over the elements of a thread gets some of them wrong below zero: with the
    first start config on a GB300, 21 of the 8192 elements of ``_remainders_below_zero``
    and 1024 of ``_quotients_by_a_negative``."""
    with gb300_target(), forbid_cuda_work():
        x = torch.empty(8193, dtype=torch.int32)
        for kernel, args in (
            (_remainders_below_zero, (x,)),
            (_remainders_in_a_row, (torch.empty(64, 8193),)),
            (_remainders_from_below_zero, (x,)),
            (_remainders_by_prims, (x,)),
            (_quotients_by_a_negative, (x,)),
        ):
            bound = _bind(kernel, *args)
            assert bound.config_spec.compiler_seed_configs, kernel
            assert bound.config_spec.compiler_default_config is None, kernel
        assert _bind(_positions, x).config_spec.compiler_default_config is not None
        # A load that waits for its address has a default of its own, of two elements
        # per thread here. It keeps off these quotients as well.
        n = 2**20 + 1
        args = (torch.zeros(n, dtype=torch.int64), torch.empty(1024), torch.empty(n))
        config = _bind(_look_up_beside_positions, *args)._unsearched_default_config()
        assert config.config["cute_vector_widths"] == [2]
        bound = _bind(_look_up_beside_remainders, *args)
        config = bound._unsearched_default_config()
        assert config == bound.config_spec.autotune_reference_config()


def test_a_kernel_bound_under_the_profiler_keeps_its_default() -> None:
    """Its trace records no guards, and so not that it took ``t.block_size > 64`` as the
    number it has in the tile of the trace."""
    with (
        gb300_target(),
        forbid_cuda_work(),
        torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]),
    ):
        for kernel, args in (
            (_add_by_tile_size, (torch.empty(8192),)),
            (_add, _pair(4096, 4096)),
        ):
            bound = _bind(kernel, *args)
            assert bound.config_spec.compiler_default_config is None, kernel


def test_an_exported_kernel_keeps_single_elements(tmp_path: Path) -> None:
    """An unversioned AOT bundle launches its code for inputs at any address, and its file
    imports no helpers of packets."""
    with gb300_target(), forbid_cuda_work():
        args = _pair(4096, 4096)
        bound = _bind(_add, *args)
        spec = bound.config_spec
        assert spec.seeds_rest_on_addresses
        # (as ``AOTAutotuneCache._hold_to_exported_code`` does)
        spec.unversioned_aot_owner = True
        bound._rank_compiler_seeds_again(args)
        default = spec.default_config()
        assert default == spec.autotune_reference_config()
        generate_standalone_file("_add", [bound.to_code(default)], "", tmp_path)


def test_an_index_table_does_not_choose_the_axis_of_the_packets() -> None:
    """``ids[i]`` is contiguous along the tile, the rows that it looks up are not: in
    packets of eight rows every thread walked whole rows."""
    with gb300_target(), forbid_cuda_work():
        for columns, blocks, threads in (
            (4096, {1, 2}, {128, 512}),
            (768, {1, 2, 4, 8}, {32, 96}),
        ):
            spec = _bind(_look_up_rows, *_rows(4096, columns)).config_spec
            persistent = [
                seed.config
                for seed in spec.compiler_seed_configs
                if seed.config.get("cute_vloop_sink")
            ]
            assert persistent
            for seed in persistent:
                assert seed["block_sizes"][0] in blocks
                assert seed["num_threads"] in [[0, count] for count in threads]
                assert seed["cute_vector_widths"] == [8, 1]


def test_no_seed_asks_for_a_thread_count_that_a_config_cannot_have() -> None:
    """A packet for each thread takes 625 threads for a row of 5000 columns of bf16, and
    125 for 1000.  The search dropped such seeds without a word."""
    with gb300_target(), forbid_cuda_work():
        for columns in (5000, 1000):
            args = _pair(4096, columns, dtype=torch.bfloat16)
            seeds = _bind(_add_rows, *args).config_spec.compiler_seed_configs
            counts = [seed.config.get("num_threads", [0, 0])[1] for seed in seeds]
            assert any(counts) and columns // 8 not in counts
