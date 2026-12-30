"""Seed of ``CuteAtomicRowsHeuristic``: whole rows in a block of 256 threads, a packet to
each, for a nest of tiles whose atomics update rows of a tensor."""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute_atomic_rows import (
    CuteAtomicRowsHeuristic,
)
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner.heuristic_search import HeuristicSearch
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.config import Config
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

cutlass = pytest.importorskip("cutlass")

NAME = CuteAtomicRowsHeuristic.name
F16, BF16, F32 = torch.float16, torch.bfloat16, torch.float32
I32, I64 = torch.int32, torch.int64


@pytest.fixture(autouse=True)
def cpu_only(request: pytest.FixtureRequest) -> Iterator[None]:
    # A ``cuda``-marked test launches on the device it runs on.
    if request.node.get_closest_marker("cuda") is not None:
        yield
        return
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        yield


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_rows(
    ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, extra: torch.Tensor
) -> torch.Tensor:
    for y, x in hl.tile(w.shape):
        hl.atomic_add(out, [ids[y], x], w[y, x].to(out.dtype))
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _largest_rows(
    ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, extra: torch.Tensor
) -> torch.Tensor:
    for y, x in hl.tile(w.shape):
        hl.atomic_max(out, [ids[y], x], w[y, x])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_rows_and_keep_the_old(
    ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, extra: torch.Tensor
) -> torch.Tensor:
    for y, x in hl.tile(w.shape):
        extra[y, x] = hl.atomic_add(out, [ids[y], x], w[y, x])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_rows_of_a_view(
    ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, extra: torch.Tensor
) -> torch.Tensor:
    """The rows of 64 columns that a flat ``out`` holds, by their offsets."""
    for y, x in hl.tile(w.shape):
        hl.atomic_add(out, [64 * ids[y][:, None] + x.index[None, :]], w[y, x])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_blocks(
    ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, extra: torch.Tensor
) -> torch.Tensor:
    for z, y, x in hl.tile(w.shape):
        hl.atomic_add(out, [ids[z], y, x], w[z, y, x])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_columns(
    ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, extra: torch.Tensor
) -> torch.Tensor:
    """Each element to a column that is loaded for it."""
    for y, x in hl.tile(w.shape):
        hl.atomic_add(out, [y, ids[x]], w[y, x])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_to_rows_of_their_own(
    ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, extra: torch.Tensor
) -> torch.Tensor:
    """Each element of a row to another row, that is loaded for it."""
    for y, x in hl.tile(w.shape):
        at = ids[x][None, :] + y.index[:, None] * 0
        hl.atomic_add(out, [at, x.index[None, :] + 0 * ids[y][:, None]], w[y, x])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_to_a_diagonal(
    ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, extra: torch.Tensor
) -> torch.Tensor:
    for y, x in hl.tile(w.shape):
        at = ids[y][:, None] + x.index[None, :]
        hl.atomic_add(extra, [at, at], w[y, x])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _release_rows(
    ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, extra: torch.Tensor
) -> torch.Tensor:
    for y, x in hl.tile(w.shape):
        hl.atomic_add(out, [ids[y], x], w[y, x], sem="release")
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_rows_of_two(
    ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, extra: torch.Tensor
) -> torch.Tensor:
    columns = hl.register_block_size(2)
    for y, x in hl.tile(w.shape, block_size=[None, columns]):
        hl.atomic_add(out, [ids[y], x], w[y, x])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_rows_of_a_loaded_length(
    ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, extra: torch.Tensor
) -> torch.Tensor:
    for z, y in hl.tile(w.shape):
        for x in hl.tile(ids[0], block_size=8):
            hl.atomic_add(out, [z, y, x], w[z, y][:, :, None].expand(z, y, x))
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_a_split_product(
    ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, extra: torch.Tensor
) -> torch.Tensor:
    for y, x, k in hl.tile([w.size(0), out.size(1), w.size(1)]):
        hl.atomic_add(out, [y, x], torch.matmul(w[y, k], extra[k, x]))
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_rows_and_columns(
    ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, extra: torch.Tensor
) -> torch.Tensor:
    """Two updates, each along another tile."""
    for y, x in hl.tile(w.shape):
        hl.atomic_add(out, [ids[y], x], w[y, x])
        hl.atomic_add(extra, [64 * ids[x][None, :] + y.index[:, None]], w[y, x])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_rows_to_their_source(
    ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, extra: torch.Tensor
) -> torch.Tensor:
    for y, x in hl.tile(w.shape):
        hl.atomic_add(w, [ids[y], x], w[y, x])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_centered_rows(
    ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, extra: torch.Tensor
) -> torch.Tensor:
    for y, x in hl.tile(w.shape):
        hl.atomic_add(out, [ids[y], x], w[y, x] - w[y, :].sum(-1)[:, None])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_rows_in_registered_blocks(
    ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, extra: torch.Tensor
) -> torch.Tensor:
    rows = hl.register_block_size(64, 128)
    for y, x in hl.tile(w.shape, block_size=[rows, None]):
        hl.atomic_add(out, [ids[y], x], w[y, x])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_elements(
    ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, extra: torch.Tensor
) -> torch.Tensor:
    for y in hl.tile(ids.size(0)):
        hl.atomic_add(out, [ids[y], 0], w[y, 0])
    return out


def _args(
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    target: torch.dtype,
    device: str = "cpu",
) -> tuple[torch.Tensor, ...]:
    """``ids``, ``w``, ``out`` and ``extra`` of one of the kernels above."""
    generator = torch.Generator(device).manual_seed(0)

    def drawn(low: int, high: int, size: tuple[int, ...]) -> torch.Tensor:
        return torch.randint(low, high, size, generator=generator, device=device)

    if kernel is _add_rows_of_a_view:
        size: tuple[int, ...] = (32 * 64,)
    elif kernel is _add_columns:
        size = shape
    elif kernel is _add_rows_of_a_loaded_length:
        size = (*shape, 8)
    elif kernel is _add_a_split_product:
        size = (shape[0], 64)
    else:
        size = (32, *shape[1:])
    count = max(shape) if kernel in (_add_columns, _add_rows_and_columns) else shape[0]
    beside = {
        _add_rows_and_columns: (32 * shape[0],),
        _add_to_a_diagonal: (64, 64),
        _add_a_split_product: (shape[1], 64),
    }.get(kernel, shape)
    return (
        drawn(0, min(32, *size) if len(size) > 1 else 32, (count,)),
        # Sums of a few of these are exact in every dtype.
        drawn(-3, 4, shape).to(dtype),
        torch.zeros(size, dtype=target, device=device),
        torch.zeros(beside, dtype=target, device=device),
    )


def _seed(bound: BoundKernel) -> Config | None:
    """The heuristic's seed: the last one of the kernel, which the search takes as it
    is; ``None`` for a kernel that gets none."""
    spec = bound.config_spec
    if NAME not in spec.autotuner_heuristics:
        return None
    seed = spec.compiler_seed_configs[-1]
    _flat, taken = spec.create_config_generation().strict_config_pair(seed)
    for key, value in seed.config.items():
        assert taken.config[key] == value, key
    return seed


# A case for each branch of the layout: how the row's tile and threads are found (32,
# 100, 101 and 2048 columns), the elements of a thread by dtype and by atomic, how the
# updated row is found, and the axes that take the threads left over.
@pytest.mark.parametrize(
    ("kernel", "shape", "dtypes", "blocks", "threads", "widths", "order"),
    [
        (_add_rows, (4096, 32), (F32, F32), [32, 32], [32, 8], [1, 4], [1, 0]),
        # A row's tile is a power of two, and its packets divide the row.
        (_add_rows, (4096, 100), (F32, F32), [8, 128], [8, 32], [1, 4], [1, 0]),
        (_add_rows, (4096, 101), (F32, F32), [2, 128], [2, 128], [1, 1], [1, 0]),
        # A row longer than a block's packets takes several blocks.
        (_add_rows, (64, 2048), (F32, F32), [1, 1024], [1, 256], [1, 4], [1, 0]),
        # Packets of the updated tensor's elements, not of the loaded one's.
        (_add_rows, (4096, 64), (F32, BF16), [32, 64], [32, 8], [1, 8], [1, 0]),
        # Two elements where each has an instruction of its own.
        (_add_rows, (4096, 64), (I32, I32), [8, 64], [8, 32], [1, 2], [1, 0]),
        (_add_rows, (4096, 64), (I64, I64), [4, 64], [4, 64], [1, 1], [1, 0]),
        (_largest_rows, (4096, 64), (F32, F32), [8, 64], [8, 32], [1, 2], [1, 0]),
        (
            _add_rows_and_keep_the_old,
            (4096, 64),
            (F32, F32),
            [8, 64],
            [8, 32],
            [1, 2],
            [1, 0],
        ),
        (
            _add_rows_of_a_view,
            (4096, 64),
            (F32, F32),
            [16, 64],
            [16, 16],
            [1, 4],
            [1, 0],
        ),
        # The threads that the row leaves: 16 rows of y, and two z.
        (
            _add_blocks,
            (512, 16, 32),
            (F32, F32),
            [2, 16, 32],
            [2, 16, 8],
            [1, 1, 4],
            [2, 0, 1],
        ),
    ],
)
def test_a_block_holds_whole_rows_with_a_packet_to_a_thread(
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    dtypes: tuple[torch.dtype, torch.dtype],
    blocks: list[int],
    threads: list[int],
    widths: list[int],
    order: list[int],
) -> None:
    seed = _seed(cpu_bind(kernel, _args(kernel, shape, *dtypes)))
    assert seed is not None
    assert seed.config == {
        "block_sizes": blocks,
        "num_threads": threads,
        "cute_vector_widths": widths,
        "loop_orders": [order],
    }


def test_a_warp_adds_packets_side_by_side() -> None:
    bound = cpu_bind(_add_rows, _args(_add_rows, (4096, 32), F32, F32))
    seed = _seed(bound)
    assert seed is not None
    code = bound.to_code(bound.config_spec.normalized_config(seed))
    # Thread x runs along the row, in packets of four, and thread y over the rows.
    thread = r"cutlass\.Int32\(cute\.arch\.thread_idx\(\)\[%d\]\)"
    assert re.search(r"lane_base_1 = tile_offset_1 \+ " + thread % 0 + r" \* 4", code)
    assert re.search(r"indices_0 = tile_offset_0 \+ " + thread % 1, code)
    assert "block=(8, 32, 1)" in code
    # One packet load of ``w`` and one packet add.
    assert code.count("cute.arch.load(w.iterator") == 1
    assert len(re.findall(r"(?<!def )_cute_red_add_f32_vec\(", code)) == 1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _count_rows(
    ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, extra: torch.Tensor
) -> torch.Tensor:
    for y, x in hl.tile(w.shape):
        hl.atomic_add(out, [ids[y], x], hl.full([y, x], 1, dtype=out.dtype))
    return out


def test_a_kernel_without_another_seed_starts_from_its_default_too() -> None:
    args = _args(_count_rows, (4096, 64), I64, I64)
    with patch.object(CuteAtomicRowsHeuristic, "get_seed_config", return_value=None):
        assert not cpu_bind(_count_rows, args).config_spec.compiler_seed_configs
    spec = cpu_bind(_count_rows, args).config_spec
    search = SimpleNamespace(
        config_gen=(gen := spec.create_config_generation()),
        config_spec=spec,
        _compiler_seeds=[flat for flat, _config in gen.seed_flat_config_pairs()],
        _autotune_seed_configs=list,
    )
    flats, count, _asked_for = HeuristicSearch._seed_flats(cast("Any", search))
    first, second = map(gen.unflatten, flats)
    assert count == 2 and first == spec.default_config()
    assert second.loop_orders == [[1, 0]] and spec.autotuner_heuristics == [NAME]


def test_a_block_may_hold_less_than_a_packet() -> None:
    args = _args(_add_rows_of_two, (4096, 64), F32, F32)
    seed = _seed(cpu_bind(_add_rows_of_two, args))
    assert seed is not None
    # ``block_sizes`` has the registered block first.
    assert seed.block_sizes == [2, 256] and seed["cute_vector_widths"] == [2, 1]
    # A row of no elements.
    ids, w, out, extra = args
    empty = cpu_bind(_add_rows_of_two, (ids, w[:, :0], out, extra[:, :0]))
    assert _seed(empty) is None
    # Each of eight ranks times configs of its own, with blocks of an eighth at most.
    args = _args(_add_rows, (4096, 16), F32, F32)
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=8),
        patch("torch.distributed.get_rank", return_value=0),
    ):
        spec = cpu_bind(_add_rows, args).config_spec
    seed = spec.compiler_seed_configs[-1]
    assert spec.autotuner_heuristics[-1] == NAME
    assert seed.block_sizes == [256, 2] and seed["cute_vector_widths"] == [1, 2]


def test_atomics_without_a_packet_form_get_8_bytes_a_thread() -> None:
    args = _args(_release_rows, (4096, 64), F32, F32)
    seed = _seed(cpu_bind(_release_rows, args))
    assert seed is not None and seed["cute_vector_widths"] == [1, 2]
    args = _args(_add_rows, (4096, 64), F32, F32)
    seed = _seed(cpu_bind(_add_rows, args, capability=(8, 0)))
    assert seed is not None and seed["cute_vector_widths"] == [1, 2]


def test_a_grid_of_more_blocks_than_a_launch_takes_gets_no_seed() -> None:
    out = torch.zeros(2, 2**19, dtype=I64)
    for rows, planted in ((2**19, True), (2**20, False)):
        w = torch.zeros(1, dtype=I64).expand(rows, 2**19)
        args = torch.zeros(rows, dtype=I32), w, out, out
        spec = cpu_bind(_count_rows, args).config_spec
        assert (NAME in spec.autotuner_heuristics) == planted, rows


def test_the_older_seeds_and_the_untuned_config_stay() -> None:
    args = _args(_add_rows, (4096, 32), F32, F32)
    spec = cpu_bind(_add_rows, args).config_spec
    with patch.object(CuteAtomicRowsHeuristic, "get_seed_config", return_value=None):
        without = cpu_bind(_add_rows, args).config_spec
    assert spec.compiler_seed_configs[:-1] == without.compiler_seed_configs
    assert spec.autotuner_heuristics == [*without.autotuner_heuristics, NAME]
    assert spec.autotuner_lead_seeds == without.autotuner_lead_seeds
    assert spec.default_config() == without.default_config()
    assert spec._flat_fields().keys() == without._flat_fields().keys()


@pytest.mark.parametrize(
    ("kernel", "shape"),
    [
        # A thread would update elements that are nowhere near each other.
        (_add_columns, (4096, 64)),
        # Along one tile the packets of one update are the columns of the other.
        (_add_rows_and_columns, (64, 64)),
        # The next element's load comes behind this one's add.
        (_add_rows_to_their_source, (4096, 64)),
        # A reduction loop beside the tiles.
        (_add_centered_rows, (4096, 64)),
        # Blocks of 64 rows or more.
        (_add_rows_in_registered_blocks, (4096, 64)),
        # No row.
        (_add_elements, (4096, 64)),
        # Adjacent elements go to rows of their own.
        (_add_to_rows_of_their_own, (64, 64)),
        (_add_to_a_diagonal, (64, 32)),
        # The row is a tile that no option sizes.
        (_add_rows_of_a_loaded_length, (64, 64)),
        # The sum over k needs the threads.
        (_add_a_split_product, (4096, 4096)),
        # Fewer packets than a warp has threads.
        (_add_rows, (4, 16)),
    ],
)
def test_no_seed(kernel: helion.Kernel, shape: tuple[int, ...]) -> None:
    assert _seed(cpu_bind(kernel, _args(kernel, shape, F32, F32))) is None


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("kernel", "shape", "dtypes"),
    [
        (_add_rows, (4096, 100), (F32, F32)),
        (_add_rows, (256, 72), (BF16, F16)),
        (_add_rows, (4096, 101), (F32, F32)),
        (_add_rows, (512, 64), (I32, I32)),
        (_largest_rows, (4096, 64), (F32, F32)),
        (_add_rows_of_a_view, (4096, 64), (F32, F32)),
        (_add_blocks, (512, 16, 32), (F32, F32)),
    ],
)
def test_the_seed_computes_what_eager_computes(
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    dtypes: tuple[torch.dtype, torch.dtype],
) -> None:
    args = _args(kernel, shape, *dtypes, device=DEVICE)
    ids, w, out, _extra = args
    expected = torch.zeros(32, *shape[1:], dtype=torch.float64, device=DEVICE)
    if kernel is _largest_rows:
        expected.index_reduce_(0, ids, w.double(), "amax")
    else:
        expected.index_add_(0, ids, w.double())
    bound = kernel.bind(args)
    seed = _seed(bound)
    assert seed is not None
    result = bound.compile_config(bound.config_spec.normalized_config(seed))(*args)
    torch.testing.assert_close(
        result, expected.view_as(out).to(out.dtype), rtol=0, atol=0
    )
