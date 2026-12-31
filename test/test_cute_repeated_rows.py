"""Seed of ``CuteRepeatedRowsHeuristic``: eight copies of a row on one thread, for a nest of
tiles that stores each row several times."""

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
from helion._compiler.cute.autotune.heuristics.cute_repeated_rows import (
    CuteRepeatedRowsHeuristic,
)
from helion._testing import DEVICE
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner.heuristic_search import HeuristicSearch
import helion.language as hl
from helion.runtime.config import Config

if TYPE_CHECKING:
    from helion.autotuner.config_spec import ConfigSpec

pytestmark = [
    pytest.mark.cpu_only,
    # (Not for the ``cuda`` tests, which launch on the device they run on.)
    pytest.mark.cpu_render(reduction_smem_budget_bytes=232448),
]

cutlass = pytest.importorskip("cutlass")

NAME = CuteRepeatedRowsHeuristic.name
BF16, F32, I32, I64 = torch.bfloat16, torch.float32, torch.int32, torch.int64
_KERNEL = {"backend": "cute", "static_shapes": True, "autotune_effort": "none"}


@helion.kernel(**_KERNEL)
def _rows_at_an_index(ids, table, out):
    for z, y, x in hl.tile(out.shape):
        out[z, y, x] = table[ids[y], x].expand(z, y, x).to(out.dtype)
    return out


@helion.kernel(**_KERNEL)
def _computed_rows(ids, table, out):
    for z, y, x in hl.tile(out.shape):
        out[z, y, x] = (table[y, x].expand(z, y, x) * 3 + 1).to(out.dtype)
    return out


@helion.kernel(**_KERNEL)
def _for_each_head(ids, table, out):
    for b, h, y, x in hl.tile(out.shape):
        out[b, h, y, x] = table[y, x].expand(b, h, y, x).to(out.dtype)
    return out


@helion.kernel(**_KERNEL)
def _one_long_row(ids, table, out):
    for z, x in hl.tile(out.shape):
        out[z, x] = table[0, x].expand(z, x).to(out.dtype)
    return out


@helion.kernel(**_KERNEL)
def _the_first_row_for_all(ids, table, out):
    for z, y, x in hl.tile(out.shape):
        out[z, y, x] = table[0, x].expand(z, y, x).to(out.dtype)
    return out


@helion.kernel(**_KERNEL)
def _rows_for_two(ids, table, out):
    other = torch.empty_like(out)
    for z, y, x in hl.tile(out.shape):
        out[z, y, x] = table[y, x].expand(z, y, x).to(out.dtype)
        other[z, y, x] = table[y, x].expand(z, y, x).to(out.dtype)
    return other


@helion.kernel(**_KERNEL)
def _copies_inside(ids, table, out):
    # As helion.inductor writes it: the store repeats the dim of one element.
    for y, z, x in hl.tile(out.shape):
        out[y, z, x] = table[y, x].reshape([y, 1, x]).to(out.dtype)
    return out


@helion.kernel(**_KERNEL)
def _zeros(ids, table, out):
    for z, y, x in hl.tile(out.shape):
        out[z, y, x] = hl.zeros([z, y, x], dtype=out.dtype)
    return out


@helion.kernel(**_KERNEL)
def _where_the_tile_begins(ids, table, out):
    # The store takes a number, no tensor.
    for z, y, x in hl.tile(out.shape):
        out[z, y, x] = x.begin
    return out


@helion.kernel(**_KERNEL)
def _one_loaded_number(ids, table, out):
    for z, y, x in hl.tile(out.shape):
        out[z, y, x] = table[0, 0].to(out.dtype)
    return out


@helion.kernel(**_KERNEL)
def _blocks_of_columns(ids, table, out):
    # ``block_sizes`` has the registered block first.
    columns = hl.register_block_size(8, 1024)
    for z, y, x in hl.tile(out.shape, block_size=[None, None, columns]):
        out[z, y, x] = table[ids[y], x].expand(z, y, x).to(out.dtype)
    return out


@helion.kernel(**_KERNEL)
def _at_most_four_copies(ids, table, out):
    copies = hl.register_block_size(4)
    for z, y, x in hl.tile(out.shape, block_size=[copies, None, None]):
        out[z, y, x] = table[ids[y], x].expand(z, y, x).to(out.dtype)
    return out


@helion.kernel(**_KERNEL)
def _at_least_eight_rows(ids, table, out):
    rows = hl.register_block_size(8, 16)
    for z, y, x in hl.tile(out.shape, block_size=[None, rows, None]):
        out[z, y, x] = table[ids[y], x].expand(z, y, x).to(out.dtype)
    return out


@helion.kernel(**_KERNEL)
def _rows_of_their_own(ids, table, out):
    for z, y, x in hl.tile(out.shape):
        out[z, y, x] = (table[y, x] * out[z, y, x]).to(out.dtype)
    return out


@helion.kernel(**_KERNEL)
def _numbered_copies(ids, table, out):
    for z, y, x in hl.tile(out.shape):
        out[z, y, x] = (table[y, x] + z.index[:, None, None]).to(out.dtype)
    return out


@helion.kernel(**_KERNEL)
def _to_the_next_copy_in_a_branch(ids, table, out):
    # (Whether two copies on a thread are ever the same one, no proof tells.)
    for z, y, x in hl.tile(out.shape):
        if table[0, 0] >= 0:
            out[(z.index + 1) % out.size(0), y, x] = table[y, x].expand(z, y, x)
    return out


@helion.kernel(**_KERNEL)
def _the_last_of_some_rows(ids, table, out):
    # A loop in steps of two takes no seed of plain tiles.
    for z, x in hl.tile(out.shape):
        for k in hl.grid(0, ids[0], 2):
            out[z, x] = table[k, x].expand(z, x).to(out.dtype)
    return out


@helion.kernel(**_KERNEL)
def _centered_rows(ids, table, out):
    for z, y in hl.tile(out.shape[:2]):
        rows = table[y, :]
        rows = rows - rows.mean(-1, keepdim=True)
        out[z, y, :] = rows.expand(z, y, out.size(2)).to(out.dtype)
    return out


def _args(
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    table_dtype: torch.dtype = F32,
    device: str = "cpu",
) -> tuple[torch.Tensor, ...]:
    rows = {_one_long_row: 1, _copies_inside: shape[0]}.get(kernel, shape[-2])
    ids = torch.arange(rows, device=device, dtype=I32).flip(0)
    table = torch.arange(rows * shape[-1], device=device).view(rows, shape[-1]) % 61
    return ids, table.to(table_dtype), torch.empty(shape, device=device, dtype=dtype)


def _seed(spec: ConfigSpec) -> Config:
    """The seed of a kernel that gets one: the only one that leads the search."""
    assert NAME in spec.autotuner_heuristics
    (seed,) = spec.autotuner_lead_seeds
    assert spec.compiler_seed_configs.count(seed) == 1
    return seed


@pytest.mark.parametrize(
    ("kernel", "shape", "dtype", "blocks", "threads", "widths"),
    [
        (_rows_at_an_index, (12, 64, 512), BF16, [8, 1, 512], [1, 1, 64], [1, 1, 8]),
        # A row's tile is a power of two, and its packets divide the row.
        (_rows_at_an_index, (8, 64, 300), BF16, [8, 1, 512], [1, 1, 128], [1, 1, 4]),
        (_blocks_of_columns, (12, 64, 512), BF16, [512, 8, 1], [64, 1, 1], [8, 1, 1]),
        (_computed_rows, (20, 64, 256), F32, [8, 1, 256], [1, 1, 64], [1, 1, 4]),
        (_copies_inside, (64, 16, 256), BF16, [1, 8, 256], [1, 1, 32], [1, 1, 8]),
        # The inner one of two axes of copies.
        (
            _for_each_head,
            (8, 16, 64, 256),
            F32,
            [1, 8, 1, 256],
            [1, 1, 1, 64],
            [1, 1, 1, 4],
        ),
        # The longest row, of 256 packets.
        (_computed_rows, (16, 64, 2048), BF16, [8, 1, 2048], [1, 1, 256], [1, 1, 8]),
    ],
)
def test_a_thread_stores_eight_copies_of_a_packet(
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    blocks: list[int],
    threads: list[int],
    widths: list[int],
) -> None:
    spec = cpu_bind(kernel, _args(kernel, shape, dtype)).config_spec
    seed = spec.normalized_config(_seed(spec))
    assert seed.block_sizes == blocks
    assert seed.num_threads == threads
    assert seed["cute_vector_widths"] == widths


@pytest.mark.parametrize(
    ("kernel", "shape"),
    [
        # Seven copies.
        (_rows_at_an_index, (7, 64, 512)),
        # Sixteen threads would store a row.
        (_rows_at_an_index, (12, 64, 128)),
        # Packets of two elements.
        (_rows_at_an_index, (12, 64, 510)),
        # Copies of one row.
        (_rows_at_an_index, (12, 1, 512)),
        (_one_long_row, (16, 2048)),
        # A row for 512 threads.
        (_rows_at_an_index, (12, 64, 2056)),
        # Two stores.
        (_rows_for_two, (12, 64, 512)),
        (_rows_of_their_own, (12, 64, 512)),
        (_numbered_copies, (12, 64, 512)),
        # One number for each row.
        (_zeros, (12, 64, 512)),
        (_one_loaded_number, (12, 64, 512)),
        (_where_the_tile_begins, (12, 64, 512)),
        (_to_the_next_copy_in_a_branch, (12, 64, 512)),
        # Not pointwise.
        (_centered_rows, (12, 64, 512)),
        # Blocks that the kernel does not allow.
        (_at_most_four_copies, (12, 64, 512)),
        (_at_least_eight_rows, (12, 64, 512)),
        (_rows_at_an_index, (12, 0, 512)),
    ],
)
def test_other_kernels_get_no_such_seed(
    kernel: helion.Kernel, shape: tuple[int, ...]
) -> None:
    spec = cpu_bind(kernel, _args(kernel, shape, BF16)).config_spec
    assert NAME not in spec.autotuner_heuristics


@helion.kernel(**_KERNEL)
def _rows_of_a_placed_view(ids, table, out):
    rows = out.as_strided((12, 64, 512), (64 * 512, 512, 1), 8)
    for z, y, x in hl.tile(rows.shape):
        rows[z, y, x] = table[ids[y], x].expand(z, y, x).to(out.dtype)
    return out


def test_a_view_that_the_wrapper_places_gets_no_such_seed() -> None:
    # (The trace does not know where a launch has the view.)
    args = _args(_rows_at_an_index, (13, 64, 512), BF16)
    assert (
        NAME
        not in cpu_bind(_rows_of_a_placed_view, args).config_spec.autotuner_heuristics
    )
    spec = cpu_bind(_rows_at_an_index, args).config_spec
    assert NAME in spec.autotuner_heuristics and spec.seeds_rest_on_addresses


@pytest.mark.parametrize(
    ("dtype", "seeded"),
    # A thread loads the elements of ``uint8`` and ``int64`` one by one.
    [(torch.int8, True), (torch.uint8, False), (torch.int32, True), (I64, False)],
)
def test_only_rows_that_are_loaded_in_packets_get_the_seed(
    dtype: torch.dtype, seeded: bool
) -> None:
    args = _args(_rows_at_an_index, (12, 64, 512 // dtype.itemsize), dtype, dtype)
    spec = cpu_bind(_rows_at_an_index, args).config_spec
    assert (NAME in spec.autotuner_heuristics) == seeded


@helion.kernel(**_KERNEL)
def _every_other_column(ids, table, out):
    for z, y, x in hl.tile(out.shape):
        out[z, y, x] = table[y, x.index * 2].expand(z, y, x).to(out.dtype)
    return out


@helion.kernel(**_KERNEL)
def _scaled_by_the_column(ids, table, out):
    for z, y, x in hl.tile(out.shape):
        rows = table[y, x] * x.index[None, :]
        out[z, y, x] = rows.expand(z, y, x).to(out.dtype)
    return out


@helion.kernel(**_KERNEL)
def _columns_at_an_index(ids, table, out):
    for z, y, x in hl.tile(out.shape):
        out[z, y, x] = table[y, ids[x]].expand(z, y, x).to(out.dtype)
    return out


@pytest.mark.parametrize(
    ("kernel", "table", "seeded"),
    [
        (_rows_at_an_index, torch.empty((64, 512), dtype=BF16), True),
        # Rows whose elements are loaded one by one.
        (_rows_at_an_index, torch.empty((1024, 1024), dtype=BF16).T, False),
        (_rows_at_an_index, torch.empty((1024, 1024), dtype=BF16)[:, ::2], False),
        (_every_other_column, torch.empty((1024, 1024), dtype=BF16), False),
        (_columns_at_an_index, torch.empty((1024, 1024), dtype=BF16), False),
        # Each row begins two bytes behind a packet, or every other one eight.
        (_rows_at_an_index, torch.empty(32769, dtype=BF16)[1:].view(64, 512), False),
        (_rows_at_an_index, torch.empty((64, 516), dtype=BF16), False),
        # One element for a whole row.
        (_computed_rows, torch.empty((64, 512), dtype=BF16)[:, :1], False),
        # One row for all rows, by the index and in memory.
        (_the_first_row_for_all, torch.empty((64, 512), dtype=BF16), True),
        (_computed_rows, torch.empty((1, 512), dtype=BF16), True),
        (_computed_rows, torch.empty(512, dtype=BF16).expand(64, 512), True),
        # Its number is no load of the row.
        (_scaled_by_the_column, torch.empty((64, 512), dtype=BF16), True),
    ],
)
def test_the_place_of_the_rows_in_the_table_decides(
    kernel: helion.Kernel, table: torch.Tensor, seeded: bool
) -> None:
    ids, _table, out = _args(kernel, (12, 64, 512), BF16)
    ids = torch.zeros(512, dtype=I32) if kernel is _columns_at_an_index else ids
    spec = cpu_bind(kernel, (ids, table, out)).config_spec
    assert (NAME in spec.autotuner_heuristics) == seeded


@pytest.mark.parametrize(
    ("dtype", "columns", "seeded"),
    # (Half a packet of int64 is one element.)
    [(BF16, 508, True), (BF16, 510, False), (I64, 34, True), (I64, 33, False)],
)
def test_rows_that_end_between_two_packets_get_no_such_seed(
    dtype: torch.dtype, columns: int, seeded: bool
) -> None:
    # Each row begins at a packet here.
    ids, table, out = _args(_rows_at_an_index, (12, 64, 512), dtype)
    args = ids, table[:, :columns], out[..., :columns]
    spec = cpu_bind(_rows_at_an_index, args).config_spec
    assert (NAME in spec.autotuner_heuristics) == seeded


@pytest.mark.parametrize(
    "out",
    [
        # Elements that are 64 apart along ``x``.
        torch.empty((12, 512, 64), dtype=BF16).transpose(1, 2),
        # Each row begins two bytes behind a packet.
        torch.empty(12 * 64 * 512 + 1, dtype=BF16)[1:].view(12, 64, 512),
    ],
)
def test_rows_that_are_not_stored_in_packets_get_no_such_seed(
    out: torch.Tensor,
) -> None:
    # (Facts leave out a table with fewer elements than ``out``.)
    ids, table = torch.zeros(64, dtype=I32), torch.empty((1024, 512), dtype=BF16)
    spec = cpu_bind(_rows_at_an_index, (ids, table, out)).config_spec
    assert spec.pointwise_facts and NAME not in spec.autotuner_heuristics


@pytest.mark.parametrize("table_dtype", [F32, BF16])
def test_the_seed_runs_in_packets(table_dtype: torch.dtype) -> None:
    args = _args(_rows_at_an_index, (12, 64, 512), BF16, table_dtype)
    bound = cpu_bind(_rows_at_an_index, args)
    spec = bound.config_spec
    code = bound.to_code(spec.normalized_config(_seed(spec)))
    kernel = code[
        code.index("def _helion_") : code.index("\ndef ", code.index("def _helion_"))
    ]
    # Eight copies in turn, each of one packet for each of 64 threads.
    copies = kernel[kernel.index("for lane_0 in range(8):") :]
    assert copies.count("cute.arch.load(table.iterator") == 1
    assert copies.count("_cute_store_u16_vec(out.iterator") == 1
    assert not re.search(r"\.store\(|\.load\(\)", copies)
    assert "block=(64, 1, 1)" in code


@pytest.mark.parametrize(
    ("kernel", "shape", "dtype", "plain_tiles", "untuned"),
    [
        (_rows_at_an_index, (12, 64, 512), BF16, False, True),
        # Few enough older seeds for those of ``cute_tile_packets``.
        (_rows_at_an_index, (8, 64, 1000), I32, True, True),
        # Few elements keep the default without packets.
        (_rows_at_an_index, (8, 3, 256), BF16, False, False),
    ],
)
def test_the_older_seeds_stay_and_the_untuned_config_is_this_one(
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    plain_tiles: bool,
    untuned: bool,
) -> None:
    args = _args(kernel, shape, dtype, I32 if dtype == I32 else F32)
    spec = cpu_bind(kernel, args).config_spec
    seed = _seed(spec)
    with patch.object(CuteRepeatedRowsHeuristic, "get_seed_config", return_value=None):
        without = cpu_bind(kernel, args).config_spec
    assert without.compiler_seed_configs
    assert bool(without.cute_tile_packet_seeds) == plain_tiles
    assert spec.compiler_seed_configs == [*without.compiler_seed_configs, seed]
    assert not without.autotuner_lead_seeds
    # Without it the kernel runs the first seed of pointwise kernels.
    first = without.compiler_seed_configs[0]
    assert without.compiler_default_config == (first if untuned else None)
    assert spec.compiler_default_config == (seed if untuned else None)
    assert (spec.default_config() == without.default_config()) == (not untuned)


def test_a_kernel_without_another_seed_keeps_starting_from_its_default() -> None:
    # Odd sizes of int64 leave the other families without a seed.  This one would take
    # the place of the default config, whatever it says of such a kernel.
    args = torch.tensor([3], dtype=I32), torch.empty(3, 33, dtype=I64)
    out = torch.empty(9, 33, dtype=I64)
    seed = Config.from_dict({"block_sizes": [8, 64], "num_threads": [1, 64]})
    with patch.object(CuteRepeatedRowsHeuristic, "get_seed_config", return_value=seed):
        spec = cpu_bind(_the_last_of_some_rows, (*args, out)).config_spec
    assert not spec.compiler_seed_configs and not spec.autotuner_heuristics
    assert _search_order(spec) == [spec.default_config()]


def _search_order(spec: ConfigSpec) -> list[Config]:
    """The configs that a search of the kernel starts from, in turn."""
    search = SimpleNamespace(
        config_gen=(gen := spec.create_config_generation()),
        config_spec=spec,
        _compiler_seeds=[flat for flat, _config in gen.seed_flat_config_pairs()],
        _autotune_seed_configs=list,
    )
    flats, count, _asked_for = HeuristicSearch._seed_flats(cast("Any", search))
    order = [gen.unflatten(flat) for flat in flats]
    assert len(order) == count
    return order


def test_a_search_times_the_seed_first() -> None:
    args = _args(_rows_at_an_index, (12, 64, 512), BF16)
    order = _search_order(cpu_bind(_rows_at_an_index, args).config_spec)
    # (It is the last one in the list of the seeds.)
    assert len(order) > 1
    assert order[0].block_sizes == [8, 1, 512] and order[0].num_threads == [1, 1, 64]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("kernel", "shape", "dtype", "table_dtype"),
    [
        (_rows_at_an_index, (12, 64, 512), BF16, F32),
        (_rows_at_an_index, (12, 64, 512), BF16, BF16),
        (_rows_at_an_index, (20, 64, 300), BF16, F32),
        (_computed_rows, (8, 64, 256), F32, F32),
        (_copies_inside, (64, 10, 256), BF16, F32),
        (_computed_rows, (17, 3, 2000), BF16, F32),
    ],
)
def test_cuda_the_seed_computes_what_eager_computes(
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    table_dtype: torch.dtype,
) -> None:
    ids, table, out = _args(kernel, shape, dtype, table_dtype, DEVICE)
    out.fill_(-1)  # No expected value is negative.
    bound = kernel.bind((ids, table, out))
    spec = bound.config_spec
    bound.compile_config(spec.normalized_config(_seed(spec)))(ids, table, out)
    rows = {
        _rows_at_an_index: table[ids.long()],
        _computed_rows: table * 3 + 1,
        _copies_inside: table[:, None],
    }[kernel]
    assert torch.equal(out, rows.expand(shape).to(dtype))
