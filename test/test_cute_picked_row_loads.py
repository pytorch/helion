"""Rows that an index picks, ``w[idx[r], :]``, loaded in packets by the threads that share
the row (``CuteLaneState.picked_row_lanes``): each packet under the row's own bound."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only

BF16, FP16, FP32 = torch.bfloat16, torch.float16, torch.float32


def looked_up(w: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    for r in hl.tile(out.size(0)):
        out[r, :] = w[idx[r], :]


def padded(w: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    """A negative index stands for a row of zeros."""
    for r in hl.tile(out.size(0)):
        i = idx[r]
        out[r, :] = hl.load(w, [i, slice(None)], extra_mask=(i >= 0)[:, None])


def moved(w: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    """The row that an index picks, to the row that another one picks."""
    for r in hl.tile(out.size(0)):
        out[idx[r], :] = w[idx[r] + 1, :]


def of_a_batch(w: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    for b, r in hl.tile(idx.shape):
        out[b, r, :] = w[b.index[:, None], idx[b, r], :]


def less_its_sum(w: torch.Tensor) -> None:
    """The rows of ``w`` from the last one on, each updated in its place."""
    for r in hl.tile(w.size(0)):
        i = w.size(0) - 1 - r.index
        row = w[i, :]
        w[i, :] = row - row.sum(-1)[:, None]


def added(w: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    """Beside a row that is updated in its place."""
    for r in hl.tile(out.size(0)):
        out[r, :] = out[r, :] + w[idx[r], :]


def of_a_view(w: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    """The wrapper places the table itself, at an offset into the storage of ``w``."""
    table = w.as_strided((12, 128), (128, 1), 5)
    for r in hl.tile(out.size(0)):
        out[r, :] = table[idx[r], :]


def of_longer_rows(
    w: torch.Tensor, idx: torch.Tensor, out: torch.Tensor, n: int
) -> None:
    """Of ``n`` the key of the binding has the type: the next call may have rows of 129."""
    table = w.new_ones((12, 128 + (n > 64)))
    for r in hl.tile(out.size(0)):
        out[r, :] = table[idx[r], :128]


def of_new_rows(w: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    table = w.new_ones(w.shape)
    for r in hl.tile(out.size(0)):
        out[r, :] = table[idx[r], :]


def _config(threads: int, width: int, rows: tuple[int, ...] = (2,)) -> helion.Config:
    return helion.Config(
        block_sizes=[*rows],
        num_threads=[*rows, threads],
        reduction_loops=[None],
        cute_vector_widths=[width, *(1 for _ in rows)],
    )


def _code(fn: Callable[..., None], dtype: torch.dtype, columns: int, width: int) -> str:
    kernel = helion.kernel(fn, backend="cute", static_shapes=True)
    args = (
        torch.empty(12, columns, dtype=dtype),
        torch.empty(8, dtype=torch.int64),
        torch.empty(8, columns, dtype=dtype),
    )
    return cpu_bind(kernel, args).to_code(_config(16, width))


@pytest.mark.parametrize("fn", [looked_up, padded, moved])
@pytest.mark.parametrize(
    ("dtype", "width", "helper"),
    [(BF16, 8, "_cute_load_v16b_if("), (FP32, 2, "_cute_load_v8b_if(")],
)
def test_a_picked_row_is_loaded_in_packets(
    fn: Callable[..., None], dtype: torch.dtype, width: int, helper: str
) -> None:
    code = _code(fn, dtype, 16 * width, width)
    # The indices are the only single elements, and no lane asks for the bound again.
    assert code.count(helper) == 1
    assert "(w.iterator" not in code.replace(helper + "w.iterator", "")
    assert " else cutlass.BFloat16(0)" not in code
    assert " else cutlass.Float32(0)" not in code


def test_the_packets_of_a_row_that_does_not_fill_its_threads_end_with_it() -> None:
    """25 packets of four elements on 16 threads: two for each, the last seven past the
    row."""
    code = _code(looked_up, BF16, 100, 4)
    assert code.count("_cute_load_v8b_if(") == 2
    assert "reduction_lane_base_1 + cutlass.Int32(64) < 100" in code


def test_fp16_lanes_are_selected_behind_the_packet() -> None:
    """(``PREDICATED_LANE_DTYPES``: they take no predicated load.)"""
    code = _code(looked_up, FP16, 128, 8)
    assert "_if(w.iterator" not in code
    assert code.count("cute.arch.load(w.iterator") == 1
    assert code.count(" else cutlass.Float16(0)") == 1


def _loads_singly(code: str, name: str) -> bool:
    return (
        f"({name}.iterator" in code
        and f"_if({name}.iterator" not in code
        and f"cute.arch.load({name}.iterator" not in code
    )


@pytest.mark.parametrize(
    "table",
    [torch.empty(12, 131)[:, 3:], torch.empty(12 * 128 + 3)[3:].view(12, 128)],
    ids=["base-and-stride", "base"],
)
def test_a_row_at_an_odd_address_is_loaded_singly(table: torch.Tensor) -> None:
    kernel = helion.kernel(looked_up, backend="cute", static_shapes=True)
    args = (table, torch.empty(8).long(), torch.empty(8, 128))
    assert _loads_singly(cpu_bind(kernel, args).to_code(_config(32, 4)), "w")


def test_a_table_that_the_wrapper_places_is_loaded_singly() -> None:
    """Its address is a number of the trace (12 bytes and 20, a packet's address), where
    the launch has it 20 bytes into the storage."""
    kernel = helion.kernel(of_a_view, backend="cute", static_shapes=True)
    base = torch.empty(12 * 128 + 16)[3:]
    args = (base, torch.empty(8).long(), torch.empty(8, 128))
    assert _loads_singly(cpu_bind(kernel, args).to_code(_config(32, 4)), "table")


def test_rows_that_a_later_call_has_further_apart_are_loaded_singly() -> None:
    """In packets every row that starts between two of them would trap."""
    args = (torch.empty(12, 128), torch.empty(8).long(), torch.empty(8, 128))
    kernel = helion.kernel(of_longer_rows, backend="cute", static_shapes=True)
    assert _loads_singly(cpu_bind(kernel, (*args, 16)).to_code(_config(32, 4)), "table")
    # The key has the sizes of ``w``.
    kernel = helion.kernel(of_new_rows, backend="cute", static_shapes=True)
    code = cpu_bind(kernel, args).to_code(_config(32, 4))
    assert code.count("_cute_load_v16b_if(table.iterator") == 1


def test_an_unversioned_bundle_loads_a_picked_row_singly() -> None:
    """It launches the code for inputs at any address."""
    kernel = helion.kernel(looked_up, backend="cute", static_shapes=True)
    args = (torch.empty(12, 128), torch.empty(8).long(), torch.empty(8, 128))
    bound = cpu_bind(kernel, args)
    bound.config_spec.unversioned_aot_owner = True
    assert _loads_singly(bound.to_code(_config(16, 4)), "w")


def test_a_picked_row_that_is_updated_in_place_is_loaded_singly() -> None:
    """Its store goes out by the element, and the lanes of the row may only be split
    where the two are at one address."""
    kernel = helion.kernel(less_its_sum, backend="cute", static_shapes=True)
    code = cpu_bind(kernel, (torch.empty(8, 128),)).to_code(_config(32, 4))
    assert _loads_singly(code, "w")


def test_an_updated_row_beside_a_picked_one_keeps_its_packets() -> None:
    """(``pipeline_state_loads`` finds the rows of a state by them.)  Seven rows in tiles of
    two: a bound for every row, those of ``out`` too."""
    kernel = helion.kernel(added, backend="cute", static_shapes=True)
    args = (
        torch.empty(12, 128, dtype=BF16),
        torch.empty(7, dtype=torch.int64),
        torch.empty(7, 128, dtype=BF16),
    )
    code = cpu_bind(kernel, args).to_code(_config(16, 8))
    assert code.count("_cute_load_v16b_if(w.iterator") == 1
    assert code.count("cute.arch.load(out.iterator") == 1
    assert "_cute_load_v16b_if(out.iterator" not in code


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("columns", [128, 100])
def test_picked_rows_hold_what_pytorch_picks(columns: int) -> None:
    generator = torch.Generator().manual_seed(5)
    rows = torch.randn(12, columns, generator=generator).to(DEVICE)
    idx = torch.tensor([3, 0, 11, 3, 7, 10, 1, 2], device=DEVICE)

    def run(
        fn: Callable[..., None], config: helion.Config, *args: torch.Tensor
    ) -> None:
        helion.kernel(fn, backend="cute", static_shapes=True, config=config)(*args)

    for dtype, width in ((BF16, 4), (FP16, 4), (FP32, 4)):
        w = rows.to(dtype)
        out = torch.full((8, columns), 7.0, dtype=dtype, device=DEVICE)
        run(looked_up, _config(16, width), w, idx, out)
        assert torch.equal(out, w[idx])
        some = torch.where(idx == 3, -1, idx)
        run(padded, _config(16, width), w, some, out)
        assert torch.equal(out, torch.where((some >= 0)[:, None], w[idx], 0))
    w = rows.to(BF16)
    batch = w.view(3, 4, columns)
    pick = torch.tensor([[1, 3], [0, 0], [2, 1]], device=DEVICE)
    out = torch.zeros(3, 2, columns, dtype=BF16, device=DEVICE)
    run(of_a_batch, _config(16, 4, (1, 2)), batch, pick, out)
    assert torch.equal(out, torch.stack([batch[b, pick[b]] for b in range(3)]))
    w = rows.clone()
    less = w - w.sum(-1, keepdim=True)
    run(less_its_sum, _config(32, 4), w)
    assert torch.allclose(w, less, atol=1e-4)
    w = rows.to(BF16)
    out = w[:7].clone()
    run(added, _config(16, 4), w, idx[:7], out)
    assert torch.equal(out, w[:7] + w[idx[:7]])
    here = torch.tensor([5, 0, 2, 7, 1, 6, 3, 4], device=DEVICE)
    out = torch.zeros(8, columns, dtype=BF16, device=DEVICE)
    run(moved, _config(16, 4), w, here, out)
    assert torch.equal(out, w[1:9])
