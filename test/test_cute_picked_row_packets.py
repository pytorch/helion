"""Packet stores into rows that an index picks or the kernel masks: a mask that holds
one value over the packet predicates the packet, one along the row stays per element.
A view whose start the trace does not know takes no packet."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only

FP8_PACKET = "_cute_store_fp8e4m3fn_vec("
BF16_PACKET = "_cute_store_u16_vec("


def routed(x: torch.Tensor, rows: torch.Tensor, out: torch.Tensor) -> None:
    """Rows to FP8 by their own scale, each to the places that a list names."""
    for i in hl.tile(x.size(0)):
        values = x[i, :].to(torch.float32)
        scale = torch.clamp(values.abs().amax(-1), min=1e-4) / 448.0
        codes = (values * (1.0 / scale)[:, None]).to(torch.float8_e4m3fn)
        for s in hl.static_range(2):
            row = rows[i, s]
            hl.store(out, [row, slice(None)], codes, extra_mask=(row >= 0)[:, None])


def paged(
    x: torch.Tensor, table: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor
) -> None:
    """The pages that a request holds, scaled in their place in a pool."""
    for b_tile, j_tile, s, d in hl.tile(
        [table.size(0), table.size(1), x.size(1), x.size(2)],
        block_size=[1, 1, None, None],
    ):
        b, j = b_tile.begin, j_tile.begin
        live = j < lengths[b]
        page = hl.load(table, [b, j], extra_mask=live)
        value = hl.load(x, [page, s, d], extra_mask=live)
        hl.store(out, [page, s, d], value * 2.0, extra_mask=live)


def scaled_rows(
    x: torch.Tensor, scales: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor
) -> None:
    """Live rows by a scale for every 16 columns: a load of one element per lane
    that no pass over the finished loop makes a packet of."""
    for i_tile, c in hl.tile(x.shape, block_size=[1, None]):
        i = i_tile.begin
        live = i < lengths[0]
        scale = hl.load(scales, [i, c.index // 16], extra_mask=live)
        value = hl.load(x, [i, c], extra_mask=live) * scale
        hl.store(out, [i, c], value, extra_mask=live)


def kept(
    x: torch.Tensor, mask: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor
) -> None:
    """Live rows under a tokenizer's mask of 64-bit integers, which has no packet."""
    for i_tile, c in hl.tile(x.shape, block_size=[1, None]):
        i = i_tile.begin
        value = torch.where(mask[i, c] != 0, x[i, c], -1.0)
        hl.store(out, [i, c], value, extra_mask=i < lengths[0])


def trimmed(x: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor) -> None:
    """A mask along the row: the packet at the end of a row holds both kinds."""
    for i, c in hl.tile(x.shape):
        keep = c.index[None, :] < lengths[i][:, None]
        hl.store(out, [i, c], x[i, c] * 2.0, extra_mask=keep)


def placed(
    x: torch.Tensor, storage: torch.Tensor, rows: torch.Tensor, out: torch.Tensor
) -> None:
    """``routed`` into a view that starts as many elements into its allocation as
    ``rows`` does into its own: the trace holds that number as a constant."""
    made = storage.clone().as_strided((64, 128), (128, 1), rows.storage_offset())
    for i in hl.tile(x.size(0)):
        values = x[i, :].to(torch.float32)
        scaled = values / values.abs().amax(-1)[:, None]
        row = rows[i]
        hl.store(
            made,
            [row, slice(None)],
            scaled.to(torch.bfloat16),
            extra_mask=(row >= 0)[:, None],
        )
    out.copy_(made)


def rows_of_eight(x: torch.Tensor, out: torch.Tensor) -> None:
    """Several rows of one output in one tile, each shifted by a multiple of the
    packet that depends on the tile."""
    for g_tile, c in hl.tile([out.size(0) // 2, out.size(1)], block_size=[1, None]):
        g = g_tile.begin
        first = x[0, c.index + (512 - 8 * g)]
        second = x[1, c.index + (512 - 8 * g)]
        out[2 * g, c] = first * 2.0
        out[2 * g + 1, c] = second * 2.0


def renamed(x: torch.Tensor, out: torch.Tensor, seen: torch.Tensor) -> None:
    """The kernel gives the row another value behind its store."""
    last = x.size(0) - 1
    for r in hl.tile(x.size(0)):
        for c in hl.tile(x.size(1)):
            row = r.index + 0
            value = x[r, c]
            out[row, c] = value
            for _step in range(3):
                row = last - row
            seen[r, c] = value + row[:, None]


def masked_again(
    x: torch.Tensor, mask: torch.Tensor, out: torch.Tensor, seen: torch.Tensor
) -> None:
    """The kernel gives the mask another value behind its store."""
    for i_tile, c in hl.tile(x.shape, block_size=[1, None]):
        i = i_tile.begin
        value = torch.where(mask[i, c] != 0, x[i, c], -1.0)
        keep = mask[i, 0] != 0
        hl.store(out, [i, c], value, extra_mask=keep)
        for _step in range(3):
            keep = ~keep
        seen[i, c] = torch.where(keep, value, -1.0)


def rerouted(x: torch.Tensor, rows: torch.Tensor, out: torch.Tensor) -> None:
    """``routed``, and behind both stores one under a mask along the row, which
    stays per element and is the last to write."""
    for i in hl.tile(x.size(0)):
        values = x[i, :]
        scaled = values / values.abs().amax(-1)[:, None]
        first, second = rows[i, 0], rows[i, 1]
        live = (second >= 0)[:, None]
        hl.store(out, [first, slice(None)], scaled, extra_mask=(first >= 0)[:, None])
        hl.store(out, [second, slice(None)], scaled, extra_mask=live)
        hl.store(
            out,
            [second, slice(None)],
            scaled * 8.0,
            extra_mask=live & (values < 0),
        )


def at_an_offset(x: torch.Tensor, rows: torch.Tensor, out: torch.Tensor) -> None:
    """``placed`` into a view of an input."""
    made = out.view(-1).as_strided((64, 128), (128, 1), rows.storage_offset())
    for i in hl.tile(x.size(0)):
        values = x[i, :].to(torch.float32)
        scaled = values / values.abs().amax(-1)[:, None]
        row = rows[i]
        hl.store(
            made,
            [row, slice(None)],
            scaled.to(torch.bfloat16),
            extra_mask=(row >= 0)[:, None],
        )


def overtaken(
    x: torch.Tensor, rows: torch.Tensor, copy: torch.Tensor, out: torch.Tensor
) -> None:
    """A store of one element at a time behind a plain packet store of the same rows,
    with picked rows between them, in one output and in another."""
    for i in hl.tile(x.size(0)):
        values = x[i, :]
        scaled = values / values.abs().amax(-1)[:, None]
        row = rows[i]
        live = (row >= 0)[:, None]
        copy[i, :] = scaled
        out[i, :] = scaled
        hl.store(out, [row, slice(None)], scaled, extra_mask=live)
        hl.store(out, [i, slice(None)], scaled * 8.0, extra_mask=values < 0)
        hl.store(copy, [i, slice(None)], scaled * 4.0, extra_mask=values < 0)


def summed(
    x: torch.Tensor, flag: torch.Tensor, dst: torch.Tensor, out: torch.Tensor
) -> None:
    """Rows are negated under a mask and then summed, called with one tensor as
    ``x`` and ``dst``."""
    for i in hl.tile(x.size(0)):
        negated = (-x[i, :].to(torch.float32)).to(dst.dtype)
        hl.store(dst, [i, slice(None)], negated, extra_mask=(flag[i] > 0)[:, None])
        out[i] = torch.sum(x[i, :].to(torch.float32), dim=-1)


def _masked(x: torch.Tensor, mask: torch.Tensor, out: torch.Tensor, kind: str) -> None:
    """``kept`` under masks that change along the row: the sums wrap on some of a
    packet's columns, on the first or on every other."""
    for i, c in hl.tile(x.shape):
        value = torch.where(mask[i, c] != 0, x[i, c], -1.0)
        column = c.index.to(torch.int32)
        if kind == "order":
            keep = (column + 2147483647) < column
        elif kind == "bound":
            keep = (column + 2147483647) < 7
        elif kind == "below":
            keep = (column - 2147483647 - 2) < 7
        elif kind == "widened":
            wide = column.to(torch.int64) + 2147483647
            keep = (column + 2147483647).to(torch.int64) == wide
        elif kind == "descending":
            keep = (-column - 1073741824 - 1073741824) > 0
        else:
            keep = column < 13
        hl.store(out, [i, c], value, extra_mask=keep)


def counted_back(
    x: torch.Tensor, mask: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor
) -> None:
    """``kept`` into rows that a remainder names."""
    for i_tile, c in hl.tile(x.shape, block_size=[1, None]):
        i = i_tile.begin
        value = torch.where(mask[i, c] != 0, x[i, c], -1.0)
        hl.store(out, [(i - 1) % 32, c], value, extra_mask=i < lengths[0])


def flattened(
    x: torch.Tensor, mask: torch.Tensor, storage: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """Rows of a flat output that starts one element into its allocation, as
    ``rows`` does into its own."""
    made = storage.clone().as_strided((2048,), (1,), rows.storage_offset())
    for i_tile, c in hl.tile(x.shape, block_size=[1, None]):
        i = i_tile.begin
        value = torch.where(mask[i, c] != 0, x[i, c], -1.0)
        made[c.index + 64 * i] = value
    return made


def behind_a_store(x: torch.Tensor, out: torch.Tensor, seen: torch.Tensor) -> None:
    """The row of the second load is computed behind the first store."""
    for r in hl.tile(out.size(0)):
        for c in hl.tile(x.size(1)):
            out[r, c] = x[r, c]
            row = r.index + 1
            seen[r, c] = x[row, c]


def masked_behind_a_store(
    x: torch.Tensor, out: torch.Tensor, seen: torch.Tensor
) -> None:
    """``behind_a_store`` under a mask that wraps on the first column."""
    for r in hl.tile(out.size(0)):
        for c in hl.tile(x.size(1)):
            out[r, c] = x[r, c]
            row = r.index + 1
            column = c.index.to(torch.int32)
            keep = (-column - 1073741824 - 1073741824) > 0
            seen[r, c] = hl.load(x, [row, c], extra_mask=keep)


def masked_and_shifted(x: torch.Tensor, out: torch.Tensor) -> None:
    """``rows_of_eight``, of which a mask that wraps leaves the first column."""
    for g_tile, c in hl.tile([out.size(0), out.size(1)], block_size=[1, None]):
        g = g_tile.begin
        column = c.index.to(torch.int32)
        keep = (column + 2147483647) < column
        out[g, c] = hl.load(x, [0, c.index + (512 - 8 * g)], extra_mask=keep) * 2.0


def _case(name: str, device: str | torch.device) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator(device).manual_seed(0)

    def draw(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen, device=device, dtype=torch.bfloat16)

    if name == "routed":
        rows = torch.randperm(128, generator=gen, device=device)[:96].view(48, 2).int()
        rows[::5, 1] = -1
        out = torch.zeros(128, 128, dtype=torch.uint8, device=device)
        return draw(48, 128), rows, out.view(torch.float8_e4m3fn)
    if name == "paged":
        table = torch.randperm(12, generator=gen, device=device).view(3, 4).int()
        lengths = torch.tensor([4, 0, 2], device=device, dtype=torch.int32)
        return draw(12, 32, 64), table, lengths, torch.zeros_like(draw(12, 32, 64))
    if name == "placed":
        rows = torch.randperm(64, generator=gen, device=device)[:49].int()
        rows[::5] = -1
        return draw(48, 128), draw(65 * 128), rows[1:], draw(64, 128)
    if name in ("eight", "shifted"):
        return draw(2, 1024), torch.zeros_like(draw(32, 256))
    if name == "renamed":
        return draw(8, 1024), draw(8, 1024) * 0, draw(8, 1024) * 0
    if name == "masked_again":
        mask = torch.randint(0, 2, (32, 64), generator=gen, device=device)
        return draw(32, 64), mask, draw(32, 64) * 0, draw(32, 64) * 0
    if name == "rerouted":
        rows = torch.randperm(128, generator=gen, device=device)[:96].view(48, 2).int()
        rows[::5, 1] = -1
        return draw(48, 128), rows, draw(128, 128) * 0
    if name == "offset":
        rows = torch.randperm(64, generator=gen, device=device)[:49].int()
        rows[::5] = -1
        return draw(48, 128), rows[1:], draw(65, 128)
    if name == "overtaken":
        rows = 48 + torch.randperm(80, generator=gen, device=device)[:48].int()
        rows[::5] = -1
        return draw(48, 128), rows, draw(48, 128) * 0, draw(128, 128) * 0
    if name == "flattened":
        mask = torch.randint(0, 2, (32, 64), generator=gen, device=device)
        rows = torch.zeros(9, device=device, dtype=torch.int32)
        return draw(32, 64), mask, draw(2049), rows[1:]
    if name in ("behind", "behind_masked"):
        return draw(9, 1024), draw(8, 1024) * 0, draw(8, 1024) * 0
    if name in ("scaled", "kept", "counted"):
        lengths = torch.tensor([20], device=device, dtype=torch.int32)
        mask = torch.randint(0, 2, (32, 64), generator=gen, device=device)
        side = draw(32, 4) if name == "scaled" else mask
        return draw(32, 64), side, lengths, torch.zeros_like(draw(32, 64))
    lengths = torch.randint(0, 65, (32,), generator=gen, device=device)
    return draw(32, 64), lengths, torch.zeros_like(draw(32, 64))


KERNELS: dict[str, Callable[..., None]] = {
    "routed": routed,
    "paged": paged,
    "scaled": scaled_rows,
    "kept": kept,
    "counted": counted_back,
    "trimmed": trimmed,
    "placed": placed,
    "eight": rows_of_eight,
    "renamed": renamed,
    "masked_again": masked_again,
    "rerouted": rerouted,
    "offset": at_an_offset,
    "overtaken": overtaken,
    "behind": behind_a_store,
    "behind_masked": masked_behind_a_store,
    "shifted": masked_and_shifted,
}
# Eight lanes per packet, on every tile and reduction of the kernels.
LANES: dict[str, dict[str, object]] = {
    "routed": {
        "block_sizes": [16],
        "num_threads": [16, 16],
        "reduction_loops": [128],
        "cute_vector_widths": [8, 8],
    },
    "paged": {
        "block_sizes": [16, 64],
        "num_threads": [16, 8],
        "cute_vector_widths": [1, 1, 1, 8],
    },
    "scaled": {
        "block_sizes": [64],
        "num_threads": [8],
        "cute_vector_widths": [1, 8],
    },
    "kept": {
        "block_sizes": [64],
        "num_threads": [8],
        "cute_vector_widths": [1, 8],
    },
    "trimmed": {
        "block_sizes": [16, 64],
        "num_threads": [16, 8],
        "cute_vector_widths": [1, 8],
    },
    "placed": {
        "block_sizes": [16],
        "num_threads": [16, 16],
        "reduction_loops": [128],
        "cute_vector_widths": [8, 8],
    },
    "eight": {
        "block_sizes": [128],
        "num_threads": [16],
        "cute_vector_widths": [1, 8],
    },
    "renamed": {
        "block_sizes": [1, 1024],
        "num_threads": [0, 128],
        "cute_vector_widths": [1, 8],
    },
}
_ROLL = "placed"
LANES.update(rerouted=LANES[_ROLL], offset=LANES[_ROLL], masked_again=LANES["kept"])
LANES.update(overtaken=LANES[_ROLL], behind=LANES["renamed"], counted=LANES["kept"])
LANES.update(behind_masked=LANES["renamed"], shifted=LANES["eight"])


@pytest.mark.parametrize(
    "name, packet, stores",
    [
        ("routed", FP8_PACKET, 2),
        ("paged", BF16_PACKET, 1),
        ("eight", BF16_PACKET, 2),
        ("scaled", BF16_PACKET, 1),
        ("kept", BF16_PACKET, 1),
        ("counted", BF16_PACKET, 1),
        ("trimmed", BF16_PACKET, 0),
        ("placed", BF16_PACKET, 0),
        ("offset", BF16_PACKET, 0),
        ("renamed", BF16_PACKET, 2),
        ("masked_again", BF16_PACKET, 2),
        ("rerouted", BF16_PACKET, 0),
        ("overtaken", BF16_PACKET, 0),
        ("behind", BF16_PACKET, 2),
    ],
)
def test_which_stores_go_out_in_packets(name: str, packet: str, stores: int) -> None:
    with cpu_target():
        kernel = helion.kernel(KERNELS[name], backend="cute", static_shapes=True)
        bound = cpu_bind(kernel, _case(name, "cpu"))
        code = bound.to_code(helion.Config.from_dict(LANES[name]))
    assert code.count(packet) == stores


def test_an_unversioned_bundle_checks_the_address_of_a_shifted_load() -> None:
    """Its code runs for an input that starts anywhere, where ``512 - 8 * g`` says
    nothing about the address."""
    with cpu_target():
        kernel = helion.kernel(rows_of_eight, backend="cute", static_shapes=True)
        bound = cpu_bind(kernel, _case("eight", "cpu"))
        config = helion.Config.from_dict(LANES["eight"])
        assert "_cute_load_v16b_if(" not in bound.to_code(config)
        bound.config_spec.unversioned_aot_owner = True
        code = bound.to_code(config)
        # (a stage of that kernel, a binding of its own that is rendered
        # while the kernel's environment waits, gets the kernel's code)
        stage = cpu_bind(kernel, _case("eight", "cpu"))
        assert not stage.config_spec.unversioned_aot_code
        with bound.env, bound.env.suspend():
            assert stage.to_code(config) == code
    assert code.count("_cute_load_v16b_if(") == 2


def _render(kernel: Callable[..., object], args: tuple[object, ...], lanes: str) -> str:
    with cpu_target():
        made = helion.kernel(kernel, backend="cute", static_shapes=True)
        return cpu_bind(made, args).to_code(helion.Config.from_dict(LANES[lanes]))


@pytest.mark.parametrize(
    "kind", ["order", "bound", "below", "widened", "descending", "part"]
)
def test_a_mask_along_the_row_stays_per_element(kind: str) -> None:
    x, mask, _lengths, out = _case("kept", "cpu")
    assert BF16_PACKET not in _render(_masked, (x, mask, out, kind), "trimmed")


def test_a_flat_output_at_an_unknown_start_stays_per_element() -> None:
    assert BF16_PACKET not in _render(flattened, _case("flattened", "cpu"), "kept")


def test_an_unversioned_bundle_loads_behind_a_store_as_before() -> None:
    with cpu_target():
        kernel = helion.kernel(behind_a_store, backend="cute", static_shapes=True)
        bound = cpu_bind(kernel, _case("behind", "cpu"))
        config = helion.Config.from_dict(LANES["behind"])
        assert bound.to_code(config).count("_tile_unroll_vec_1_1 = ") == 1
        bound.config_spec.unversioned_aot_owner = True
        code = bound.to_code(config)
        assert "_tile_unroll_vec_1_1 = " not in code
        # (and so does a stage of that kernel)
        stage = cpu_bind(kernel, _case("behind", "cpu"))
        assert not stage.config_spec.unversioned_aot_code
        with bound.env, bound.env.suspend():
            assert stage.to_code(config) == code


@skipIfNotCUDA()
@pytest.mark.cuda
@pytest.mark.parametrize(
    "kind", ["order", "bound", "below", "widened", "descending", "part"]
)
def test_masks_along_the_row_against_eager(kind: str) -> None:
    x, mask, _lengths, out = _case("kept", DEVICE)
    want = out.clone()
    # (Eager's int32 sums wrap as well.)
    helion.kernel(_masked, ref_mode=helion.RefMode.EAGER)(x, mask, want, kind)
    kernel = helion.kernel(_masked, backend="cute", static_shapes=True)
    bound = kernel.bind((x, mask, out, kind))
    config = helion.Config.from_dict(LANES["trimmed"])
    bound.compile_config(config)(x, mask, out, kind)
    assert torch.equal(out, want)


@skipIfNotCUDA()
@pytest.mark.cuda
def test_a_load_behind_a_masked_store_of_an_overlapping_argument() -> None:
    x = torch.randn(32, 128, device=DEVICE, dtype=torch.bfloat16)
    flag = (torch.arange(32, device=DEVICE) % 2).int()
    sums = []
    for width in (1, 16):
        own, out = x.clone(), torch.empty(32, device=DEVICE)
        kernel = helion.kernel(summed, backend="cute", static_shapes=True)
        config = {
            "block_sizes": [4],
            "num_threads": [4, 1],
            "reduction_loops": [32],
            "cute_vector_widths": [width, 1],
        }
        bound = kernel.bind((own, flag, own, out))
        bound.compile_config(helion.Config.from_dict(config))(own, flag, own, out)
        sums.append(out)
    assert torch.equal(*sums)


@skipIfNotCUDA()
@pytest.mark.cuda
@pytest.mark.parametrize("name", list(KERNELS))
def test_rows_that_no_index_names_keep_their_values(name: str) -> None:
    want, got = _case(name, DEVICE), _case(name, DEVICE)
    helion.kernel(KERNELS[name], ref_mode=helion.RefMode.EAGER)(*want)
    bound = helion.kernel(KERNELS[name], backend="cute", static_shapes=True).bind(got)
    bound.compile_config(helion.Config.from_dict(LANES[name]))(*got)
    for made, expected in zip(got, want, strict=True):
        torch.testing.assert_close(
            made.to(torch.float32), expected.to(torch.float32), rtol=0, atol=0
        )
