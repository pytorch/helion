"""Packets for a reduced row that is read through an index expression.

``x[64 * (r // 32) + r % 32]`` (a transposed view), ``x[8 * idx[y] + r]`` (a
gathered base) and the parts of a cat read consecutive elements over each
chunk of V lanes, from a multiple of V.  A rolled and a persistent row load
them as packets where ``chunk_lanes.lane_form`` proves that, and one element
at a time everywhere else.  The ``cuda`` tests compare the results with eager.
"""

from __future__ import annotations

import ast
from collections import Counter
from itertools import product
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import pytest
import sympy
import torch

import helion
from helion._compiler.cute import chunk_lanes
from helion._compiler.cute import memory_ops
from helion._compiler.cute.chunk_lanes import LaneChunk
from helion._compiler.cute.chunk_lanes import lane_form
from helion._compiler.cute.memory_ops import _cute_index_range
from helion._testing import DEVICE
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = [pytest.mark.cpu_only]

_Y, _R = 4, 1024
_ROLLED = {"reduction_loops": [512], "num_threads": [1, 64]}
_PERSISTENT = {"reduction_loops": [None], "num_threads": [1, 128]}
_LAYOUTS = ("rolled", "persistent")
_RELOADS = ("auto", "register", "register_prefetch")


# How each form reads row ``y`` along ``r``: the index and the mask of each
# part, from the row's gathered base ``b`` and the gathered row ``g``.
_PARTS: dict[str, Callable[..., list[tuple[Any, Any]]]] = {
    "transposed": lambda b, g, y, r: [(4096 * y + 64 * (r // 32) + r % 32, None)],
    "gathered": lambda b, g, y, r: [(8 * b + r, None)],
    "wrapped": lambda b, g, y, r: [(1024 * torch.where(b < 8, b + 8, b) + r, None)],
    "wrapped-bound": lambda b, g, y, r: [
        (2048 * y + r, r < 8 * torch.where(b < 8, b + 8, b))
    ],
    "cat": lambda b, g, y, r: [
        (2048 * y + r, r < 512),
        (2048 * y + 8192 + r - 512, r >= 512),
    ],
    "cat-of-runs": lambda b, g, y, r: [
        (2048 * y + r, r // 64 < 8),
        (2048 * y + 8192 + r - 512, r // 64 >= 8),
    ],
    # Weights that repeat every two rows.
    "repeated": lambda b, g, y, r: [((1024 * y + r) % 2048, None)],
    "repeated-by-12": lambda b, g, y, r: [((1024 * y + r) % 1020, None)],
    "gathered-by-4": lambda b, g, y, r: [(4 * b + r, None)],
    "runs-of-12": lambda b, g, y, r: [(4096 * y + 24 * (r // 12) + r % 12, None)],
    "shifted-runs": lambda b, g, y, r: [
        (4096 * y + 64 * ((r + 1) // 32) + (r + 1) % 32, None)
    ],
    "offset-3": lambda b, g, y, r: [(4096 * y + r + 3, None)],
    "reversed": lambda b, g, y, r: [(4096 * y + 1023 - r, None)],
    "strided": lambda b, g, y, r: [(4096 * y + 2 * r, None)],
    "gathered-row": lambda b, g, y, r: [(4096 * y + g, None)],
    "split-packet": lambda b, g, y, r: [(4096 * y + r, r < 100)],
    # y * 0.5 * 8 is a multiple of 4, not of 8.
    "float-base": lambda b, g, y, r: [
        ((y.to(torch.float32) * 0.5 * 8).to(torch.int32) + r, None)
    ],
}
_FORMS = list(_PARTS)


def _load(x: Any, parts: list[tuple[Any, Any]]) -> Any:
    """The row: its parts, each 0 where its mask is off."""
    first, *rest = (
        hl.load(x, [index], extra_mask=mask).to(torch.float32) for index, mask in parts
    )
    return sum(rest, start=first)


@helion.kernel(backend="cute", static_shapes=True)
def _row(
    x: torch.Tensor,
    idx: torch.Tensor,
    gather: torch.Tensor,
    out: torch.Tensor,
    form: hl.constexpr,
) -> None:
    # ``v * sum(v * v)`` over rows of 1024 that the form reads from ``x``.
    for tile_y in hl.tile(4):
        rdim = out[tile_y, :].size(1)
        base = idx[tile_y][:, None]
        row = gather[:]
        parts = _PARTS[_FORMS[form]](base, row, tile_y.index[:, None], hl.arange(rdim))
        v = _load(x, parts)
        out[tile_y, :] = v * torch.sum(v * v, -1)[:, None]


_PACKETS, _SCALAR = _FORMS[:7], _FORMS[7:]


def _args(dtype: torch.dtype, device: str = "cpu") -> tuple[torch.Tensor, ...]:
    # Small integers: the sums are exact in fp32.
    values = torch.arange(1 << 15, device=device) * 7 % 17 - 8
    idx = torch.tensor([3, 14, 7, 0], dtype=torch.int32, device=device)
    gather = torch.arange(_R, dtype=torch.int32, device=device) * 5 % _R
    out = torch.zeros(_Y, _R, device=device)
    return values.to(dtype), idx, gather, out


def _config(bound: Any, layout: str, **extra: object) -> helion.Config:
    config = bound.config_spec.default_config()
    config.config.update(_ROLLED if layout == "rolled" else _PERSISTENT)
    config.config.update({"block_sizes": [1], "cute_vector_widths": [8, 1]})
    if "cute_indexed_packets" in bound.config_spec._flat_fields():
        config.config["cute_indexed_packets"] = True
    config.config.update(extra)
    return config


def _loads(code: str) -> tuple[int, int]:
    """The packets of ``x`` that no run-time alignment check guards, and the
    element loads."""
    body = code[code.index("@cute.kernel") :]
    packets = re.findall(
        r"_(?:unroll_vec|persistent_branch_vec|pipe_load)_\d+ = "
        r"(?:cute\.arch\.load|_cute_load_v\w+)\(\(?x\.iterator",
        body,
    )
    return len(packets), len(re.findall(r"\(x\.iterator[^\n]*\)\.load\(\)", body))


# One case per form: each is an index of another shape, proven or refused for a
# reason of its own.  A rolled and a persistent row lower their loads apart, and
# register reloads move the constants of an index in front of the row's loop.
@pytest.mark.parametrize("form", _FORMS)
def test_only_a_proven_run_loads_packets(form: str) -> None:
    bound = cpu_bind(_row, (*_args(torch.bfloat16), _FORMS.index(form)))
    for layout, reloads in product(_LAYOUTS, _RELOADS):
        config = _config(bound, layout, cute_reduction_reloads=[reloads])
        packets, elements = _loads(bound.to_code(config))
        assert bool(packets) == (form in _PACKETS), (layout, reloads)
        assert bool(elements) == (form in _SCALAR), (layout, reloads)


@pytest.mark.parametrize("form", _PACKETS)
def test_the_knob_is_off_by_default(form: str) -> None:
    # A config that does not name the knob keeps the element loads it had.
    bound = cpu_bind(_row, (*_args(torch.bfloat16), _FORMS.index(form)))
    fields = bound.config_spec._flat_fields()
    assert fields["cute_indexed_packets"].default() is False
    config = _config(bound, "rolled")
    del config.config["cute_indexed_packets"]
    code = bound.to_code(config)
    assert _loads(code)[0] == 0
    assert code == bound.to_code(_config(bound, "rolled", cute_indexed_packets=False))


# Masks over the columns ``i`` of a row (``j``: as int64).  A tile's index is
# int32, in PyTorch too, so ``i + 2147483645`` wraps in the fourth lane of the
# first packet of four.
_COLUMN_MASKS: dict[str, Callable[..., Any]] = {
    "cast": lambda i, j: (j + 2147483645).to(torch.int32) < j,
    "sum": lambda i, j: i + 2147483645 < i,
    "cast-bound": lambda i, j: (j + 2147483645).to(torch.int32) < 2147483641,
    "sum-bound": lambda i, j: i + 2147483645 < 2147483641,
    # Off the packets' grid, but far from the wrap in a tile this short.
    "short": lambda i, j: i + 3 < 67,
    "short-cast": lambda i, j: (j - 3).to(torch.int32) < 61,
    # Every packet wraps as a whole.
    "whole": lambda i, j: i + 2147483640 < 0,
    "below": lambda i, j: i - 3 < 61,
    "double": lambda i, j: i + i < i + 64,
    "cancel": lambda i, j: i + (i - i) * 16 < 64,
}
_COLUMN_FORMS = list(_COLUMN_MASKS)


@helion.kernel(backend="cute", static_shapes=True)
def _masked_columns(
    x: torch.Tensor, ids: torch.Tensor, out: torch.Tensor, form: hl.constexpr
) -> None:
    for tile_y in hl.tile(8):
        y = ids[tile_y][:, None]
        total = hl.zeros([tile_y], dtype=torch.float32)
        for tile_x in hl.tile(256):
            i = tile_x.index
            keep = _COLUMN_MASKS[_COLUMN_FORMS[form]](i, i.to(torch.int64))
            total = total + hl.load(x, [y, i[None, :]], extra_mask=keep[None, :]).sum(1)
        out[tile_y] = total


def _column_args(device: str) -> tuple[torch.Tensor, ...]:
    x = (torch.arange(12 * 256, device=device) * 7 % 113).view(12, 256).float()
    ids = torch.arange(8, dtype=torch.int32, device=device) * 5 % 12
    return x, ids, torch.zeros(8, device=device)


_COLUMN_PACKETS = {
    "block_sizes": [2, 128],
    "num_threads": [2, 32],
    "cute_vector_widths": [1, 4],
    "cute_lane_layouts": "strided",
}


@pytest.mark.parametrize("form", _COLUMN_FORMS)
def test_a_sum_that_wraps_inside_a_packet_guards_no_packet(form: str) -> None:
    args = (*_column_args("cpu"), _COLUMN_FORMS.index(form))
    code = cpu_bind(_masked_columns, args).to_code(helion.Config(**_COLUMN_PACKETS))
    whole = form in ("short", "short-cast", "whole", "below")
    assert ("_tile_unroll_vec_" in code) is whole


def _masked_copy(x: torch.Tensor, out: torch.Tensor, cast: hl.constexpr) -> None:
    for tile_y, tile_x in hl.tile([8, 256]):
        i = tile_x.index.to(torch.uint64) if cast else tile_x.index
        keep = i - 3 < 61
        out[tile_y, tile_x] = hl.load(x, [tile_y, tile_x], extra_mask=keep[None, :])


@pytest.mark.parametrize(
    ("dtype", "cast"),
    [
        (torch.int32, False),
        (torch.uint32, False),
        (torch.uint64, False),
        # The option knows an index behind this cast.
        (torch.int32, True),
    ],
)
def test_an_unsigned_index_wraps_below_zero(dtype: torch.dtype, cast: bool) -> None:
    # The first packet holds ``i - 3`` of -3, -2, -1 and 0: one value of the
    # mask, but for an unsigned ``i``, of which the first three are 2**32 - 3
    # and up.
    kernel = helion.kernel(
        _masked_copy, backend="cute", static_shapes=True, index_dtype=dtype
    )
    bound = cpu_bind(kernel, (torch.zeros(8, 256), torch.zeros(8, 256), cast))
    option = {"cute_indexed_packets": True} if cast else {}
    code = bound.to_code(helion.Config(**_COLUMN_PACKETS, **option))
    assert ("_tile_unroll_vec_" in code) is (dtype.is_signed and not cast)


@pytest.mark.parametrize("knob", [False, True])
@pytest.mark.parametrize("form", ["double", "cancel"])
def test_a_mask_of_two_indices_guards_a_packet_under_the_knob(
    form: str, knob: bool
) -> None:
    args = (*_column_args("cpu"), _COLUMN_FORMS.index(form))
    config = helion.Config(**_COLUMN_PACKETS, cute_indexed_packets=knob)
    code = cpu_bind(_masked_columns, args).to_code(config)
    assert ("_tile_unroll_vec_" in code) is knob


# (expression, lanes, its form without the option, its form with it): a packet
# that only the option finds is new to a saved config, and may cost it time.
@pytest.mark.parametrize(
    ("expression", "kind", "before", "indexed"),
    [
        ("i + 3 + 5", "tile", (1, 0, 1), (1, 0, 8)),
        ("i + 3 + 5", "base row", (1, 0, 1), (1, 0, 8)),
        ("i + 3 + 5", "row", (1, 0, 8), (1, 0, 8)),
        ("i + 4 * n", "tile", (1, 0, 4), (1, 0, 4)),
        ("i + 4 * n", "row", (1, 0, 1), (1, 0, 4)),
        ("i + 2 * (4 * n)", "row", (1, 0, 1), (1, 0, 8)),
        ("i + 8 * n", "tile", (1, 0, 8), (1, 0, 8)),
        ("i + 8 * n", "row", (1, 0, 8), (1, 0, 8)),
        ("i + i", "tile", None, (2, 0, 8)),
        # A tile's products, quotients and remainders read the index in the
        # quotient of a packet's row alone, not where it cancels.
        ("i + 8 * (i // 16)", "tile", (1, 0, 8), (1, 0, 8)),
        ("i + (i - i) * 16", "tile", None, (1, 0, 8)),
        ("i + (i - i) // 3", "tile", None, (1, 0, 1)),
        ("i + _cute_python_mod(i - i, 3)", "tile", None, (1, 0, 1)),
        ("(i + n) * 8", "row", (8, 0, 1), (8, 0, 8)),
        # A floor is an integer, also where nothing says that ``s`` is one.
        ("i + 8 * (n // s)", "tile", (1, 0, 0), (1, 0, 8)),
        ("i + 8 * (n // s)", "base row", (1, 0, 8), (1, 0, 8)),
        ("i + 8 * (n // s)", "row", None, (1, 0, 8)),
        ("i + 8 * (n % 3)", "base row", (1, 0, 8), (1, 0, 8)),
        ("i + 8 * (n % 3)", "row", None, (1, 0, 8)),
        ("i + operator.mul(8, n)", "row", None, (1, 0, 8)),
    ],
)
def test_the_proof_without_the_knob_stops_where_it_did(
    expression: str, kind: Any, before: Any, indexed: Any
) -> None:
    node = ast.parse(expression, mode="eval").body
    integers = frozenset({"n", "m"})
    for knob, form in ((False, before), (True, indexed)):
        chunk = LaneChunk("i", 8, integers=integers, kind=kind, indexed=knob)
        assert lane_form(node, chunk) == form, knob


@pytest.mark.parametrize("knob", [False, True])
def test_a_quotient_of_quotients_is_read_once(knob: bool) -> None:
    # Two questions of each quotient (its form, and where it reads the index)
    # ask both of the next one: 2**40 of the innermost.
    node = ast.parse("i // 16" + " // 2" * 40, mode="eval").body
    assert lane_form(node, LaneChunk("i", 8, kind="tile", indexed=knob)) == (0, 0, 1)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_the_range_of_a_chunk_is_that_of_the_index_dtype(dtype: torch.dtype) -> None:
    kernel = helion.kernel(
        _masked_columns.fn, backend="cute", static_shapes=True, index_dtype=dtype
    )
    bound = cpu_bind(kernel, (*_column_args("cpu"), 0))
    limits = torch.iinfo(dtype)
    zero = sympy.S.Zero
    with bound.env:
        # The last chunk ends past the loop; a loaded begin or end is unknown.
        assert _cute_index_range([(zero, 13)], 4) == (0, 16)
        assert _cute_index_range([(None, 13)], 4) == (limits.min, 16)
        assert _cute_index_range([(zero, None)], 4) == (0, limits.max)
        # The flat index over a grid passes 2**31 where no dimension does, and
        # is 64-bit there.
        assert _cute_index_range([(zero, 8), (sympy.Integer(1), 5)], 4) == (0, 35)
        grid = _cute_index_range([(zero, 2**16), (zero, 2**16)], 4)
        assert grid == (0, 2**32 + 3)
        assert _cute_index_range([(zero, 8), (None, 5)], 4) == (0, 2**63 - 1)


@pytest.mark.cuda
@pytest.mark.parametrize("form", _COLUMN_FORMS)
def test_masked_columns_match_eager(form: str) -> None:
    # With a packet guarded by its first lane, the fourth read ``x[0, 3]``.
    x, ids, out = _column_args(str(DEVICE))
    bound = _masked_columns.bind((x, ids, out, _COLUMN_FORMS.index(form)))
    bound.set_config(helion.Config(**_COLUMN_PACKETS))
    bound(x, ids, out, _COLUMN_FORMS.index(form))
    i = torch.arange(256, dtype=torch.int32, device=DEVICE)
    keep = _COLUMN_MASKS[form](i, i.to(torch.int64))
    expected = torch.where(keep, x, 0.0)[ids.long()].sum(1)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True)
def _embedding_columns(x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    # Columns 0 to 63 of each row are row ``idx`` of a table, a negative
    # ``idx`` counted from its end.
    for tile_y, tile_x in hl.tile([4, 256]):
        n = idx[tile_y]
        n = torch.where(n < 0, n + 16, n)
        index = 64 * n[:, None] + tile_x.index
        out[tile_y, tile_x] = hl.load(x, [index], extra_mask=tile_x.index < 64)


@pytest.mark.parametrize("knob", [False, True])
def test_a_tile_at_a_wrapped_base_loads_packets_under_the_knob(knob: bool) -> None:
    x, idx = torch.zeros(1024), torch.zeros(4, dtype=torch.int32)
    bound = cpu_bind(_embedding_columns, (x, idx, torch.zeros(4, 256)))
    config = bound.config_spec.default_config()
    config.config.update(
        block_sizes=[1, 256], num_threads=[1, 64], cute_vector_widths=[1, 4]
    )
    config.config["cute_indexed_packets"] = knob
    body = bound.to_code(config).partition("@cute.kernel")[2]
    assert ("arch.load(x.iterator" in body) == knob
    assert (").load() if" in body) != knob


def test_the_seeds_have_knob_on_twins() -> None:
    bound = cpu_bind(_row, (*_args(torch.bfloat16), _FORMS.index("transposed")))
    (group,) = (
        group
        for group in bound.config_spec.compiler_coverage_groups
        if group.key == "cute_indexed_packets"
    )
    assert group.legacy is False
    assert all(witness.value is True for witness in group.witnesses)


@helion.kernel(backend="cute", static_shapes=True)
def _masked_store_beside(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, varies: hl.constexpr
) -> None:
    # A row through an index, and one that no index reads whose store leaves
    # every third element or half of the row out.
    for tile_y in hl.tile(4):
        r = hl.arange(out[tile_y, :].size(1))
        y = tile_y.index[:, None]
        v = x[4096 * y + 64 * (r // 32) + r % 32].to(torch.float32)
        s = torch.sum(v * v, -1)
        f = w[tile_y, :].to(torch.float32) * s[:, None]
        keep = r % 3 != 1 if varies else r < 512
        hl.store(out, [tile_y, slice(None)], f.to(out.dtype), extra_mask=keep)


@pytest.mark.parametrize("varies", [False, True])
def test_a_mask_that_varies_in_a_packet_stores_elements(varies: bool) -> None:
    # Both ends of a packet may be live and a lane between them not.  (Of a
    # masked store only bool and FP8 packets reach this proof.)
    x = torch.zeros(1 << 15, dtype=torch.bfloat16)
    w = torch.zeros(_Y, 1024, dtype=torch.bfloat16)
    out = torch.zeros(_Y, 1024, dtype=torch.bool)
    bound = cpu_bind(_masked_store_beside, (x, w, out, varies))
    code = bound.to_code(_config(bound, "persistent"))
    assert _loads(code)[0]
    assert ("_cute_store_" in code) is not varies


def test_the_sweeps_of_a_gathered_row_share_its_packets() -> None:
    # The base loads once, above the lanes, and one packet of the row serves
    # the sum and the store.
    bound = cpu_bind(_row, (*_args(torch.bfloat16), _FORMS.index("wrapped")))
    code = bound.to_code(_config(bound, "persistent"))
    assert _loads(code) == (1, 0)
    assert len(re.findall(r"\(idx\.iterator[^\n]*\)\.load\(\)", code)) <= 2


@pytest.mark.parametrize("guarded", [False, True])
def test_a_rolled_part_of_a_cat_can_load_predicated(guarded: bool) -> None:
    # A predicated packet leaves zeros outside its part: no lane selects.
    bound = cpu_bind(_row, (*_args(torch.bfloat16), _FORMS.index("cat")))
    code = bound.to_code(_config(bound, "rolled", cute_guarded_lanes=guarded))
    assert ("_cute_load_v16b_if(x.iterator" in code) == guarded
    selected = re.findall(r"_unroll_vec_\d+\[[^\n]* else cutlass\.BFloat16\(0\)", code)
    assert bool(selected) != guarded


@helion.kernel(backend="cute", static_shapes=True)
def _pitched(
    x: torch.Tensor,
    w: torch.Tensor,
    out: torch.Tensor,
    run: hl.constexpr,
    pitch: hl.constexpr,
) -> None:
    # A LayerNorm's scale that reads rows from a flat ``x``, and stores them in
    # runs, each at a multiple of the pitch: ``out[256 * (r // 250) + r % 250]``.
    for tile_y in hl.tile(4):
        r = hl.arange(w[tile_y, :].size(1))
        v = x[w.size(1) * tile_y.index[:, None] + r].to(torch.float32)
        index = 4096 * tile_y.index[:, None] + pitch * (r // run) + r % run
        f = v * w[tile_y, :] * torch.sum(v * v, -1)[:, None]
        out[index] = f.to(torch.bfloat16)


def _pitched_config(bound: Any, layout: str, width: int, **extra: Any) -> helion.Config:
    config = _config(bound, layout, cute_vector_widths=[width, 1], **extra)
    assert config.config["cute_indexed_packets"] is True
    return config


# (run, pitch): a pitch between the runs, and runs that write elements again.
# A row of 1000 columns is padded to 1024, one of 1024 is not.
@pytest.mark.parametrize("columns", [1000, 1024])
@pytest.mark.parametrize(("run", "pitch"), [(250, 256), (32, 64), (96, 0)])
def test_the_stores_of_a_row_through_an_index(
    run: int, pitch: int, columns: int
) -> None:
    # The option loads the row in packets.  A persistent row stores whole runs
    # in packets with it and without it, a rolled row stores elements.
    args = (
        torch.zeros(4096, dtype=torch.bfloat16),
        torch.zeros(_Y, columns),
        torch.zeros(1 << 14, dtype=torch.bfloat16),
        run,
        pitch,
    )
    bound = cpu_bind(_pitched, args)
    for layout in _LAYOUTS:
        config = _pitched_config(bound, layout, 8)
        code = bound.to_code(config)
        assert _loads(code)[0] and not _loads(code)[1], layout
        whole = layout == "persistent" and run % 8 == 0
        assert ("_cute_store_" in code) is whole, layout
        if layout == "rolled" and not pitch:
            # Threads that write one element in two iterations keep the row's
            # order.
            assert "sync_threads()" in code[code.index("(out.iterator") :]
        config.config["cute_indexed_packets"] = False
        code = bound.to_code(config)
        assert ("_cute_store_" in code) is whole, layout


@pytest.mark.cuda
@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize(("run", "pitch"), [(250, 256), (32, 64)])
@pytest.mark.parametrize("columns", [1000, 1024])
def test_a_pitched_row_is_stored_whole(
    columns: int, run: int, pitch: int, layout: str
) -> None:
    x = _args(torch.bfloat16, str(DEVICE))[0][:4096]
    w = torch.arange(_Y * columns, device=DEVICE).view(_Y, columns) % 5 - 2.0
    out = torch.zeros(1 << 14, dtype=torch.bfloat16, device=DEVICE)
    y = torch.arange(_Y, device=DEVICE)[:, None]
    r = torch.arange(columns, device=DEVICE)
    v = x[columns * y + r].to(torch.float32)
    expected = torch.full_like(out, 7)
    index = 4096 * y + pitch * (r // run) + r % run
    expected[index] = (v * w * (v * v).sum(-1, True)).to(torch.bfloat16)
    bound = _pitched.bind((x, w, out, run, pitch))
    for width, unroll in ((2, 2), (8, 1)):
        out.fill_(7)
        knobs = {"cute_replicated_reduction": unroll > 1, "cute_lane_unroll": unroll}
        bound.set_config(_pitched_config(bound, layout, width, **knobs))
        bound(x, w, out, run, pitch)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True)
def _copied_rows(x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    for y in hl.tile(4):
        r = hl.arange(out[y, :].size(1))
        out[idx[y], :] = x[1024 * idx[y][:, None] + r]


@helion.kernel(backend="cute", static_shapes=True)
def _copied_rows_of_a_cat(
    x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor
) -> None:
    for y in hl.tile(4):
        r = hl.arange(out[y, :].size(1))
        index = 1024 * idx[y][:, None] + r
        out[idx[y], :] = hl.load(x, [index], extra_mask=(r < 512)[None, :])


@helion.kernel(backend="cute", static_shapes=True)
def _copied_rows_of_a_matrix(
    x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor
) -> None:
    rows = x.view(32, 1024)
    for y in hl.tile(4):
        r = hl.arange(out[y, :].size(1))
        out[idx[y], :] = hl.load(rows, [y, r], extra_mask=(r < 512)[None, :])


@helion.kernel(backend="cute", static_shapes=True)
def _copied_whole_rows(x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    rows = x.view(32, 1024)
    for y in hl.tile(4):
        keep = (idx[y] > 0)[:, None]
        out[idx[y], :] = hl.load(rows, [y, slice(None)], extra_mask=keep)


@pytest.mark.parametrize(
    ("kernel", "width", "guarded"),
    [
        (_copied_rows, 2, False),
        (_copied_rows_of_a_cat, 4, False),
        (_copied_rows_of_a_matrix, 8, False),
        # A packet that is a packet without the option: no other guard either.
        (_copied_whole_rows, 4, True),
    ],
)
def test_the_option_leaves_a_row_that_is_only_copied(
    kernel: Any, width: int, guarded: bool
) -> None:
    # The affine packet pass stores such a row in packets, at a row that an index
    # gives too, and loads it so where it can.  Nor does the option take it where
    # that pass declines: an unversioned bundle launches the code for inputs at
    # any residue.
    args = (
        torch.zeros(1 << 15),
        torch.zeros(4, dtype=torch.int32),
        torch.zeros(16, 1024),
    )
    bound = cpu_bind(kernel, args)
    for layout, unversioned in product(_LAYOUTS, (False, True)):
        bound.config_spec.unversioned_aot_owner = unversioned
        assert bound.config_spec.unversioned_aot_code is unversioned
        config = _config(bound, layout, cute_vector_widths=[width, 1])
        config.config["cute_guarded_lanes"] = guarded
        assert config.config["cute_indexed_packets"] is True
        code = bound.to_code(config)
        config.config["cute_indexed_packets"] = False
        assert code == bound.to_code(config), (layout, unversioned)
        # (A mask that ends inside the row keeps the persistent row's stores
        # elements.)
        if layout == "persistent" and not unversioned:
            whole = kernel in (_copied_rows, _copied_whole_rows)
            assert ("_cute_store_u32" in code) is whole


# A base of 8, a multiple of the packet width, and what changes it, the whole
# index or its mask.  ``n[y]`` counts the row's changes.


@helion.kernel(backend="cute", static_shapes=True)
def _changed_in_a_loop(x: torch.Tensor, n: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y in hl.tile(4, block_size=1):
        base = hl.zeros([tile_y], dtype=torch.int32) + 8
        for tile_z in hl.tile(16, block_size=1):
            row = x[base[:, None] + 2048 * tile_y.index[:, None] + hl.arange(1024)]
            out[tile_y, tile_z] = torch.sum(row.to(torch.float32), -1)[:, None]
            base = base + 3


@helion.kernel(backend="cute", static_shapes=True)
def _changed_in_the_row(x: torch.Tensor, n: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y in hl.tile(4, block_size=1):
        base = hl.zeros([tile_y], dtype=torch.int32) + 8
        total = hl.zeros([tile_y], dtype=torch.float32)
        for tile_r in hl.tile(1024, block_size=64):
            index = base[:, None] + 2048 * tile_y.index[:, None] + tile_r.index[None, :]
            total = total + torch.sum(x[index].to(torch.float32), -1)
            base = base + 3
        out[tile_y] = total


@helion.kernel(backend="cute", static_shapes=True)
def _changed_in_a_while(x: torch.Tensor, n: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y in hl.tile(4, block_size=1):
        base = hl.zeros([tile_y], dtype=torch.int32) + 8
        left = n[tile_y.id]
        while left > 0:
            row = x[base[:, None] + 2048 * tile_y.index[:, None] + hl.arange(1024)]
            out[tile_y, :] = out[tile_y, :] + row.to(torch.float32)
            base = base + 3
            left = left - 1


@helion.kernel(backend="cute", static_shapes=True)
def _changed_in_a_branch(x: torch.Tensor, n: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y in hl.tile(4, block_size=1):
        base = hl.zeros([tile_y], dtype=torch.int32) + 8
        if n[tile_y.id] > 0:
            base = base + 3
        row = x[base[:, None] + 2048 * tile_y.index[:, None] + hl.arange(1024)]
        out[tile_y] = torch.sum(row.to(torch.float32), -1)


@helion.kernel(backend="cute", static_shapes=True)
def _set_again(x: torch.Tensor, n: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y in hl.tile(4, block_size=1):
        base = hl.zeros([tile_y], dtype=torch.int32) + 8
        if n[tile_y.id] > 0:
            base = hl.zeros([tile_y], dtype=torch.int32) + 8
        row = x[base[:, None] + 2048 * tile_y.index[:, None] + hl.arange(1024)]
        out[tile_y] = torch.sum(row.to(torch.float32), -1)


@helion.kernel(backend="cute", static_shapes=True)
def _changed_index(x: torch.Tensor, n: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y in hl.tile(4, block_size=1):
        index = 2048 * tile_y.index[:, None] + 8 + hl.arange(1024)
        for _ in range(3):
            index = index + 3
        out[tile_y] = torch.sum(x[index].to(torch.float32), -1)


@helion.kernel(backend="cute", static_shapes=True)
def _changed_mask(x: torch.Tensor, n: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y in hl.tile(4, block_size=1):
        r = hl.arange(1024)
        keep = r < 512
        if n[tile_y.id] > 0:
            keep = r >= 512
        index = 2048 * tile_y.index[:, None] + 8 + r
        row = hl.load(x, [index], extra_mask=keep)
        out[tile_y] = torch.sum(row.to(torch.float32), -1)


_REASSIGNED = {
    "loop": (_changed_in_a_loop, (_Y, 16)),
    "row": (_changed_in_the_row, (_Y,)),
    "while": (_changed_in_a_while, (_Y, _R)),
    "branch": (_changed_in_a_branch, (_Y,)),
    "same": (_set_again, (_Y,)),
    "index": (_changed_index, (_Y,)),
    "mask": (_changed_mask, (_Y,)),
}


def _reassigned(form: str, device: str) -> tuple[Any, tuple[torch.Tensor, ...]]:
    kernel, shape = _REASSIGNED[form]
    n = torch.tensor([2, 0, 3, 1], dtype=torch.int32, device=device)
    x = _args(torch.bfloat16, device)[0]
    return kernel, (x, n, torch.zeros(shape, device=device))


def _row_config(bound: Any, reloads: str = "auto") -> helion.Config:
    config = bound.config_spec.default_config()
    slots = len(config.config.get("cute_reduction_reloads") or ())
    config.config["cute_reduction_reloads"] = [reloads] * slots
    widths = config.config["cute_vector_widths"]
    config.config["cute_vector_widths"] = [8] + [1] * (len(widths) - 1)
    config.config["cute_indexed_packets"] = True
    if len(bound.config_spec.num_threads):
        config.config["num_threads"] = [128]
    return config


@pytest.mark.parametrize("form", list(_REASSIGNED))
def test_a_reassigned_base_is_not_its_first_value(form: str) -> None:
    # ``base = 8`` holds until ``base = base + 3``: no packet, not even where
    # the new value is 8 again.  So does an index, and a mask.
    kernel, args = _reassigned(form, "cpu")
    # No device reports its shared memory here.
    budget = "helion._compiler.cute.thread_budget.shared_memory_budget_bytes"
    with patch(budget, return_value=232448):
        bound = cpu_bind(kernel, args)
        for reloads in _RELOADS:
            code = bound.to_code(_row_config(bound, reloads))
            assert _loads(code) == (0, 1), reloads


@helion.kernel(backend="cute", static_shapes=True)
def _row_of_a_branch(x: torch.Tensor, ids: torch.Tensor, out: torch.Tensor) -> None:
    for y in hl.grid(ids.size(0)):
        if ids[y] > 3:
            row = ids[y] - 3
        else:
            row = ids[y] + 1
        out[y] = x[row, :].to(torch.float32).sum(-1)


def _branch_config(width: int, indexed: bool | None) -> helion.Config:
    return helion.Config(
        num_threads=[32],
        reduction_loops=[None],
        cute_vector_widths=[width, 1],
        cute_indexed_packets=indexed,
    )


_BRANCH_CONFIGS = pytest.mark.parametrize(
    ("width", "indexed"), [(4, None), (8, None), (4, True), (8, True)]
)


@_BRANCH_CONFIGS
def test_a_row_number_that_a_branch_assigns_reads_elements(
    width: int, indexed: bool | None
) -> None:
    # The branch runs in the row's lanes, behind the place of a packet, where
    # ``row`` is still the 0 that the join starts it with.
    args = (
        torch.empty(64, 1024, dtype=torch.bfloat16),
        torch.zeros(64, dtype=torch.int32),
        torch.empty(64),
    )
    code = cpu_bind(_row_of_a_branch, args).to_code(_branch_config(width, indexed))
    assert "arch.load(x.iterator" not in code
    assert _loads(code) == (0, 1)


@pytest.mark.cuda
@_BRANCH_CONFIGS
def test_a_row_number_of_a_branch_matches_eager(
    width: int, indexed: bool | None
) -> None:
    x = _args(torch.bfloat16, str(DEVICE))[0].view(32, 1024)
    ids = torch.arange(64, dtype=torch.int32, device=DEVICE) * 5 % 31
    out = torch.zeros(64, device=DEVICE)
    bound = _row_of_a_branch.bind((x, ids, out))
    bound.set_config(_branch_config(width, indexed))
    bound(x, ids, out)
    rows = torch.where(ids > 3, ids - 3, ids + 1).long()
    torch.testing.assert_close(out, x[rows].float().sum(-1), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("row", "kind"),
    [
        ("(idx.iterator + y).load()", "row"),
        ("(idx.iterator + y).load()", "base row"),
        ("abs(number)", "row"),
        ("abs(number)", "base row"),
    ],
)
def test_a_loaded_row_number_is_an_integer_without_the_option(
    row: str, kind: Any
) -> None:
    # 1024 times an integer is a multiple of the packet width.  An element of
    # another tensor may be a float, and 0.5 * 1024 + 0.25 is none.
    names = {"row": row, "number": "(idx.iterator + y).load()"}
    definitions = {
        name: ast.parse(text, mode="eval").body for name, text in names.items()
    }
    index = ast.parse("row * 1024 + i", mode="eval").body
    for integer_tensors, proven in ((frozenset({"idx"}), True), (frozenset(), False)):
        chunk = LaneChunk(
            "i", 8, definitions, integer_tensors=integer_tensors, kind=kind
        )
        assert chunk_lanes.contiguous_lanes(index, chunk) is proven


@pytest.mark.parametrize(
    ("statements", "one_value"),
    [
        # A second root loop's program id: its earlier value is not a lane's.
        ("pid = pid - 256\nrow = pid", True),
        ("pid = cutlass.Int32(7)\npid = pid - 256\nrow = pid", True),
        # The value that the name held, or adds, is.
        ("pid = 2 * i\npid = pid - 256\nrow = pid", False),
        ("pid = pid + i\nrow = pid", False),
        ("n = i\npid = pid + n\nrow = pid", False),
        # So is one that another such name brings in, whichever comes first.
        ("n = 2 * i\nn = n + 1\npid = pid + n\nrow = pid", False),
        ("pid = pid + 1\nn = 2 * i\nn = n + 1\npid = pid + n\nrow = pid", False),
        ("n = pid\nn = n + 1\npid = pid + n + i\nrow = n", False),
        ("n = n + 1\npid = pid + n\nrow = pid", True),
    ],
)
def test_a_name_that_is_assigned_from_itself(
    statements: str, one_value: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    nothing: frozenset[str] = frozenset()
    monkeypatch.setattr(memory_ops, "_index_integers", lambda _: (nothing, nothing))
    codegen = SimpleNamespace(
        current_grid_state=None,
        statements_stack=[ast.parse(statements).body],
        open_loop_names=dict,
    )
    strategy: Any = SimpleNamespace(block_index=0, index_var=lambda _: "i")
    function = SimpleNamespace(merged_values={})
    state: Any = SimpleNamespace(codegen=codegen, device_function=function)
    known = memory_ops._address_definitions(state, strategy, None, ["row"], 8)
    assert (known is not None) is one_value
    if known is not None:
        chunk = LaneChunk("i", 8, known.definitions)
        assert lane_form(ast.parse("row", mode="eval").body, chunk) == (0, 0, 0)


@pytest.mark.parametrize(("open_loop", "modulus"), [(False, 8), (True, 1)])
def test_a_merged_name_is_no_multiple_in_a_loop_that_updates_it(
    open_loop: bool, modulus: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Steps of 8 keep ``start`` a multiple of 8.  A second loop reads it and adds
    # 3 behind that: while its body is generated, the code shows the 8s alone.
    statements = "start = 2048 * y\nfor _step in range(3):\n    start = start + 8"
    integers = frozenset({"y"}), frozenset()
    monkeypatch.setattr(memory_ops, "_index_integers", lambda _: integers)
    monkeypatch.setattr(memory_ops, "_varies_along_row", lambda *_: False)
    merged = {"start": torch.zeros(4, dtype=torch.int32)}
    codegen = SimpleNamespace(
        current_grid_state=None,
        statements_stack=[ast.parse(statements).body],
        open_loop_names=lambda: merged if open_loop else {},
    )
    function = SimpleNamespace(
        merged_values=merged, variable_aliases=lambda name: (name,)
    )
    strategy: Any = SimpleNamespace(block_index=0, index_var=lambda _: "i")
    state: Any = SimpleNamespace(codegen=codegen, device_function=function)
    known = memory_ops._address_definitions(state, strategy, None, ["start"], 8)
    assert known is not None
    chunk = LaneChunk("i", 8, known.definitions, integers=known.integers)
    start = ast.parse("start", mode="eval").body
    assert lane_form(start, chunk) == (0, 0, modulus)


@helion.kernel(backend="cute", static_shapes=True)
def _doubled_rows(x: torch.Tensor, ids: torch.Tensor, out: torch.Tensor) -> None:
    for y in hl.tile(4):
        n = ids[y]
        r = hl.arange(1024)
        q = r
        for _ in hl.static_range(14):
            n = n + n
            q = q + q
        row = x[8 * n[:, None] + r].float() * x[8 * q + r].float()
        out[y] = torch.sum(row, -1)


@helion.kernel(backend="cute", static_shapes=True)
def _doubled_columns(x: torch.Tensor, ids: torch.Tensor, out: torch.Tensor) -> None:
    for y in hl.tile(4):
        n = ids[y]
        total = hl.zeros([y])
        for c in hl.tile(1024):
            q = c.index
            for _ in hl.static_range(14):
                q = q + q
            keep = 8 * q < 512
            row = hl.load(x, [8 * n[:, None] + c.index], extra_mask=keep)
            total = total + torch.sum(row.float(), -1)
        out[y] = total


@pytest.mark.parametrize("knob", [False, True])
@pytest.mark.parametrize("kernel", [_doubled_rows, _doubled_columns])
def test_a_chain_of_doublings_is_read_once(
    kernel: Any, knob: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The last name of the chain spells the first one 2**14 times.  The proofs
    # read each name once, and no packet's address is spelled out that long.
    asked: Counter[str] = Counter()

    def counted(name: str, question: Callable[..., Any]) -> Callable[..., Any]:
        def ask(*args: Any) -> Any:
            asked[name] += 1
            return question(*args)

        return ask

    for name in ("_form", "_values", "_reads_index", "wraps_between_lanes"):
        question = counted(name, getattr(chunk_lanes, name))
        monkeypatch.setattr(chunk_lanes, name, question)
    x, ids = _args(torch.bfloat16)[:2]
    bound = cpu_bind(kernel, (x, ids, torch.zeros(4)))
    config = bound.config_spec.default_config()
    columns = kernel is _doubled_columns
    config.config.update(
        block_sizes=[1, 64] if columns else [1],
        num_threads=[1, 8] if columns else [1, 128],
        cute_vector_widths=[1, 8] if columns else [8, 1],
        cute_indexed_packets=knob,
    )
    assert _loads(bound.to_code(config)) == (0, 1 if columns else 2)
    assert max(asked.values(), default=0) < 2**14 // 8, asked
    assert asked["_form"] or not knob


@helion.kernel(backend="cute", static_shapes=True)
def _three_grids_of_rows(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, out: torch.Tensor
) -> None:
    for i in hl.tile(256, block_size=1):
        out[0, i] = x[i, :].to(torch.float32).sum(-1)
    for i in hl.tile(256, block_size=1):
        out[1, i] = y[i, :].to(torch.float32).amax(-1)
    for i in hl.tile(256, block_size=1):
        out[2, i] = z[i, :].to(torch.float32).sum(-1)


def test_every_grid_of_rows_loads_packets() -> None:
    # The second and the third grid begin with ``pid_shared = pid_shared -
    # 256``: the row number is one value for the lanes, though it is defined by
    # itself.
    rows = [torch.empty(256, 1024, dtype=torch.bfloat16) for _ in range(3)]
    bound = cpu_bind(_three_grids_of_rows, (*rows, torch.empty(3, 256)))
    spec = bound.config_spec
    slots = len(spec.autotune_reference_config().config["cute_vector_widths"])
    config = helion.Config(
        num_threads=[32] * len(spec.num_threads),
        reduction_loops=[None] * len(spec.reduction_loops),
        cute_vector_widths=[8] + [1] * (slots - 1),
    )
    code = bound.to_code(config)
    for name in ("x", "y", "z"):
        assert f"cute.arch.load({name}.iterator" in code
        assert f"({name}.iterator" not in code.replace(
            f"cute.arch.load({name}.iterator", ""
        )


@pytest.mark.cuda
@pytest.mark.parametrize("form", list(_REASSIGNED))
def test_a_reassigned_base_matches_eager(form: str) -> None:
    kernel, args = _reassigned(form, str(DEVICE))
    x, n, out = args
    y, r = torch.arange(_Y, device=DEVICE), torch.arange(_R, device=DEVICE)
    # The rows after 0, 1, ... 15 changes of the base: [y, change, r].
    changes = torch.arange(16, device=DEVICE)[:, None]
    rows = x[(2048 * y)[:, None, None] + 8 + 3 * changes + r].to(torch.float32)
    expected = {
        "loop": rows.sum(-1),
        "row": rows.view(_Y, 16, 16, 64).diagonal(dim1=1, dim2=2).sum((-2, -1)),
        "while": (rows * (changes < n[:, None, None])).sum(1),
        "branch": rows[y, (n > 0).long()].sum(-1),
        "same": rows[:, 0].sum(-1),
        "index": rows[:, 3].sum(-1),
        "mask": (rows[:, 0] * ((r < 512) != (n > 0)[:, None])).sum(-1),
    }[form]
    bound = kernel.bind(args)
    for reloads in _RELOADS[:2]:
        bound.set_config(_row_config(bound, reloads))
        out.zero_()
        bound(*args)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


# One case per form, as above: a wrong packet reads other elements.  The proven
# forms run in both layouts, the element loads of the others in one.
@pytest.mark.cuda
@pytest.mark.parametrize("form", _FORMS)
def test_the_rows_match_eager(form: str) -> None:
    x, idx, gather, out = _args(torch.bfloat16, str(DEVICE))
    base, y = idx[:, None], torch.arange(_Y, device=DEVICE)[:, None]
    v = torch.zeros_like(out)
    for index, mask in _PARTS[form](base, gather, y, torch.arange(_R, device=DEVICE)):
        # A part's index may leave ``x`` where its mask is off.
        part = x[index.clamp(0, x.numel() - 1).expand_as(out)].to(torch.float32)
        v += part if mask is None else torch.where(mask, part, 0.0)
    args = (x, idx, gather, out, _FORMS.index(form))
    bound = _row.bind(args)
    layouts = _LAYOUTS if form in _PACKETS else _LAYOUTS[_FORMS.index(form) % 2 :][:1]
    for layout in layouts:
        for guarded, reloads in ((False, "register"), (True, "auto")):
            bound.set_config(
                _config(
                    bound,
                    layout,
                    cute_guarded_lanes=guarded,
                    cute_reduction_reloads=[reloads],
                )
            )
            out.zero_()
            bound(*args)
            torch.testing.assert_close(out, v * (v * v).sum(-1, True), rtol=0, atol=0)
