"""Packets for a reduced row that is read through an index expression.

``x[64 * (r // 32) + r % 32]`` (a transposed view), ``x[8 * idx[y] + r]`` (a
gathered base) and the parts of a cat read consecutive elements over each
chunk of V lanes, from a multiple of V.  A rolled and a persistent row load
them as packets where ``chunk_lanes.lane_form`` proves that, a rolled row as
narrower ones where it proves that of fewer lanes, and one element at a time
everywhere else.  The ``cuda`` tests compare the results with eager.
"""

from __future__ import annotations

import ast
from itertools import product
import re
import traceback
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import pytest
import sympy
import torch

import helion
from helion._compiler.ast_extension import expr_from_string
from helion._compiler.cute import chunk_lanes
from helion._compiler.cute import fuse_two_pass_loads
from helion._compiler.cute import memory_ops
from helion._compiler.cute.autotune.heuristics.cute_indexed_row_packets import (
    indexed_row_packet_seed_configs,
)
from helion._compiler.cute.autotune.search_surface import _cute_reduction_plans
from helion._compiler.cute.chunk_lanes import LaneChunk
from helion._compiler.cute.chunk_lanes import lane_form
from helion._compiler.cute.chunk_lanes import one_truth
from helion._compiler.cute.kernel_generators import CuteRegeneration
from helion._compiler.cute.memory_ops import _cute_index_range
from helion._compiler.cute.register_loads import storages_never_written
from helion._compiler.cute.state import cute_env_state
from helion._testing import DEVICE
from helion._testing import pairwise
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
    "transposed-by-bits": lambda b, g, y, r: [
        ((y << 12) + ((r >> 5) << 6) + (r & 31), None)
    ],
    "clamped": lambda b, g, y, r: [(1024 * b.clamp(0, 15) + r, None)],
    "gathered": lambda b, g, y, r: [(8 * b + r, None)],
    "wrapped": lambda b, g, y, r: [(1024 * torch.where(b < 8, b + 8, b) + r, None)],
    "wrapped-bound": lambda b, g, y, r: [
        (2048 * y + r, r < 8 * torch.where(b < 8, b + 8, b))
    ],
    "cat": lambda b, g, y, r: [
        (2048 * y + r, r < 512),
        (2048 * y + 8192 + r - 512, r >= 512),
    ],
    "cat-of-three": lambda b, g, y, r: [
        (2048 * y + r, r <= 255),
        (2048 * y + 8192 + r - 256, (r >= 256) & (r < 768)),
        (2048 * y + 16384 + r - 768, r > 767),
    ],
    "row-and-column": lambda b, g, y, r: [(2048 * y + r, (b > 3) & (r < 512))],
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


_PACKETS = _FORMS[:11]
# These step by one over 4 lanes, from a multiple of 4: a rolled row loads its 8 lanes in
# two packets.
_HALVES = ("repeated-by-12", "gathered-by-4", "runs-of-12", "split-packet")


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
        proven = form in _PACKETS or layout == "rolled" and form in _HALVES
        assert bool(packets) is proven, (layout, reloads)
        assert bool(elements) is not proven, (layout, reloads)


@pytest.mark.parametrize("form", ["transposed", "cat"])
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


def _copied_row(x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y in hl.tile(4):
        r = hl.arange(out[tile_y, :].size(1))
        out[tile_y, :] = x[1024 * idx[tile_y][:, None] + r]


def _gathered_row(x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    rows = x.view(32, 1024)
    for tile_y in hl.tile(4):
        v = rows[idx[tile_y], :]
        out[tile_y, :] = v * v.sum(-1)[:, None]


def _tile_of_columns(x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile([4, 1024]):
        out[tile_y, tile_x] = x[1024 * idx[tile_y][:, None] + tile_x.index]


def _multiplied_rows(x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    rows = x.view(512, 64)
    for tile_y in hl.tile(4):
        r = hl.arange(rows[tile_y, :].size(1))
        v = x[64 * idx[tile_y][:, None] + r]
        out[tile_y, 0:32] = v @ rows[0:32, :].T


@pytest.mark.parametrize(
    "kernel, offered",
    [
        (_copied_row, True),
        # These two load packets without it.
        (_gathered_row, False),
        (_tile_of_columns, False),
        (_multiplied_rows, True),
    ],
)
def test_the_knob_is_offered_for_rows_read_through_an_index(
    kernel: Callable[..., None], offered: bool
) -> None:
    args = (*_args(torch.float32)[:2], torch.zeros(_Y, _R))
    bound = cpu_bind(helion.kernel(kernel, backend="cute", static_shapes=True), args)
    assert ("cute_indexed_packets" in bound.config_spec._flat_fields()) is offered


def _scaled_product(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    y: torch.Tensor,
    y_scale: torch.Tensor,
    out: torch.Tensor,
) -> None:
    groups = x.size(1) // 32
    for tile_m, tile_n in hl.tile([x.size(0), y.size(0)]):
        g = hl.arange(groups)
        left = x_scale[tile_m.index[:, None] * groups + g[None, :]]
        right = y_scale[tile_n.index[:, None] * groups + g[None, :]]
        out[tile_m, tile_n] = hl.dot_scaled(
            x[tile_m, :], left, "e4m3", y[tile_n, :].T, right, "e4m3"
        )


def test_the_knob_is_not_offered_for_the_scales_of_a_product() -> None:
    # No lanes step through a row of 48 scales, so it would change no code.  But the
    # seeds name every knob that is offered: a saved config was none of them then.
    x, y = (torch.zeros(64, 1536, dtype=torch.float8_e4m3fn) for _ in range(2))
    x_scale, y_scale = (torch.zeros(64 * 48, dtype=torch.uint8) for _ in range(2))
    kernel = helion.kernel(_scaled_product, backend="cute", static_shapes=True)
    bound = cpu_bind(kernel, (x, x_scale, y, y_scale, torch.zeros(64, 64)))
    assert "cute_indexed_packets" not in bound.config_spec._flat_fields()


@pytest.mark.parametrize("columns, offered", [(1024, False), (5632, True)])
def test_the_knob_is_offered_for_a_mask_where_a_loop_can_roll(
    columns: int, offered: bool
) -> None:
    # A row of a power of two, up to 4096, has no loop.
    x = torch.zeros(_Y, columns, dtype=torch.bfloat16)
    bound = cpu_bind(_last_columns, (x, torch.zeros(_Y), columns - 512))
    assert bool(bound.config_spec.reduction_loops) is offered
    assert ("cute_indexed_packets" in bound.config_spec._flat_fields()) is offered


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
    whole = form in ("short", "short-cast", "whole", "below", "double", "cancel")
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
    code = bound.to_code(helion.Config(**_COLUMN_PACKETS))
    assert ("_tile_unroll_vec_" in code) is (dtype.is_signed and not cast)


@pytest.mark.parametrize(
    ("expression", "form"),
    [
        ("i + 3 + 5", (1, 0, 8)),
        ("i + 4 * n", (1, 0, 4)),
        ("i + 2 * (4 * n)", (1, 0, 8)),
        ("i + 8 * n", (1, 0, 8)),
        ("i + i", (2, 0, 8)),
        ("i + 8 * (i // 16)", (1, 0, 8)),
        ("i + (i - i) * 16", (1, 0, 8)),
        ("i + (i - i) // 3", (1, 0, 1)),
        ("i + _cute_python_mod(i - i, 3)", (1, 0, 1)),
        ("(i + n) * 8", (8, 0, 8)),
        # A floor is an integer, also where nothing says that ``s`` is one.
        ("i + 8 * (n // s)", (1, 0, 8)),
        ("i + 8 * (n % 3)", (1, 0, 8)),
        ("i + operator.mul(8, n)", (1, 0, 8)),
    ],
)
def test_the_form_of_an_index(expression: str, form: tuple[int, int, int]) -> None:
    node = ast.parse(expression, mode="eval").body
    assert lane_form(node, LaneChunk("i", 8, integers=frozenset({"n", "m"}))) == form


@pytest.mark.parametrize(
    ("condition", "proven", "tile", "row"),
    [
        # The packets that a tensor has where the kernel writes it too, in a tile and
        # in a masked row.
        ("i < 512", True, True, True),
        ("i < 8 * n", True, True, True),
        ("8 * n <= i + 8", True, True, True),
        ("i + 3 < 67", True, True, False),
        ("i + 3 < i + 5", True, True, False),
        ("i // 64 < 2", True, True, False),
        ("2 * i - i < 512", True, False, True),
        ("i < 8 * n - 3 + 3", True, False, True),
        # Nothing says that ``s`` is an integer.
        ("i < 8 * s", False, False, True),
        # Only of a tensor that the kernel only loads.
        ("i >> 6 < 2", True, False, False),
        ("64 - i < 1", True, False, False),
        ("i - i < n", True, False, False),
        ("i < 100", False, False, False),
        # The sum wraps ahead of the last lanes.
        ("i + 2147483645 < i", False, False, False),
        ("cutlass.Int64(i + 2147483645) + 3 < 8 * n", False, False, False),
    ],
)
def test_the_conditions_of_a_packet(
    condition: str, proven: bool, tile: bool, row: bool
) -> None:
    # The nodes of generated code have operators of classes of their own.
    for node in ast.parse(condition, mode="eval").body, expr_from_string(condition):
        for plain, expected in (("", proven), ("tile", tile), ("row", row)):
            chunk = LaneChunk(
                "i", 8, integers=frozenset({"n"}), low=0, high=1007, plain=plain
            )
            assert one_truth(node, chunk) is expected, plain


@pytest.mark.parametrize(
    ("expression", "rules"),
    [
        # All that is proven (""), and the packets that a tensor has where the kernel
        # writes it too: in a tile, in a line and in another masked row.
        ("i + 8 * n", {"", "tile", "line", "row"}),
        ("i + 8 * (i // 16)", {"", "tile", "line", "row"}),
        ("cutlass.Int16(i + 8)", {"", "line"}),
        ("i + 3 + 5", {"", "row"}),
        ("i * 1", {"", "row"}),
        ("i + (n << 3)", {""}),
        ("i + 8 * (n if n > 0 else 0)", {"", "line"}),
        # Nothing says that ``s`` is an integer.  An index reads no other, though.
        ("i + 8 * s", {"line", "row"}),
        ("i + 8 * (s // 5)", {"", "line", "row"}),
        ("i + _cute_python_mod(8 * n, 12)", set()),
    ],
)
def test_the_packets_of_a_tensor_that_is_also_written(
    expression: str, rules: set[str]
) -> None:
    node = ast.parse(expression, mode="eval").body
    for plain in ("", "tile", "line", "row"):
        chunk = LaneChunk("i", 8, integers=frozenset({"n"}), plain=plain)
        assert chunk_lanes.contiguous_lanes(node, chunk) is (plain in rules), plain


def test_a_quotient_of_quotients_is_read_once() -> None:
    # Two questions of each quotient (its form, and where it reads the index)
    # ask both of the next one: 2**40 of the innermost.
    node = ast.parse("i // 16" + " // 2" * 40, mode="eval").body
    assert lane_form(node, LaneChunk("i", 8)) == (0, 0, 1)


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


@helion.kernel(backend="cute", static_shapes=True)
def _gathered_columns(x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    # The same rows at a base that no ``torch.where`` wraps.
    for tile_y, tile_x in hl.tile([4, 256]):
        out[tile_y, tile_x] = x[64 * idx[tile_y][:, None] + tile_x.index]


@pytest.mark.parametrize("kernel", [_embedding_columns, _gathered_columns])
def test_a_tile_at_a_loaded_base_loads_packets(kernel: Any) -> None:
    x, idx = torch.zeros(1024), torch.zeros(4, dtype=torch.int32)
    bound = cpu_bind(kernel, (x, idx, torch.zeros(4, 256)))
    config = bound.config_spec.default_config()
    config.config.update(
        block_sizes=[1, 256], num_threads=[1, 64], cute_vector_widths=[1, 4]
    )
    body = bound.to_code(config).partition("@cute.kernel")[2]
    assert "arch.load(x.iterator" in body
    assert ").load() if" not in body


@helion.kernel(backend="cute", static_shapes=True)
def _runs_of_columns(x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile([4, 256]):
        keep = tile_x.index // 64 < 2
        out[tile_y, tile_x] = hl.load(x, [tile_y, tile_x], extra_mask=keep)


@pytest.mark.parametrize(
    "kernel, before",
    [(_embedding_columns, False), (_gathered_columns, False), (_runs_of_columns, True)],
)
def test_a_bundle_gets_no_more_packets_of_tiles(kernel: Any, before: bool) -> None:
    # An unversioned AOT bundle launches its code for a tensor at any address, where
    # a packet faults and an element does not.
    x = torch.zeros((4, 256) if before else 1024)
    idx = torch.zeros(4, dtype=torch.int32)
    bound = cpu_bind(kernel, (x, idx, torch.zeros(4, 256)))
    bound.config_spec.unversioned_aot_owner = True
    config = bound.config_spec.default_config()
    config.config.update(
        block_sizes=[1, 256], num_threads=[1, 64], cute_vector_widths=[1, 4]
    )
    assert ("arch.load(x" in bound.to_code(config)) is before


@helion.kernel(backend="cute", static_shapes=True)
def _rows_kept_whole(x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y in hl.tile(4):
        r = hl.arange(out[tile_y, :].size(1))
        keep = idx[tile_y][:, None] > 3
        v = hl.load(x, [2048 * tile_y.index[:, None] + r], extra_mask=keep)
        out[tile_y, :] = v * v.sum(-1)[:, None]


@pytest.mark.parametrize("reloads", _RELOADS)
def test_a_bundle_keeps_the_packets_of_a_row(reloads: str) -> None:
    # The mask is one value for the row.  With register reloads its constant stands
    # in front of the only loop that loads, where no packet looked for it.
    x, idx = torch.zeros(1 << 15), torch.zeros(4, dtype=torch.int32)
    bound = cpu_bind(_rows_kept_whole, (x, idx, torch.zeros(4, 1024)))
    bound.config_spec.unversioned_aot_owner = True
    config = _config(bound, "persistent", cute_vector_widths=[4, 1])
    config.config["cute_reduction_reloads"] = [reloads]
    assert ("masked_packet_load" in bound.to_code(config)) is (reloads == "auto")


@helion.kernel(backend="cute", static_shapes=True)
def _normed_at_a_loaded_base(
    x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> None:
    for _tile in hl.tile(1):
        scale = w[:].to(torch.float32)
        v = x[384 * idx[0] + hl.arange(scale.size(0))].to(torch.float32) * scale
        d = v - torch.sum(v, 0) / 384
        out[:] = (d * torch.rsqrt(torch.sum(d * d, 0))).to(out.dtype)


@pytest.mark.parametrize("option", [None, False])
def test_a_base_in_registers_keeps_the_packets_that_read_it(
    option: bool | None,
) -> None:
    # The sums keep ``idx[0]`` in a register array for each other, and the last sweep
    # loads its packets at that base, without the option too.
    x, w = (torch.zeros(n, dtype=torch.bfloat16) for n in (384 * 64, 384))
    args = (x, torch.zeros(1, dtype=torch.int64), w, torch.zeros_like(w))
    bound = cpu_bind(_normed_at_a_loaded_base, args)
    config = bound.config_spec.default_config()
    slots = len(bound.config_spec.cute_vector_widths)
    config.config.update(
        block_sizes=[1],
        num_threads=[0, 32],
        reduction_loops=[None],
        cute_vector_widths=[8] + [1] * (slots - 1),
        cute_reduction_reloads=["register"],
    )
    if option is not None:
        config.config["cute_indexed_packets"] = option
    code = bound.to_code(config)
    assert re.search(
        r"_fuse_cache_\d+ = cute\.make_rmem_tensor\(1, cutlass\.Int64", code
    )
    assert _loads(code)[0] == 2


@pytest.mark.parametrize(
    ("form", "layout"),
    [
        *product(["transposed", "gathered", "cat"], _LAYOUTS),
        # (A persistent row loads no narrower packets.)
        ("runs-of-12", "rolled"),
    ],
)
def test_a_bundle_gets_no_more_packets_of_rows(form: str, layout: str) -> None:
    # Nor does a config that asks for them.
    bound = cpu_bind(_row, (*_args(torch.bfloat16), _FORMS.index(form)))
    config = _config(bound, layout, cute_guarded_lanes=True)
    assert _loads(bound.to_code(config))[0]
    bound.config_spec.unversioned_aot_owner = True
    code = bound.to_code(config)
    assert _loads(code)[0] == 0
    assert "masked_packet_load" not in code
    # Nor does a stage of such a kernel, a binding of its own that is rendered while
    # the kernel's environment waits: its config spec does not carry the flag.
    stage = cpu_bind(_row, (*_args(torch.bfloat16), _FORMS.index(form)))
    assert not stage.config_spec.unversioned_aot_code
    with bound.env, bound.env.suspend():
        assert stage.to_code(config) == code
    assert _loads(stage.to_code(config))[0]


@helion.kernel(
    backend="cute",
    static_shapes=True,
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _part_of_a_placed_row(x: torch.Tensor, out: torch.Tensor) -> None:
    rows = x.as_strided((4, 1024), (1024, 1), 8)
    for tile_y in hl.tile(4):
        r = hl.arange(out[tile_y, :].size(1))
        v = hl.load(rows, [tile_y, slice(None)], extra_mask=(r < 512)[None, :])
        out[tile_y, :] = v * v.sum(-1)[:, None]


def test_a_row_that_the_wrapper_places_gets_no_more_packets() -> None:
    # The trace has ``x`` at the start of its storage, and a call may not.
    bound = cpu_bind(
        _part_of_a_placed_row, (torch.zeros(1 << 13), torch.zeros(4, 1024))
    )
    config = _config(bound, "persistent", cute_vector_widths=[4, 1])
    config.config["cute_indexed_packets"] = False
    assert "_persistent_branch_vec_" not in bound.to_code(config)


@helion.kernel(backend="cute", static_shapes=True)
def _two_grids_of_tiles(
    x: torch.Tensor, y: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor
) -> None:
    for tile_y, tile_x in hl.tile([64, 64]):
        out0[tile_y, tile_x] = x[tile_y, tile_x] + 1.0
    for tile_y, tile_x in hl.tile([64, 64]):
        out1[tile_y, tile_x] = y[64 * tile_y.index[:, None] + tile_x.index] + 1.0


def test_every_grid_of_tiles_loads_packets() -> None:
    # The second one begins with ``pid_shared = pid_shared - 4``, as below.
    out = [torch.zeros(64, 64) for _ in range(3)]
    bound = cpu_bind(_two_grids_of_tiles, (out[0], torch.zeros(64 * 64), *out[1:]))
    config = bound.config_spec.default_config()
    config.config.update(
        block_sizes=[16, 64] * 2,
        num_threads=[1, 16] * 2,
        cute_vector_widths=[1, 4] * 2,
        flatten_loops=[False],
    )
    code = bound.to_code(config)
    assert "arch.load(x.iterator" in code and "arch.load(y.iterator" in code


def _rolled_lanes(spec: Any, seed: helion.Config) -> int:
    """The vector lanes in which ``seed`` rolls the row of ``_row``: 1 where it holds the
    row in registers or has a thread for each element of the chunk."""
    (plan,) = _cute_reduction_plans(spec, spec.normalized_config(seed).config)
    return plan.rolled_width


@pytest.mark.parametrize("form", ["transposed", "cat"])
def test_a_rolled_seed_is_seeded_again_with_predicated_packets(form: str) -> None:
    # With one of the two options a cat keeps a load or a select per lane.  (The
    # transposed row has its packets from ``cute_indexed_packets`` alone.)  No other
    # family sets both.
    bound = cpu_bind(_row, (*_args(torch.bfloat16), _FORMS.index(form)))
    spec = bound.config_spec
    options = {"cute_indexed_packets": True, "cute_guarded_lanes": True}
    twins = [
        seed.config
        for seed in spec.compiler_seed_configs
        if options.items() <= seed.config.items()
    ]
    older = spec.compiler_seed_configs[: -len(twins)]
    assert not any(seed.config.get(key) for seed in older for key in options)
    # One for each older seed that rolls the row in more than two lanes, behind all of
    # them.  (With two lanes the options gained nothing: ``cute_indexed_row_packets``.)
    rolled = [seed.config for seed in older if _rolled_lanes(spec, seed) > 2]
    assert rolled and twins == [seed | options for seed in rolled]
    assert "cute_indexed_row_packets" in spec.autotuner_heuristics
    code = bound.to_code(spec.normalized_config(helion.Config.from_dict(twins[0])))
    packets, elements = _loads(code)
    assert packets and not elements
    # The mask of a cat is its packet's predicate.  The transposed row needs none.
    predicated = len(re.findall(r"_cute_load_v\d+b_if\(x\.iterator", code))
    assert predicated == (packets if form == "cat" else 0)


def test_a_row_that_no_packet_can_read_is_not_seeded_again() -> None:
    # ``x[4096 * y + gather[r]]``: the loaded index takes any value from one column to
    # the next, so both options would leave the code as it is.
    bound = cpu_bind(_row, (*_args(torch.bfloat16), _FORMS.index("gathered-row")))
    spec = bound.config_spec
    assert {"cute_indexed_packets", "cute_guarded_lanes"} <= spec._flat_fields().keys()
    assert any(_rolled_lanes(spec, seed) > 2 for seed in spec.compiler_seed_configs)
    assert "cute_indexed_row_packets" not in spec.autotuner_heuristics
    assert not any(
        seed.config.get("cute_indexed_packets") for seed in spec.compiler_seed_configs
    )


@helion.kernel(backend="cute", static_shapes=True)
def _wide_row(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y in hl.tile(4):
        row = 8192 * tile_y.index[:, None] + hl.arange(w[:].size(0))[None, :]
        out[tile_y] = (x[row] * w[None, :]).sum(-1)


@pytest.mark.parametrize(
    ("x_type", "w_type", "seeded"),
    [
        (torch.bfloat16, torch.float32, True),
        (torch.int8, torch.float32, False),
        (torch.float32, torch.int8, False),
        (torch.float32, torch.float64, False),
    ],
)
def test_a_row_with_a_load_of_no_packets_is_not_seeded_again(
    x_type: torch.dtype, w_type: torch.dtype, seeded: bool
) -> None:
    # Whichever of its two tensors it is.
    args = (torch.zeros(4 * 8192, dtype=x_type), torch.zeros(4096, dtype=w_type))
    spec = cpu_bind(_wide_row, (*args, torch.zeros(4))).config_spec
    options = {"cute_indexed_packets", "cute_guarded_lanes"}
    assert options <= spec._flat_fields().keys()
    assert any(_rolled_lanes(spec, seed) > 2 for seed in spec.compiler_seed_configs)
    assert ("cute_indexed_row_packets" in spec.autotuner_heuristics) is seeded


def test_a_seed_without_lanes_is_not_seeded_again() -> None:
    # 1024 threads take a chunk of 1024 an element each, whatever width the seed names.
    args = (torch.zeros(4 * 8192), torch.zeros(4096), torch.zeros(4))
    spec = cpu_bind(_wide_row, args).config_spec
    twins = [
        seed
        for seed in spec.compiler_seed_configs
        if seed.config.get("cute_indexed_packets")
    ]
    without = []
    for seed in spec.compiler_seed_configs[: -len(twins)]:
        config = spec.normalized_config(seed).config
        named = config["reduction_loops"], config["cute_vector_widths"][0]
        if named == ([1024], 4) and _rolled_lanes(spec, seed) == 1:
            without.append(seed.config)
    assert without
    options = {"cute_indexed_packets": True, "cute_guarded_lanes": True}
    assert not any(seed | options == twin.config for seed in without for twin in twins)


@helion.kernel(backend="cute", static_shapes=True)
def _sums_of_two_rows(
    x: torch.Tensor, w: torch.Tensor, y: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> None:
    for tile_y in hl.tile(4):
        row = 8192 * tile_y.index[:, None] + hl.arange(w[:].size(0))[None, :]
        a[tile_y] = (x[row] * w[None, :]).sum(-1)
    for tile_z in hl.tile(4):
        b[tile_z] = y[tile_z, :].sum(-1)


def test_a_seed_that_rolls_only_a_plain_row_is_not_seeded_again() -> None:
    # The row of ``x`` can load in packets through its index.  The row of ``y`` is
    # read as it is, so both options change nothing in a seed that rolls that one.
    out = torch.zeros(4)
    x, w, y = torch.zeros(4 * 8192), torch.zeros(4096), torch.zeros(4, 2048)
    bound = cpu_bind(_sums_of_two_rows, (x, w, y, out, out.clone()))
    spec = bound.config_spec
    seeds = []
    for rolled in (4096, 2048):
        (row,) = (b.block_id for b in bound.env.block_sizes if b.size == rolled)
        config = spec.default_config()
        for name, unset, value in (
            ("reduction_loops", None, 512),
            ("num_threads", 0, 64),
            ("cute_vector_widths", 1, 4),
        ):
            slots = getattr(spec, name)
            config.config[name] = [unset] * len(slots)
            config.config[name][slots.block_id_to_index(row)] = value
        seeds.append(config)
    with bound.env:
        twins = indexed_row_packet_seed_configs(
            bound.env, bound.host_function.device_ir, seeds
        )
    options = {"cute_indexed_packets": True, "cute_guarded_lanes": True}
    assert [twin.config for twin in twins] == [seeds[0].config | options]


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


@helion.kernel(backend="cute", static_shapes=True)
def _stored_at_a_loaded_row(
    x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor, total: torch.Tensor
) -> None:
    # Half of each row is loaded.
    for tile_y in hl.tile(4):
        r = hl.arange(x[tile_y, :].size(1))
        half = hl.load(x, [tile_y, slice(None)], extra_mask=(r < 512)[None, :])
        v = half.to(torch.float32)
        out[1024 * idx[tile_y][:, None] + r] = v.to(out.dtype)
        total[tile_y] = v.sum(-1)


@pytest.mark.parametrize("policy", ["", "streaming"])
def test_a_row_number_loaded_with_a_cache_policy_keeps_the_packets(policy: str) -> None:
    x = torch.zeros(4, 1024, dtype=torch.bfloat16)
    idx, out = torch.zeros(4, dtype=torch.int32), torch.zeros(1 << 15, dtype=x.dtype)
    bound = cpu_bind(_stored_at_a_loaded_row, (x, idx, out, torch.zeros(4)))
    config = _config(bound, "persistent")
    slots = len(config.config["load_eviction_policies"])
    config.config["load_eviction_policies"] = [policy] * slots
    code = bound.to_code(config)
    assert ("_cute_scalar_policy_load(idx.iterator" in code) is bool(policy)
    assert "_cute_store_u16_vec(out.iterator" in code
    assert "(out.iterator" not in code.replace("_cute_store_u16_vec(out.iterator", "")


@pytest.mark.parametrize(
    ("layout", "dtype"), [("persistent", torch.bool), ("rolled", torch.bfloat16)]
)
@pytest.mark.parametrize("varies", [False, True])
def test_a_masked_store_beside_the_packets_stays_per_element(
    layout: str, dtype: torch.dtype, varies: bool
) -> None:
    # The option is for loads.  (Of the masked stores in a persistent row only those
    # of a byte could be packets.)
    x = torch.zeros(1 << 15, dtype=torch.bfloat16)
    w = torch.zeros(_Y, 1024, dtype=torch.bfloat16)
    out = torch.zeros(_Y, 1024, dtype=dtype)
    bound = cpu_bind(_masked_store_beside, (x, w, out, varies))
    code = bound.to_code(_config(bound, layout))
    assert _loads(code)[0]
    assert "_cute_store_" not in code


@helion.kernel(backend="cute", static_shapes=True)
def _sum_beside_a_write(
    x: torch.Tensor, out: torch.Tensor, write: hl.constexpr
) -> None:
    # Half of a transposed row, and a store that may reach the elements of ``x``.
    rows = x.view(32, 1024)
    for tile_y in hl.tile(4):
        r = hl.arange(out[tile_y, :].size(1))
        index = 4096 * tile_y.index[:, None] + 64 * (r // 32) + r % 32
        total = hl.load(x, [index], extra_mask=(r < 512)[None, :]).sum(-1)
        if write == "itself":
            x[tile_y.index + 8] = total
        elif write == "a view":
            rows[tile_y, 8] = total
        elif write == "an atomic":
            hl.atomic_add(rows, [tile_y, 8], total)
        else:
            out[tile_y, 8] = total


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize(
    "write", ["another tensor", "another argument", "itself", "a view", "an atomic"]
)
def test_a_tensor_that_the_kernel_writes_keeps_its_loads(
    write: str, guarded: bool
) -> None:
    # A packet reads its elements at once and maybe a trip ahead, where a store may
    # come first.  (A persistent row with such a store is refused.)  ``write`` is each
    # way to the tensor, told apart by its storage; ``guarded`` admits the packets with
    # a predicate, by a test of their own that has to know every one of these ways.
    x = torch.zeros(1 << 15)
    out = x.view(32, 1024)[4:8] if write == "another argument" else torch.zeros(4, 1024)
    bound = cpu_bind(_sum_beside_a_write, (x, out, write))
    config = _config(
        bound, "rolled", cute_vector_widths=[4, 1], cute_guarded_lanes=guarded
    )
    code = bound.to_code(config)
    if write == "another tensor":
        assert _loads(code) == (1, 0)
    else:
        config.config["cute_indexed_packets"] = False
        assert _loads(code) == (0, 1) and code == bound.to_code(config)


@helion.kernel(backend="cute", static_shapes=True)
def _runs_plus_one(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile([4, 256]):
        keep = tile_x.index >> 6 < 2
        out[tile_y, tile_x] = hl.load(x, [tile_y, tile_x], extra_mask=keep) + 1


@pytest.mark.parametrize("in_place", [False, True])
def test_a_tile_that_updates_in_place_keeps_its_loads(in_place: bool) -> None:
    # ``>>`` in the mask is no plain arithmetic.
    x = torch.zeros(4, 256)
    bound = cpu_bind(_runs_plus_one, (x, x if in_place else torch.zeros(4, 256)))
    config = bound.config_spec.default_config()
    config.config.update(
        block_sizes=[1, 256], num_threads=[1, 64], cute_vector_widths=[1, 4]
    )
    assert ("arch.load(x" in bound.to_code(config)) is not in_place


def test_a_peer_may_write_every_tensor() -> None:
    x = torch.zeros(1 << 15)
    bound = cpu_bind(_sum_beside_a_write, (x, torch.zeros(4, 1024), "another tensor"))
    env, host_function = bound.env, bound.host_function
    with env, host_function:
        graphs = host_function.device_ir.graphs
        assert len(storages_never_written(env, graphs)) == 1
        with patch.object(env, "process_group_name", "ranks"):
            assert not storages_never_written(env, graphs)


def test_the_sweeps_of_a_gathered_row_share_its_packets() -> None:
    # The base loads once, above the lanes, and one packet of the row serves
    # the sum and the store.
    bound = cpu_bind(_row, (*_args(torch.bfloat16), _FORMS.index("wrapped")))
    code = bound.to_code(_config(bound, "persistent"))
    assert _loads(code) == (1, 0)
    assert len(re.findall(r"\(idx\.iterator[^\n]*\)\.load\(\)", code)) <= 2


@pytest.mark.parametrize(
    ("width", "guarded", "predicated"),
    [(8, False, False), (8, True, True), (4, True, True), (2, True, False)],
)
def test_a_rolled_part_of_a_cat_can_load_predicated(
    width: int, guarded: bool, predicated: bool
) -> None:
    # A predicated packet leaves zeros outside its part: no lane selects.  One of 4
    # bytes keeps the anchor and its two selects.
    bound = cpu_bind(_row, (*_args(torch.bfloat16), _FORMS.index("cat")))
    config = _config(
        bound, "rolled", cute_vector_widths=[width, 1], cute_guarded_lanes=guarded
    )
    code = bound.to_code(config)
    assert bool(re.search(r"_cute_load_v\d+b_if\(x\.iterator", code)) is predicated
    selected = re.findall(r"_unroll_vec_\d+\[[^\n]* else cutlass\.BFloat16\(0\)", code)
    assert bool(selected) is not predicated


@pytest.mark.parametrize("guarded", [False, True])
def test_register_reloads_keep_the_packets_of_a_rolled_cat(guarded: bool) -> None:
    # The first sweep's packets fill a register cache that the second one reads,
    # with the zeros of a predicated one.
    bound = cpu_bind(_row, (*_args(torch.bfloat16), _FORMS.index("cat")))
    config = _config(bound, "rolled", cute_guarded_lanes=guarded)
    config.config["cute_reduction_reloads"] = ["register"]
    code = bound.to_code(config)
    assert ("_cute_load_v16b_if(x.iterator" in code) is guarded
    second = code[code.rindex("for roffset_") :]
    assert "x.iterator" not in second
    assert "_fuse_cache_0[" in second and "_fuse_cache_1[" in second


@helion.kernel(backend="cute", static_shapes=True)
def _last_columns(x: torch.Tensor, out: torch.Tensor, first: hl.constexpr) -> None:
    for tile_y in hl.tile(4):
        r = hl.arange(hl.zeros([tile_y, x.size(1)]).size(1))
        keep = (r >= first)[None, :]
        v = hl.load(x, [tile_y, slice(None)], extra_mask=keep).to(torch.float32)
        d = v - v.sum(-1)[:, None]
        out[tile_y] = (d * d).sum(-1)


@pytest.mark.parametrize("guarded", [False, True])
def test_a_packet_loaded_a_trip_ahead_stays_in_its_row(guarded: bool) -> None:
    # ``r >= 4096`` holds past the row's end as well.  So the last trip, which
    # loads for none after it, loads its own columns again.
    x = torch.zeros(_Y, 5632, dtype=torch.bfloat16)
    bound = cpu_bind(_last_columns, (x, torch.zeros(_Y), 4096))
    code = bound.to_code(_config(bound, "rolled", cute_guarded_lanes=guarded))
    ahead = re.findall(r"_pipe_lane_base_\d+ = (roffset_[^\n]*)", code)
    assert ahead
    for base in ahead:
        assert "< cutlass.Int32(5632) else reduction_lane_base_" in base


@helion.kernel(backend="cute", static_shapes=True)
def _kept_rows(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y in hl.tile(4):
        keep = tile_y.index[:, None] < 3
        v = hl.load(x, [tile_y, slice(None)], extra_mask=keep).to(torch.float32)
        d = v - v.sum(-1)[:, None]
        out[tile_y] = (d * d).sum(-1)


@pytest.mark.parametrize("kernel", ["_last_columns", "_kept_rows"])
def test_a_stage_of_a_bundle_loads_a_masked_rolled_row_as_the_bundle_does(
    kernel: str,
) -> None:
    # The row's packets load with a predicate under ``cute_guarded_lanes``, by a
    # helper that the export of an unversioned AOT bundle does not take.  A binding
    # that such a bundle may hold loads without it, and so does a stage of it.  A
    # mask over the columns takes its packets by the proof of the indices; one that
    # is the same along the row takes them without ``cute_indexed_packets``.
    if kernel == "_last_columns":
        args = (torch.zeros(_Y, 5632, dtype=torch.bfloat16), torch.zeros(_Y), 4096)
        bound, held = (cpu_bind(_last_columns, args) for _ in range(2))
        config = _config(bound, "rolled", cute_guarded_lanes=True)
    else:
        args = (torch.zeros(4, 1024, dtype=torch.bfloat16), torch.zeros(4))
        bound, held = (cpu_bind(_kept_rows, args) for _ in range(2))
        config = _config(
            bound, "rolled", cute_guarded_lanes=True, cute_indexed_packets=False
        )
    assert "_cute_load_v16b_if(x.iterator" in bound.to_code(config)
    held.config_spec.unversioned_aot_owner = True
    code = held.to_code(config)
    assert "masked_packet_load" not in code
    # The held rows of the first kernel load elements; those of the second, whose
    # mask no column decides, keep plain packets.
    assert (_loads(code)[0] == 0) is (kernel == "_last_columns")
    with held.env, held.env.suspend():
        assert bound.to_code(config) == code


@helion.kernel(backend="cute", static_shapes=True)
def _blocks(
    x: torch.Tensor, out: torch.Tensor, run: hl.constexpr, pitch: hl.constexpr
) -> None:
    # Rows of a flat ``x`` in blocks of ``run`` elements, a ``pitch`` apart, as a slice
    # of its last dim viewed as rows has them.
    for tile_y in hl.tile(4):
        r = hl.arange(out[tile_y, :].size(1))
        index = 2048 * tile_y.index[:, None] + pitch * (r // run) + r % run
        v = x[index].to(torch.float32)
        out[tile_y, :] = v * torch.sum(v * v, -1)[:, None]


# (run, pitch, width): the widest packet that divides both, of 8 lanes.
_BLOCKS = [(30, 32, 2), (100, 104, 4), (12, 20, 4), (96, 128, 8)]


@pytest.mark.parametrize(("run", "pitch", "width"), _BLOCKS)
def test_flags_in_blocks_load_the_widest_packets(
    run: int, pitch: int, width: int
) -> None:
    # A pair of them has two bytes.
    x = torch.zeros(8192, dtype=torch.bool)
    bound = cpu_bind(_blocks, (x, torch.zeros(_Y, 1024), run, pitch))
    code = bound.to_code(_config(bound, "rolled", cute_bool_byte_packets=True))
    assert _loads(code)[1] == 0
    packets = re.findall(r"_unroll_vec_\d+ = cute[^\n]*cutlass\.Uint(\d+)\)", code)
    # Two sweeps of the row.
    assert packets == [str(8 * width)] * (2 * 8 // width)


# Each kind of blocks has a width of its own.  A row of 1000 is masked, one of 1024
# is not, which are two forms of every packet.
@pytest.mark.parametrize("columns", [1000, 1024])
@pytest.mark.parametrize(("run", "pitch", "width"), [*_BLOCKS, (15, 16, 1)])
def test_a_rolled_row_in_blocks_loads_the_widest_packets(
    run: int, pitch: int, width: int, columns: int
) -> None:
    x = torch.zeros(8192, dtype=torch.bfloat16)
    bound = cpu_bind(_blocks, (x, torch.zeros(_Y, columns), run, pitch))

    def packets(**knobs: object) -> int:
        code = bound.to_code(_config(bound, "rolled", **knobs))
        assert bool(_loads(code)[1]) is (width == 1)
        # The row keeps the index inside.
        assert "< 8192" not in code
        # Packets that share a guard compute their indices ahead of it.
        assert ("_packet_index" in code) is (1 < width < 8)
        return len(set(re.findall(r"_unroll_vec_\d+(?= = )", code)))

    count = 0 if width == 1 else 8 // width
    # Two sweeps of the row, or one whose packets stay in registers.
    assert packets() == packets(cute_guarded_lanes=True) == 2 * count
    assert packets(cute_reduction_reloads=["register"]) == count


# (The last element of 1020 ends a block, so that it is the greatest place itself.  The
# one of 1021 begins a block.)
@pytest.mark.parametrize("columns", [1020, 1021, 1024])
def test_an_index_that_may_pass_the_end_keeps_its_bound(columns: int) -> None:
    # The greatest place, if its row, its block and its element are the last ones.
    last = 2048 * 3 + 32 * ((columns - 1) // 30) + 29
    for size, kept in ((last, True), (last + 1, False)):
        x = torch.zeros(size, dtype=torch.bfloat16)
        bound = cpu_bind(_blocks, (x, torch.zeros(_Y, columns), 30, 32))
        assert (f"< {size}" in bound.to_code(_config(bound, "rolled"))) is kept


@helion.kernel(backend="cute", static_shapes=True, index_dtype=torch.uint32)
def _steps(x: torch.Tensor, out: torch.Tensor, step: hl.constexpr) -> None:
    for tile_y in hl.tile(4):
        r = hl.arange(out[tile_y, :].size(1), dtype=torch.int64)
        v = x[tile_y, r * step].to(torch.float32)
        out[tile_y, :] = v * torch.sum(v * v, -1)[:, None]


def _one_to_the_left(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile([4, 1024]):
        at = tile_x.index - 1
        out[tile_y, tile_x] = hl.load(x, [tile_y, at], extra_mask=(at >= 0)[None, :])


@pytest.mark.parametrize("index_dtype", [torch.uint16, torch.int32])
def test_a_narrow_unsigned_index_has_a_signed_bound(index_dtype: torch.dtype) -> None:
    # ``cutlass.Int32(at) < 1024`` masks nothing that is negative, and repeats the mask
    # of the tile, ``indices_1 - tile_offset_1 < 1024``.
    kernel = helion.kernel(
        _one_to_the_left, backend="cute", static_shapes=True, index_dtype=index_dtype
    )
    bound = cpu_bind(kernel, (torch.zeros(_Y, 1024), torch.zeros(_Y, 1024)))
    config = bound.config_spec.default_config().config | {"cute_guarded_lanes": True}
    code = bound.to_code(helion.Config.from_dict(config))
    assert ").load() if " in code
    assert not re.search(r"cutlass\.\w+\(\w+\) < 1024", code)


@pytest.mark.parametrize(("step", "kept"), [(2, False), (-2, True)])
def test_an_unsigned_bound_masks_what_is_negative(step: int, kept: bool) -> None:
    # ``cutlass.Uint32(-2) < 8192`` is false.
    x = torch.zeros(_Y, 8192, dtype=torch.bfloat16)
    bound = cpu_bind(_steps, (x, torch.zeros(_Y, 1024), step))
    assert ("< 8192" in bound.to_code(_config(bound, "rolled"))) is kept


@pytest.mark.parametrize(("columns", "fused"), [(1024, True), (2048, False)])
def test_register_reloads_count_every_packet_of_a_row(
    columns: int, fused: bool
) -> None:
    # Two trips of 8 lanes are 16 elements in registers, in packets of 8 and in
    # pairs, and 128 trips are 1,024 of the 1,024 that a thread may hold.
    x = torch.zeros(1 << 17, dtype=torch.bfloat16)
    for run, pitch in ((32, 64), (30, 32)):
        bound = cpu_bind(_blocks, (x, torch.zeros(_Y, 8 * columns), run, pitch))
        config = _config(bound, "rolled", cute_reduction_reloads=["register"])
        config.config.update(reduction_loops=[64], num_threads=[1, 8])
        assert ("_fuse_cache_" in bound.to_code(config)) is fused, run


@helion.kernel(backend="cute", static_shapes=True)
def _whole_and_in_blocks(
    x: torch.Tensor, z: torch.Tensor, out: torch.Tensor, first: hl.constexpr
) -> None:
    for tile_y in hl.tile(4):
        r = hl.arange(out[tile_y, :].size(1))
        row = 16384 * tile_y.index[:, None]
        if first:
            whole = z[row + r].to(torch.float32)
        blocks = x[row + 32 * (r // 30) + r % 30].to(torch.float32)
        if not first:
            whole = z[row + r].to(torch.float32)
        v = whole * blocks
        out[tile_y, :] = v * torch.sum(v, -1)[:, None]


@pytest.mark.parametrize("first", [False, True])
def test_register_reloads_count_each_tensor_alone(first: bool) -> None:
    # 64 trips of 8 lanes: 512 elements of each tensor, one packet of ``z`` and four of
    # ``x``.  (8 for ``z`` times 4 for ``x`` would be 2,048, past the 1,024.)
    x, z = (torch.zeros(1 << 16, dtype=torch.bfloat16) for _ in range(2))
    bound = cpu_bind(_whole_and_in_blocks, (x, z, torch.zeros(_Y, 8192), first))
    config = _config(bound, "rolled", cute_reduction_reloads=["register"])
    config.config.update(reduction_loops=[128], num_threads=[1, 16])
    code = bound.to_code(config)
    assert "_fuse_cache_" in code
    assert ".iterator" not in code[code.rindex("for roffset_") :].replace("(out.", "")


@helion.kernel(backend="cute", static_shapes=True)
def _two_steps(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y in hl.tile(4):
        r = hl.arange(out[tile_y, :].size(1)) + 2
        row = 2048 * tile_y.index[:, None]
        v = x[row + r].to(torch.float32) + 2 * x[row + (r + 2)].to(torch.float32)
        out[tile_y, :] = v * torch.sum(v, -1)[:, None]


_FLAGS = {"cute_bool_byte_packets": True}


@pytest.mark.parametrize("knobs", [{}, _FLAGS])
def test_two_widths_share_no_packet(knobs: dict[str, object]) -> None:
    # ``r`` begins at 2 and loads in pairs.  The second one is at ``base + 2 + 2``, and
    # there ``r + 2`` has a packet of four, whose last two lanes no pair holds.
    x = torch.zeros(8192, dtype=torch.bool if knobs else torch.bfloat16)
    bound = cpu_bind(_two_steps, (x, torch.zeros(_Y, 1024)))
    code = bound.to_code(_config(bound, "rolled", **knobs))
    packets = dict(
        re.findall(
            r"(_unroll_vec_\d+) = [^\n]*(\[\d\]|Uint16\)$|Uint32\)$)",
            code,
            re.MULTILINE,
        )
    )
    groups = re.findall(r"\((_unroll_vec_\d+(?:, _unroll_vec_\d+)+)\)", code)
    assert groups
    for group in groups:
        assert len({packets[name] for name in group.split(", ")}) == 1


@helion.kernel(backend="cute", static_shapes=True)
def _blocks_of_one_row(x: torch.Tensor, out: torch.Tensor) -> None:
    rows = hl.register_block_size(1, out.size(0))
    for tile_y in hl.tile(out.size(0), block_size=rows):
        r = hl.arange(out[tile_y, :].size(1))
        base = 4096 * tile_y.index.reshape([tile_y, 1])
        v = x[base + 32 * (r // 30) + r % 30].to(torch.float32)
        out[tile_y, :] = v * torch.sum(v * v, -1)[:, None]


@pytest.mark.parametrize("guarded", [False, True])
def test_the_index_of_a_tile_of_one_row_keeps_its_bound(guarded: bool) -> None:
    # Its shape is [1, 1] there, and says nothing of the tile that it ranges over.
    x = torch.zeros(4096, dtype=torch.bfloat16)
    bound = cpu_bind(_blocks_of_one_row, (x, torch.zeros(1, 1024)))
    code = bound.to_code(_config(bound, "rolled", cute_guarded_lanes=guarded))
    assert _loads(code)[1] == 0 and "_packet_index" in code
    assert "< 4096" in code


@helion.kernel(backend="cute", static_shapes=True)
def _columns_of_one_row(x: torch.Tensor, out: torch.Tensor) -> None:
    rows = hl.register_block_size(1, out.size(0))
    for tile_y, tile_x in hl.tile(out.shape, block_size=[rows, None]):
        base = 64 * tile_y.index.reshape([tile_y, 1])
        out[tile_y, tile_x] = x[base + tile_x.index]


def test_the_columns_of_a_tile_of_one_row_keep_their_bound() -> None:
    # The same without a rolled row, where ``cute_guarded_lanes`` asks.
    args = (torch.zeros(64), torch.zeros(1, 64))
    bound = cpu_bind(_columns_of_one_row, args)
    config = bound.config_spec.default_config()
    config.config.update(block_sizes=[1, 4], cute_guarded_lanes=True)
    assert "< 64" in bound.to_code(config)


@helion.kernel(backend="cute", static_shapes=True)
def _steps_back(x: torch.Tensor, out: torch.Tensor, short: hl.constexpr) -> None:
    for tile_y in hl.tile(4):
        if short:
            r = hl.arange(out[tile_y, :].size(1), dtype=torch.int16)
        else:
            r = hl.arange(out[tile_y, :].size(1))
        v = x[tile_y.index[:, None] + r * -40]
        out[tile_y, :] = v * torch.sum(v, -1)[:, None]


@pytest.mark.parametrize("short", [False, True])
def test_an_index_that_wraps_in_16_bits_keeps_its_bound(short: bool) -> None:
    # The last ``r * -40`` is -39960, or 25576 in 16 bits.
    args = (torch.zeros(8192), torch.zeros(_Y, 1000), short)
    bound = cpu_bind(_steps_back, args)
    assert ("< 8192" in bound.to_code(_config(bound, "rolled"))) is short


@pytest.mark.cuda
@pytest.mark.parametrize("knobs", [{}, _FLAGS])
def test_two_widths_match_eager(knobs: dict[str, object]) -> None:
    x = _args(torch.bfloat16, str(DEVICE))[0][:8192]
    x = x > 0 if knobs else x
    y = torch.arange(_Y, device=DEVICE)[:, None]
    r = 2048 * y + torch.arange(1024, device=DEVICE)
    v = x[r + 2].to(torch.float32) + 2 * x[r + 4].to(torch.float32)
    bound = _two_steps.bind((x, out := torch.zeros(_Y, 1024, device=DEVICE)))
    bound.set_config(_config(bound, "rolled", **knobs))
    bound(x, out)
    torch.testing.assert_close(out, v * v.sum(-1, True), rtol=0, atol=0)


# Each kind of blocks has packets of a width of its own.  bf16, fp32 and flags have a
# carrier each, and fp16 never loads predicated.  1000 columns end in a whole chunk, 1021
# inside a pair, and 1024 have no mask.  The packets are loaded for each sweep, with
# predicates, or once into registers.
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("dtype", "blocks", "columns", "knobs"),
    pairwise(
        dtype=[torch.bfloat16, torch.float16, torch.float32, torch.bool],
        blocks=_BLOCKS,
        columns=[1000, 1021, 1024],
        knobs=[
            {},
            {"cute_guarded_lanes": True, "cute_vloop_sink": True},
            {"cute_reduction_reloads": ["register"]},
        ],
    ),
)
def test_rows_in_blocks_match_eager(
    dtype: torch.dtype,
    blocks: tuple[int, int, int],
    columns: int,
    knobs: dict[str, object],
) -> None:
    run, pitch, _width = blocks
    x = _args(dtype, str(DEVICE))[0][:8192]
    y = torch.arange(_Y, device=DEVICE)[:, None]
    r = torch.arange(columns, device=DEVICE)
    v = x[2048 * y + pitch * (r // run) + r % run].to(torch.float32)
    # (No value of the rows is 7: what is not stored shows.)
    out = torch.full((_Y, columns), 7.0, device=DEVICE)
    bound = _blocks.bind((x, out, run, pitch))
    flags = {"cute_bool_byte_packets": True} if dtype is torch.bool else {}
    bound.set_config(_config(bound, "rolled", **flags, **knobs))
    bound(x, out, run, pitch)
    torch.testing.assert_close(out, v * (v * v).sum(-1, True), rtol=0, atol=0)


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
def _copied_in_place(x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    for y in hl.tile(4):
        r = hl.arange(out[y, :].size(1))
        out[y, :] = x[1024 * idx[y][:, None] + 64 * (r // 32) + r % 32]


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_a_row_that_is_only_copied_loads_packets(layout: str) -> None:
    x, idx = torch.zeros(1 << 15), torch.zeros(4, dtype=torch.int32)
    bound = cpu_bind(_copied_in_place, (x, idx, torch.zeros(4, 1024)))
    code = bound.to_code(_config(bound, layout, cute_vector_widths=[4, 1]))
    assert _loads(code)[0] and not _loads(code)[1]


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
    for y in hl.tile(4):
        r = hl.arange(out[y, :].size(1))
        out[idx[y], :] = hl.load(x, [y, r], extra_mask=(r < 512)[None, :])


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
        torch.zeros((32, 1024) if kernel is _copied_rows_of_a_matrix else 1 << 15),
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
        if layout == "persistent" and not unversioned:
            assert "_cute_store_u32" in code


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
    if bound.config_spec.cute_indexed_row_sites:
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


def _branch_config(width: int) -> helion.Config:
    return helion.Config(
        num_threads=[32], reduction_loops=[None], cute_vector_widths=[width, 1]
    )


@pytest.mark.parametrize("width", [4, 8])
def test_a_row_number_that_a_branch_assigns_reads_elements(width: int) -> None:
    # The branch runs in the row's lanes, behind the place of a packet, where
    # ``row`` is still the 0 that the join starts it with.
    args = (
        torch.empty(64, 1024, dtype=torch.bfloat16),
        torch.zeros(64, dtype=torch.int32),
        torch.empty(64),
    )
    code = cpu_bind(_row_of_a_branch, args).to_code(_branch_config(width))
    assert "arch.load(x.iterator" not in code
    assert _loads(code) == (0, 1)


@pytest.mark.cuda
@pytest.mark.parametrize("width", [4, 8])
def test_a_row_number_of_a_branch_matches_eager(width: int) -> None:
    x = _args(torch.bfloat16, str(DEVICE))[0].view(32, 1024)
    ids = torch.arange(64, dtype=torch.int32, device=DEVICE) * 5 % 31
    out = torch.zeros(64, device=DEVICE)
    bound = _row_of_a_branch.bind((x, ids, out))
    bound.set_config(_branch_config(width))
    bound(x, ids, out)
    rows = torch.where(ids > 3, ids - 3, ids + 1).long()
    torch.testing.assert_close(out, x[rows].float().sum(-1), rtol=0, atol=0)


@pytest.mark.parametrize("row", ["(idx.iterator + y).load()", "abs(number)"])
def test_a_loaded_row_number_is_an_integer(row: str) -> None:
    # 1024 times an integer is a multiple of the packet width.  An element of
    # another tensor may be a float, and 0.5 * 1024 + 0.25 is none.
    names = {"row": row, "number": "(idx.iterator + y).load()"}
    definitions = {
        name: ast.parse(text, mode="eval").body for name, text in names.items()
    }
    index = ast.parse("row * 1024 + i", mode="eval").body
    for integer_tensors, proven in ((frozenset({"idx"}), True), (frozenset(), False)):
        chunk = LaneChunk("i", 8, definitions, integer_tensors=integer_tensors)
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


def test_a_chain_of_doublings_is_read_once() -> None:
    # ``a27`` spells ``a0`` 2**27 times.
    chain = {
        f"a{step + 1}": ast.parse(f"a{step} + a{step}", mode="eval").body
        for step in range(27)
    }
    index = ast.parse("i + 8 * a27", mode="eval").body
    mask = ast.parse("a27 < 16 * a27", mode="eval").body
    of_a_row = LaneChunk("i", 8, chain, integers=frozenset({"a0"}))
    assert chunk_lanes.contiguous_lanes(index, of_a_row)
    of_a_lane = LaneChunk("a0", 8, chain, low=0, high=1007)
    assert not one_truth(mask, of_a_lane)


@helion.kernel(backend="cute", static_shapes=True)
def _sums_of_gathered_rows(
    x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor
) -> None:
    columns = hl.register_block_size(32, 32)
    for tile_y in hl.tile(4):
        total = hl.zeros([tile_y], dtype=torch.float32)
        for tile_x in hl.tile(64, block_size=columns):
            row = 64 * idx[tile_y][:, None] + tile_x.index[None, :]
            total = total + x[row].sum(-1)
        out[tile_y] = total


@helion.kernel(backend="cute", static_shapes=True)
def _sums_then_a_copy(
    x: torch.Tensor, idx: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_sums_of_gathered_rows`` as a phase of its own, which a launch apiece runs."""
    out = torch.empty([4], dtype=x.dtype, device=x.device)
    copy = torch.empty_like(y)
    columns = hl.register_block_size(32, 32)
    for tile_y in hl.tile(4):
        total = hl.zeros([tile_y], dtype=torch.float32)
        for tile_x in hl.tile(64, block_size=columns):
            row = 64 * idx[tile_y][:, None] + tile_x.index[None, :]
            total = total + x[row].sum(-1)
        out[tile_y] = total
    hl.barrier()
    for tile in hl.tile(4):
        copy[tile] = y[tile]
    return out, copy


def _sums_code(bound: Any, threads: int) -> str:
    """The code with a tile of 32 columns on ``threads`` threads, in lanes of 4."""
    spec = bound.config_spec
    columns = [block.min_size == 32 for block in spec.block_sizes]
    config = spec.default_config()
    config.config |= {
        "block_sizes": [32 if wide else 1 for wide in columns],
        "num_threads": [threads if wide else 1 for wide in columns],
        "cute_vector_widths": [4 if wide else 1 for wide in columns],
        "pid_type": "flat",
    }
    return bound.to_code(spec.normalized_config(config))


@pytest.mark.parametrize("kernel", [_sums_of_gathered_rows, _sums_then_a_copy])
def test_a_kernel_refused_with_new_packets_loads_elements(kernel: Any) -> None:
    args = (torch.zeros(16 * 64), torch.zeros(4, dtype=torch.int32), torch.zeros(4))
    bound = cpu_bind(kernel, args)
    # One thread that sums the tile: the packet's address needs the loaded row ahead
    # of the lanes, where the pass that makes one loop of them takes no load.
    with (
        patch.object(CuteRegeneration, "run", lambda self, generate, _: generate()),
        pytest.raises(helion.exc.BackendUnsupported, match="scalar ownership proof"),
    ):
        _sums_code(bound, 1)
    packet = "cute.arch.load(x.iterator"
    code = _sums_code(bound, 1)
    assert packet not in code
    assert _loads(code)[1] == 1
    # The next config has its packet, as in a binding that rendered none before.
    code = _sums_code(bound, 4)
    assert code.count(packet) == 1
    assert code == _sums_code(cpu_bind(kernel, args), 4)


def test_a_refusal_behind_several_packets_loads_elements() -> None:
    fuse = fuse_two_pass_loads.fuse_two_pass_loads

    def refuses_packets(body: list[ast.stmt], *args: Any, **knobs: Any) -> Any:
        if "_unroll_vec_" in ast.unparse(ast.Module(body=body, type_ignores=[])):
            raise helion.exc.BackendUnsupported("cute", "a packet")
        return fuse(body, *args, **knobs)

    x = torch.zeros(8192, dtype=torch.bfloat16)
    bound = cpu_bind(_blocks, (x, torch.zeros(_Y, 1024), 30, 32))
    config = _config(bound, "rolled")
    assert "_packet_index" in bound.to_code(config)
    with patch.object(fuse_two_pass_loads, "fuse_two_pass_loads", refuses_packets):
        code = bound.to_code(config)
    # As with the option off, the bound of the index included.
    assert "_packet_index" not in code
    assert code.count(").load() if ") == 2
    assert "< 8192" in code


@pytest.mark.parametrize(
    ("noted", "refusal", "cause", "generations"),
    [
        (True, "unsupported", None, 2),
        (True, "config", "unsupported", 2),
        (True, "config", None, 1),
        (False, "unsupported", None, 1),
    ],
    ids=["refused", "explained", "bad-config", "no-new-packet"],
)
def test_only_a_refusal_after_a_new_packet_generates_again(
    noted: bool, refusal: str, cause: str | None, generations: int
) -> None:
    errors: dict[str, Callable[[int], Exception]] = {
        "unsupported": lambda i: helion.exc.BackendUnsupported("cute", f"pass {i}"),
        "config": lambda i: helion.exc.InvalidConfig(f"pass {i}"),
    }
    args = (torch.zeros(16 * 64), torch.zeros(4, dtype=torch.int32), torch.zeros(4))
    bound = cpu_bind(_sums_of_gathered_rows, args)
    disabled: list[bool] = []

    def generate() -> ast.Module:
        disabled.append(state.proven_packets_disabled)
        if noted and not disabled[-1]:
            memory_ops.note_proven_packet()
        try:
            if cause is not None:
                raise errors[cause](len(disabled))
        except helion.exc.BackendUnsupported as error:
            raise errors[refusal](len(disabled)) from error
        raise errors[refusal](len(disabled))

    with bound.env:
        state = cute_env_state(bound.env)
        with pytest.raises(
            (helion.exc.BackendUnsupported, helion.exc.InvalidConfig)
        ) as raised:
            CuteRegeneration()._run_without_refused_packets(generate)
    assert disabled == [False, True][:generations]
    assert not state.proven_packets_disabled
    assert f"pass {generations}" in str(raised.value)
    # A traceback shows the first refusal too.
    assert "pass 1" in "".join(traceback.format_exception(raised.value))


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


# One case per form, as above: a wrong packet reads other elements.  The forms with
# packets in either layout run in both, the element loads of the others in one.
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
    layouts = _LAYOUTS[_FORMS.index(form) % 2 :][:1]
    if form in (*_PACKETS, *_HALVES):
        layouts = _LAYOUTS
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
