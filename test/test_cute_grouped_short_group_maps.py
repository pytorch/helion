"""A grouped kernel's rewritten TensorMaps hold the fetch window or give it up.

The rows of a group are read through a TensorMap that is rewritten for the group.
The device does not simply clip a box that sticks out of a rewritten map: for the
box rows outside a large-class map it fetches memory inside the first 2**17 bytes
behind the map's base (GB300, two-byte elements), whether or not the map reaches
that far. Behind a short group at the operand's end that is memory the caller
does not own. A template gives the window up by taking the small allocation
class (``tensormap_alloc_class``), which asks for no memory behind a map.

The rows of a worklist under a rank-2 map hold the window and keep the large
class: the map of a group shorter than the window starts ``row_shift`` rows in
front of the group, far enough to hold the window but never in front of the
operand, and the tile's coordinate starts at ``row_shift``; the map still ends
at the group's last row. Every other rewritten template gives the window up:
the weights' template, for whose maps no shift is rendered; the rows of an
operand smaller than the window, which keep the map of each group's own rows;
both templates under a rank-3 map
(mode ``direct``, whoever builds its pointer tables, and rows or weights that
are not contiguous under ``dynamic``); and the rows of a kernel without a
worklist proof, whose groups are slots of whole tiles. The flat grouped
template (``jagged_dense_bmm`` over FP32) rewrites its row map for every group
too: it takes the same shift, and gives the window up where the shifted map
cannot hold it (``test_cute_flat_grouped_codegen.py``).
"""

from __future__ import annotations

import ast
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.mma_support import get_cute_mma_support
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import tcgen05_target
import helion.language as hl
from helion.runtime.cute.launcher import _validate_compiled_dtypes
from helion.runtime.cute.launcher import _validate_tcgen05_grouped_dynamic_ab_tensormaps

pytestmark = pytest.mark.cpu_only

_ROWS, _GROUPS, _COLUMNS, _REDUCTION = 32768, 4, 512, 256
_NM = {
    "block_sizes": [256, 128, 64],
    "pid_type": "persistent_interleaved",
    "tcgen05_cluster_m": 2,
    "tcgen05_cluster_n": 1,
    "tcgen05_ab_stages": 2,
    "tcgen05_acc_stages": 2,
    "tcgen05_c_stages": 2,
    "tcgen05_num_epi_warps": 4,
    "tcgen05_grouped_mode": "worklist_nm",
}
_MN = _NM | {
    "tcgen05_grouped_worklist_orientation": "mn",
    "tcgen05_grouped_worklist_mma_n": 224,
    "tcgen05_grouped_worklist_source_m_tile": 256,
    "tcgen05_grouped_full_allocation_a": False,
    "tcgen05_grouped_d_shift": False,
}
_MN_IMMUTABLE = _MN | {
    "tcgen05_grouped_worklist_mma_n": 256,
    "tcgen05_grouped_worklist_source_m_tile": 128,
    "tcgen05_grouped_full_allocation_a": True,
    "tcgen05_grouped_d_shift": True,
}


# The tests of this module read plans and code as the default 32-bit index type
# spells them: every kernel here names that type, whatever HELION_INDEX_DTYPE
# says.
@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    index_dtype=torch.int32,
)
def _grouped_rows(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    out = torch.empty((rows, columns), device=a.device, dtype=a.dtype)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(out, [row_indices, column_tile], acc, extra_mask=valid[:, None])
    return out


def _code(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...], config: dict[str, object]
) -> str:
    with forbid_cuda_work(), tcgen05_target(), mock_cuda_unavailable():
        return cpu_bind(kernel, args).to_code(helion.Config(**config))


def _assignments_of(code: str) -> dict[str, list[str]]:
    """The assignments of a generated kernel, by target name."""
    found: dict[str, list[str]] = {}
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            found.setdefault(node.targets[0].id, []).append(ast.unparse(node.value))
    return found


def _map_rank(code: str) -> int:
    """The rank of the maps a generated kernel rewrites: its launch plan
    names rank 2, and one without the key is rank 3
    (``plan_facts.tcgen05_grouped_dynamic_ab_tensormap_rank``)."""
    assert "'dynamic_ab_tensormaps': True" in code
    return 2 if "'dynamic_ab_tensormap_rank': 2" in code else 3


def _windowless_templates(code: str) -> set[str]:
    """The operand templates of a generated kernel ("a", "b") that take the
    small allocation class and so give the fetch window up: the clear
    (``tensormap_alloc_class.select_small_alloc_class``) follows their
    initialization, ahead of the first group's rewrite."""
    statements = [line.strip() for line in code.splitlines()]
    windowless = set()
    for operand in ("a", "b"):
        template = f"tcgen05_grouped_tensormap_{operand}_smem_ptr"
        starts = [
            index
            for index, statement in enumerate(statements)
            if f"init_tensormap_from_atom(tma_atom_{operand}, {template}, " in statement
        ]
        if not starts:
            continue
        (index,) = starts
        warp = int(statements[index].rsplit(", ", 1)[1].rstrip(")"))
        if (
            statements[index + 1]
            == f"_cute_select_small_alloc_class({template}, {warp})"
        ):
            windowless.add(operand)
    # No other statement of the kernel clears an operand template's class
    # (the output's template has a clear of its own).
    assert code.count(
        "_cute_select_small_alloc_class(tcgen05_grouped_tensormap_"
    ) == len(windowless)
    return windowless


_WORKLIST_CODE: dict[tuple[str, int, int], str] = {}


def _worklist_code(
    config: dict[str, object], rows: int = _ROWS, reduction: int = _REDUCTION
) -> str:
    """The worklist over ``rows`` rows in four groups, generated for ``config``.
    The tests that read the same worklist share one render."""
    key = (repr(sorted(config.items())), rows, reduction)
    if key not in _WORKLIST_CODE:
        args = (
            torch.empty((rows, reduction), dtype=torch.bfloat16),
            torch.empty((_GROUPS, _COLUMNS, reduction), dtype=torch.bfloat16),
            torch.arange(_GROUPS + 1, dtype=torch.int32) * (rows // _GROUPS),
        )
        kernel = helion.kernel(
            _grouped_rows.fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
            index_dtype=torch.int32,
        )
        _WORKLIST_CODE[key] = _code(kernel, args, config)
    return _WORKLIST_CODE[key]


def _statements(
    config: dict[str, object], rows: int = _ROWS, reduction: int = _REDUCTION
) -> dict[str, list[str]]:
    """The assignments of that worklist, by target name."""
    return _assignments_of(_worklist_code(config, rows, reduction))


def _index_type(
    config: dict[str, object], rows: int = _ROWS, reduction: int = _REDUCTION
) -> str:
    """The type in which that worklist counts the rows from an operand's
    address to a map's base: the kernel's row indices', ``cutlass.Int64``
    where the kernel has 64-bit ones. The type is read from the generated
    text, whatever index type a test's bind names."""
    wide = "._helion_cute_index_bits = 64" in _worklist_code(config, rows, reduction)
    return "cutlass.Int64" if wide else "cutlass.Int32"


_SHIFT = "tcgen05_grouped_tensormap_row_shift"
_GROUP_START = "tcgen05_grouped_global_m_start"
_GROUP_ROWS = "tcgen05_grouped_problem_m"


def _shift(statement: str, start: int, rows: int) -> int:
    """The generated shift statement, evaluated on the host."""
    scope = {
        "cutlass": SimpleNamespace(Int32=int),
        _GROUP_START: start,
        _GROUP_ROWS: rows,
    }
    return eval(statement, scope)


# One case per orientation: the rows are physical B under N,M and physical A
# under M,N. The weights keep the map of the group's matrix in both.
@pytest.mark.parametrize(
    "config,rows,weights",
    [(_NM, ("b", 224), "a"), (_MN, ("a", 256), "b")],
    ids=["nm", "mn"],
)
def test_a_short_group_map_holds_the_fetch_window(
    config: dict[str, object], rows: tuple[str, int], weights: str
) -> None:
    found = _statements(config)
    operand, tile = rows
    (shift,) = found[_SHIFT]
    # 2**16 two-byte elements are 256 rows of the operand; the shift is those
    # rows less the group's own, but at most the rows in front of the group.
    window = 65536 // _REDUCTION
    assert shift == (
        f"min(max(cutlass.Int32({window}) - {_GROUP_ROWS}, cutlass.Int32(0)), "
        f"cutlass.Int32({_GROUP_START}))"
    )
    for start, group_rows in [
        (0, 68),  # the first group: the map starts at the operand
        (100, 68),  # fewer rows in front of the group than the window lacks
        (window - 68, 68),  # the window ends at the group's last row
        (_ROWS - 68, 68),  # the last group
        (_ROWS - 1, 1),
        (4096, window - 1),
        (4096, window),  # a group of the window's rows keeps its own map
        (4096, 8192),
    ]:
        moved = _shift(shift, start, group_rows)
        assert 0 <= moved <= start
        assert moved == start or group_rows + moved >= window
        assert moved == 0 or group_rows + moved == window or moved == start
    # The base moves back by the shift, in rows of the operand.
    index = _index_type(config)
    (base,) = found[f"tcgen05_grouped_tensormap_{operand}_base"]
    assert base == (
        f"a.iterator + {index}({_GROUP_START} - {_SHIFT}) * {index}(a.layout.stride[0])"
    )
    # The map ends at the group's last row.
    (view,) = found[f"tcgen05_grouped_tensormap_real_{operand}"]
    assert (
        f"cute.make_layout(({_GROUP_ROWS} + {_SHIFT}, tcgen05_grouped_problem_k), "
        in view
    )
    # The tile's coordinate starts at the shift.
    (tile_view,) = found[f"g{operand.upper()}_tma"]
    assert tile_view == (
        f"cute.local_tile(cute.domain_offset(({_SHIFT}, 0), tma_tensor_{operand}), "
        f"({tile}, 64), (tcgen05_grouped_cta_tile_idx_m, None))"
    )
    # The weights' map is the group's matrix, as before.
    (weight_base,) = found[f"tcgen05_grouped_tensormap_{weights}_base"]
    assert weight_base == (
        f"weights.iterator + {index}(tcgen05_grouped_group_idx) * "
        f"{index}(weights.layout.stride[0])"
    )
    (weight_view,) = found[f"tcgen05_grouped_tensormap_real_{weights}"]
    assert "cute.make_layout((tcgen05_grouped_problem_n, " in weight_view
    (weight_tile,) = found[f"g{weights.upper()}_tma"]
    assert weight_tile.startswith(f"cute.local_tile(tma_tensor_{weights}, ")


def test_an_immutable_row_map_carries_no_shift() -> None:
    found = _statements(_MN_IMMUTABLE)
    assert _SHIFT not in found
    assert "tcgen05_grouped_tensormap_real_a" not in found
    (tile_view,) = found["gA_tma"]
    assert tile_view.startswith(f"cute.local_tile(cute.domain_offset(({_GROUP_START}, ")


@pytest.mark.parametrize(
    "config,weights_operand", [(_NM, "a"), (_MN, "b")], ids=["nm", "mn"]
)
def test_a_worklist_keeps_the_class_of_the_rows_that_hold_the_window(
    config: dict[str, object], weights_operand: str
) -> None:
    # The rows hold the window by the shift: their template keeps the class
    # it was encoded with, and the weights' template, for whose maps no shift
    # is rendered, takes the small class. No shift makes the rows of an
    # operand smaller than the window hold it: both templates take the small
    # class there.
    for rows, windowless in ((_ROWS, {weights_operand}), (128, {"a", "b"})):
        code = _worklist_code(config, rows=rows)
        assert _map_rank(code) == 2
        assert _windowless_templates(code) == windowless


def test_an_operand_smaller_than_the_window_keeps_the_group_map() -> None:
    # 128 rows of 256 two-byte elements are half of 2**17 bytes: no map of
    # theirs holds the window, so their template takes the small class (the
    # test above) and each group keeps the map of its own rows.
    found = _statements(_NM, rows=128)
    assert _SHIFT not in found
    index = _index_type(_NM, rows=128)
    (base,) = found["tcgen05_grouped_tensormap_b_base"]
    assert base == f"a.iterator + {index}({_GROUP_START}) * {index}(a.layout.stride[0])"
    (view,) = found["tcgen05_grouped_tensormap_real_b"]
    assert f"cute.make_layout(({_GROUP_ROWS}, tcgen05_grouped_problem_k), " in view
    (tile_view,) = found["gB_tma"]
    assert tile_view.startswith("cute.local_tile(tma_tensor_b, ")
    # 256 rows hold the window.
    assert _SHIFT in _statements(_NM, rows=256)


def test_the_window_is_counted_in_whole_rows() -> None:
    # 2**16 two-byte elements are 18.3 rows of 3584: 19 rows hold them.
    (shift,) = _statements(_NM, rows=2048, reduction=3584)[_SHIFT]
    assert shift.startswith(f"min(max(cutlass.Int32(19) - {_GROUP_ROWS}, ")


def test_rows_off_16_bytes_have_no_map_to_move() -> None:
    # The base moves by whole rows, so it keeps the 16-byte alignment of the
    # group's own base while a row is whole 16-byte units. Rows of 100
    # two-byte elements are not, and are no tcgen05 matmul: the worklist
    # config is refused.
    with pytest.raises(exc.InvalidConfig, match="tcgen05-enabled"):
        _statements(_NM, reduction=100)


def _launch_plans(code: str) -> list[dict[str, object]]:
    """The launch plans a generated kernel hands the launcher."""
    return next(
        ast.literal_eval(node.value)
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Attribute)
        and node.targets[0].attr == "_helion_cute_wrapper_plans"
    )


def _launch_plan(code: str) -> dict[str, object]:
    """The grouped plan among them."""
    (plan,) = (
        plan
        for plan in _launch_plans(code)
        if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    return plan


def _launch_refusal(plan: dict[str, object], rows: int, reduction: int) -> str | None:
    """What the launcher's check of the rewritten maps says to a launch of
    ``plan``'s kernel over ``rows`` contiguous rows of ``reduction``
    elements: the refusal, or None where it takes them. The operands are
    host tensors; the launcher asks for device tensors ahead of this check."""
    operands = {
        "lhs_idx": torch.empty((rows, reduction), dtype=torch.bfloat16),
        "rhs_idx": torch.empty((_GROUPS, _COLUMNS, reduction), dtype=torch.bfloat16),
    }
    with patch(
        "helion.runtime.cute.launcher._tcgen05_grouped_dynamic_ab_tensor_arg",
        side_effect=lambda plan, args, key, operand: operands[key],
    ):
        try:
            _validate_tcgen05_grouped_dynamic_ab_tensormaps(plan, ())
        except exc.BackendUnsupported as refusal:
            return str(refusal)
    return None


@helion.kernel(backend="cute", index_dtype=torch.int32)
def _slot_groups(
    a: torch.Tensor,
    weights: torch.Tensor,
    layout: torch.Tensor,
    n_sizes: torch.Tensor,
    k_sizes: torch.Tensor,
    out: torch.Tensor,
    pointers: torch.Tensor,
    strides: torch.Tensor,
) -> torch.Tensor:
    """Groups in 128-row slots of ``a`` (``layout`` names the group of a row,
    -1 for none), each with its own columns and reduction: the form the
    grouped modes ``dynamic`` and ``direct`` run. ``pointers`` and ``strides``
    are tables a config of mode ``direct`` may name: the caller's addresses
    and strides of each group's rows, weights and output, in place of the
    operands'."""
    rows, max_k = a.size()
    _, max_n, _ = weights.size()
    for tile_m, tile_n in hl.tile([rows, max_n]):
        group_id = layout[tile_m.begin]
        group = torch.where(group_id >= 0, group_id, 0)
        valid_rows = layout[tile_m] == group
        valid_cols = tile_n.index < n_sizes[group]
        valid = valid_rows[:, None] & valid_cols[None, :]  # pyrefly: ignore[bad-index]
        group_k = k_sizes[group]
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(max_k):
            valid_k = tile_k.index < group_k
            left = a[tile_m, tile_k]
            right = weights[group, tile_n, tile_k]
            masked_left = torch.where(valid_k[None, :], left, torch.zeros_like(left))
            masked_right = torch.where(valid_k[None, :], right, torch.zeros_like(right))
            acc = torch.addmm(acc, masked_left, masked_right.T)
        out[tile_m, tile_n] = torch.where(valid, acc.to(out.dtype), out[tile_m, tile_n])
    return out


def _slot_group_args(max_k: int = 1536) -> tuple[torch.Tensor, ...]:
    """Four groups in 128-row slots of ``max_k`` two-byte elements: at 1536
    the operand holds the window, at 64 it is smaller than it."""
    rows, max_n = 4 * 128, 128
    return (
        torch.empty((rows, max_k), dtype=torch.bfloat16),
        torch.empty((4, max_n, max_k), dtype=torch.bfloat16),
        torch.arange(rows, dtype=torch.int32) // 128,
        torch.tensor([64, 128, 64, 80], dtype=torch.int32),
        torch.tensor([32, max_k, 16, 16], dtype=torch.int32),
        torch.empty((rows, max_n), dtype=torch.bfloat16),
        torch.zeros((4, 3), dtype=torch.int64),
        torch.zeros((4, 3, 2), dtype=torch.int32),
    )


_SLOT_GROUPS = {
    "block_sizes": [128, 64, 64],
    "pid_type": "persistent_interleaved",
    "tcgen05_cluster_m": 1,
    "tcgen05_ab_stages": 2,
    "tcgen05_acc_stages": 2,
    "tcgen05_c_stages": 2,
    "tcgen05_num_epi_warps": 4,
}


@pytest.mark.parametrize("max_k", [1536, 64])
def test_slots_without_a_worklist_proof_give_the_rows_window_up(max_k: int) -> None:
    # Mode ``dynamic`` on contiguous operands rewrites a rank-2 row map for
    # every group as well. Each group has a slot of whole 128-row tiles, but
    # its map is rewritten to the slot's live rows, and the window behind a
    # slot's base can leave the operand: of an operand of 2**17 bytes in two
    # slots, 2**16 bytes follow the second slot's base. The kernel has no
    # worklist proof, so the rows' template takes the small class and the map
    # keeps each group's own extents, for an operand that holds the window
    # and for one smaller than it. The weights' template takes it as in
    # every grouped kernel.
    config = _SLOT_GROUPS | {"tcgen05_grouped_mode": "dynamic"}
    code = _code(_slot_groups, _slot_group_args(max_k), config)
    assert _map_rank(code) == 2
    assert _windowless_templates(code) == {"a", "b"}
    found = _assignments_of(code)
    assert _SHIFT not in found
    (base,) = found["tcgen05_grouped_tensormap_a_base"]
    assert base == (
        f"a.iterator + cutlass.Int32({_GROUP_START}) * "
        "cutlass.Int32(a.layout.stride[0])"
    )
    (view,) = found["tcgen05_grouped_tensormap_real_a"]
    assert f"cute.make_layout(({_GROUP_ROWS}, tcgen05_grouped_problem_k), " in view
    (tile_view,) = found["gA_tma"]
    assert tile_view.startswith("cute.local_tile(tma_tensor_a, ")


@pytest.mark.parametrize("tables", ["the launcher's", "the caller's"])
def test_both_templates_give_the_window_up_under_direct(tables: str) -> None:
    # Mode ``direct`` rewrites rank-3 maps from pointer tables. The kernel
    # learns their strides at launch, and the weights' map is built for the
    # whole (N, K, groups) tensor and rewritten to one group: no row in front
    # of a group is known to start a longer map at, and the window behind a
    # group's base can leave either operand. Both templates give the window
    # up, right after they are initialized and before the first group
    # rewrites them, whether the launcher derives the tables from the
    # operands or the caller builds them (a group's operands then lie
    # wherever the caller put them).
    config = _SLOT_GROUPS | {"tcgen05_grouped_mode": "direct"}
    if tables == "the caller's":
        config |= {
            "tcgen05_grouped_external_direct_pointers": "pointers",
            "tcgen05_grouped_external_direct_strides": "strides",
        }
    code = _code(_slot_groups, _slot_group_args(), config)
    assert _map_rank(code) == 3
    assert "'direct_pointer_metadata': True" in code
    assert ("'external_direct_pointer_metadata': True" in code) == (
        tables == "the caller's"
    )
    assert _windowless_templates(code) == {"a", "b"}
    assert _SHIFT not in code


@helion.kernel(backend="cute", static_shapes=False, index_dtype=torch.int32)
def _work_tiles(
    a: torch.Tensor, weights: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    """A worklist the caller builds: a row of ``table`` names a group, the
    first of its rows in ``a`` and how many they are, one tile of at most 128
    rows (and a zero). The store has the load's mask, so the kernel also runs
    under the grouped modes ``dynamic`` and ``direct``."""
    rows, reduction = a.shape
    _, columns, _ = weights.shape
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    out = torch.empty(rows, columns, dtype=a.dtype, device=a.device)
    for work_tile, row_tile, column_tile in hl.tile(
        [table.size(0), 256, columns], block_size=[1, block_m, block_n]
    ):
        work = work_tile.begin
        group = table[work, 0]
        start = table[work, 1]
        extent = table[work, 2]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


# The caller's worklist on one CTA; a case adds its grouped mode.
_WORK_TILES = {
    "block_sizes": [128, 128, 64],
    "pid_type": "persistent_interleaved",
    "tcgen05_cluster_m": 1,
    "tcgen05_ab_stages": 2,
    "tcgen05_acc_stages": 2,
    "tcgen05_c_stages": 2,
    "tcgen05_num_epi_warps": 4,
}


def _work_tile_table(rows: int) -> list[list[int]]:
    """A tile of 68 rows at the operand's start, one at its end, and two whole
    tiles between them."""
    return [
        [0, 0, 68, 0],
        [1, 68, 128, 0],
        [2, rows - 196, 128, 0],
        [3, rows - 68, 68, 0],
    ]


def _work_tile_code(mode: str, rows: torch.Tensor, weights: torch.Tensor) -> str:
    """The caller's worklist over ``rows`` under a grouped mode."""
    table = torch.tensor(_work_tile_table(rows.shape[0]), dtype=torch.int32)
    config = _WORK_TILES | {"tcgen05_grouped_mode": mode}
    return _code(_work_tiles, (rows, weights, table), config)


def test_a_callers_worklist_takes_the_window_under_dynamic() -> None:
    # The worklist proof decides, not the grouped mode: these tiles need not
    # be whole, so a box leaves the last one as it leaves a short group of a
    # device worklist, and contiguous operands give ``dynamic`` rank-2 maps.
    # The rows are physical A here.
    code = _work_tile_code(
        "dynamic",
        torch.empty((_ROWS, _REDUCTION), dtype=torch.bfloat16),
        torch.empty((_GROUPS, _COLUMNS, _REDUCTION), dtype=torch.bfloat16),
    )
    assert _map_rank(code) == 2
    assert _windowless_templates(code) == {"b"}
    found = _assignments_of(code)
    window = 65536 // _REDUCTION
    (shift,) = found[_SHIFT]
    assert shift == (
        f"min(max(cutlass.Int32({window}) - {_GROUP_ROWS}, cutlass.Int32(0)), "
        f"cutlass.Int32({_GROUP_START}))"
    )
    (base,) = found["tcgen05_grouped_tensormap_a_base"]
    assert base == (
        f"a.iterator + cutlass.Int32({_GROUP_START} - {_SHIFT}) * "
        "cutlass.Int32(a.layout.stride[0])"
    )
    (view,) = found["tcgen05_grouped_tensormap_real_a"]
    assert (
        f"cute.make_layout(({_GROUP_ROWS} + {_SHIFT}, tcgen05_grouped_problem_k" in view
    )
    (tile_view,) = found["gA_tma"]
    assert tile_view.startswith(
        f"cute.local_tile(cute.domain_offset(({_SHIFT}, 0), tma_tensor_a), "
    )
    # The weights' map is the group's matrix.
    (weight_tile,) = found["gB_tma"]
    assert weight_tile.startswith("cute.local_tile(tma_tensor_b, ")


_WINDOWED_WORK_TILES: list[str] = []


def _windowed_work_tile_code() -> str:
    """The caller's worklist under ``dynamic`` over compact rows that hold
    the window, rendered once for the tests of its launches."""
    if not _WINDOWED_WORK_TILES:
        _WINDOWED_WORK_TILES.append(
            _work_tile_code(
                "dynamic",
                torch.empty((_ROWS, _REDUCTION), dtype=torch.bfloat16),
                torch.empty((_GROUPS, _COLUMNS, _REDUCTION), dtype=torch.bfloat16),
            )
        )
    return _WINDOWED_WORK_TILES[0]


def test_a_launch_takes_fewer_rows_than_the_window_was_counted_for() -> None:
    # The shift is counted when the kernel is compiled, over an operand that
    # holds the window. A call of the kernel binds anew for operands of
    # other sizes; a caller may hand the compiled kernel another count of
    # rows of the compiled length, and the launcher's check of the rewritten
    # maps takes them. An operand of fewer rows than the window is smaller
    # than the window: the host encodes the rows' template from the launch's
    # own tensor, the encoder gives a tensor under 2**17 bytes the small
    # class, and the kernel leaves the class of that template as it was
    # encoded (``test_a_callers_worklist_takes_the_window_under_dynamic``:
    # no clear follows its initialization), so its maps ask for nothing
    # behind them. The worklist is the caller's, a table the host reads: its
    # launch holds the table to the operand's rows.
    # ``test_cuda_a_compiled_worklist_takes_rows_below_its_window`` launches
    # such an operand.
    plan = _launch_plan(_windowed_work_tile_code())
    window = 65536 // _REDUCTION
    assert "device_split_sizes" not in plan
    for rows in (_ROWS, window, window - 1, 128):
        assert _launch_refusal(plan, rows, _REDUCTION) is None
    # With one row less than the window the operand is under 2**17 bytes.
    assert (window - 1) * _REDUCTION * 2 < 2**17 <= window * _REDUCTION * 2


def test_rows_of_another_element_type_are_refused() -> None:
    # The window is counted in rows of the element size the kernel is
    # compiled for: 256 rows of 256 two-byte elements here. One-byte rows
    # hold 2**17 bytes only in 512 of them, so a shift counted for two-byte
    # rows would leave the map of a short group short of the window. The
    # launcher compares the tensors of every launch with the element types
    # the kernel was compiled for, where it marshals the launch
    # (``_validate_compiled_dtypes``), and refuses such rows.
    code = _windowed_work_tile_code()
    # The launch's arguments: the table, the rows, the weights.
    grouped = _launch_plan(code)
    assert (grouped["lhs_idx"], grouped["rhs_idx"]) == (1, 2)
    kernel = SimpleNamespace(_helion_cute_wrapper_plans=_launch_plans(code))
    weights = torch.empty((_GROUPS, _COLUMNS, _REDUCTION), dtype=torch.bfloat16)
    _validate_compiled_dtypes(
        kernel, (None, torch.empty((1024, _REDUCTION), dtype=torch.bfloat16), weights)
    )
    with pytest.raises(
        exc.BackendUnsupported,
        match="argument 1 is cutlass.Uint8, and the kernel was compiled for "
        "cutlass.BFloat16",
    ):
        _validate_compiled_dtypes(
            kernel, (None, torch.empty((1024, _REDUCTION), dtype=torch.uint8), weights)
        )


def test_a_callers_worklist_gives_the_window_up_under_direct() -> None:
    # Under ``direct`` the same worklist reads through rank-3 maps at the
    # addresses of the launcher's tables: both templates give the window up
    # and the row map keeps each tile's own address and rows.
    code = _work_tile_code(
        "direct",
        torch.empty((_ROWS, _REDUCTION), dtype=torch.bfloat16),
        torch.empty((_GROUPS, _COLUMNS, _REDUCTION), dtype=torch.bfloat16),
    )
    assert _map_rank(code) == 3
    assert _windowless_templates(code) == {"a", "b"}
    found = _assignments_of(code)
    assert _SHIFT not in found
    (base,) = found["tcgen05_grouped_tensormap_a_base"]
    assert base == (
        "cute.make_ptr(cutlass.BFloat16, "
        "cutlass.Int64(tcgen05_grouped_tensormap_a_addr), cute.AddressSpace.gmem)"
    )
    (view,) = found["tcgen05_grouped_tensormap_real_a"]
    assert f"cute.make_layout(({_GROUP_ROWS}, tcgen05_grouped_problem_k" in view
    (tile_view,) = found["gA_tma"]
    assert tile_view.startswith("cute.local_tile(tma_tensor_a, ")


def _overlapping_rows(rows: int, reduction: int, stride: int) -> torch.Tensor:
    """``rows`` rows of ``reduction`` elements that lie ``stride`` apart."""
    flat = torch.empty((rows - 1) * stride + reduction, dtype=torch.bfloat16)
    return torch.as_strided(flat, (rows, reduction), (stride, 1))


@pytest.mark.parametrize("layout", ["rows apart", "rows overlap", "weights sliced"])
def test_strides_learned_at_launch_give_the_window_up(layout: str) -> None:
    # Under ``dynamic`` a kernel whose rows or weights are not contiguous
    # rewrites rank-3 maps as well. Rows that lie apart span more memory
    # than their elements (512 rows of 64 elements 256 apart: 2**16 bytes of
    # elements over 2**18), rows that overlap span less than a row count
    # suggests (256 rows of 256 elements 128 apart: about 2**16 bytes), and
    # sliced weights make the maps of contiguous rows rank 3 too. No row
    # count holds the window on strides the kernel learns at launch: both
    # templates give it up.
    if layout == "rows apart":
        rows = torch.empty((512, 256), dtype=torch.bfloat16)[:, :64]
    elif layout == "rows overlap":
        rows = _overlapping_rows(1024, 256, 128)
    else:
        rows = torch.empty((512, 64), dtype=torch.bfloat16)
    reduction = rows.shape[1]
    weights = torch.empty((_GROUPS, _COLUMNS, reduction), dtype=torch.bfloat16)
    if layout == "weights sliced":
        weights = torch.empty((_GROUPS, _COLUMNS, 128), dtype=torch.bfloat16)
        weights = weights[:, :, :reduction]
    code = _work_tile_code("dynamic", rows, weights)
    assert _map_rank(code) == 3
    assert _windowless_templates(code) == {"a", "b"}
    assert _SHIFT not in code


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_a_compiled_worklist_takes_rows_below_its_window() -> None:
    """The compiled call behind
    ``test_a_launch_takes_fewer_rows_than_the_window_was_counted_for``: the
    caller's worklist compiled for 1024 rows of 256 elements, whose row maps
    keep the window (256 rows), is launched on those rows and then handed
    128 rows, an operand of 2**16 bytes. The host encodes the rows' template
    of that launch from the 128 rows, and the kernel leaves its class as
    encoded. Both launches give every tile the product of its rows. A call
    of the kernel, or of a binding its cache holds, would bind anew for such
    an operand."""
    with torch.cuda.device(DEVICE):
        major, _minor = torch.cuda.get_device_capability(DEVICE)
    if major < 10 or not get_cute_mma_support().tcgen05_f16bf16:
        pytest.skip("the worklist needs tcgen05 F16/BF16 MMA (SM100 or newer)")
    # Four tiles of 32 rows inside the first 128 rows: the table is valid
    # for both operands below, and a box leaves the map of each tile.
    tiles = [[group, 32 * group, 32, 0] for group in range(_GROUPS)]

    def operands(rows: int) -> tuple[torch.Tensor, ...]:
        return (
            torch.randint(-2, 3, (rows, _REDUCTION), device=DEVICE).bfloat16(),
            torch.randint(-2, 3, (_GROUPS, 128, _REDUCTION), device=DEVICE).bfloat16(),
            torch.tensor(tiles, dtype=torch.int32, device=DEVICE),
        )

    config = helion.Config(**_WORK_TILES, tcgen05_grouped_mode="dynamic")
    kernel = helion.kernel(
        _work_tiles.fn, backend="cute", static_shapes=False, index_dtype=torch.int32
    )
    torch.manual_seed(0)
    bound = kernel.bind(operands(1024))
    code = bound.to_code(config)
    assert _map_rank(code) == 2
    assert _windowless_templates(code) == {"b"}
    compiled = bound.compile_config(config)
    for rows in (1024, 128):
        a, weights, table = operands(rows)
        out = compiled(a, weights, table)
        torch.cuda.synchronize()
        for group, start, extent, _zero in tiles:
            tile = slice(start, start + extent)
            expected = (a[tile].float() @ weights[group].float().T).to(a.dtype)
            torch.testing.assert_close(out[tile], expected, rtol=0, atol=0)
