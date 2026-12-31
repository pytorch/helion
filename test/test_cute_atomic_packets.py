"""The relaxed adds of a loop's lanes in one vector reduction
(``cute/atomic_packets.py``): the generated code without a GPU, and sums with
duplicate rows on one."""

from __future__ import annotations

import ast
import re
import textwrap
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import PropertyMock
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute import atomic_packets
from helion._testing import DEVICE
from helion._testing import code_and_output
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import kernel_body
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only

# ``cute.arch.atomic_add(``, or a helper for 16 bits: ``_cute_atomic_add_bf16(``
ELEMENT = "atomic_add"
PACKETS = {
    torch.bfloat16: "_cute_red_add_bf16_vec(",
    torch.float16: "_cute_red_add_f16_vec(",
    torch.float32: "_cute_red_add_f32_vec(",
}


def _centered(x: torch.Tensor) -> torch.Tensor:
    row = x.float()
    return row - row.sum(1)[:, None] / 128


def _into_rows(ids: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for i in hl.tile(x.size(0)):
        hl.atomic_add(out, [ids[i], slice(None)], _centered(x[i, :]).to(out.dtype))
    return out


def _into_flat(ids: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for i in hl.tile(x.size(0)):
        at = ids[i][:, None] * x.size(1) + hl.arange(x.size(1))
        hl.atomic_add(out, [at], _centered(x[i, :]).to(out.dtype))
    return out


def _into_tile(ids: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for i in hl.tile(x.size(0)):
        hl.atomic_add(out, [i], x[i])
    return out


def _config(
    threads: int, lanes: int = 4, chunk: int | None = None, **more: Any
) -> dict[str, Any]:
    return {
        "block_sizes": [4],
        "num_threads": [4, threads],
        "cute_vector_widths": [lanes, 1],
        "reduction_loops": [chunk],
        **more,
    }


# Who the lanes belong to and how their address is written, each with one type: the
# kernel, the type, the columns, the packets of a thread, the guards that they stand
# under and the config.
FORMS = {
    "rolled": (_into_rows, torch.bfloat16, 128, 1, 0, _config(8, 8, 64)),
    "whole": (_into_rows, torch.float16, 128, 1, 0, _config(16, 8)),
    "four_packets": (_into_rows, torch.float32, 128, 4, 0, _config(8)),
    # 12 of the 32 threads have a packet of the row.
    "masked": (_into_rows, torch.bfloat16, 96, 1, 1, _config(32, 8)),
    # Each thread has one packet of the row, and 8 of them a second one.
    "two_guards": (_into_rows, torch.float16, 160, 2, 2, _config(32)),
    # Two packets under each of the two guards.
    "shared_guards": (_into_rows, torch.float32, 320, 4, 2, _config(32, 8)),
    # The row ends between the two packets of a thread.
    "rolled_guards": (_into_rows, torch.float32, 100, 2, 2, _config(8, 8, 64)),
    "flat": (
        _into_flat,
        torch.bfloat16,
        128,
        4,
        0,
        _config(4, 8, cute_reduction_reloads=["register"]),
    ),
    "kept_index": (
        _into_flat,
        torch.float16,
        128,
        1,
        0,
        _config(32, cute_reduction_reloads=["register"]),
    ),
    "strided_tile": (
        _into_tile,
        torch.float32,
        128,
        1,
        0,
        {
            "block_sizes": [128],
            "num_threads": [32],
            "cute_vector_widths": [4],
            "cute_lane_layouts": ["strided"],
        },
    ),
}


def _codegen(
    fn: Callable[..., torch.Tensor],
    args: tuple[object, ...],
    config: dict[str, Any],
    **settings: Any,
) -> str:
    kernel = helion.kernel(fn, backend="cute", static_shapes=True, **settings)
    with cpu_target():
        bound = cpu_bind(kernel, args)
        return kernel_body(bound.to_code(helion.Config(**config)))


def _args(
    dtype: torch.dtype = torch.bfloat16,
    x: tuple[int, ...] = (16, 128),
    table: tuple[int, ...] = (5, 128),
) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty(16, dtype=torch.int64),
        torch.empty(x, dtype=dtype),
        torch.empty(table, dtype=dtype),
    )


@pytest.mark.parametrize("form", FORMS)
def test_lanes_add_in_packets(form: str) -> None:
    fn, dtype, columns, packets, guards, config = FORMS[form]
    args = _args(
        dtype,
        (640,) if fn is _into_tile else (16, columns),
        (5, columns) if fn is _into_rows else (640,),
    )
    code = _codegen(fn, args, config)
    assert code.count(PACKETS[dtype]) == packets, code
    found = re.findall(rf"if (.*) < {columns}:\n", code)
    assert len(found) == len(set(found)) == guards, code
    assert ELEMENT not in code, code
    # The lanes of the second sweep read the row, or the index, from registers.
    assert form != "flat" or "cute.make_rmem_tensor(" in code, code
    assert ("_lane_stash[" in code) == (form == "kept_index"), code


def _into_a_part(ids: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # The last packet has three lanes: under a guard for four, none would add.
    for i in hl.tile(x.size(0)):
        update = _centered(x[i, :-1])
        hl.atomic_add(out, [ids[i], slice(0, 127)], update.to(out.dtype))
    return out


def _read_behind(ids: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # A lane reads what it added.
    for i in hl.tile(x.size(0)):
        hl.atomic_add(out, [i], x[i])
        x[i] = out[i]
    return x


def _every_other(ids: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for i in hl.tile(x.size(0)):
        update = _centered(x[i, :]).to(out.dtype)
        hl.atomic_add(out, [ids[i][:, None] + hl.arange(128) * 2], update)
    return out


@pytest.mark.parametrize(
    ("fn", "x", "table", "config"),
    [
        (_into_a_part, (16, 128), (5, 128), _config(32)),
        (_every_other, (16, 128), (640,), _config(32)),
        (_read_behind, (640,), (640,), FORMS["strided_tile"][-1]),
    ],
)
def test_lanes_that_need_their_own_adds(
    fn: Callable[..., torch.Tensor],
    x: tuple[int, ...],
    table: tuple[int, ...],
    config: dict[str, Any],
) -> None:
    code = _codegen(fn, _args(torch.float32, x, table), config, fast_math=True)
    assert ELEMENT in code, code
    assert PACKETS[torch.float32] not in code, code


def _lanes(
    around: str = "{add}",
    index: str = "base + cutlass.Int32(lane)",
    before: str = "",
    value: str = "v",
    after: str = "",
    lanes: int = 4,
) -> str:
    """``lanes`` that add at ``table[row, index]``, with other statements of the
    loop ``around`` the add and with statements ``before`` and ``after`` it, as the
    pass leaves them.  ``alias`` may share memory with the table, ``other`` does not."""
    add = (
        f"cute.arch.atomic_add((table.iterator + cute.crd2idx((row, {index}), "
        f"table.layout)).llvm_ptr, val={value}, sem='relaxed')"
    )
    body = ast.parse(
        "row = cutlass.Int32(cute.arch.block_idx()[0])\n"
        "base = cutlass.Int32(cute.arch.thread_idx()[0]) * 4\n"
        "packet = cute.arch.load(other.iterator + 0, packet_type)\n"
        "values = []\n"
        f"{before}\n"
        f"for lane in cutlass.range_constexpr({lanes}):\n"
        + textwrap.indent(around.format(add=add), "    ")
        + f"\n{after}"
    ).body
    packer = atomic_packets._LaneAdds(
        body,
        tensors={"table", "alias", "other"},
        helpers=dict.fromkeys(("table", "other"), ("_cute_red_add_f32_vec", 4)),
        strides={("table", 0): 128, ("table", 1): 1, ("other", 0): 1},
        alignments={"table": 16, "other": 16},
        disjoint={frozenset(("table", "other"))},
        constexpr={},
    )
    return ast.unparse(ast.Module(body=packer.body(body), type_ignores=[]))


def _packets(*args: str, **kwargs: Any) -> int:
    code = _lanes(*args, **kwargs)
    packets = code.count("_cute_red_add_f32_vec((table.")
    assert ("cute.arch.atomic_add((table." in code) == (packets == 0), code
    return packets


@pytest.mark.parametrize(
    ("statement", "alone"),
    [
        ("v = (other.iterator + lane).load() * packet[lane]", True),
        ("v = cutlass.Float32((packet, packet)[lane // 4][lane % 4])", True),
        ("v = v + (row, base)[lane // 2]", True),
        ("values.append(cutlass.Uint16(packet[lane]).bitcast(cutlass.BFloat16))", True),
        ("(other.iterator + lane).store(v)", True),
        ("(alias.iterator + lane).store(v)", False),
        ("v = (table.iterator + lane).load()", False),
        ("v = (alias.iterator + lane).load()", False),
        ("v = table[lane]", False),
        ("v = operator.getitem(table, lane)", False),
        ("v = _cute_load_v16b_if(table.iterator, on, packet_type)", False),
        ("v = cute.arch.load(pointer, packet_type)", False),
        ("cute.arch.sync_threads()", False),
        ("cute.arch.cluster_wait()", False),
        ("anything(v)", False),
        # Another thread that sees this one has to see the adds ahead of it.
        (
            "cute.arch.atomic_add((other.iterator + 0).llvm_ptr, val=v, sem='release')",
            False,
        ),
        # A lane that does not get to the end.
        ("if v > 0:\n    continue", False),
        ("if v > 0:\n    w = v\nelse:\n    return", False),
        ("while w < v:\n    w = w + v", False),
    ],
)
def test_what_else_the_lanes_do(statement: str, alone: bool) -> None:
    # Each line is a rule of its own (no kernel is compiled). Ahead of the add it is
    # what the later lanes do before they add, behind it what the lane itself does.
    assert _packets("{add}\n" + statement) == alone
    assert _packets(statement + "\n{add}") == alone


def test_a_lane_that_does_not_add() -> None:
    # The value of ``torch.where(v > 0, v, 0)`` adds nothing to a sum that starts from
    # zeros: each lane has a guard of its own, and a packet has one for all.
    assert _packets("v = packet[lane]\nif v > 0:\n    {add}") == 0
    assert _packets("if cutlass.Int32(lane) > row:\n    {add}") == 0
    assert _packets("v = packet[lane]\nif row > 0:\n    {add}") == 1


def test_beside_a_packet_of_the_lowering() -> None:
    # Its values are a list of the loop, like those of a packet store.
    after = "_cute_red_add_f32_vec((other.iterator + base).llvm_ptr, made)"
    around = "made.append(v)\n{add}"
    assert _packets(around, before="made = []", after=after) == 1
    assert _packets(around, before="made = []", after="anything(made)") == 0


def test_elements_of_other_names() -> None:
    # Each may be the table, or a list that somebody else changes.
    four = "ir.VectorType.get([4], cutlass.Float32.mlir_type)"
    for before, value in (
        ("view = table[0, None]", "view[lane]"),
        ("views = []\nviews.append(table)\nview = views[0]", "view[lane]"),
        ("views = []\nsame = views\nsame.append(table)", "views[0][lane]"),
        ("p = table.iterator", "p[lane]"),
        ("p = table.iterator", f"_cute_load_v16b_if(p, on, {four})"),
        ("p = table.iterator", f"cute.arch.load(p, {four})"),
        ("", "unknown[lane]"),
    ):
        assert _packets(f"{{add}}\nw = {value}", before=before) == 0, value
    assert _packets(f"{{add}}\nw = cute.arch.load(other.iterator + 4, {four})") == 1
    # ``alias`` is still the tensor in the first lane.
    assert _packets("{add}\nw = alias[0]\nalias = [w]") == 0


def test_two_tables() -> None:
    count = (
        "cute.arch.atomic_add(({0}.iterator + cute.crd2idx((lane,), "
        "{0}.layout)).llvm_ptr, val=v, sem='relaxed')"
    )
    code = _lanes("{add}\n" + count.format("other"))
    assert "atomic_add" not in code, code
    assert code.count("_cute_red_add_f32_vec((table.") == 1, code
    assert code.count("_cute_red_add_f32_vec((other.") == 1, code
    assert _packets("{add}\n" + count.format("alias")) == 0


def test_a_tensor_that_the_kernel_binds_again() -> None:
    # ``other`` is the table now, with its strides, and behind the loop ``table`` is
    # another tensor.
    again = "other = table"
    assert _packets("{add}\n(other.iterator + lane).store(v)", before=again) == 0
    guard = "if cutlass.Int32(lane) < 129 - other.layout.stride[0]:\n    {add}"
    assert _packets(guard, before=again) == 0
    assert _packets("{add}\ntable = other") == 0


def test_an_address_that_the_lanes_change() -> None:
    # Each lane takes the row that the one before it left, in memory or in a value
    # that is kept: behind the loop it is another row.
    store = "(other.iterator + 0).store(v)"
    load = "row = cutlass.Int32((other.iterator + 0).load())"
    assert _packets(f"{load}\n{{add}}\n{store}") == 0
    assert _packets(f"if other[0] < 1:\n    {{add}}\n{store}") == 0
    assert (
        _packets(f"if flag[0] < 1:\n    {{add}}\n{store}", before="flag = other") == 0
    )
    assert _packets(f"{{add}}\n{store}", before=load) == 1
    registers = "rows = cute.make_rmem_tensor(1, cutlass.Int32)\nrows[0] = row"
    for before, read, change in (
        ("", "row", "row = row + 1"),
        ("rows = [row]", "rows[-1]", "rows.append(row + 1)"),
        ("rows = [[row]]", "rows[0][0]", "rows[0][0] = row + 1"),
        (registers, "rows[0]", "rows[0] = row + 1"),
        (registers + "\nsame = rows", "rows[0]", "same[0] = row + 1"),
    ):
        around = f"row = {read}\n{{add}}\n{change}"
        assert _packets(around, before=before) == 0, change
    # An address or a guard that binds a name would do it behind the loop.
    assert _packets("row = (w := base)\n{add}") == 0
    assert _packets("if (w := base) < 8:\n    {add}\nx = w") == 0


def test_a_value_ahead_of_its_guard() -> None:
    # The list takes the values of all lanes, and the guard goes behind the loop: a
    # value that loads would load past the guard, and a divisor could be 0.
    guard = "if base < 8:\n    {add}"
    assert _packets(guard) == 1
    assert _packets(guard, value="cutlass.Float32(v) * 2") == 1
    for value in (
        "(other.iterator + lane).load()",
        "other[base + lane]",
        "operator.getitem(other, base + lane)",
        "cutlass.Float32(base // d)",
    ):
        assert _packets(guard, value=value) == 0, value
    # So has a value that only the guard's threads have.
    bound = "if base < 8:\n    w = v + 1"
    assert _packets(f"{bound}\n{guard}", value="w") == 0
    assert _packets(guard, value="w", before=bound) == 0
    assert _packets(value="w", before=f"w = v\n{bound}") == 1
    assert _packets(guard, value="row[lane]", before="row = []") == 0


def test_an_index_that_wraps() -> None:
    # 2**32, 2**32 + 1, 2, 3: the Int32 in the middle wraps at the third lane.
    middle = "cutlass.Int32(cutlass.Int64(2147483646) + cutlass.Int64(lane))"
    assert _packets(index=f"cutlass.Int64({middle}) + cutlass.Int64(2147483650)") == 0
    # A factor of 2**32, and 0 without the wrap: 0, 1, 2**32 + 2, 2**32 + 3.
    wrap = "cutlass.Int64(2147483648) - cutlass.Int64(cutlass.Int32(2147483648))"
    index = f"cutlass.Int64(lane) + ({wrap}) * cutlass.Int64(lane // 2)"
    assert _packets(index=index) == 0
    # The same with an ``n`` of 2**32 in a thread.
    n = "n = cutlass.Int64(base) * cutlass.Int64(1073741824)"
    wrap = "cutlass.Int64(n) - cutlass.Int64(cutlass.Int32(n))"
    index = f"cutlass.Int64(lane) + ({wrap}) * cutlass.Int64(lane % 2)"
    assert _packets(index=index, before=n) == 0
    # A sum that starts at a multiple of four cannot wrap within the packet.
    aligned = "cutlass.Int64(base + cutlass.Int32(lane)) + cutlass.Int64(8)"
    assert _packets(index=aligned) == 1
    shifted = "cutlass.Int64(base + 3 + cutlass.Int32(lane)) + cutlass.Int64(5)"
    assert _packets(index=shifted) == 0


def test_a_guard_that_wraps_between_two_packets() -> None:
    # ``start + lane`` is negative from lane 8 on. 12 lanes from a multiple of 12 on have
    # one guard only where 2**31 does not part them, as it can no 8 or 4 lanes.
    guard = "if cutlass.Int32(cutlass.Int64({start}) + cutlass.Int64(lane)) < 12:\n    "
    code = _lanes(guard.format(start=(1 << 31) - 8) + "{add}", lanes=24)
    assert code.count("_cute_red_add_f32_vec((table.") == 6, code
    found = re.findall(r"if (.*) < 12:", code)
    assert len(found) == len(set(found)) == 6, code
    assert _packets(guard.format(start=0) + "{add}", lanes=12) == 3


def test_an_index_that_the_lanes_kept() -> None:
    def keep(value: str, lanes: int = 4) -> str:
        return (
            f"for lane in cutlass.range_constexpr({lanes}):\n    kept.append({value})\n"
        )

    column = "base + cutlass.Int32(lane)"
    before = "kept = []\n" + keep(column)
    assert _packets(index="kept[lane]", before=before) == 1
    # The packet would read entry 0 behind the loop, which another one took then.
    for store, more in (("kept", ""), ("mirror", "mirror = kept\n")):
        around = f"{{add}}\n{store}[lane] = base + 4"
        assert _packets(around, index="kept[lane]", before=before + more) == 0
    # The entries are those of the ``base`` that the list was filled with.
    before = f"base = base + 1\nkept = []\n{keep(column)}base = base - 1\n"
    assert _packets(index="kept[lane]", before=before) == 0
    # Lanes that leave the loop early have no entry.
    before = "kept = []\n" + keep(column).replace(
        "kept.", "if v > 0:\n        break\n    kept."
    )
    assert _packets(index="kept[lane]", before=before) == 0
    # Entries 2 and 3 are those of another loop.
    before = "kept = []\n" + keep(column, 2) * 2
    assert _packets(index="kept[lane]", before=before) == 0
    # Each lane takes the row that the one before it stored, or appended.
    before = "kept = []\n" + keep("cutlass.Int32((other.iterator + 0).load())")
    before += "    (other.iterator + 0).store(v)\n"
    assert _packets("row = kept[lane]\n{add}", before=before) == 0
    for start, value, change in (
        ("rows = [row]", "rows[-1]", "rows.append(rows[-1] + 1)"),
        ("rows = []\nsame = rows", "len(rows)", "same.append(lane)"),
        ("", "state.row", "bump(state)"),
    ):
        before = f"{start}\nkept = []\n{keep(value)}    {change}\n"
        assert _packets("row = kept[lane]\n{add}", before=before) == 0, change
    # A second name can reorder the entries.
    for same in ("(kept,)[0]", "(kept,)[:][0]"):
        before = f"kept = []\n{keep(column)}same = {same}\nsame.reverse()\n"
        assert _packets(index="kept[lane]", before=before) == 0, same


def test_a_row_kept_in_registers() -> None:
    # The stores into the registers leave ``base`` as it was.
    before = (
        "kept = cute.make_rmem_tensor(4, cutlass.Float32)\n"
        "for lane in cutlass.range_constexpr(4):\n"
        "    kept[lane] = (other.iterator + base + lane).load()\n"
    )
    assert _packets("v = kept[lane]\n{add}", before=before) == 1


def _at_an_index(
    ids: torch.Tensor,
    x: torch.Tensor,
    out: torch.Tensor,
    weight: torch.Tensor,
    flag: int,
    kind: hl.constexpr,
) -> torch.Tensor:
    n = x.size(1)
    for i in hl.tile(x.size(0)):
        update = _centered(x[i, :]).to(out.dtype)
        row = ids[i]
        if kind == "row_loop":
            for _step in range(3):
                row = row + 1
        start = row * n
        if kind == "start_float":
            start = (weight[i] * n).to(torch.int64)
        elif kind == "start_loop":
            for _step in range(3):
                start = start + 1
        elif kind == "start_branch":
            if flag > 0:
                start = start + 1
        index = start[:, None] + hl.arange(n)
        if kind == "index_int32":
            index = index.to(torch.int32).to(index.dtype)
        elif kind == "index_bf16":
            index = index.to(torch.bfloat16).to(index.dtype)
        elif kind == "index_loop":
            for _step in range(3):
                index = index + 4
        elif kind == "index_branch":
            if flag > 0:
                index = index + 4
        hl.atomic_add(out, [index], update)
    return out


@pytest.mark.parametrize(
    ("kind", "packed"),
    [
        ("plain", True),
        ("index_int32", True),
        ("row_loop", True),
        # In bf16, 256 to 259 are 256, 256, 258 and 260.
        ("index_bf16", False),
        # 3 for a weight of 0.03: no packet begins there.
        ("start_float", False),
        ("start_loop", False),
        ("start_branch", False),
        # The lanes add behind the loop or the branch, not at the first index.
        ("index_loop", False),
        ("index_branch", False),
    ],
)
def test_lanes_at_a_computed_index(kind: str, packed: bool) -> None:
    ids, x, _ = _args()
    flat = torch.empty(9 * 128, dtype=x.dtype)
    args = (ids, x, flat, torch.empty(16), 1, kind)
    code = _codegen(_at_an_index, args, _config(32))
    assert (PACKETS[torch.bfloat16] in code) == packed, code
    assert (ELEMENT in code) == (not packed), code


def _into_a_view(
    ids: torch.Tensor, x: torch.Tensor, flat: torch.Tensor, kind: hl.constexpr
) -> torch.Tensor:
    if kind == "moved":
        flat.as_strided_(flat.size(), flat.stride(), flat.storage_offset() // 4)
        out = flat
    elif kind == "clone":
        out = flat.clone().as_strided((5, 128), (128, 1), flat.storage_offset())
    else:
        out = flat.as_strided((5, 128), (128, 1), 5)
    for i in hl.tile(x.size(0)):
        hl.atomic_add(out, [ids[i], slice(None)], _centered(x[i, :]).to(out.dtype))
    return out


@pytest.mark.parametrize("kind", ["view", "clone", "moved"])
def test_a_table_that_the_wrapper_places(kind: str) -> None:
    # The trace has a stand-in for the input: it does not tell where a view that
    # the wrapper makes of it begins.
    ids, x, _ = _args()
    storage = torch.empty(648, dtype=x.dtype)
    flat = storage[8:].view(5, 128) if kind == "moved" else storage[3:]
    kernel = helion.kernel(
        _into_a_view,
        backend="cute",
        static_shapes=True,
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    with cpu_target():
        bound = cpu_bind(kernel, (ids, x, flat, kind))
        code = kernel_body(bound.to_code(helion.Config(**_config(32))))
    assert ELEMENT in code, code
    assert PACKETS[torch.bfloat16] not in code, code


def test_a_table_off_the_packet_boundary() -> None:
    ids, x, _ = _args()
    out = torch.empty(5, 129, dtype=x.dtype)[:, 1:]
    code = _codegen(_into_rows, (ids, x, out), _config(32))
    assert ELEMENT in code, code
    assert PACKETS[torch.bfloat16] not in code, code


def _into_zeros(ids: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([5, x.size(1)], dtype=x.dtype, device=x.device)
    for i in hl.tile(x.size(0)):
        row = _centered(x[i, :]).to(out.dtype)
        hl.atomic_add(out, [ids[i], hl.arange(128)], row)
    return out


def test_lanes_add_in_packets_to_a_table_that_the_wrapper_makes() -> None:
    code = _codegen(_into_zeros, _args()[:2], _config(32))
    assert PACKETS[torch.bfloat16] in code, code
    assert ELEMENT not in code, code


def _rows_and_sums() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ids = torch.arange(16, device=DEVICE) % 5
    x = (torch.arange(2048, device=DEVICE).view(16, 128) % 8).to(torch.bfloat16)
    sums = torch.zeros(5, 128, device=DEVICE).index_add_(0, ids, x.float() - 3.5)
    return ids, x, sums


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_packets_into_a_table_that_the_wrapper_makes() -> None:
    kernel = helion.kernel(_into_zeros, backend="cute", static_shapes=True)
    ids, x, sums = _rows_and_sums()
    run = kernel.bind((ids, x)).compile_config(helion.Config(**_config(32)))
    torch.testing.assert_close(run(ids, x).float(), sums, rtol=0, atol=0)


def _into_new_rows(ids: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros([5, 128 + (n > 128)], dtype=x.dtype, device=x.device)
    for i in hl.tile(x.size(0)):
        row = _centered(x[i, :]).to(out.dtype)
        hl.atomic_add(out, [ids[i], hl.arange(128)], row)
    return out


def test_a_table_that_can_change_keeps_its_single_elements() -> None:
    # Of n the key of the binding holds the type.  With 129 values in a row, a packet of
    # the second row stops the GPU (cudaErrorMisalignedAddress).
    code = _codegen(_into_new_rows, (*_args()[:2], 128), _config(32))
    assert ELEMENT in code, code
    assert PACKETS[torch.bfloat16] not in code, code


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_a_table_with_rows_of_another_length() -> None:
    kernel = helion.kernel(_into_new_rows, backend="cute", static_shapes=True)
    ids, x, sums = _rows_and_sums()
    bound = kernel.bind((ids, x, 128))
    run = bound.compile_config(helion.Config(**_config(32)))
    for n in (128, 129):
        assert kernel.bind((ids, x, n)) is bound
        out = run(ids, x, n)
        assert out.shape == (5, n)
        torch.testing.assert_close(out[:, :128].float(), sums, rtol=0, atol=0)


def test_code_for_inputs_at_any_address() -> None:
    kernel = helion.kernel(_into_rows, backend="cute", static_shapes=True)
    with cpu_target():
        bound = cpu_bind(kernel, _args())
        with patch.object(
            type(bound.env.config_spec),
            "unversioned_aot_code",
            new_callable=PropertyMock,
            return_value=True,
        ):
            code = kernel_body(bound.to_code(helion.Config(**_config(32))))
        # A stage of a kernel that such a bundle holds: the waiting kernel's config
        # spec says so, the stage's does not.
        held = cpu_bind(kernel, _args())
        held.config_spec.unversioned_aot_owner = True
        with held.env, held.env.suspend():
            staged = kernel_body(bound.to_code(helion.Config(**_config(32))))
        packets = kernel_body(bound.to_code(helion.Config(**_config(32))))
    assert ELEMENT in code, code
    assert PACKETS[torch.bfloat16] not in code, code
    assert staged == code
    assert PACKETS[torch.bfloat16] in packets, packets


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("form", FORMS)
def test_sums_of_duplicate_rows(form: str) -> None:
    fn, dtype, size, _, _, config = FORMS[form]
    # Three rows for each row of the table, the last tile is partial. Each eight
    # columns hold 0 to 7 in an order of their own. A whole number of 128ths is taken off
    # them, of 8ths in the 16-bit types, so that the sums are exact in every order.
    rows, columns = (
        torch.arange(15, device=DEVICE)[:, None],
        torch.arange(size, device=DEVICE),
    )
    ids = rows[:, 0] % 5
    odd = 2 * ((rows + rows // 8 + columns // 64) % 4) + 1
    x = ((columns * odd + columns // 8 + rows) % 8).to(dtype)
    expected = (x - x.sum(1, keepdim=True) / 128).view(3, 5, size).sum(0)
    out = torch.zeros(5, size, dtype=dtype, device=DEVICE)
    if fn is not _into_rows:
        out = out.view(-1)
    if fn is _into_tile:
        expected = x[:5]
        x = expected.reshape(-1)
    kernel = helion.kernel(fn, backend="cute", static_shapes=True)
    code, result = code_and_output(kernel, (ids, x, out), **config)
    if torch.cuda.get_device_capability() >= (9, 0):
        assert PACKETS[dtype] in code, code
    torch.testing.assert_close(result.view(5, size), expected, rtol=0, atol=0)
