"""An unrolled row computes each value in one sweep and stores it where it dies."""

from __future__ import annotations

import ast
import re
import textwrap

import pytest
import torch

import helion
from helion._compiler.cute.carry_unrolled_sweeps import carry_unrolled_sweeps
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = pytest.mark.cpu_only

_SWEEPS = """
s1 = cutlass.Float32(0)
for lane in cutlass.range_constexpr(24):
    i = base + cutlass.Int32(lane)
    x = load(xs)
    s1 = s1 + x * x
r1 = cute.math.rsqrt(cute.arch.warp_reduction_sum(s1))
s2 = cutlass.Float32(0)
for lane in cutlass.range_constexpr(24):
    i = base + cutlass.Int32(lane)
    x = load(xs)
    a = x * r1
    y = load(ys)
    b = a + y
    s2 = s2 + b * b
r2 = cute.math.rsqrt(cute.arch.warp_reduction_sum(s2))
for lane in cutlass.range_constexpr(24):
    i = base + cutlass.Int32(lane)
    x = load(xs)
    a = x * r1
    store(out0, a)
    y = load(ys)
    b = a + y
    c = b * r2
    store(out1, c)
"""
_TENSORS = ("xs", "ys", "ps", "out0", "out1")
_LANES = "for lane in cutlass.range_constexpr(24):"


def _spelled(source: str, elements: tuple[str, ...] = ()) -> str:
    """``source`` with its accesses spelled as ``persistent_branch_vec``'s
    packets, or as the single elements they replace (``elements``)."""

    def load(match: re.Match[str]) -> str:
        pointer = f"{match[1]}.iterator + i"
        if match[1] in elements:
            return f"({pointer}).load()"
        head = "_helion_persistent_branch_vec_load(1, 4, 'cutlass.Uint32', ''"
        return f"{head}, {pointer}, ({pointer}).load())"

    def store(match: re.Match[str]) -> str:
        pointer = f"{match[1]}.iterator + i"
        if match[1] in elements:
            return f"({pointer}).store({match[2]})"
        head = "_helion_persistent_branch_vec_store(1, 4, 'cutlass.Float32'"
        return f"{head}, {pointer}, {match[2]}, None)"

    source = re.sub(r"\bload\((\w+)\)", load, source)
    source = re.sub(r"\bstore\((\w+), (\w+)\)", store, source)
    return ast.unparse(ast.parse(source))


def _carried(
    source: str,
    *aliased: frozenset[str],
    held: bool = True,
    elements: tuple[str, ...] = (),
    renames: dict[str, str] | None = None,
) -> str:
    body = ast.parse(_spelled(source, elements)).body
    pairs = {frozenset((p, q)) for p in _TENSORS for q in _TENSORS if p != q}
    carry_unrolled_sweeps(
        body,
        held=lambda loop: held,
        tensors=_TENSORS,
        disjoint=pairs - set(aliased),
        strides={},
        renames=renames or {},
    )
    return ast.unparse(body)


def test_each_value_is_computed_once_and_stored_where_it_dies() -> None:
    assert _carried(_SWEEPS) == _spelled(
        """
s1 = cutlass.Float32(0)
_swept_x = []
for lane in cutlass.range_constexpr(24):
    i = base + cutlass.Int32(lane)
    x = load(xs)
    _swept_x.append(x)
    s1 = s1 + x * x
r1 = cute.math.rsqrt(cute.arch.warp_reduction_sum(s1))
s2 = cutlass.Float32(0)
_swept_b = []
for lane in cutlass.range_constexpr(24):
    x = _swept_x[lane]
    i = base + cutlass.Int32(lane)
    a = x * r1
    y = load(ys)
    b = a + y
    _swept_b.append(b)
    s2 = s2 + b * b
    store(out0, a)
r2 = cute.math.rsqrt(cute.arch.warp_reduction_sum(s2))
for lane in cutlass.range_constexpr(24):
    b = _swept_b[lane]
    i = base + cutlass.Int32(lane)
    c = b * r2
    store(out1, c)
"""
    )


def test_a_store_moves_with_its_guard() -> None:
    guarded = _SWEEPS.replace(
        "    store(out0, a)", "    if i < n:\n        store(out0, a)"
    )
    first, last = _carried(guarded).rsplit(_LANES, 1)
    assert "if i < n:" in first and "out0" in first and "out0" not in last
    # Not where the guard reads an element, which may have changed.
    guarded = f"buf = cute.make_rmem_tensor(8, cutlass.Float32)\n{guarded}"
    guarded = guarded.replace("if i < n:", "if buf[i]:")
    assert "out0" not in _carried(guarded).rsplit(_LANES, 1)[0]


_SHARED = "d = a * y; e = d + b; store(out0, e); store(ps, a)"


@pytest.mark.parametrize(
    ("lanes", "last", "moves"),
    [
        (24, "store(out0, a); c = b * r2", True),
        (16, "store(out0, a); c = b * r2", False),
        # Two values that their stores alone read there.
        (16, "store(out0, a); store(ps, y); c = b * r2", True),
        # One such value beside one that ``c`` reads too, and beside a value that
        # is no lane's.
        (16, "d = a * y; store(out0, d); c = b * r2 * y", False),
        (16, "d = a * r1; store(out0, d); c = b * r2", False),
        # ``c`` reads ``d``, which moves with the store: it takes the place of
        # ``b`` there, or of ``a``, ``y`` and ``b``.
        (24, "d = a * a; e = d + b; store(out0, e); c = (d - a) * r2", False),
        (16, "d = a * y; e = d + b; store(out0, e); c = d * r2", True),
        # With ``d`` the last sweep reads neither ``a`` nor ``y``, so the store of
        # ``a`` moves too.  Only the two together free enough.
        (16, f"{_SHARED}; tail = d * d; c = x * r2", True),
        (16, f"{_SHARED}; c = d * x * r2", True),
        # The last sweep reads ``a`` for a value of the code after it.
        (24, "store(out0, a); tail = a + r2; c = b * r2", False),
        # Nor does the store of ``a`` follow one that moves.
        (24, "store(out0, a); store(ps, y); tail = a + r2; c = b * r2", False),
    ],
)
def test_stores_move_where_they_free_enough_registers(
    lanes: int, last: str, moves: bool
) -> None:
    source = _SWEEPS.replace("    store(out0, a)\n", "").replace("c = b * r2", last)
    if "tail" in last:
        source += "last = tail\n"
    code = _carried(source.replace("constexpr(24)", f"constexpr({lanes})"))
    first, final = code.rsplit(_LANES.replace("24", str(lanes)), 1)
    assert ("out0" in first, "out0" in final) == (moves, not moves)
    assert ("ps" in first) is ("store(ps" in last)
    made, filled, read = (
        set(re.findall(rf"_swept_\w+(?={use})", code))
        for use in (r" = \[\]", r"\.append\(", r"\[")
    )
    assert made == filled == read >= {"_swept_x"}


def test_what_stays_in_the_last_sweep() -> None:
    last = "for lane in cutlass.range_constexpr(24):"
    # out0 may hold ys, which another lane still loads after the store.
    source = _carried(_SWEEPS, frozenset(("out0", "ys")))
    assert "out0" not in source.rsplit(last, 1)[0]
    # The last sweep reads ``a`` for c as well: storing it there costs nothing.
    source = _carried(_SWEEPS.replace("c = b * r2", "c = a * r2"))
    assert "out0" not in source.rsplit(last, 1)[0]
    # Two stores to one tensor keep their order.
    source = _carried(_SWEEPS.replace("out1", "out0"))
    assert "out0" not in source.rsplit(last, 1)[0]


def test_what_is_computed_again() -> None:
    # A write between the sweeps that may reach xs.
    loads = "vec_load(1, 4, 'cutlass.Uint32', '', xs"
    write = "(out1.iterator + 0).store(r1)\ns2 = cutlass.Float32(0)"
    written = _SWEEPS.replace("s2 = cutlass.Float32(0)", write)
    assert _carried(written).count(loads) == 1
    source = _carried(written, frozenset(("out1", "xs")))
    assert source.count(loads) == 3
    # A name of two values, and a policy that loads again.
    renamed = _SWEEPS.replace("x = load(xs)\n    s1", "x = r0\n    s1")
    assert "_swept_x" not in _carried(renamed)
    assert _carried(_SWEEPS, held=False) == _spelled(_SWEEPS)


def test_single_elements_stay_where_a_later_pass_packs_them() -> None:
    # ``vectorize_affine_tile_lanes`` tests a packet's alignment at run time
    # and traces both arms, which would each fill a list.  The sweeps that
    # load ys hand nothing on, the one of xs alone does.
    source = _carried(_SWEEPS, elements=("ys",))
    assert "_swept_x.append(x)" in source and "_swept_b" not in source
    assert source.count("(ys.iterator + i).load()") == 2
    # An element store stays in the last sweep.
    source = _carried(_SWEEPS, elements=("out0",))
    assert "_swept_b" in source
    assert source.index("(out0.iterator + i).store(a)") > source.rindex("for lane")
    # Lanes in chunks of two, 64 apart, hand values on, and so does a row whose
    # padding is masked by chunks: that pass would pack them too, but computing
    # each value once is worth as much.
    row = _SWEEPS.replace("lane", "synthetic_lane_1")
    index = "Int32(synthetic_lane_1 // 2 * 64 + synthetic_lane_1 % 2)"
    chunks = row.replace("Int32(synthetic_lane_1)", index)
    assert "_swept_b" in _carried(chunks, elements=("ys",))
    mask = "mask_1 = base + cutlass.Int32(synthetic_lane_1 // 4 * 128) < 96"
    padded = row.replace("    x =", f"    {mask}\n    x =")
    assert "_swept_b" in _carried(padded, elements=("ys",))
    # The row's index and mask decide, not a division of the lane beside them.
    side = row.replace("    x =", "    side = synthetic_lane_1 // 1\n    x =")
    assert "_swept_b" not in _carried(side, elements=("ys",))
    # An address that selects inline still counts as a packet, and hands nothing
    # on; an index bound to a select is no packet of that pass.
    chosen = _SWEEPS.replace("load(ys)", "(ys.iterator + (i if m else 0)).load()")
    assert "_swept_b" not in _carried(chosen)
    chosen = _SWEEPS.replace("    y = load(ys)", "    j = i if m else 0\n    y = q")
    assert "_swept_b" in _carried(chosen.replace("= q", "= (ys.iterator + j).load()"))


def test_a_value_moves_with_its_store_only_where_its_readers_find_it() -> None:
    # The last sweep loads ys by elements, so it hands nothing on: ``a``,
    # which ``c`` reads too, stays there with its store.
    source = _SWEEPS.replace("c = b * r2", "c = a * y").replace("b = a + y\n    c", "c")
    source = source.replace("store(out0, a)", "store(out0, a)\n    d = a + r2")
    last = _carried(source, elements=("ys",)).rsplit("for lane", 1)[1]
    assert last.index("a = x * r1") < last.index("c = a * y")
    # Sweeps that hand values on let it move: the list serves the reader.
    first, last = _carried(source.replace("load(ys)", "load(xs)")).rsplit("for lane", 1)
    assert "out0" in first and "a = _swept_a[lane]" in last


def test_an_address_moves_behind_the_values_it_reads() -> None:
    # out0's address comes from a load of the last sweep.
    source = _SWEEPS.replace(
        "    store(out0, a)", "    p = load(ps)\n    j = p + i\n    put(a)"
    )
    source = source.replace("put(a)", "(out0.iterator + j).store(a)")
    code = _carried(source)
    second = code.split("for lane in cutlass.range_constexpr(24):")[2]
    p, j, stored = (second.index(text) for text in ("p = ", "j = ", ".store(a)"))
    assert p < j < stored
    # Nothing reads either in the last sweep.
    assert "_swept_p" not in code


def test_the_parts_of_a_cat_stay_loads() -> None:
    # Each keeps a register of its own in the fuser's cache.
    parts = _SWEEPS.replace("x = load(xs)", "p = load(xs)\n    x = p if i < n else y")
    parts = parts.replace("    p = load", "    y = load(ys)\n    p = load")
    assert _carried(parts) == _spelled(parts)
    # A select of a load or a constant is no merge.
    masked = _SWEEPS.replace("x = load(xs)", "p = load(xs)\n    x = p if i < n else 0")
    assert "_swept_b" in _carried(masked)


def test_an_address_of_two_values_keeps_its_store() -> None:
    # ``k`` names one address in the second sweep and another in the last.
    source = _SWEEPS.replace("    y = load(ys)", "    k = i\n    y = load(ys)", 1)
    source = source.replace("    store(out0, a)", "    k = i + 1\n    store(out0, a)")
    source = _spelled(source).replace("out0.iterator + i", "out0.iterator + k")
    first, last = _carried(source).rsplit("for lane", 1)
    assert "out0" not in first and last.index("k = i + 1") < last.index("out0")


def test_a_pointer_in_a_name_reads_any_tensor() -> None:
    # The stores of the last sweep may reach what it loads in a later lane.
    source = _SWEEPS.replace(
        "x = load(xs)", "j = i if m else 0\n    x = (p + j).load()"
    )
    assert _carried(source).count("(p + j).load()") == 3
    # Without the load there, the two others hold one value.
    first, last = source.rsplit("    x = (p + j).load()\n", 1)
    source = first + last.replace("a = x * r1", "a = r1")
    assert _carried(source).count("(p + j).load()") == 1


@pytest.mark.parametrize(
    ("first", "between", "last", "renames"),
    [
        # A second sweep that reads what the first one's last lane left.
        ("t = cutlass.Float32(lane)\n    v = t * t", "", "v = t * t", {}),
        # A store that the next lane loads.
        ("v = load(xs)", "", "v = load(xs)\n    (xs.iterator + 1).store(v)", {}),
        ("(xs.iterator + 1).store(s)\n    v = load(xs)", "", "v = load(xs)", {}),
        # A pointer in a name: the tensor in its offset is not what it loads.
        (
            "v = (p + ys.layout.stride[0]).load()",
            "(xs.iterator + 1).store(s)",
            "v = (p + ys.layout.stride[0]).load()",
            {},
        ),
        # Two names of one variable.
        ("v = bias + lane", "acc = bias + 1", "v = bias + lane", {"acc": "bias"}),
        # A tensor's name that is bound to another tensor under such a name.
        (
            "v = load(xs)",
            "zs = xs\n(ys.iterator + 1).store(s)",
            "v = load(xs)",
            {"zs": "ys"},
        ),
        # A list that each lane makes anew.
        ("a = []\n    a.append(s)\n    v = a[0]", "", "a = []\n    v = r", {}),
        (
            "a = [0] * 4\n    a.append(s)\n    v = a[4]",
            "",
            "a = [0] * 4\n    a.append(r)\n    v = a[4]",
            {},
        ),
    ],
)
def test_a_value_that_changes_between_its_sweeps_is_computed_again(
    first: str, between: str, last: str, renames: dict[str, str]
) -> None:
    source = f"""
{_LANES}
    i = base + lane
    {first}
    s = s + v
{between}
{_LANES}
    i = base + lane
    {last}
    store(out0, v)
"""
    assert _carried(source, renames=renames) == _spelled(source)


_BUF = "buf = cute.make_rmem_tensor(8, cutlass.Float32)"
_WRITE = "(xs.iterator + 1).store(s)"


@pytest.mark.parametrize(
    ("setup", "element", "change"),
    [
        # Of a register fragment written under another name.
        (f"{_BUF}\nq = buf", "buf[lane]", "q[0] = s"),
        # Of a list that grows, its length too, under another name too.
        ("vals = [s]", "vals[-1]", "vals.append(s)"),
        ("vals = [s]", "cutlass.Float32(len(vals))", "vals.append(s)"),
        ("vals = [s]\nmore = vals", "max(more)", "vals.append(s)"),
        ("vals = [s]\nmore = (vals,)[0]", "max(more)", "vals.append(s)"),
        ("vals = [s]\nfor more in (vals,):\n    pass", "max(more)", "vals.append(s)"),
        ("", "max(more)", "more.append(s)"),
        # A field of an element.
        ("views = [xs]", "cutlass.Float32(views[-1].shape[0])", "views.append(ys)"),
        (
            "views = [xs]",
            "cutlass.Float32(views[-1].layout.stride[0])",
            "views.append(ys)",
        ),
        (
            "views = [xs]",
            "cutlass.Float32(len(views[-1].shape))",
            "views.append(ys)",
        ),
        # Of a kernel tensor, or of what may be a view of one.
        ("", "xs[lane]", _WRITE),
        ("", "max(xs)", _WRITE),
        ("", "operator.getitem(view, lane)", _WRITE),
        ("", "view[lane]", _WRITE),
        ("", "max(xs, ys)[lane]", _WRITE),
        (_BUF, "(buf if m else xs)[lane]", _WRITE),
    ],
)
# (each with its bindings below a compound statement too)
@pytest.mark.parametrize("nested", [False, True])
def test_an_element_that_may_change_is_read_again(
    setup: str, element: str, change: str, nested: bool
) -> None:
    source = _spelled(
        f"""
{setup}
{_LANES}
    i = base + lane
    v = {element}
    s = s + v
{change}
{_LANES}
    i = base + lane
    v = {element}
    store(out0, v)
"""
    )
    if nested:
        source = ast.unparse(ast.parse("if m:\n" + textwrap.indent(source, "    ")))
    assert _carried(source) == source


@pytest.mark.parametrize(
    ("setup", "pointer"),
    [
        ("p = buf.iterator", "p"),
        ("", "buf.iterator"),
        # The name of a tensor that the body binds to the fragment.
        ("xs = buf\np = xs.iterator", "p"),
        ("xs = buf", "xs.iterator"),
    ],
)
def test_a_pointer_into_a_fragment_reads_what_it_holds(
    setup: str, pointer: str
) -> None:
    # (written under its other name, and no store in the last sweep, which
    # could reach what the pointer reads)
    source = f"""
buf = same = cute.make_rmem_tensor(8, cutlass.Float32)
{setup}
{_LANES}
    v = ({pointer} + 0).load()
    s = s + v
same[0] = s
{_LANES}
    v = ({pointer} + 0).load()
    t = t + v
"""
    assert _carried(source) == _spelled(source)


def test_a_thread_coordinate_is_a_value() -> None:
    source = _SWEEPS.replace("base", "cute.arch.thread_idx()[0]")
    assert _carried(source) == _carried(_SWEEPS).replace(
        "base", "cute.arch.thread_idx()[0]"
    )


def test_registers_are_no_memory() -> None:
    written = _SWEEPS.replace("s2 = cut", "buf[0] = r1\ns2 = cut")
    # What is bound to a new fragment alone holds no element of xs ...
    assert "x = _swept_x[lane]" in _carried(f"{_BUF}\n{written}")
    # ... but any other name may, and so may another name of one variable.
    assert "_swept_x" not in _carried(written)
    renames = {"buf_next": "buf"}
    source = f"{_BUF}\nbuf_next = view\n{written}"
    assert "_swept_x" not in _carried(source, renames=renames)
    # A target that takes an element of a list holds what the element is.
    for bound in ("buf, = [xs]", "for buf in [xs]:\n    pass"):
        assert "_swept_x" not in _carried(f"{bound}\n{written}")
    # A store does not pass a read of what may be a view of its tensor.
    viewed = _SWEEPS.replace("c = b * r2", "c = b * r2 + buf[i]")
    first, _last = _carried(f"{_BUF}\n{viewed}").rsplit(_LANES, 1)
    assert "out0" in first
    first, _last = _carried(viewed).rsplit(_LANES, 1)
    assert "out0" not in first


@pytest.mark.parametrize(
    ("value", "stored", "moves"),
    [("vals[3]", "x * v", False), ("r0", "x * vals[3]", False), ("r0", "x * v", True)],
)
def test_a_store_stays_behind_the_appends_that_fill_the_list_it_reads(
    value: str, stored: str, moves: bool
) -> None:
    source = _spelled(
        f"""
vals = []
{_LANES}
    i = base + lane
    x = load(xs)
    vals.append(x * x)
{_LANES}
    i = base + lane
    x = load(xs)
    v = {value}
    store(out0, v)
"""
    )
    source = source.replace("out0.iterator + i, v", f"out0.iterator + i, {stored}")
    # (``x`` alone is worth the move)
    assert ("out0" in _carried(source).split(_LANES)[1]) is moves


def test_a_value_all_lanes_share_outlives_its_sweep() -> None:
    # What the last lane of the first sweep left in ``k`` is every lane's
    # value; in ``x`` it is not.
    code = _carried(
        f"""
{_LANES}
    i = base + lane
    k = (ps.iterator + 0).load()
    x = load(xs)
    y = load(ys)
    s = s + x * k + y
r = cute.math.rsqrt(s)
{_LANES}
    i = base + lane
    y = load(ys)
    b = y * k + x * r
    store(out0, b)
"""
    )
    last = code.rsplit(_LANES, 1)[1]
    assert "k = _swept_k[lane]" in last and "y = _swept_y[lane]" in last
    assert "_swept_x" not in code


def test_an_update_of_its_own_element_reads_the_value_of_the_first_sweep() -> None:
    source = _spelled(
        f"""
{_LANES}
    i = base + lane
    x = load(xs)
    s = s + x
{_LANES}
    i = base + lane
    x = load(xs)
    c = x * s
    store(xs, c)
"""
    )
    source = source.replace("lane", "synthetic_lane_1").replace("Uint32", "Float32")
    assert "x = _swept_x[synthetic_lane_1]" in _carried(source)
    # The next lane's element is another matter.
    head, tail = source.rsplit("xs.iterator + i", 1)
    shifted = f"{head}xs.iterator + i + 1{tail}"
    assert _carried(shifted) == shifted
    # So is a store through a pointer in a name, whose offset names a tensor.
    pointer = f"{source}\n    (p + (ps.iterator + 0).load()).store(c)"
    assert _carried(pointer) == pointer
    # So are a store to an element, and a load that reads another one.
    element = f"{source}\n    ys[i + 1] = c"
    assert _carried(element, frozenset(("xs", "ys"))) == element
    head, tail = source.split(".load())", 1)
    both = f"{head}.load()) + xs[0]{tail}".replace(".load())\n", ".load()) + xs[0]\n")
    assert _carried(both) == both


@pytest.mark.parametrize("bounds", ["3, -1, -1", "1, 5", "0, 8, 2"])
def test_a_list_holds_the_lanes_from_zero_up(bounds: str) -> None:
    source = _SWEEPS.replace("range_constexpr(24)", f"range_constexpr({bounds})")
    assert _carried(source) == _spelled(source)


def test_a_name_that_a_statement_between_the_sweeps_reads_stays_bound() -> None:
    # ``a`` holds what it held ahead of the row until the last sweep, whose
    # store of it could move beside the last other read of ``x``.
    source = f"""
{_LANES}
    i = base + lane
    x = load(xs)
    s = s + x
r = cute.math.rsqrt(s)
{_LANES}
    i = base + lane
    x = load(xs)
    t = t + x * x
r2 = t + a
{_LANES}
    i = base + lane
    x = load(xs)
    a = x * r
    store(out0, a)
    store(out1, r2)
"""
    assert "a = x * r" in _carried(source).rsplit(_LANES, 1)[1]
    source = source.replace("r2 = t + a", "r2 = t")
    assert "a = x * r" not in _carried(source).rsplit(_LANES, 1)[1]


def test_rows_whose_sweeps_alternate() -> None:
    spelled = _spelled(_SWEEPS) + "\n"
    other = spelled.replace("range_constexpr(24)", "range_constexpr(2)")
    for name in ("s1", "s2", "r1", "r2", "x", "y", "a", "b", "c", "i"):
        other = re.sub(rf"\b{name}\b", f"{name}_z", other)
    first, second = (
        re.split(r"(?=^s2|^for lane.*\n.*\n.*\n.*r1)", text, flags=re.MULTILINE)
        for text in (spelled, other)
    )
    assert len(first) == len(second) > 1
    mixed = "".join(part for pair in zip(first, second, strict=True) for part in pair)
    source = _carried(mixed)
    for name in ("_swept_x", "_swept_b", "_swept_x_z", "_swept_b_z"):
        assert source.count(f"{name} = []") == 1, source


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_norms(
    x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, u: torch.Tensor, v: torch.Tensor
) -> None:
    for i in hl.tile(x.size(0)):
        a = x[i, :].to(torch.float32)
        a = a * torch.rsqrt((a * a).sum(-1))[:, None] * w[:]
        u[i, :] = a.to(u.dtype)
        b = a + y[i, :].to(torch.float32)
        v[i, :] = b * torch.rsqrt((b * b).sum(-1))[:, None]


def _norm_args(device: str = "cpu", width: int = 256) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(0)
    x, y = (torch.randn(512, width, device=device).bfloat16() for _ in range(2))
    w = torch.randn(width, device=device)
    return x, y, w, torch.empty_like(x), torch.empty(512, width, device=device)


_HELD = helion.Config(
    block_sizes=[4],
    num_threads=[4, 32],
    reduction_loops=[None],
    cute_vector_widths=[8, 1],
    cute_reduction_reloads=["register"],
)


def test_two_chained_norms_load_once_and_store_the_first_beside_the_second() -> None:
    # 24 elements a thread, in three packets.
    code = cpu_bind(_two_norms, _norm_args(width=768)).to_code(_HELD)
    for operand in ("x", "y", "w"):
        assert code.count(f"({operand}.iterator") == 3
    first, second = (code.index(f"_vec({out}.iterator") for out in "uv")
    assert first < code.rindex("warp_reduction_sum(") < second
    # The products still pair: the lists hold what a pair's operands read.
    assert "mul_packed_f32x2" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _norm_and_residual(
    x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, u: torch.Tensor, v: torch.Tensor
) -> None:
    for i in hl.tile(x.size(0)):
        a = x[i, :].to(torch.float32)
        a = a * torch.rsqrt((a * a).sum(-1))[:, None]
        u[i, :] = a.to(u.dtype)
        v[i, :] = (a + y[i, :]) * w[:] * (a * a).amax(-1)[:, None]


def test_a_product_that_a_later_sweep_adds_stays_unpaired() -> None:
    # The last sweep reads ``a = x * r`` under its own name and adds y to it,
    # which contracts the two: packed, the product would round on its own.
    code = cpu_bind(_norm_and_residual, _norm_args()).to_code(_HELD)
    lists = re.findall(r"_swept_(\w+) = \[\]", code)
    (value,) = [name for name in lists if f" = {name} + " in code]
    assert f"    {value} = _swept_{value}[" in code
    assert re.search(rf"^ +{value} = v_\d+ \* v_\d+$", code, re.MULTILINE), code
    # The product of the sum still pairs.
    assert "mul_packed_f32x2" in code.split(f"    {value} = _swept_{value}[")[1]


def _outputs(
    fn: helion.Kernel, args: tuple[torch.Tensor, ...], **knobs: object
) -> tuple[torch.Tensor, torch.Tensor]:
    x, y, w, u, v = args
    out = torch.empty_like(u), torch.empty_like(v)
    config = helion.Config(**{**_HELD.config, **knobs})
    helion.kernel(fn.fn, backend="cute", static_shapes=True, config=config)(
        x, y, w, *out
    )
    return out


def _same_bits(left: torch.Tensor, right: torch.Tensor) -> bool:
    bits = torch.int16 if left.dtype.itemsize == 2 else torch.int32
    return torch.equal(left.view(bits), right.view(bits))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_two_chained_norms_match_eager_and_pairs_keep_every_bit() -> None:
    args = _norm_args("cuda", width=768)
    x, y, w = args[:3]
    u, v = _outputs(_two_norms, args)
    a = x.float()
    a = a * torch.rsqrt((a * a).sum(-1, keepdim=True)) * w
    b = a + y.float()
    torch.testing.assert_close(u, a.bfloat16())
    torch.testing.assert_close(v, b * torch.rsqrt((b * b).sum(-1, keepdim=True)))
    if torch.cuda.get_device_capability() >= (10, 0):
        # Pairing is on by default there, and older devices have no such knob.
        unpaired = _outputs(_two_norms, args, cute_pair_lane_math=False)
        assert all(map(_same_bits, (u, v), unpaired))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@skipIfCudaCapabilityLessThan((10, 0))
def test_pairs_beside_a_product_a_later_sweep_adds_keep_every_bit() -> None:
    args = _norm_args("cuda")
    unpaired = _outputs(_norm_and_residual, args, cute_pair_lane_math=False)
    assert all(map(_same_bits, _outputs(_norm_and_residual, args), unpaired))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_by_a_normed_row(x: torch.Tensor, w: torch.Tensor, u: torch.Tensor) -> None:
    for i in hl.tile(x.size(0)):
        a = w[:].to(torch.float32)
        a = a * torch.rsqrt((a * a).sum(-1))
        a = a * torch.rsqrt((a * a * a).sum(-1))
        u[i, :] = x[i, :] * a[None, :]


def test_a_row_all_tile_lanes_share_leaves_their_loop_with_its_lists() -> None:
    args = torch.empty(512, 256), torch.empty(256), torch.empty(512, 256)
    config = helion.Config(**{**_HELD.config, "num_threads": [1, 32]})
    code = cpu_bind(_scaled_by_a_normed_row, args).to_code(config)
    lanes = code.index("for lane_0 in range(4):")
    assert code.index("_swept_") < lanes and code.rindex("warp_reduction_sum(") < lanes


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_norms_of_flat_runs(
    x: torch.Tensor, y: torch.Tensor, u: torch.Tensor, v: torch.Tensor
) -> None:
    for i in hl.tile(x.size(0)):
        rdim = x[i, :].size(1)
        index = 16 * i.index[:, None] + 8192 * (hl.arange(rdim) // 16)
        a = x[i, :].to(torch.float32)
        a = a * torch.rsqrt((a * a).sum(-1))[:, None]
        u[i, :] = a.to(u.dtype)
        b = a + y[index + hl.arange(rdim) % 16].to(torch.float32)
        v[i, :] = b * torch.rsqrt((b * b).sum(-1))[:, None]


def test_a_sweep_that_reads_a_list_still_packs_its_elements() -> None:
    x, y, _w, u, v = _norm_args()
    bound = cpu_bind(_two_norms_of_flat_runs, (x, y.view(-1), u, v))
    code = bound.to_code(_HELD)
    assert "_swept_v_7" in code
    assert "_helion_affine_load" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _permuted_rest(
    x: torch.Tensor, perm: torch.Tensor, u: torch.Tensor, v: torch.Tensor
) -> None:
    for i in hl.tile(x.size(0)):
        a = x[i, :].float()
        b = a - a.sum(-1)[:, None] * 0.125
        u[i, :] = a * (b * b).sum(-1)[:, None]
        v[i, perm[0, :] + perm[1, :]] = b


def _permuted_args(device: str = "cpu") -> tuple[torch.Tensor, ...]:
    x, _y, _w, _u, v = _norm_args(device, width=768)
    perm = torch.stack([torch.randperm(768), torch.zeros(768).long()]).int()
    return x, perm.to(device), torch.empty_like(v), v


def test_a_store_at_loaded_indices_moves() -> None:
    code = cpu_bind(_permuted_rest, _permuted_args()).to_code(_HELD)
    assert code.count("(v.iterator") == 1
    assert code.index("(v.iterator") < code.rindex("warp_reduction_sum(")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_store_at_loaded_indices_matches_eager() -> None:
    x, perm, u, v = _permuted_args("cuda")
    helion.kernel(_permuted_rest.fn, backend="cute", static_shapes=True, config=_HELD)(
        x, perm, u, v
    )
    a = x.float()
    b = a - a.sum(-1, keepdim=True) * 0.125
    torch.testing.assert_close(u, a * (b * b).sum(-1, keepdim=True))
    torch.testing.assert_close(v[:, perm[0].long()], b)
