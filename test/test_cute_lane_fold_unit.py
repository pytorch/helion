"""Pure-AST unit tests for ``fold_lane_reductions``' read analysis: the names a
lane statement reads before it defines them decide which statements the
fold's per-lane slice keeps.  These run the pass on parsed ASTs, no CUDA."""

from __future__ import annotations

import ast
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

from helion import exc
from helion._compiler.cute.fold_lane_reductions import _exposed_reads
from helion._compiler.cute.fold_lane_reductions import fold_lane_reductions
from helion._compiler.cute.fold_lane_reductions import fold_site_key
from helion._compiler.cute.hoist_loop_invariant_recip import hoist_loop_invariant_recips

pytestmark = pytest.mark.cpu_only


def _statement(source: str) -> ast.stmt:
    (statement,) = ast.parse(textwrap.dedent(source)).body
    return statement


@pytest.mark.parametrize(
    ("source", "exposed"),
    [
        # One block of an ``if`` assigns ``tmp``; the other reads the value it
        # had before the ``if``.
        (
            """
            if c:
                tmp = 0
            else:
                acc = acc + tmp
            """,
            {"c", "acc", "tmp"},
        ),
        # A name both blocks assign is defined after the ``if``; one only
        # one block assigns is not.
        (
            """
            for i in steps:
                if c:
                    x = 1
                    y = 1
                else:
                    x = 2
                z = x + y
            """,
            {"steps", "c", "y"},
        ),
        # A ``for`` loop over a ``range`` that may be empty, like a
        # ``while``, may run its body no time: what it assigns is not
        # defined after it; a V-loop's ``range_constexpr(16)`` runs.
        (
            """
            for i in steps:
                for j in range(n):
                    w = 1
                for k in cutlass.range_constexpr(16):
                    q = k
                u = w + q
            """,
            {"steps", "range", "n", "cutlass", "w"},
        ),
        # A loop's own ``continue`` may skip the rest of its body.
        (
            """
            for i in steps:
                for j in range(2):
                    if c:
                        continue
                    w = 1
                u = w
            """,
            {"steps", "range", "c", "w"},
        ),
        # A ``while`` body may run no time: what it assigns is not defined
        # in its ``else`` or after it.
        (
            """
            for i in steps:
                while c:
                    w = 1
                else:
                    v = w
                u = w
            """,
            {"steps", "c", "w"},
        ),
    ],
)
def test_exposed_reads_keep_what_a_block_may_not_define(
    source: str, exposed: set[str]
) -> None:
    assert _exposed_reads(_statement(source)) == exposed


def _fold(source: str, *, fast_math: bool = False) -> list[ast.stmt]:
    """``fold_lane_reductions`` on ``source``, every warp reduction a site."""
    body = ast.parse(textwrap.dedent(source)).body
    if fast_math:
        body = hoist_loop_invariant_recips(body, fast_math=True)
    calls = [
        node
        for node in ast.walk(body[0])
        if isinstance(node, ast.Call)
        and ast.unparse(node.func)
        in ("cute.arch.warp_reduction_sum", "cute.arch.warp_reduction_max")
    ]
    names = iter(range(1, 100))
    return fold_lane_reductions(
        body,
        {"lane_1": {fold_site_key(call) for call in calls}},
        lambda name: f"{name}{next(names)}",
    )


def _pair_source(
    *, fast_math: bool = False, doubled: bool = False, rebound: bool = False
) -> str:
    frame = "top + top" if doubled else "cute.math.max(lowest, top, propagate_nan=True)"
    term = (
        "cute.math.exp2(cutlass.Float32(shift) * 1.4426950408889634)"
        if fast_math
        else "cute.math.exp(shift)"
    )
    return f"""
for tile_offset_1 in range(1):
    for lane_1 in cutlass.range_constexpr(2):
        packet = x[lane_1]
        acc = cutlass.Float32(float('-inf'))
        for v in cutlass.range_constexpr(4):
            acc = cute.arch.fmax(acc, packet[v], nan=True)
        top = cute.arch.warp_reduction_max(acc)
        frame = {frame}
        {"packet = y[lane_1]" if rebound else ""}
        total = cutlass.Float32(0)
        for v in cutlass.range_constexpr(4):
            shift = packet[v] - frame
            total = total + {term}
        result = cute.arch.warp_reduction_sum(total)
"""


def test_pair_cache_reads_preserve_expression_grouping() -> None:
    def folds(grouped: bool) -> bool:
        value = "(packet[j] + 1000.0)" if grouped else "packet[j] + 1000.0"
        source = (
            _pair_source()
            .replace(
                "for v in",
                "cache = cute.make_rmem_tensor((4,), cutlass.Float32)\n"
                "        for j in",
                1,
            )
            .replace(
                "acc = cute.arch.fmax(acc, packet[v]",
                "cache[j] = packet[j] + 1000.0\n"
                f"            acc = cute.arch.fmax(acc, {value} * j",
            )
            .replace("packet[v] - frame", "cache[v] * v - frame")
        )
        code = ast.unparse(ast.fix_missing_locations(ast.Module(_fold(source), [])))
        return "_pair_root" in code

    assert not folds(False)
    assert folds(True)


def test_pair_rejects_a_loop_variable_shadowing_an_outer_value() -> None:
    # The maximum subtracts a lane scalar, the sum an element position.
    source = (
        _pair_source()
        .replace("for v in", "v = 1000 + lane_1\n        for j in", 1)
        .replace("packet[v]", "packet[j] - v", 1)
        .replace("packet[v] - frame", "packet[v] - v - frame")
    )
    code = ast.unparse(ast.fix_missing_locations(ast.Module(_fold(source), [])))
    assert "_pair_root" not in code


@pytest.mark.parametrize("fast_math", [False, True])
@pytest.mark.parametrize(
    "doubled,rebound,observe",
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, False, True),
    ],
)
def test_online_pair_extreme_frames(
    fast_math: bool, doubled: bool, rebound: bool, observe: bool
) -> None:
    """Execute two packets of a single thread. Shuffles are identities."""
    source = _pair_source(fast_math=fast_math, doubled=doubled, rebound=rebound)
    if observe:
        # The final shift must still use the global frame, including its floor.
        source += "    observed[0] = shift\n"
    body = _fold(source, fast_math=fast_math)
    module = ast.fix_missing_locations(ast.Module(body, []))
    code = compile(module, "<online pair>", "exec")
    arch = SimpleNamespace(
        warp_reduction_max=lambda x: x,
        warp_reduction_sum=lambda x: x,
        fmax=lambda x, y, **kwargs: np.maximum(x, y),
    )
    math = SimpleNamespace(
        max=lambda x, y, **kwargs: np.maximum(x, y),
        exp=np.exp,
        exp2=np.exp2,
    )
    for low, high, floor in (
        (-np.inf, -np.inf, -np.inf),
        (-np.inf, -np.inf, 0.0),
        (-np.inf, -1e4, -np.inf),
        (-1000, 0, 0),
        (-100, 0, -np.inf),
        (-1e10, 0, -np.inf),
        (-3e38, 0, -np.inf),
        (0, 0, 2),
        (1, 1, np.inf),
        (1, np.inf, 0.0),
    ):
        x = np.array([[low] * 4, [high] * 4], dtype=np.float32)
        y = np.zeros_like(x)
        observed = np.empty(1, dtype=np.float32)
        namespace = {
            "x": x,
            "y": y,
            "observed": observed,
            "lowest": np.float32(floor),
            "cutlass": SimpleNamespace(Float32=np.float32, range_constexpr=range),
            "cute": SimpleNamespace(arch=arch, math=math),
        }
        with np.errstate(all="ignore"):
            exec(code, namespace)
            top = x.max()
            center = top + top if doubled else np.maximum(np.float32(floor), top)
            expected = np.exp((y if rebound else x) - center).sum()
            if observe:
                np.testing.assert_equal(observed[0], x[-1, -1] - center)
        np.testing.assert_allclose(namespace["result"], expected, rtol=1e-6)
    assert ("_pair_root" in ast.unparse(module)) == (
        not (doubled or rebound or observe)
    )


@pytest.mark.parametrize(
    "old,new",
    [
        # The same operand spelling at a different index or over a shorter range.
        ("packet[v]", "packet[0]"),
        ("range_constexpr(4)", "range_constexpr(2)"),
        ("shift = packet[v]", "v = 0\n            shift = packet[v]"),
        # A packet overwritten before the max site.
        ("top = ", "packet = y[lane_1]\n        top = "),
        # Arithmetic and lossy casts can lower the bound, including in
        # the reduction statement itself.
        ("top = ", "acc = acc + acc\n        top = "),
        ("top = ", "top = 2.0 * "),
        ("warp_reduction_max(acc)", "warp_reduction_max(cutlass.Float16(acc))"),
        ("result = ", "total = total + packet[0]\n        result = "),
    ],
)
def test_pair_needs_the_same_elements_and_unmodified_accumulators(
    old: str, new: str
) -> None:
    source = _pair_source()
    assert old in source
    code = ast.unparse(ast.Module(_fold(source.replace(old, new, 1)), []))
    assert "_pair_root" not in code
    assert code.count("cute.arch.warp_reduction_max(") == 1
    assert code.count("cute.arch.warp_reduction_sum(") == 1


@pytest.mark.parametrize(
    "max_body,sum_body",
    [
        # A read before assignment sees the last value from the max loop.
        ("value = packet[v]", "shift = value - frame\nvalue = packet[v]"),
        # Multiple definitions in each loop cannot match by name.
        (
            "value = packet[v]\nvalue = packet[v]",
            "value = packet[v]\nvalue = y[lane_1][v]\nshift = value - frame",
        ),
    ],
)
def test_pair_requires_reaching_definitions_for_loop_locals(
    max_body: str, sum_body: str
) -> None:
    source = (
        _pair_source()
        .replace(
            "acc = cute.arch.fmax(acc, packet[v], nan=True)",
            max_body.replace("\n", "\n            ")
            + "\n            acc = cute.arch.fmax(acc, value, nan=True)",
        )
        .replace("shift = packet[v] - frame", sum_body.replace("\n", "\n            "))
    )
    code = ast.unparse(ast.Module(_fold(source), []))
    assert "_pair_root" not in code
    assert "shift = value - frame" in code


_TWO_SITES = """
for tile_offset_1 in range(0, 256, 128):
    x = cutlass.Float32(5)
    for lane_1 in cutlass.range_constexpr(2):
{earlier}        acc = cutlass.Float32(0)
{assignment}        acc = acc + x
        red = cute.arch.warp_reduction_sum(acc)
        acc2 = cutlass.Float32(0)
        acc2 = acc2 + x * x
        red2 = cute.arch.warp_reduction_sum(acc2)
"""


@pytest.mark.parametrize(
    ("earlier", "assignment"),
    [
        # ``x`` keeps the value it had before the lane loop on lane 0 and lane
        # 1's on later lanes; the two reductions' split lane loops would hand
        # lane 0 of the second loop the value the first loop's last lane left
        # (red2 = 2, not 26).
        ("", "        if lane_1 == 1:\n            x = cutlass.Float32(lane_1)\n"),
        # The same with an ``else`` that assigns another name.
        (
            "",
            (
                "        if lane_1 == 1:\n            x = cutlass.Float32(lane_1)\n"
                "        else:\n            y = cutlass.Float32(3)\n"
            ),
        ),
    ],
)
def test_a_value_assigned_on_some_paths_only_refuses_the_split_lane_loops(
    earlier: str, assignment: str
) -> None:
    with pytest.raises(exc.BackendUnsupported, match="earlier lane's value of x"):
        _fold(_TWO_SITES.format(earlier=earlier, assignment=assignment))


def test_a_value_each_lane_assigns_first_folds_with_the_assignment() -> None:
    # Each lane assigns ``x`` from its own lane index before the ``if``: the
    # fold keeps that assignment per lane, so each split loop that reads
    # ``x`` repeats it.
    (device_loop,) = _fold(
        _TWO_SITES.format(
            earlier="        x = cutlass.Float32(lane_1 + 5)\n",
            assignment="        if lane_1 == 1:\n            x = cutlass.Float32(lane_1)\n",
        )
    )
    assert isinstance(device_loop, ast.For)
    lane_loops = [stmt for stmt in device_loop.body if isinstance(stmt, ast.For)]
    assert len(lane_loops) == 2
    for lane_loop in lane_loops:
        assert ast.unparse(lane_loop.body[0]) == "x = cutlass.Float32(lane_1 + 5)"


# A lane body with an ``if`` of its own (a lane's guarded packets), which
# takes the analysis written for that form.
_REFUSED = """
for tile_offset_1 in range(0, 256, 128):
    for lane_1 in cutlass.range_constexpr(2):
        tmp = cutlass.Float32(lane_1 + 1)
        acc = cutlass.Float32(0)
        if lane_1 == 0:
            acc = acc + tmp
{form}
        red = cute.arch.warp_reduction_sum(acc)
"""


# One case per form the fold refuses to analyze in a lane body with an ``if``
# of its own: each runs a statement of the lane body other than once per lane
# (or once per trip of a V-loop), outside the blocks of a top-level ``if``.
@pytest.mark.parametrize(
    ("form", "problem"),
    [
        (
            "        while acc < tmp:\n            acc = acc + cutlass.Float32(1)",
            "a while loop",
        ),
        # A loop of a run-time extent may run no time.
        (
            "        for i in range(lane_1):\n            acc = acc + tmp",
            "a loop that may not run its whole range",
        ),
        # The empty ``range(0)`` left lane 1's ``tmp`` at 2; the slice dropped
        # its definition when the loop's assignment counted as made.
        (
            (
                "        if lane_1 == 1:\n"
                "            for i in range(0):\n"
                "                tmp = cutlass.Float32(0)\n"
                "            acc = acc + tmp"
            ),
            "a loop that may not run its whole range",
        ),
        (
            (
                "        for i in cutlass.range_constexpr(2):\n"
                "            acc = acc + tmp\n"
                "        else:\n"
                "            acc = acc + cutlass.Float32(1)"
            ),
            "a loop that may not run its whole range",
        ),
        # The ``continue`` skipped the reassignment, so lane 1 added its own
        # ``tmp``; the slice dropped its definition when the loop over a
        # non-empty range counted as making the assignment.
        (
            (
                "        if lane_1 == 1:\n"
                "            for i in range(1):\n"
                "                if i == 0:\n"
                "                    continue\n"
                "                tmp = cutlass.Float32(0)\n"
                "            acc = acc + tmp"
            ),
            "a loop that may not run its whole range",
        ),
        ("        acc = acc + tmp\n        break", "a break"),
        (
            (
                "        for i in cutlass.range_constexpr(2):\n"
                "            acc = acc + tmp\n"
                "            continue"
            ),
            "a loop that may not run its whole range",
        ),
        ("        acc = acc + (t := tmp)", "an assignment expression"),
        (
            "        if (t := tmp) > cutlass.Float32(1):\n            acc = acc + t",
            "an assignment expression",
        ),
        # An ``if`` in a V-loop, as in ``x = ...; if v == 1: x = 0`` per trip.
        (
            (
                "        for v in cutlass.range_constexpr(2):\n"
                "            x = cutlass.Float32(lane_1 + v)\n"
                "            if v == 1:\n"
                "                x = cutlass.Float32(0)\n"
                "            acc = acc + x"
            ),
            "an if inside a loop or another if",
        ),
        (
            (
                "        if lane_1 == 1:\n"
                "            acc = acc + tmp\n"
                "        elif lane_1 == 0:\n"
                "            acc = acc + cutlass.Float32(1)"
            ),
            "an if inside a loop or another if",
        ),
        (
            "        try:\n            acc = acc + tmp\n        finally:\n            pass",
            "a try",
        ),
        ("        with ctx:\n            acc = acc + tmp", "a with"),
    ],
)
def test_a_lane_body_the_fold_does_not_analyze_refuses_the_fold(
    form: str, problem: str
) -> None:
    with pytest.raises(exc.BackendUnsupported, match=f"lane_1 holds {problem};"):
        _fold(_REFUSED.format(form=form))


def test_the_slice_keeps_a_value_one_branch_reassigns_and_the_other_reads() -> None:
    # Lane 1's ``else`` adds the ``tmp`` of its own lane (2); the slice used to
    # drop ``tmp``'s definition, as the ``if`` branch's assignment hid the
    # ``else`` branch's read, and lane 1 added lane 0's 0.
    body = ast.parse(
        textwrap.dedent(
            """
            for tile_offset_1 in range(0, 256, 128):
                for lane_1 in cutlass.range_constexpr(2):
                    tmp = cutlass.Float32(lane_1 + 1)
                    acc = cutlass.Float32(0)
                    if lane_1 == 0:
                        tmp = cutlass.Float32(0)
                    else:
                        acc = acc + tmp
                    red = cute.arch.warp_reduction_sum(acc)
                    total = cutlass.Float32(red)
            """
        )
    ).body
    (call,) = [
        node
        for node in ast.walk(body[0])
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "cute.arch.warp_reduction_sum"
    ]
    names = iter(range(1, 100))
    folded = fold_lane_reductions(
        body, {"lane_1": {fold_site_key(call)}}, lambda name: f"{name}{next(names)}"
    )
    (device_loop,) = folded
    assert isinstance(device_loop, ast.For)
    lane_loop = device_loop.body[1]
    assert isinstance(lane_loop, ast.For)
    assert [ast.unparse(stmt).split("\n")[0] for stmt in lane_loop.body] == [
        "tmp = cutlass.Float32(lane_1 + 1)",
        "acc = cutlass.Float32(0)",
        "if lane_1 == 0:",
        "_fold_parts_1.append(acc)",
    ]


def _split_loops(source: str) -> list[list[str]]:
    """The statements of each split lane loop of ``source``'s fold, the
    appends of the parts left out."""
    (device_loop,) = _fold(source)
    assert isinstance(device_loop, ast.For)
    return [
        [
            ast.unparse(stmt).split("\n")[0]
            for stmt in loop.body
            if "_fold_parts_" not in ast.unparse(stmt)
        ]
        for loop in device_loop.body
        if isinstance(loop, ast.For)
    ]


def _lane_body(*lines: str) -> str:
    return (
        "for tile_offset_1 in range(0, 256, 128):\n"
        "    for lane_1 in cutlass.range_constexpr(2):\n"
        + "".join(f"        {line}\n" for line in lines)
    )


_ACC = "acc = cutlass.Float32(0)"
_ACC2 = "acc2 = cutlass.Float32(0)"
_RED0 = "red0 = cute.arch.warp_reduction_sum(acc0)"
_RED = "red = cute.arch.warp_reduction_sum(acc)"
_RED2 = "red2 = cute.arch.warp_reduction_sum(acc2)"
_IF = "if lane_1 == 1:"
_X5 = "x = cutlass.Float32(5)"
_X_LANE = "x = cutlass.Float32(lane_1)"
_X_LANE5 = "x = cutlass.Float32(lane_1 + 5)"
_ACC2_X = "acc2 = acc2 + x * cutlass.Float32(lane_1 + 1)"
_FIRST = ("acc0 = cutlass.Float32(0)", "acc0 = acc0 + x")
_LANE_ACC0 = ("acc0 = cutlass.Float32(0)", "acc0 = acc0 + cutlass.Float32(lane_1)")
_ACC1 = ("acc1 = cutlass.Float32(0)", "acc1 = acc1 + cutlass.Float32(lane_1)")
_RED1 = "red1 = cute.arch.warp_reduction_sum(acc1)"


@pytest.mark.parametrize(
    ("source", "loops"),
    [
        # A lane-invariant reassignment of ``x`` after the ``if``: the second
        # split loop repeats it after the per-lane assignment and the ``if``
        # (it used to stay out, and that loop read lane_1 + 5 or 1, not 10).
        (
            _lane_body(
                _X_LANE5,
                _ACC,
                _IF,
                "    " + _X_LANE,
                "acc = acc + x",
                _RED,
                "x = cutlass.Float32(10)",
                _ACC2,
                _ACC2_X,
                _RED2,
            ),
            [
                [_X_LANE5, _ACC, _IF, "acc = acc + x"],
                [_X_LANE5, _IF, "x = cutlass.Float32(10)", _ACC2, _ACC2_X],
            ],
        ),
        # A lane-invariant reassignment between a per-lane assignment and the
        # ``if``: the last split loop repeats it in its place (it used to run
        # once, before the loops, and lane 0 read 0, not 7).
        (
            _lane_body(
                _X_LANE,
                *_FIRST,
                _RED0,
                "x = cutlass.Float32(7)",
                *_ACC1,
                _RED1,
                _ACC,
                _IF,
                "    x = cutlass.Float32(9)",
                "acc = acc + x",
                _RED,
            ),
            [
                [_X_LANE, *_FIRST],
                list(_ACC1),
                [_X_LANE, "x = cutlass.Float32(7)", _ACC, _IF, "acc = acc + x"],
            ],
        ),
        # A lane-invariant read of a first assignment the fold keeps per lane:
        # ``y = x`` follows ``x = 5`` in the lane loop (it used to run once,
        # before any assignment of ``x``).
        (
            _lane_body(
                _X5, "y = x", _ACC, _IF, "    " + _X_LANE, "acc = acc + x + y", _RED
            ),
            [[_X5, "y = x", _ACC, _IF, "acc = acc + x + y"]],
        ),
        # A lane-invariant first assignment of ``x`` that a reduction separates
        # from the ``if``: each split loop that reads ``x`` repeats it (it used
        # to run once, and the last loop's lane 0 read the previous loop's 1).
        (
            _lane_body(
                _X5,
                *_LANE_ACC0,
                _RED0,
                _ACC,
                _IF,
                "    " + _X_LANE,
                "acc = acc + x",
                _RED,
                _ACC2,
                "acc2 = acc2 + x * x",
                _RED2,
            ),
            [
                list(_LANE_ACC0),
                [_X5, _ACC, _IF, "acc = acc + x"],
                [_X5, _IF, _ACC2, "acc2 = acc2 + x * x"],
            ],
        ),
    ],
)
def test_a_statement_touching_a_per_lane_name_stays_per_lane(
    source: str, loops: list[list[str]]
) -> None:
    assert _split_loops(source) == loops


def test_a_value_an_earlier_lane_leaves_refuses_the_fold() -> None:
    # ``acc = acc + c`` reads the ``c`` the previous lane assigned (5 on lane
    # 0, 0 on lane 1); a split loop repeats no earlier lane, so the fold would
    # add the outer 5 on both lanes.
    # The plain analysis keeps ``acc = acc + c`` out of the lane values (it
    # reads no lane value before ``c`` does), so the reduction refuses.
    with pytest.raises(exc.BackendUnsupported, match="does not reduce a per-lane"):
        _fold(
            """
            for tile_offset_1 in range(0, 256, 128):
                c = cutlass.Float32(5)
                for lane_1 in cutlass.range_constexpr(2):
                    acc = cutlass.Float32(0)
                    acc = acc + c
                    c = cutlass.Float32(lane_1)
                    red = cute.arch.warp_reduction_sum(acc)
            """
        )


@pytest.mark.parametrize(
    "use",
    [
        # Lane 0 adds the 5 from before the loop and later lanes the 3 that the
        # previous lane assigned; ``x = 3`` must not run once ahead of the
        # read, where both lanes would add 3.
        "    if lane_1 == 0:\n                        acc = acc + x\n",
        # The same without a branch (also on origin/main).
        "    acc = acc + x * cutlass.Float32(lane_1 + 1)\n",
    ],
)
def test_a_later_write_of_a_name_a_lane_read_refuses_the_fold(use: str) -> None:
    with pytest.raises(exc.BackendUnsupported, match="reads x before x = "):
        _fold(
            f"""
            for tile_offset_1 in range(0, 256, 128):
                x = cutlass.Float32(5)
                for lane_1 in cutlass.range_constexpr(2):
                    acc = cutlass.Float32(0)
                {use}
                    x = cutlass.Float32(3)
                    red = cute.arch.warp_reduction_sum(acc)
            """
        )


def test_a_register_cache_slot_an_earlier_lane_stores_refuses_the_fold() -> None:
    # Lane 0 adds the 5 stored before the loop and lane 1 the 0 that lane 0
    # stored; the split loop would add 5 on both lanes.
    # The plain analysis keeps ``acc = acc + cache[0]`` out of the lane
    # values, so the reduction refuses.
    with pytest.raises(exc.BackendUnsupported, match="does not reduce a per-lane"):
        _fold(
            """
            for tile_offset_1 in range(0, 256, 128):
                cache = cute.make_rmem_tensor((1,), cutlass.Float32)
                cache[0] = cutlass.Float32(5)
                for lane_1 in cutlass.range_constexpr(2):
                    acc = cutlass.Float32(0)
                    acc = acc + cache[0]
                    cache[0] = cutlass.Float32(lane_1)
                    red = cute.arch.warp_reduction_sum(acc)
            """
        )


def test_a_register_cache_each_lane_makes_and_fills_before_reading_folds() -> None:
    # A cache the lane makes itself holds only that lane's elements.
    assert _split_loops(
        _lane_body(
            "cache = cute.make_rmem_tensor((1,), cutlass.Float32)",
            "cache[0] = cutlass.Float32(lane_1)",
            _ACC,
            "acc = acc + cache[0]",
            _RED,
        )
    ) == [
        [
            "cache = cute.make_rmem_tensor((1,), cutlass.Float32)",
            "cache[0] = cutlass.Float32(lane_1)",
            _ACC,
            "acc = acc + cache[0]",
        ]
    ]


def test_a_consumer_after_the_reduction_folds_with_the_tiles_incoming_value() -> None:
    # The consumer runs once, after the fold, so each lane reads the tile's
    # incoming ``scale`` (the tile program's value).
    assert _split_loops(
        _lane_body(
            _ACC,
            "acc = acc + scale * cutlass.Float32(lane_1)",
            _RED,
            "scale = cutlass.Float32(red)",
        )
    ) == [[_ACC, "acc = acc + scale * cutlass.Float32(lane_1)"]]


_PLAIN_REFUSED = [
    # A lane-invariant reassignment of ``x`` between a per-lane assignment and
    # a per-lane read: the second split loop repeats the per-lane assignment
    # after it (origin/main read lane_1 + 5, not 10).
    (
        _lane_body(
            _X_LANE5,
            _ACC,
            "acc = acc + x",
            _RED,
            "x = cutlass.Float32(10)",
            _ACC2,
            _ACC2_X,
            _RED2,
        ),
        "x = cutlass.Float32[(]10[)] runs once and reassigns x",
    ),
    # The same with the read two reductions on (origin/main read 0, not 7).
    (
        _lane_body(
            _X_LANE,
            *_FIRST,
            _RED0,
            "x = cutlass.Float32(7)",
            *_ACC1,
            _RED1,
            _ACC,
            "acc = acc + x",
            _RED,
        ),
        "x = cutlass.Float32[(]7[)] runs once and reassigns x",
    ),
    # A lane-invariant read of an initialization the fold keeps per lane, run
    # once ahead of it (origin/main's ``y`` read the value from before the
    # loop, not 5).
    (
        _lane_body(_X5, "y = x", _ACC, _X_LANE, "acc = acc + x + y", _RED),
        "y = x runs once, ahead of the lane loop in which x = cutlass.Float32",
    ),
    # A lane-invariant read of a kept V-loop's index (origin/main read the
    # value from before the loop on the first trip).
    (
        _lane_body(
            _ACC,
            "for v in cutlass.range_constexpr(2):",
            "    acc = acc + cutlass.Float32(lane_1 + v)",
            "scale = cutlass.Float32(v)",
            "acc = acc + scale",
            _RED,
        ),
        "scale = cutlass.Float32[(]v[)] runs once, ahead of the lane loop",
    ),
    # A run-time loop assigns ``x`` on some lanes only; the second split loop
    # handed lane 0 the ``x`` the first loop's last lane left (origin/main: 0,
    # not 25).
    (
        _TWO_SITES.format(
            earlier="",
            assignment=(
                "        for i in range(lane_1):\n            x = cutlass.Float32(i)\n"
            ),
        ),
        "acc2 = acc2 [+] x [*] x reads x, which for i in range[(]lane_1[)]: assigns on",
    ),
    # The same with an ``if`` in a V-loop (origin/main: red2 = 200, not 125,
    # with ``x = 10 * lane_1`` on lane 1 only).
    (
        _TWO_SITES.format(
            earlier="",
            assignment=(
                "        for v in cutlass.range_constexpr(2):\n"
                "            if lane_1 == 1:\n"
                "                x = cutlass.Float32(lane_1 * 10)\n"
                "            acc = acc + cutlass.Float32(lane_1 + v)\n"
            ),
        ),
        "acc2 = acc2 [+] x [*] x reads x, which for v in cutlass.range_constexpr",
    ),
]


_LATER = """
for tile_offset_1 in range(0, 256, 128):
    c = cutlass.Float32(5)
    cache = cute.make_rmem_tensor((1,), cutlass.Float32)
    cache[0] = cutlass.Float32(5)
    for lane_1 in cutlass.range_constexpr(2):
        acc = cutlass.Float32(0)
        acc = acc + {read} * cutlass.Float32(lane_1 + 1)
        {write} = cutlass.Float32(lane_1)
{after}        red = cute.arch.warp_reduction_sum(acc)
"""
_PLAIN_REFUSED += [
    # A per-lane read of a name that only a later per-lane statement assigns:
    # each lane reads the value the previous lane left, which the folded loop
    # does not hand it (origin/main: 15 for 5).
    (
        _LATER.format(read="c", write="c", after=""),
        "reads c, which only c = cutlass.Float32[(]lane_1[)] after it",
    ),
]


_SLOTS = """
for tile_offset_1 in range(0, 256, 128):
    cache = cute.make_rmem_tensor((2,), cutlass.Float32)
    cache[1] = cutlass.Float32(5)
    for lane_1 in cutlass.range_constexpr(2):
{first}        acc = cutlass.Float32(0)
        acc = acc + cache[{read}] * cutlass.Float32(lane_1 + 1)
        cache[1] = cutlass.Float32(lane_1)
        red = cute.arch.warp_reduction_sum(acc)
    tail = cache[1]
"""
_PLAIN_REFUSED += [
    # A read of ``c`` in one block of an ``if`` that the other block assigns
    # (origin/main: 15 for 5).
    (
        _lane_body(
            _ACC,
            "for v in cutlass.range_constexpr(1):",
            "    if v == 1:",
            "        c = cutlass.Float32(0)",
            "    else:",
            "        acc = acc + c * cutlass.Float32(lane_1 + 1)",
            "c = cutlass.Float32(lane_1)",
            _RED,
        ),
        "reads c, which only c = cutlass.Float32[(]lane_1[)] after it",
    ),
]


# One case per wrong fold of a lane body without an ``if`` of its own that
# origin/main made; each fails there (an interpreter of the pass's input and
# output) and refuses here.
@pytest.mark.parametrize(("source", "problem"), _PLAIN_REFUSED)
def test_a_plain_lane_body_refuses_the_folds_origin_main_got_wrong(
    source: str, problem: str
) -> None:
    with pytest.raises(exc.BackendUnsupported, match=problem):
        _fold(source)


_FILLED = """
for tile_offset_1 in range(0, 256, 128):
    cache = cute.make_rmem_tensor((2,), cutlass.Float32)
    k = 0
    for lane_1 in cutlass.range_constexpr(2):
        cache[k] = cutlass.Float32(lane_1 + 1)
{between}        acc = cutlass.Float32(0)
        acc = acc + cache[{read}]
        red = cute.arch.warp_reduction_sum(acc)
"""


# Lane bodies without an ``if`` of their own that origin/main folds right:
# they fold as before (none of the forms ``_lane_body_problem`` refuses in a
# body with an ``if`` applies to them).
@pytest.mark.parametrize(
    "source",
    [
        _lane_body(
            _ACC,
            "for v in cutlass.range_constexpr(2):",
            "    x = cutlass.Float32(lane_1 + v)",
            "    if v == 1:",
            "        x = cutlass.Float32(0)",
            "    acc = acc + x",
            _RED,
        ),
        _lane_body(
            _ACC,
            "for v in cutlass.range_constexpr(2):",
            "    if v == 1:",
            "        if lane_1 == 0:",
            "            acc = acc + cutlass.Float32(v)",
            _RED,
        ),
        _lane_body(
            _ACC,
            "for i in range(lane_1):",
            "    if i == 0:",
            "        acc = acc + cutlass.Float32(i)",
            _RED,
        ),
        _lane_body(
            _ACC,
            "for v in cutlass.range_constexpr(2):",
            "    for i in range(lane_1):",
            "        acc = acc + cutlass.Float32(v)",
            _RED,
        ),
        _lane_body(_ACC, "for t in (lane_1, lane_1):", "    acc = acc + t", _RED),
        _lane_body(_ACC, "acc = acc + (t := cutlass.Float32(lane_1))", _RED),
        _FILLED.format(between="", read="k"),
        _FILLED.format(between="", read="1 - k"),
        _FILLED.format(between="        k = lane_1\n", read="k"),
        # The later assignment runs in the read's lane loop, after it.
        _LATER.format(read="c", write="c", after="        acc = acc + c\n"),
        # A fill of the element read by a loop of literal extent.
        """
for tile_offset_1 in range(0, 256, 128):
    cache = cute.make_rmem_tensor((1,), cutlass.Float32)
    for lane_1 in cutlass.range_constexpr(2):
        for v in cutlass.range_constexpr(1):
            cache[v] = cutlass.Float32(lane_1 + 1)
        acc = cutlass.Float32(0)
        acc = acc + cache[0]
        cache[0] = cutlass.Float32(lane_1 + 7)
        red = cute.arch.warp_reduction_sum(acc)
    tail = cache[0]
""",
        # A later store to another element, one past the index read.
        _SLOTS.format(first="", read="k")
        .replace(
            "    cache[1] = cutlass.Float32(5)\n",
            "    k = 0\n    cache[0] = cutlass.Float32(5)\n",
        )
        .replace(
            "cache[1] = cutlass.Float32(lane_1)",
            "cache[k + 1] = cutlass.Float32(lane_1)",
        ),
        # A later store to another element than the one read.
        _SLOTS.format(first="", read="0").replace(
            "    cache[1] = cutlass.Float32(5)\n", "    cache[0] = cutlass.Float32(5)\n"
        ),
        # A cache filled before its read, which another name reads after the
        # lane loop.
        _FILLED.format(between="", read="k").replace(
            "    k = 0\n", "    k = 0\n    alias = cache\n"
        )
        + "    tail = alias[0]\n",
    ],
)
def test_a_plain_lane_body_folds_as_before(source: str) -> None:
    (device_loop,) = _fold(source)
    assert isinstance(device_loop, ast.For)
    assert "_fold_parts_" in ast.unparse(device_loop)


@pytest.mark.parametrize(
    "use",
    [
        # A view of the cache's registers under another name.
        "alias = cache[None]",
        # The same through a name that holds no loop's index.
        "coord = None\n                alias = cache[coord]",
        # The same through a name a ``range`` loop and another loop bind.
        (
            "for coord in range(1):\n                    pass\n"
            "                for coord in (None,):\n                    pass\n"
            "                alias = cache[coord]"
        ),
        # The cache under another name.
        "alias = cache",
    ],
)
def test_a_guarded_lane_body_refuses_a_cache_used_other_than_by_element(
    use: str,
) -> None:
    # The lane adds 1 + 5, then the 0 lane 0 stored, through the view; the
    # split loop would add 5 on both lanes.
    with pytest.raises(exc.BackendUnsupported, match="the register cache cache"):
        _fold(
            f"""
            for tile_offset_1 in range(0, 256, 128):
                cache = cute.make_rmem_tensor((1,), cutlass.Float32)
                {use}
                cache[0] = cutlass.Float32(5)
                for lane_1 in cutlass.range_constexpr(2):
                    acc = cutlass.Float32(0)
                    if lane_1 == 0:
                        acc = acc + cutlass.Float32(1)
                    acc = acc + alias[0]
                    cache[0] = cutlass.Float32(lane_1)
                    red = cute.arch.warp_reduction_sum(acc)
            """
        )


@pytest.mark.parametrize(
    "rebind",
    [
        "",
        # The lane body rebinds the cache name to the same registers.
        "        cache = initial\n",
    ],
)
def test_one_reduction_runs_its_trailing_store_in_its_lane_loop(rebind: str) -> None:
    # A register-cache element read per lane and stored per lane after the
    # read, with one reduction: the store runs in the reduction's lane loop,
    # after the read, so each lane reads what the previous lane stored (5 then
    # 0); a trailing loop would hand both lanes the 5 from before the loop.
    (device_loop,) = _fold(
        _LATER.format(read="cache[0]", write="cache[0]", after="").replace(
            "    for lane_1 in cutlass.range_constexpr(2):\n",
            "    initial = cache\n    for lane_1 in cutlass.range_constexpr(2):\n"
            + rebind,
        )
    )
    assert isinstance(device_loop, ast.For)
    lane_loops = [stmt for stmt in device_loop.body if isinstance(stmt, ast.For)]
    assert len(lane_loops) == 1
    assert [ast.unparse(stmt) for stmt in lane_loops[0].body][-3:-1] == [
        "acc = acc + cache[0] * cutlass.Float32(lane_1 + 1)",
        "cache[0] = cutlass.Float32(lane_1)",
    ]


def test_one_reduction_runs_every_statement_before_it_once_it_runs_a_trailing_store() -> (
    None
):
    # The V-loop refills the cache through a name it binds itself, which no
    # slice or trailing loop takes; once the store runs in the reduction's
    # lane loop, the refill runs there too, before the read (15, as the lane
    # body gives).
    (device_loop,) = _fold(
        """
for tile_offset_1 in range(0, 256, 128):
    cache = cute.make_rmem_tensor((1,), cutlass.Float32)
    alias = cute.make_rmem_tensor((1,), cutlass.Float32)
    cache[0] = cutlass.Float32(5)
    for lane_1 in cutlass.range_constexpr(2):
        for v in cutlass.range_constexpr(lane_1 + 1):
            alias = cache
            alias[0] = cutlass.Float32(5)
        acc = cutlass.Float32(0)
        acc = acc + cache[0] * cutlass.Float32(lane_1 + 1)
        cache[0] = cutlass.Float32(lane_1)
        red = cute.arch.warp_reduction_sum(acc)
"""
    )
    assert isinstance(device_loop, ast.For)
    (lane_loop,) = [stmt for stmt in device_loop.body if isinstance(stmt, ast.For)]
    assert [ast.unparse(stmt).splitlines()[0] for stmt in lane_loop.body][:4] == [
        "for v in cutlass.range_constexpr(lane_1 + 1):",
        "acc = cutlass.Float32(0)",
        "acc = acc + cache[0] * cutlass.Float32(lane_1 + 1)",
        "cache[0] = cutlass.Float32(lane_1)",
    ]
