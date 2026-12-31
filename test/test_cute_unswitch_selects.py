"""``cute_unswitch_selects``: a loop that selects on a condition it does not
change is copied under the condition, each copy with the loads and the
arithmetic of the side it takes.  The pass on hand-written bodies (run on a
small memory model with the condition true and false, beside the body as it
was), the loops it leaves alone, and the knob on a kernel.
``test_cute_unswitch_selects_cuda.py`` checks the values on a GPU.
"""

from __future__ import annotations

import ast
import operator
import textwrap
from types import SimpleNamespace

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.row_lookahead import stage_row_lookahead
from helion._compiler.cute.unswitch_selects import MAX_CONDITIONS
from helion._compiler.cute.unswitch_selects import unswitch_selects
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.select_loop_kernels import ROW_CONFIG
from helion._testing.select_loop_kernels import gated_halves_row_sums
from helion._testing.select_loop_kernels import scaled_rows

pytestmark = pytest.mark.cpu_only

# Two sides joined by the row's half: side ``a`` loads ``x`` and ``g``, side
# ``b`` loads ``y``; each load is masked to its half and reads the tensor's
# first element where it is off, as a masked packet's anchor does.
_BODY = """
c = operator.lt(cutlass.Int32(row), 4)
d = operator.ge(cutlass.Int32(row), 4)
acc = cutlass.Float32(0)
for offset in range(0, 8, 2):
    c_copy = c
    pa = (x.iterator + offset if c_copy and offset < 8 else x.iterator + 0).load()
    pg = (g.iterator + offset if c_copy else g.iterator + 0).load()
    d_copy = d
    pb = (y.iterator + offset if d_copy else y.iterator + 0).load()
    a = cutlass.Float32(pa if c_copy else 0.0) * cutlass.Float32(pg if c_copy else 0.0)
    b = cutlass.Float32(pb if d_copy else 0.0) + 1.0
    value = a if c_copy else b
    (out.iterator + offset).store(value)
    acc = acc + value
"""


class _Pointer:
    def __init__(self, values: list[float], stats: dict[str, int], offset: int = 0):
        self.values, self.stats, self.offset = values, stats, offset

    def __add__(self, offset: int) -> _Pointer:
        return _Pointer(self.values, self.stats, self.offset + int(offset))

    def load(self) -> float:
        self.stats["loads"] += 1
        return self.values[self.offset]

    def store(self, value: float) -> None:
        self.stats["stores"] += 1
        self.values[self.offset] = float(value)


def _run(body: list[ast.stmt], **scalars: object) -> tuple[list[float], float, dict]:
    """``body`` on tensors of eight elements: ``(out, acc, access counts)``."""
    stats = {"loads": 0, "stores": 0}
    out = [-1.0] * 8
    names: dict[str, object] = {
        "operator": operator,
        "cutlass": SimpleNamespace(Float32=float, Int32=int, range_constexpr=range),
        "x": SimpleNamespace(iterator=_Pointer([1.0 + i for i in range(8)], stats)),
        "g": SimpleNamespace(iterator=_Pointer([0.5 * i for i in range(8)], stats)),
        "y": SimpleNamespace(iterator=_Pointer([10.0 * i for i in range(8)], stats)),
        "out": SimpleNamespace(iterator=_Pointer(out, stats)),
        **scalars,
    }
    module = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    exec(compile(module, "<unswitch>", "exec"), names)
    return out, float(names["acc"]), stats  # type: ignore[arg-type]


def _parsed(source: str) -> list[ast.stmt]:
    return ast.parse(textwrap.dedent(source)).body


def _switched(source: str, parameters: tuple[str, ...] = ("row",)) -> list[ast.stmt]:
    return unswitch_selects(
        _parsed(source), frozenset((*parameters, "x", "g", "y", "out"))
    )


@pytest.mark.parametrize("row", [0, 3, 4, 7])
def test_each_copy_keeps_its_sides_loads_and_stores_the_same_values(row: int) -> None:
    """The loop runs under ``c``; its copy for a row of the first half loads
    ``x`` and ``g`` only, the other one ``y`` only, and both store what the
    one loop stored."""
    body = _switched(_BODY)
    (switch,) = (stmt for stmt in body if isinstance(stmt, ast.If))
    assert ast.unparse(switch.test) == "c"
    first, second = ast.unparse(switch.body), ast.unparse(switch.orelse)
    assert "x.iterator" in first and "g.iterator" in first
    assert "y.iterator" not in first
    assert "y.iterator" in second and "x.iterator" not in second
    # The condition's names are folded out of both copies.
    for copy in (first, second):
        assert "c_copy" not in copy and "d_copy" not in copy
    expected, expected_acc, before = _run(_parsed(_BODY), row=row)
    actual, actual_acc, after = _run(body, row=row)
    assert actual == expected and actual_acc == expected_acc
    assert before == {"loads": 12, "stores": 4}
    assert after == {"loads": 8 if row < 4 else 4, "stores": 4}


def test_a_complement_and_a_copy_of_the_condition_fold_with_it() -> None:
    """``operator.ge(row, 4)`` is ``not operator.lt(row, 4)`` for an
    integer ``row`` and ``c_copy = c`` holds ``c``: in the copy under ``c``
    the select on ``d_copy`` is its false side, and the copy's assignment
    is gone."""
    body = _switched(_BODY)
    (switch,) = (stmt for stmt in body if isinstance(stmt, ast.If))
    first = ast.unparse(switch.body)
    assert "value = a" in first and "b =" not in first
    second = ast.unparse(switch.orelse)
    assert "value = b" in second and "a =" not in second


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # A cross-thread reduce in the loop: a thread that takes the other
        # copy would not arrive at it.
        (
            "    acc = acc + value",
            "    acc = acc + _cute_grouped_reduce_warp(value, 'sum', 0.0, 0)",
        ),
        (
            "    acc = acc + value",
            "    acc = acc + value\n    cute.arch.sync_threads()",
        ),
        # A condition bound twice, bound from memory, or bound by no
        # comparison is no one value the pass knows.
        (
            "d = operator.ge(cutlass.Int32(row), 4)",
            "d = operator.ge(cutlass.Int32(row), 4)\nc = operator.lt(cutlass.Int32(row), 2)",
        ),
        (
            "c = operator.lt(cutlass.Int32(row), 4)",
            "c = operator.lt(x.iterator.load(), 4)",
        ),
        ("c = operator.lt(cutlass.Int32(row), 4)", "c = flag"),
        # A jump out of the loop.
        ("    acc = acc + value", "    acc = acc + value\n    if value > 99: break"),
        # The helper of another option's sums, which an earlier pass wrote
        # into the loop (``cute_compensated_sums``, ``cute_fixed_point_sums``):
        # no call the pass knows for a value of its operands.
        ("    acc = acc + value", "    acc = _cute_cs_add(acc, value)"),
        ("    acc = acc + value", "    acc = _cute_fx_group(acc, value)"),
    ],
    ids=[
        "reduce",
        "barrier",
        "rebound",
        "loaded",
        "no comparison",
        "break",
        "compensated sums",
        "fixed-point sums",
    ],
)
def test_other_loops_stay_as_they_are(old: str, new: str) -> None:
    assert old in _BODY
    source = _BODY.replace(old, new)
    before = ast.unparse(ast.parse(source))
    after = ast.unparse(
        ast.Module(body=_switched(source, parameters=("row", "flag")), type_ignores=[])
    )
    if old.startswith(("c =", "d =")):
        # ``c`` is no condition; ``d`` is still one comparison, and the
        # loop is unswitched on it alone.
        assert "if d:" in after and "if c:" not in after
        (switch,) = (stmt for stmt in ast.parse(after).body if isinstance(stmt, ast.If))
        assert "c_copy" in ast.unparse(switch.body)
        return
    assert after == before


def test_ordered_comparisons_of_floats_are_no_complements() -> None:
    """A NaN is neither below 4 nor at least 4: ``operator.lt(row, 4)`` and
    ``operator.ge(row, 4)`` of a ``row`` that is no integer by its spelling
    are both false there.  ``d`` is not folded with ``c``: the copy under
    ``c`` reads nothing of the other side (its select took the first), the
    copy under ``not c`` keeps ``d`` as a condition of its own and is copied
    under it in turn, and every row, a NaN included, stores what the one
    loop stored."""
    source = _BODY.replace("cutlass.Int32(row)", "row")
    assert "c = operator.lt(row, 4)" in source
    body = _switched(source)
    (switch,) = (stmt for stmt in body if isinstance(stmt, ast.If))
    assert ast.unparse(switch.test) == "c"
    assert "y.iterator" not in ast.unparse(switch.body)
    (inner,) = switch.orelse
    assert isinstance(inner, ast.If) and ast.unparse(inner.test) == "d"
    assert "y.iterator + offset" in ast.unparse(inner.body)
    assert ".load()" not in ast.unparse(inner.orelse)
    for row in (float("nan"), 1.5, 4.0, 6.5):
        expected = _run(_parsed(source), row=row)
        assert _run(body, row=row)[:2] == expected[:2]
    # Neither side's value at a NaN: the second side's arithmetic on zero.
    assert _run(body, row=float("nan"))[0] == [1.0, -1.0] * 4


def test_eq_and_ne_are_complements_of_any_operands() -> None:
    source = _BODY.replace(
        "operator.lt(cutlass.Int32(row), 4)", "operator.eq(row, 4.0)"
    )
    source = source.replace(
        "operator.ge(cutlass.Int32(row), 4)", "operator.ne(row, 4.0)"
    )
    assert (
        "c = operator.eq(row, 4.0)" in source and "d = operator.ne(row, 4.0)" in source
    )
    body = _switched(source)
    (switch,) = (stmt for stmt in body if isinstance(stmt, ast.If))
    for copy in (ast.unparse(switch.body), ast.unparse(switch.orelse)):
        assert "c_copy" not in copy and "d_copy" not in copy and "if d" not in copy
    for row in (float("nan"), 4.0, 5.0):
        expected = _run(_parsed(source), row=row)
        assert _run(body, row=row)[:2] == expected[:2]


def test_a_loop_that_fills_a_list_bound_around_it_stays_one_loop() -> None:
    """A compile-time list has one length where the two copies come back
    together: a loop that appends to a list bound around it (the lanes
    ``cute_lane_unroll`` collects ahead of their arithmetic) is not copied;
    one that binds its own list is."""
    outer = "seen = []\n" + textwrap.dedent(_BODY) + "    seen.append(value)\n"
    before = ast.unparse(ast.parse(outer))
    assert ast.unparse(ast.Module(body=_switched(outer), type_ignores=[])) == before
    own = textwrap.dedent(_BODY).replace(
        "    c_copy = c\n", "    seen = []\n    c_copy = c\n"
    )
    own += "    seen.append(value)\n"
    after = ast.unparse(ast.Module(body=_switched(own), type_ignores=[]))
    assert "if c:" in after and after.count("seen.append(value)") == 2


def test_a_condition_bound_behind_the_loop_is_none() -> None:
    source = textwrap.dedent(_BODY).replace(
        "c = operator.lt(cutlass.Int32(row), 4)\n", ""
    )
    source = "c = True\n" + source + "c = operator.lt(cutlass.Int32(row), 4)\n"
    after = ast.unparse(ast.Module(body=_switched(source), type_ignores=[]))
    assert "if c:" not in after and "if d:" in after


def test_a_value_the_kernel_reads_behind_the_loop_is_kept() -> None:
    """``b`` of the side a copy does not take is dropped only where nothing
    reads it: a statement behind the loop keeps it in both copies."""
    source = textwrap.dedent(_BODY) + "last = b\n"
    body = _switched("b = 0.0\n" + source)
    (switch,) = (stmt for stmt in body if isinstance(stmt, ast.If))
    assert "b = cutlass.Float32(0.0) + 1.0" in ast.unparse(switch.body)
    for row in (1, 6):
        expected = _run(_parsed("b = 0.0\n" + source), row=row)
        assert _run(body, row=row)[:2] == expected[:2]


def test_a_copy_of_the_condition_read_behind_the_loop_keeps_its_name() -> None:
    """``c_copy`` is bound ahead of the loop too and read after it: its
    assignment stays in both copies, with the condition's value there, and
    its selects stay selects on it."""
    source = textwrap.dedent(_BODY) + "last = c_copy\n"
    body = _switched("c_copy = False\n" + source)
    (switch,) = (stmt for stmt in body if isinstance(stmt, ast.If))
    assert "c_copy = True" in ast.unparse(switch.body)
    assert "c_copy = False" in ast.unparse(switch.orelse)
    assert "if c_copy else" in ast.unparse(switch.body)
    for row in (1, 6):
        expected = _run(_parsed("c_copy = False\n" + source), row=row)
        assert _run(body, row=row)[:2] == expected[:2]


def test_a_loop_is_unswitched_on_at_most_two_conditions() -> None:
    """Three independent conditions: the loop is copied for the two with
    the most selects (four copies), and the third stays a select."""
    source = """
    c = operator.lt(row, 4)
    e = operator.lt(col, 2)
    f = operator.lt(col, 6)
    acc = cutlass.Float32(0)
    for offset in range(0, 8, 2):
        a = (x.iterator + offset).load() if c else 0.0
        b = (g.iterator + offset).load() if e else 0.0
        b2 = (g.iterator + offset).load() if e else 1.0
        h = (y.iterator + offset).load() if f else 0.0
        value = a + b + b2 + h
        (out.iterator + offset).store(value)
        acc = acc + value
    """
    body = _switched(source, parameters=("row", "col"))
    text = ast.unparse(ast.Module(body=body, type_ignores=[]))
    assert MAX_CONDITIONS == 2
    assert text.count("for offset in range") == 4
    assert text.count("if e:") == 1 and text.count("if c:") == 2
    assert text.count("if f else") == 4
    for row in (0, 5):
        for col in (0, 3, 7):
            expected = _run(_parsed(source), row=row, col=col)
            assert _run(body, row=row, col=col)[:2] == expected[:2]


def _lookahead(definition: ast.FunctionDef) -> None:
    """``stage_row_lookahead`` (``cute_row_lookahead_stages=1``, the pass the
    pipeline runs behind this one) on a kernel of one block of 32 threads
    whose ``x`` and ``out`` are apart."""
    stage_row_lookahead(
        definition,
        thread_block_dims=(32, 1, 1),
        tensors=frozenset({"x", "out"}),
        proven_disjoint_tensor_pairs={frozenset({"x", "out"})},
        constexpr_values={},
        uniform_names=frozenset(),
        footprint=lambda definition: (0, 0),
        smem_budget=232448,
        smem_per_sm=233472,
        declared_blocks=2,
        hinted_copies=False,
    )


def test_the_row_lookahead_refuses_the_copies_of_its_loop() -> None:
    """A top-level loop that reads a packet a trip and selects on a
    condition from around it.  The row lookahead stages the loop as it is,
    and refuses the kernel that this pass has made of it: no copy under the
    condition is a top-level loop.  The pipeline runs this pass first
    (``test_cute_pass_pipeline.py`` pins the order), so the two keys on one
    such kernel are refused with the lookahead's reason; and a loop the
    lookahead has staged is none this pass copies."""
    source = """
    def kernel(x, out, half):
        tid = cutlass.Int32(cute.arch.thread_idx()[0])
        c = operator.lt(cutlass.Int32(half), 4)
        acc = cutlass.Float32(0.0)
        for v in range(cutlass.Int32(0), cutlass.Int32(4)):
            c_copy = c
            a = cute.arch.load(x.iterator + cutlass.Int32(v) * cutlass.Int32(x.layout.stride[0]) + tid * cutlass.Int32(8), ir.VectorType.get([8], cutlass.Uint16.mlir_type))
            value = cutlass.Float32(a[0]) if c_copy else cutlass.Float32(0.0)
            acc = acc + value
        (out.iterator + tid).store(acc)
    """
    parameters = frozenset({"x", "out", "half"})

    def definition() -> ast.FunctionDef:
        (parsed,) = _parsed(source)
        assert isinstance(parsed, ast.FunctionDef)
        return parsed

    staged = definition()
    _lookahead(staged)
    text = ast.unparse(staged)
    assert text.count("_cute_row_slot_load16(") == 1
    assert text.count("for v in range") == 1

    switched = definition()
    switched.body = unswitch_selects(switched.body, parameters)
    copies = ast.unparse(switched)
    assert copies.count("for v in range") == 2 and "if c:" in copies
    with pytest.raises(
        exc.InvalidConfig,
        match="cute_row_lookahead_stages=1 requires a top-level loop of the kernel",
    ):
        _lookahead(switched)

    staged.body = unswitch_selects(staged.body, parameters)
    assert ast.unparse(staged) == text


def test_the_knob_is_offered_where_a_loop_selects_on_an_outer_condition() -> None:
    with mock_cuda_unavailable(), cpu_render_target():
        x = torch.zeros(2, 8, 4000, dtype=torch.bfloat16)
        g = torch.zeros(2, 4, 4000, dtype=torch.bfloat16)
        bound = cpu_bind(gated_halves_row_sums, (x, g))
        spec = bound.config_spec
        assert spec.cute_invariant_select_sites
        assert "cute_unswitch_selects" in spec._flat_fields()
        assert spec.default_config().config["cute_unswitch_selects"] is False
        (group,) = (
            group
            for group in spec.compiler_coverage_groups
            if group.key == "cute_unswitch_selects"
        )
        assert group.witnesses
        other = cpu_bind(scaled_rows, (torch.zeros(4, 64),)).config_spec
        assert not other.cute_invariant_select_sites
        assert "cute_unswitch_selects" not in other._flat_fields()
        with pytest.raises(helion.exc.InvalidConfig, match="requires a select"):
            other.normalize({"cute_unswitch_selects": True})


@pytest.mark.parametrize(
    "lanes",
    [{}, {"cute_vector_widths": [1, 1, 1]}],
    ids=["eight lanes", "one lane"],
)
def test_the_kernel_runs_its_row_loop_once_per_half(lanes: dict[str, object]) -> None:
    """Absent and off are the same code.  On, the row's loop stands under
    the half's comparison, with two of the four loads and the sigmoid in the
    first copy and the other two loads in the second."""
    with mock_cuda_unavailable(), cpu_render_target():
        x = torch.zeros(2, 8, 4000, dtype=torch.bfloat16)
        g = torch.zeros(2, 4, 4000, dtype=torch.bfloat16)
        bound = cpu_bind(gated_halves_row_sums, (x, g))
        spec = bound.config_spec

        def code(**knobs: object) -> str:
            return bound.to_code(
                spec.normalized_config(
                    helion.Config(**{**ROW_CONFIG, **lanes, **knobs})
                )
            )

        absent = code()
        assert absent == code(cute_unswitch_selects=False)
        on = code(cute_unswitch_selects=True)
    assert "if v_1:" not in absent
    tree = ast.parse(on)
    (switch,) = (
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "v_1"
    )
    first, second = ast.unparse(switch.body), ast.unparse(switch.orelse)
    assert first.count("x.iterator") == 1 and first.count("g.iterator") == 1
    assert second.count("x.iterator") == 1 and second.count("g.iterator") == 1
    assert "cute.math.exp2" in first and "cute.math.exp2" not in second
    # One loop loaded all four; the cross-thread reduce stays behind it.
    assert absent.count("x.iterator") == 2 and absent.count("g.iterator") == 2
    assert on.count("_cute_grouped_reduce_") == absent.count("_cute_grouped_reduce_")
