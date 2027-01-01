"""Adjacent V-lanes' exps, erfs, log1ps, tanhs, exact divisions and fp32
arithmetic paired into packed fp32 ops.

``helion/_compiler/cute/pair_lane_math.py`` (the pass and why each paired
operation returns the bits of its scalar form) with its device helpers
``exp_f32x2_parts`` and ``exact_div_fast_f32x2`` (``device/ptx.py``) and
``erf_f32x2``, ``log1p_f32x2`` and ``tanh_f32x2`` (``epilogue_helpers.py``).

CPU: the pass on AST snippets (which lane ``b`` statements move up to a
pair, which keep their order, what keeps a pair scalar) and renders of a
softmax-statistics row kernel, paired in both sweeps on sm_100 and scalar
under ``fast_math`` or before sm_100.  GPU (``cuda``): the paired kernels
against the same kernels with the pass switched off, bit for bit: an
elementwise ``exp`` over every fp32 exponent with random significands, the
specials and the subnormal results, an elementwise ``erf``, ``log1p`` and
``tanh`` over every bf16 value and dense fp32 edges, and the softmax statistics
on rows with large, tiny and -inf entries.
"""

from __future__ import annotations

import ast
import collections
import operator
import textwrap
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute import half_extremum_folds
from helion._compiler.cute import pair_lane_math
from helion._compiler.cute.autotune.heuristics import _has_lanes_to_pair
from helion._compiler.cute.autotune.heuristics import _register_knob_witnesses
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import with_exact_division
from helion.autotuner.compiler_coverage import CoverageDependency
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl
from helion.runtime import default_cute_launcher

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

EXP_PAIR = "_cute_exp_f32x2_parts("
DIV_PAIR = "_cute_exact_div_fast_f32x2("
MUL_PAIR = "cute.arch.mul_packed_f32x2("
ADD_PAIR = "cute.arch.add_packed_f32x2("
SUB_PAIR = "cute.arch.sub_packed_f32x2("


# Where the snippets' containers come from.  The pass follows a container
# only where the kernel allocates or loads it (the forms of its input, in its
# module docstring), which most snippets leave out: ``_run`` puts the binding
# of each of these names in front of a snippet that reads the name and binds
# it nowhere, and takes the bindings off the result.  The element types are
# left unknown, so an element is fp32 only where a snippet converts it.
_CONTAINERS = {
    "frag": "cute.make_rmem_tensor(4, element_type)",
    "other": "cute.make_rmem_tensor(4, element_type)",
    "src": "cute.make_rmem_tensor(4, element_type)",
    "packet": "cute.arch.load(ptr, vector_type)",
}


def _run(
    source: str,
    *,
    fast_math: bool = False,
    capability: tuple[int, int] | None = (10, 0),
    tensor_dtypes: dict[str, str] | None = None,
    constants: dict[str, int] | None = None,
    parameters: frozenset[str] | None = None,
    constexpr_parameters: frozenset[str] = frozenset(),
    typed_extrema: bool = True,
    exact_division: bool = False,
) -> str:
    body = ast.parse(textwrap.dedent(source)).body
    names = [node for statement in body for node in ast.walk(statement)]
    names = [node for node in names if isinstance(node, ast.Name)]
    bound = {node.id for node in names if isinstance(node.ctx, ast.Store)}
    bound |= parameters or frozenset()
    read = {node.id for node in names} - bound
    setup = ast.parse(
        "\n".join(
            f"{name} = {value}" for name, value in _CONTAINERS.items() if name in read
        )
    ).body
    body = pair_lane_math.pair_lane_math(
        setup + body,
        fast_math=fast_math,
        target_device_capability=capability,
        tensor_dtypes=tensor_dtypes,
        constants=constants,
        parameters=parameters,
        constexpr_parameters=constexpr_parameters,
        typed_extrema=typed_extrema,
        exact_division=exact_division,
    )
    assert all(map(operator.is_, body, setup))
    return ast.unparse(ast.Module(body=body[len(setup) :], type_ignores=[]))


def _same(source: str) -> str:
    return ast.unparse(ast.parse(textwrap.dedent(source)))


# --------------------------------------------------------------------------
# The pass on AST snippets
# --------------------------------------------------------------------------

_CONTAINERS_SETUP = f"frag = {_CONTAINERS['frag']}\n"
_EXP_SUM = """\
acc = cutlass.Float32(0)
for v in cutlass.range_constexpr(4):
    x = cutlass.Float32(frag[v]) - m
    e = cute.math.exp(cutlass.Float32(x))
    acc = acc + e
total = acc
"""


def test_exp_lanes_pair_and_keep_the_running_sum_in_lane_order() -> None:
    expected = """\
        acc = cutlass.Float32(0)
        for v_pair in cutlass.range_constexpr(2):
            x = cutlass.Float32(frag[2 * v_pair]) - m
            x_b = cutlass.Float32(frag[2 * v_pair + 1]) - m
            e_pa, e_pb, e_sa, e_sb = _cute_exp_f32x2_parts(cutlass.Float32(x), cutlass.Float32(x_b))
            e = e_pa * e_sa
            acc = acc + e
            e_b = e_pb * e_sb
            acc = acc + e_b
        total = acc
        """
    assert _run(_EXP_SUM) == _same(expected)


def test_the_whole_body_analyses_share_one_walk() -> None:
    # A large kernel's body holds hundreds of thousands of nodes, so the
    # analyses that read all of it iterate one walk of it (``_walked``) and
    # share one map of each node's parent; each of them walked every
    # statement again before, 22 or 23 walks of each statement here.
    body = ast.parse(textwrap.dedent(_CONTAINERS_SETUP + _EXP_SUM)).body
    walks: collections.Counter[int] = collections.Counter()
    walk = ast.walk

    def counted(node: ast.AST) -> Iterator[ast.AST]:
        walks[id(node)] += 1
        return walk(node)

    with patch.object(ast, "walk", counted):
        paired = pair_lane_math.pair_lane_math(
            list(body), fast_math=False, target_device_capability=(10, 0)
        )
    assert any(EXP_PAIR in ast.unparse(statement) for statement in paired)
    assert max(walks[id(statement)] for statement in body) <= 5, [
        walks[id(statement)] for statement in body
    ]


@pytest.mark.parametrize(
    ("fast_math", "capability"),
    [(True, (10, 0)), (False, (9, 0)), (False, None)],
    ids=["fast_math", "sm90", "unknown_target"],
)
def test_fast_math_and_targets_without_packed_fp32_stay_scalar(
    fast_math: bool, capability: tuple[int, int] | None
) -> None:
    assert _run(_EXP_SUM, fast_math=fast_math, capability=capability) == _same(_EXP_SUM)


@pytest.mark.parametrize(
    "loop",
    [
        "for v in cutlass.range_constexpr(3):",
        "for v in range(4):",
        "for v in cutlass.range_constexpr(0, 4, 1):",
    ],
    ids=["odd_extent", "lane_loop", "three_argument_range"],
)
def test_only_even_constexpr_v_loops_pair(loop: str) -> None:
    source = _EXP_SUM.replace("for v in cutlass.range_constexpr(4):", loop)
    assert _run(source) == _same(source)


_library_calls = pytest.mark.parametrize("name", ["erf", "log1p", "tanh"])


@_library_calls
def test_library_calls_pair_and_keep_the_running_sum_in_lane_order(name: str) -> None:
    source = f"""\
        for v in cutlass.range_constexpr(4):
            x = cutlass.Float32(frag[v])
            y = cute.math.{name}(x)
            acc = acc + y
        """
    expected = f"""\
        for v_pair in cutlass.range_constexpr(2):
            x = cutlass.Float32(frag[2 * v_pair])
            x_b = cutlass.Float32(frag[2 * v_pair + 1])
            y, y_b = _cute_{name}_f32x2(cutlass.Float32(x), cutlass.Float32(x_b))
            acc = acc + y
            acc = acc + y_b
        """
    assert _run(source) == _same(expected)
    assert _run(source, fast_math=True) == _same(source)
    assert _run(source, capability=(9, 0)) == _same(source)


@pytest.mark.parametrize(
    ("loop", "result", "pairs"),
    [
        ("y = cute.math.erf(x)\ntotal = total + y", "total", 0),
        # The name of the call is assigned again, to a sum or to another call.
        ("y = cute.math.erf(x)\ny = total + y", "y", 0),
        ("y = cute.math.erf(x)\ny = cute.math.tanh(y)", "y", 0),
        # Another value, and a loop that pairs.
        ("y = cute.math.erf(x + 1.0)\ntotal = total + y", "total", 1),
        ("y = cute.math.erf(x)\nsum_of_lane = total + y", "sum_of_lane", 2),
    ],
    ids=["one-value", "then-a-sum", "then-a-call", "two-values", "both-loops-pair"],
)
def test_an_erf_that_another_loop_keeps_scalar_stays_scalar(
    loop: str, result: str, pairs: int
) -> None:
    # A loop that assigns a name twice in one lane, here a running sum of its own for
    # each lane, does not pair.  LLVM computes the erf of both loops once if both are
    # scalar.  With a pair in the second loop alone, the kernel computes it twice.
    code = _run(f"""
sums = []
for v in cutlass.range_constexpr(4):
    x = cutlass.Float32(frag[v])
    total = (s0, s1, s2, s3)[v]
{textwrap.indent(loop, "    ")}
    sums.append(cutlass.BFloat16({result}).bitcast(cutlass.Uint16))
_cute_store_u16_vec(address, sums)
for v in cutlass.range_constexpr(4):
    x = cutlass.Float32(frag[v])
    y = cute.math.erf(x)
    out[v] = cutlass.BFloat16(y)
""")
    assert code.count("_cute_erf_f32x2(") == pairs


@pytest.mark.parametrize(
    ("frag", "between"),
    [
        (
            "cute.arch.load(ptr, vector_type)",
            "frag = cute.arch.load(next_ptr, vector_type)",
        ),
        ("cute.make_rmem_tensor(4, cutlass.Float32)", "frag[0] = cutlass.Float32(z)"),
    ],
    ids=["another-packet", "stored-into"],
)
def test_an_erf_of_a_fragment_that_changed_between_the_loops_pairs(
    frag: str, between: str
) -> None:
    def paired(between: str) -> int:
        return _run(f"""
frag = {frag}
for v in cutlass.range_constexpr(4):
    total = (s0, s1, s2, s3)[v]
    y = cute.math.erf(cutlass.Float32(frag[v]))
    total = total + y
{between}
for v in cutlass.range_constexpr(4):
    y = cute.math.erf(cutlass.Float32(frag[v]))
    out[v] = cutlass.BFloat16(y)
""").count("_cute_erf_f32x2(")

    assert paired("") == 0
    assert paired(between) == 1


@_library_calls
def test_what_reads_a_library_call_pairs_as_fp32(name: str) -> None:
    source = f"""\
        for v in cutlass.range_constexpr(2):
            x = cute.math.{name}(cutlass.Float32(frag[v]))
            y = cute.math.{name}(x)
            z = y * 3.0
            out[v] = cutlass.BFloat16(z)
        """
    code = _run(source)
    assert code.count(f"_cute_{name}_f32x2(") == 2
    assert f"cute.math.{name}(" not in code
    assert MUL_PAIR in code


@pytest.mark.parametrize(
    "arguments",
    [
        "frag[v]",
        "cutlass.Float64(frag[v])",
        "cutlass.Float32(frag[v]), fastmath=True",
        "cutlass.Float32(y)",
    ],
    ids=["unknown_dtype", "fp64", "fastmath", "running_value"],
)
def test_a_library_call_that_is_not_a_plain_fp32_lane_stays_scalar(
    arguments: str,
) -> None:
    source = f"""\
        for v in cutlass.range_constexpr(2):
            y = cute.math.tanh({arguments})
            out[v] = y
        """
    assert _run(source) == _same(source)


def test_an_exp_folded_into_a_sum_reuses_the_assignment_beside_it() -> None:
    # The reduction folds keep the dead ``e = exp(d)`` beside ``acc + exp(d)``:
    # the fold reads the paired ``e`` instead of a second exp.
    source = """\
        for v in cutlass.range_constexpr(2):
            d = cutlass.Float32(frag[v]) - m
            e = cute.math.exp(cutlass.Float32(d))
            acc = acc + cutlass.Float32(cute.math.exp(cutlass.Float32(d)))
        """
    expected = """\
        for v_pair in cutlass.range_constexpr(1):
            d = cutlass.Float32(frag[2 * v_pair]) - m
            d_b = cutlass.Float32(frag[2 * v_pair + 1]) - m
            e_pa, e_pb, e_sa, e_sb = _cute_exp_f32x2_parts(cutlass.Float32(d), cutlass.Float32(d_b))
            e = e_pa * e_sa
            acc = acc + cutlass.Float32(e)
            e_b = e_pb * e_sb
            acc = acc + cutlass.Float32(e_b)
        """
    assert _run(source) == _same(expected)


def test_a_nested_exp_gets_its_own_assignment() -> None:
    source = """\
        for v in cutlass.range_constexpr(2):
            vals.append(cutlass.Float32(cute.math.exp(cutlass.Float32(frag[v]))).bitcast(cutlass.Uint32))
        """
    expected = """\
        for v_pair in cutlass.range_constexpr(1):
            _helion_paired_call_pa, _helion_paired_call_pb, _helion_paired_call_sa, _helion_paired_call_sb = _cute_exp_f32x2_parts(cutlass.Float32(frag[2 * v_pair]), cutlass.Float32(frag[2 * v_pair + 1]))
            _helion_paired_call = _helion_paired_call_pa * _helion_paired_call_sa
            vals.append(cutlass.Float32(_helion_paired_call).bitcast(cutlass.Uint32))
            _helion_paired_call_b = _helion_paired_call_pb * _helion_paired_call_sb
            vals.append(cutlass.Float32(_helion_paired_call_b).bitcast(cutlass.Uint32))
        """
    assert _run(source) == _same(expected)


def test_an_exp_assigned_over_its_operand_is_not_reused() -> None:
    # ``y = exp(y)`` holds the exp of the earlier ``y``, and the later
    # ``exp(y)`` reads the new one: it gets an assignment of its own (the
    # pair of ``z`` rewrites the loop).
    source = """\
        c = cutlass.Float32(cp)
        frag = cute.make_rmem_tensor(2, cutlass.Float32)
        out = cute.make_rmem_tensor(2, cutlass.Float32)
        for v in cutlass.range_constexpr(2):
            y = cute.math.exp(cutlass.Float32(y))
            z = cutlass.Float32(frag[v]) + c
            out[v] = cutlass.Float32(cute.math.exp(cutlass.Float32(y))) + z
        """
    code = _run(source)
    assert "z, z_b = " + ADD_PAIR in code, code
    assert "_helion_paired_call = cute.math.exp(cutlass.Float32(y))" in code, code
    assert "_helion_paired_call_b = cute.math.exp(cutlass.Float32(y))" in code, code


def test_conditional_arms_and_nested_scopes_are_not_hoisted() -> None:
    # Hoisting an exp out of a conditional arm would evaluate it always, out
    # of a lambda would read its parameter outside it.
    source = """\
        for v in cutlass.range_constexpr(2):
            y = cute.math.exp(cutlass.Float32(frag[v])) if flag else cutlass.Float32(0)
            f = lambda q: cute.math.exp(cutlass.Float32(q))
            out[v] = y + f(frag[v])
        """
    assert _run(source) == _same(source)


def test_exact_divisions_by_an_invariant_divisor_pair() -> None:
    source = """\
        for v in cutlass.range_constexpr(2):
            e = cutlass.Float32(frag[v])
            q = cutlass.Float32(_cute_exact_div_fast_f32(e, s, y))
            lo = cute.arch.fmin(lo, cute.math.abs(e), nan=True)
            out[v] = q
        """
    expected = """\
        for v_pair in cutlass.range_constexpr(1):
            e = cutlass.Float32(frag[2 * v_pair])
            e_b = cutlass.Float32(frag[2 * v_pair + 1])
            q, q_b = _cute_exact_div_fast_f32x2(e, e_b, s, y)
            lo = cute.arch.fmin(lo, cute.math.abs(e), nan=True)
            out[2 * v_pair] = q
            lo = cute.arch.fmin(lo, cute.math.abs(e_b), nan=True)
            out[2 * v_pair + 1] = q_b
        """
    assert _run(source) == _same(expected)
    # A divisor the loop assigns is no invariant.
    varying = """\
        for v in cutlass.range_constexpr(2):
            e = cutlass.Float32(frag[v])
            s = e + 1.0
            q = cutlass.Float32(_cute_exact_div_fast_f32(e, s, y))
            out[v] = q
        """
    assert DIV_PAIR not in _run(varying)


def test_an_exp_feeding_a_division_pairs_both() -> None:
    # Lane ``b``'s exp product is emitted right after the pair when the next
    # pair reads it.
    source = """\
        for v in cutlass.range_constexpr(2):
            d = cutlass.Float32(frag[v]) - m
            e = cute.math.exp(cutlass.Float32(d))
            q = _cute_exact_div_fast_f32(e, s, y)
            acc = acc + q
        """
    expected = """\
        for v_pair in cutlass.range_constexpr(1):
            d = cutlass.Float32(frag[2 * v_pair]) - m
            d_b = cutlass.Float32(frag[2 * v_pair + 1]) - m
            e_pa, e_pb, e_sa, e_sb = _cute_exp_f32x2_parts(cutlass.Float32(d), cutlass.Float32(d_b))
            e = e_pa * e_sa
            e_b = e_pb * e_sb
            q, q_b = _cute_exact_div_fast_f32x2(e, e_b, s, y)
            acc = acc + q
            acc = acc + q_b
        """
    assert _run(source) == _same(expected)
    # NVVM contracts the product into an add that also reads the exp
    # wherever the product sits in the unrolled body: the division pairs
    # all the same.
    summed = """\
        for v in cutlass.range_constexpr(2):
            d = cutlass.Float32(frag[v]) - m
            e = cute.math.exp(cutlass.Float32(d))
            q = _cute_exact_div_fast_f32(e, s, y)
            acc = acc + q
            sum_e = sum_e + e
        """
    expected = """\
        for v_pair in cutlass.range_constexpr(1):
            d = cutlass.Float32(frag[2 * v_pair]) - m
            d_b = cutlass.Float32(frag[2 * v_pair + 1]) - m
            e_pa, e_pb, e_sa, e_sb = _cute_exp_f32x2_parts(cutlass.Float32(d), cutlass.Float32(d_b))
            e = e_pa * e_sa
            e_b = e_pb * e_sb
            q, q_b = _cute_exact_div_fast_f32x2(e, e_b, s, y)
            acc = acc + q
            sum_e = sum_e + e
            acc = acc + q_b
            sum_e = sum_e + e_b
        """
    assert _run(summed) == _same(expected)


def test_a_statement_between_an_exp_and_its_division_runs_after_the_product() -> None:
    # The division's lane ``b`` operand reads the exp through a rounding to
    # bf16: lane ``b``'s deferred exp product is emitted before the moved
    # statements that read it, in the order of the loop body.
    source = """\
        for v in cutlass.range_constexpr(2):
            d = cutlass.Float32(frag[v]) - m
            e = cute.math.exp(cutlass.Float32(d))
            r = cutlass.Float32(cutlass.BFloat16(e))
            q = _cute_exact_div_fast_f32(r, s, y)
            acc = acc + q
        """
    expected = """\
        for v_pair in cutlass.range_constexpr(1):
            d = cutlass.Float32(frag[2 * v_pair]) - m
            d_b = cutlass.Float32(frag[2 * v_pair + 1]) - m
            e_pa, e_pb, e_sa, e_sb = _cute_exp_f32x2_parts(cutlass.Float32(d), cutlass.Float32(d_b))
            e = e_pa * e_sa
            r = cutlass.Float32(cutlass.BFloat16(e))
            e_b = e_pb * e_sb
            r_b = cutlass.Float32(cutlass.BFloat16(e_b))
            q, q_b = _cute_exact_div_fast_f32x2(r, r_b, s, y)
            acc = acc + q
            acc = acc + q_b
        """
    assert _run(source) == _same(expected)


def test_lane_b_reads_of_a_running_value_keep_the_pair_scalar() -> None:
    # Lane ``b``'s ``m_new`` reads the running max lane ``a`` updates later
    # in the trip: computing it early would read the stale max.
    source = """\
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(frag[v])
            m_new = cute.arch.fmax(m, x)
            acc = acc * cute.math.exp(cutlass.Float32(m - m_new)) + cute.math.exp(cutlass.Float32(x - m_new))
            m = m_new
        """
    assert _run(source) == _same(source)


def test_a_running_value_a_lane_updates_twice_keeps_lane_order() -> None:
    # The window trackers of a speculated quotient: each lane updates the
    # running minimum twice.  Those statements keep their order, lane ``a``'s
    # then lane ``b``'s, and the exps still pair.
    source = """\
        lo = cutlass.Float32(float('inf'))
        for v in cutlass.range_constexpr(4):
            x = cutlass.Float32(frag[v])
            e = cute.math.exp(cutlass.Float32(x))
            lo = cute.arch.fmin(lo, cute.math.abs(x))
            lo = cute.arch.fmin(lo, cute.math.abs(e))
            out[v] = e
        total = lo
        """
    expected = """\
        lo = cutlass.Float32(float('inf'))
        for v_pair in cutlass.range_constexpr(2):
            x = cutlass.Float32(frag[2 * v_pair])
            x_b = cutlass.Float32(frag[2 * v_pair + 1])
            e_pa, e_pb, e_sa, e_sb = _cute_exp_f32x2_parts(cutlass.Float32(x), cutlass.Float32(x_b))
            e = e_pa * e_sa
            lo = cute.arch.fmin(lo, cute.math.abs(x))
            lo = cute.arch.fmin(lo, cute.math.abs(e))
            out[2 * v_pair] = e
            e_b = e_pb * e_sb
            lo = cute.arch.fmin(lo, cute.math.abs(x_b))
            lo = cute.arch.fmin(lo, cute.math.abs(e_b))
            out[2 * v_pair + 1] = e_b
        total = lo
        """
    assert _run(source) == _same(expected)


def test_a_local_assigned_twice_keeps_the_loop_scalar() -> None:
    # Lane ``b``'s copy of ``x`` would need both bindings renamed in order.
    source = """\
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(frag[v])
            x = x * 2.0
            e = cute.math.exp(cutlass.Float32(x))
            out[v] = e
        """
    assert _run(source) == _same(source)


def test_loads_and_stored_tensors_keep_the_pair_scalar() -> None:
    load = """\
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32((src.iterator + v).load())
            e = cute.math.exp(cutlass.Float32(x))
            out[v] = e
        """
    assert _run(load) == _same(load)
    # Lane ``b`` indexes a register tensor lane ``a`` stores into.
    stored = """\
        for v in cutlass.range_constexpr(2):
            frag[v] = cutlass.Float32(frag[v]) * 2.0
            e = cute.math.exp(cutlass.Float32(frag[v]))
            out[v] = e
        """
    assert _run(stored) == _same(stored)
    # ... or a packet a call statement appends to.
    appended = """\
        for v in cutlass.range_constexpr(2):
            parts.append(cutlass.Float32(frag[v]))
            e = cute.math.exp(cutlass.Float32(parts[v]))
            out[v] = e
        """
    assert _run(appended) == _same(appended)


@pytest.mark.parametrize(
    "setup",
    [
        "alias = frag",
        "alias = frag[None]",
        "alias = cute.make_rmem_tensor(2, cutlass.Float32)\nfrag = alias",
    ],
    ids=["alias", "view", "aliased_by"],
)
def test_lane_b_reads_of_storage_lane_a_writes_under_another_name_stay_scalar(
    setup: str,
) -> None:
    # Lane ``a`` stores through ``alias`` into the storage lane ``b``'s exp
    # reads as ``frag``: run early, that exp would read the element before
    # lane ``a``'s trip writes it.  Two fragments of their own pair.
    source = """\
        frag = cute.make_rmem_tensor(2, cutlass.Float32)
        SETUP
        for v in cutlass.range_constexpr(2):
            alias[v] = cutlass.Float32(1.0)
            e = cute.math.exp(cutlass.Float32(frag[v]))
            vals.append(e)
        """
    shared = textwrap.dedent(source).replace("SETUP", setup)
    assert _run(shared) == _same(shared)
    own = textwrap.dedent(source).replace(
        "SETUP", "alias = cute.make_rmem_tensor(2, cutlass.Float32)"
    )
    assert EXP_PAIR in _run(own)


def test_a_fragment_appended_to_a_list_may_be_written_through_it() -> None:
    # ``zero_fragments(frags)`` may write ``frag`` through the list it was
    # appended to: run early, lane ``b``'s exp would read its element before
    # lane ``a``'s call writes it.  An appended loaded packet is a value.
    source = """\
        frags = []
        frag = cute.make_rmem_tensor(2, cutlass.Float32)
        frags.append(frag)
        for v in cutlass.range_constexpr(2):
            e = cute.math.exp(cutlass.Float32(frag[v]))
            zero_fragments(frags)
            vals.append(e)
        """
    assert _run(source) == _same(source)
    loaded = source.replace(
        "cute.make_rmem_tensor(2, cutlass.Float32)", "cute.arch.load(ptr, vector_type)"
    )
    assert EXP_PAIR in _run(loaded)


def test_a_loaded_packet_read_back_from_its_list_pairs() -> None:
    # The loads-first lane unroll appends each lane's packet to a list and
    # reads it back: a loaded packet, which no store reaches.
    source = """\
        packets = []
        for lane in range(2):
            vec = cute.arch.load(ptr, vector_type)
            packets.append(vec)
        for lane in range(2):
            vec = packets[lane]
            for v in cutlass.range_constexpr(2):
                e = cute.math.exp(cutlass.Float32(vec[v]))
                vals.append(e)
        """
    assert EXP_PAIR in _run(source)


@pytest.mark.parametrize(
    ("write", "read"),
    [
        ("frag[v] = cutlass.Float32(src[v])", "operator.getitem(frag, v)"),
        ("write_into(holder)", "holder.frag[v]"),
    ],
    ids=["getitem", "attribute"],
)
def test_reads_of_a_container_spelled_another_way_keep_their_place(
    write: str, read: str
) -> None:
    # Lane ``b``'s exp reads the element lane ``b``'s store (or call) has
    # just changed: run early, it would read the old one.
    source = f"""\
        for v in cutlass.range_constexpr(2):
            {write}
            e = cute.math.exp(cutlass.Float32({read}))
            vals.append(e)
        """
    assert _run(source) == _same(source)


def test_an_exp_of_storage_an_alias_writes_is_not_reused() -> None:
    # ``alias[v] = 0`` writes the element the second exp reads, so that exp
    # is no repeat of ``old``.  The plain sum pairs, keeping the rewrite.
    source = """\
        c = cutlass.Float32(cp)
        alias = frag
        for v in cutlass.range_constexpr(2):
            old = cute.math.exp(cutlass.Float32(frag[v]))
            alias[v] = cutlass.Float32(0.0)
            y = cutlass.Float32(cute.math.exp(cutlass.Float32(frag[v]))) + c
            s = cutlass.Float32(src[v]) + c
            vals.append(old)
            vals.append(y)
            vals.append(s)
        """
    code = _run(source)
    assert ADD_PAIR in code and "cutlass.Float32(old) + c" not in code, code


@pytest.mark.parametrize(
    ("setup", "read"),
    [
        ("frags = [frag]", "frags[0][v]"),
        ("frags = []\nfrags.append(frag)", "frags[0][v]"),
        ("view = cute.make_tensor(frag.iterator, layout)\nalias = view", "alias[v]"),
    ],
    ids=["listed", "appended", "alias_of_a_view"],
)
def test_lane_b_reads_through_a_list_or_an_alias_of_storage_lane_a_writes(
    setup: str, read: str
) -> None:
    # Lane ``b``'s exp reads ``frag`` through the list it is in or through an
    # alias of a view of it: run early, it would read the element before
    # lane ``b``'s own store writes it.  So does a list of another fragment
    # (a list that holds storage is not followed, ``_storage_followed``); a
    # list of scalars pairs.
    source = """\
        frag = cute.make_rmem_tensor(2, cutlass.Float32)
        SETUP
        for v in cutlass.range_constexpr(2):
            frag[v] = cutlass.Float32(src[v])
            e = cute.math.exp(cutlass.Float32(READ))
            vals.append(e)
        """
    shared = textwrap.dedent(source).replace("SETUP", setup).replace("READ", read)
    assert _run(shared) == _same(shared)
    other = (
        textwrap.dedent(source)
        .replace(
            "SETUP",
            "other = cute.make_rmem_tensor(2, cutlass.Float32)\nfrags = [other]",
        )
        .replace("READ", "frags[0][v]")
    )
    assert _run(other) == _same(other)
    scalars = (
        textwrap.dedent(source)
        .replace("SETUP", "loads = [cutlass.Float32(a), cutlass.Float32(b)]")
        .replace("READ", "loads[v]")
    )
    assert EXP_PAIR in _run(scalars)


def test_an_exp_of_storage_written_through_its_list_is_not_reused() -> None:
    # ``frag[v] = 0`` writes the element the second exp reads through
    # ``frags``, so that exp is no repeat of ``old``.
    source = """\
        frag = cute.make_rmem_tensor(2, cutlass.Float32)
        frags = [frag]
        for v in cutlass.range_constexpr(2):
            old = cute.math.exp(cutlass.Float32(frags[0][v]))
            frag[v] = cutlass.Float32(0.0)
            y = cute.math.exp(cutlass.Float32(frags[0][v])) + c
            vals.append(old)
            vals.append(y)
        """
    assert _run(source) == _same(source)


def test_the_lane_index_is_no_invariant_divisor() -> None:
    # Each lane divides by its own index: the exps pair, the divisions not.
    source = """\
        y = cutlass.Float32(yp)
        for v in cutlass.range_constexpr(2):
            e = cute.math.exp(cutlass.Float32(frag[v]))
            q = _cute_exact_div_fast_f32(e, v, y)
            vals.append(q)
        """
    code = _run(source)
    assert EXP_PAIR in code and DIV_PAIR not in code, code


def test_an_exp_assigned_through_a_conversion_pairs() -> None:
    source = """\
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(frag[v])
            y = cutlass.Float32(cute.math.exp(cutlass.Float32(x)))
            vals.append(y)
        """
    assert EXP_PAIR in _run(source)


def test_names_read_after_the_loop_keep_their_names() -> None:
    source = """\
        for v in cutlass.range_constexpr(2):
            d = cutlass.Float32(frag[v]) - m
            e = cute.math.exp(cutlass.Float32(d))
            last = e
        result = last
        """
    expected = """\
        for v_pair in cutlass.range_constexpr(1):
            d = cutlass.Float32(frag[2 * v_pair]) - m
            d_b = cutlass.Float32(frag[2 * v_pair + 1]) - m
            e_pa, e_pb, e_sa, e_sb = _cute_exp_f32x2_parts(cutlass.Float32(d), cutlass.Float32(d_b))
            e = e_pa * e_sa
            last = e
            e_b = e_pb * e_sb
            last = e_b
        result = last
        """
    assert _run(source) == _same(expected)


def test_a_v_loop_whose_index_is_read_after_it_stays_scalar() -> None:
    # After the loop ``v`` holds its last lane; the paired loop binds
    # ``v_pair`` instead.
    source = """\
        for v in cutlass.range_constexpr(2):
            e = cute.math.exp(cutlass.Float32(frag[v]))
            vals.append(e)
        last = v
        """
    assert _run(source) == _same(source)
    assert EXP_PAIR in _run(source.replace("last = v", "last = 1"))


def test_a_lambda_keeps_its_parameters_in_the_lane_copy() -> None:
    # Lane ``b``'s copy renames the local ``a``, but not the parameter of the
    # combine, which shadows it.
    source = """\
        for v in cutlass.range_constexpr(2):
            a = cute.math.exp(cutlass.Float32(frag[v]))
            r = cute.arch.warp_reduction(a, lambda a, b: cute.arch.fmax(a, b))
            vals.append(r)
        """
    code = _run(source)
    assert EXP_PAIR in code
    assert "warp_reduction(a_b, lambda a, b: cute.arch.fmax(a, b))" in code, code


def test_nested_v_loops_pair_inside_lane_loops_and_branches() -> None:
    source = """\
        for lane in range(2):
            if lane_ok:
                for v in cutlass.range_constexpr(2):
                    e = cute.math.exp(cutlass.Float32(frag[lane * 2 + v]))
                    out[lane * 2 + v] = e
        """
    code = _run(source)
    assert code.count(EXP_PAIR) == 1
    assert "for v_pair in cutlass.range_constexpr(1):" in code
    assert "out[lane * 2 + (2 * v_pair + 1)] = e_b" in code


_ARITHMETIC = """\
w = cutlass.Float32(wp)
b = cutlass.Float32(bp)
vals = []
for v in cutlass.range_constexpr(2):
    x = cutlass.Float32(frag[v])
    y = x * w
    z = y * y
    s = x * w
    t = s + b
    u = cute.math.fma(x, w, b)
    vals.append(cutlass.BFloat16(z))
    vals.append(cutlass.BFloat16(t))
    vals.append(cutlass.BFloat16(u))
"""


def test_fp32_arithmetic_pairs_unless_it_could_contract() -> None:
    # ``y`` feeds only a product and ``z`` only a conversion, so they pair,
    # as does the explicit fma.  ``s`` feeds the sum ``t``, which NVVM fuses
    # into an FFMA: both stay scalar in each lane.
    expected = """\
        w = cutlass.Float32(wp)
        b = cutlass.Float32(bp)
        vals = []
        for v_pair in cutlass.range_constexpr(1):
            x = cutlass.Float32(frag[2 * v_pair])
            x_b = cutlass.Float32(frag[2 * v_pair + 1])
            y, y_b = cute.arch.mul_packed_f32x2((cutlass.Float32(x), cutlass.Float32(x_b)), (cutlass.Float32(w), cutlass.Float32(w)))
            z, z_b = cute.arch.mul_packed_f32x2((cutlass.Float32(y), cutlass.Float32(y_b)), (cutlass.Float32(y), cutlass.Float32(y_b)))
            s = x * w
            t = s + b
            u, u_b = cute.arch.fma_packed_f32x2((cutlass.Float32(x), cutlass.Float32(x_b)), (cutlass.Float32(w), cutlass.Float32(w)), (cutlass.Float32(b), cutlass.Float32(b)))
            vals.append(cutlass.BFloat16(z))
            vals.append(cutlass.BFloat16(t))
            vals.append(cutlass.BFloat16(u))
            s_b = x_b * w
            t_b = s_b + b
            vals.append(cutlass.BFloat16(z_b))
            vals.append(cutlass.BFloat16(t_b))
            vals.append(cutlass.BFloat16(u_b))
        """
    assert _run(_ARITHMETIC) == _same(expected)


def test_a_sum_of_a_fragment_holding_a_product_stays_scalar() -> None:
    # The fragment's element is the product the first loop stored: NVVM may
    # fuse it into the second loop's sum, which therefore stays scalar.  An
    # element of a fragment holding loaded values pairs.
    source = """\
        w = cutlass.Float32(wp)
        frag = cute.make_rmem_tensor(2, cutlass.Float32)
        held = cute.make_rmem_tensor(2, cutlass.Float32)
        for v in cutlass.range_constexpr(2):
            frag[v] = cutlass.Float32(src[v]) * w
            held[v] = cutlass.Float32(src[v])
        vals = []
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(other[v])
            t = x + frag[v]
            u = x + held[v]
            vals.append(cutlass.BFloat16(t))
            vals.append(cutlass.BFloat16(u))
        """
    code = _run(source)
    assert "t = x + frag[2 * v_pair]" in code
    assert ADD_PAIR in code and code.count(ADD_PAIR) == 1


@pytest.mark.parametrize(
    ("statement", "read"),
    [
        ("y = x * q", "y"),
        ("y = x * 1", "y"),
        ("y = cutlass.Float32(cute.math.tanh(x)) + w", "y"),
        ("k = v * 4", "frag[k]"),
    ],
    ids=[
        "operand_of_unknown_type",
        "identity_product",
        "sum_of_a_math_call",
        "integers",
    ],
)
def test_arithmetic_that_is_not_plain_fp32_stays_scalar(
    statement: str, read: str
) -> None:
    # An operand whose type the pass cannot tell, a product NVVM folds to its
    # operand, a sum whose operand may end in an inlined product, and index
    # arithmetic.
    source = f"""\
        w = cutlass.Float32(wp)
        vals = []
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(frag[v])
            {statement}
            vals.append(cutlass.BFloat16({read}))
        """
    assert _run(source) == _same(source)


@pytest.mark.parametrize(
    "fold",
    [
        "m / 1.0",
        "m * -1.0",
        "m / -1.0",
        "-1.0 * m",
        "m / cutlass.Float32(1.0)",
        "m - 0.0",
        "m - 0",
        "m + -0.0",
        "-0.0 + m",
        "-0.0 - m",
        "m + cutlass.Float32(-0.0)",
        "m - z",
        "m - v",
        "cutlass.Float32(cutlass.Float64(m))",
    ],
)
def test_a_product_through_a_unit_fold_still_feeds_its_sum(fold: str) -> None:
    # NVVM folds ``m / 1`` and ``m - 0.0`` to ``m``, ``-0.0 - m`` and the -1
    # forms to ``-m``, and ``Float32(Float64(m))`` back to ``m``, whatever
    # spells the constant, then fuses ``m``'s product into the sum: the
    # product and the sum stay scalar.  ``z`` may be either zero, and the
    # lane index is 0 in lane 0.
    source = f"""\
        w = cutlass.Float32(wp)
        c = cutlass.Float32(cp)
        z = 0.0
        if flag:
            z = -0.0
        vals = []
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(frag[v])
            m = x * w
            n = {fold}
            t = n + c
            vals.append(cutlass.BFloat16(t))
        """
    assert _run(source) == _same(source)


def test_a_product_through_another_constexpr_loop_s_index_feeds_its_sum() -> None:
    # ``u`` is 1 in the outer loop's second trip: NVVM folds ``t * u`` to
    # ``t`` and fuses ``t``'s product into the sum, so ``t`` stays scalar.
    # A factor that folds nowhere leaves ``t`` to pair.
    source = """\
        w = cutlass.Float32(x)
        acc = cutlass.Float32(0.0)
        for u in cutlass.range_constexpr(2):
            for v in cutlass.range_constexpr(2):
                t = cutlass.Float32(frag[v]) * w
                s = t * u
                acc = acc + s
        """
    assert _run(source) == _same(source)
    assert MUL_PAIR in _run(source.replace("t * u", "t * 2.0"))


def test_a_product_through_a_bitcast_round_trip_feeds_its_sum() -> None:
    # LLVM folds ``bitcast(bitcast(p))`` back to ``p`` and fuses the product
    # into the sum, through the integer conversion that keeps its bits; an
    # integer change of the bits ends the product.
    source = """\
        w = cutlass.Float32(wp)
        c = cutlass.Float32(cp)
        for v in cutlass.range_constexpr(2):
            p = cutlass.Float32(frag[v]) * w
            t = cutlass.Float32(p).bitcast(cutlass.Uint32)
            q = cutlass.Uint32(t).bitcast(cutlass.Float32)
            s = q + c
            vals.append(cutlass.BFloat16(s))
        """
    assert _run(source) == _same(source)
    assert ADD_PAIR in _run(source.replace("Uint32(t)", "Uint32(t + 1)"))


@pytest.mark.parametrize("fold", ["m + 0.0", "m - -0.0", "m - 1.0", "0.0 - m"])
def test_a_sum_whose_constant_does_not_fold_is_no_product(fold: str) -> None:
    # ``m + 0.0`` turns -0.0 into +0.0, so NVVM keeps it, and so it keeps the
    # others: ``n`` is a sum, and the sum reading it pairs.
    source = f"""\
        w = cutlass.Float32(wp)
        c = cutlass.Float32(cp)
        vals = []
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(frag[v])
            m = x * w
            n = {fold}
            t = n + c
            vals.append(cutlass.BFloat16(t))
        """
    code = _run(source)
    assert code.count(ADD_PAIR) == 1 and "t, t_b = " in code, code


def test_operands_of_unknown_origin_may_be_products() -> None:
    # A product of operands of unknown type, an element of a list a product
    # was appended to and of a fragment written by a call: each may be a
    # product NVVM fuses into the sum, which stays scalar (and so does the
    # appended product).  An element of a loaded packet is no product.
    source = """\
        c = cutlass.Float32(cp)
        w = cutlass.Float32(wp)
        stash = []
        frag = cute.make_rmem_tensor(2, cutlass.Float32)
        frag.store(vector)
        packet = cute.arch.load(ptr, vector_type)
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(src[v])
            stash.append(x * w)
        vals = []
        for v in cutlass.range_constexpr(2):
            y = p[v] * q[v]
            s = cutlass.Float32(y) + c
            t = cutlass.Float32(stash[v]) + c
            u = frag[v] + c
            z = cutlass.Float32(packet[v]) + c
            vals.append(cutlass.BFloat16(s))
            vals.append(cutlass.BFloat16(t))
            vals.append(cutlass.BFloat16(u))
            vals.append(cutlass.BFloat16(z))
        """
    code = _run(source)
    assert MUL_PAIR not in code, code
    assert code.count(ADD_PAIR) == 1 and "z, z_b = " in code, code


def test_a_call_may_end_in_a_product_unless_known_not_to() -> None:
    # A grouped reduction by product ends in a multiply, and so may a helper
    # NVVM inlines: the sums reading them stay scalar.  A reduction by sum
    # ends in its add, and the sum reading it pairs.
    source = """\
        r = cutlass.Float32(_cute_grouped_reduce_warp(acc, 'prod', cutlass.Float32(1.0), lane, pre=1, group_span=32))
        s = cutlass.Float32(_cute_grouped_reduce_warp(acc, 'sum', cutlass.Float32(0.0), lane, pre=1, group_span=32))
        h = cutlass.Float32(_scaled(acc))
        packet = cute.arch.load(ptr, vector_type)
        vals = []
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(packet[v])
            t = x + r
            u = x + s
            w = x + h
            vals.append(cutlass.BFloat16(t))
            vals.append(cutlass.BFloat16(u))
            vals.append(cutlass.BFloat16(w))
        """
    code = _run(source)
    assert code.count(ADD_PAIR) == 1 and "u, u_b = " in code, code


def test_a_rounded_division_is_no_product() -> None:
    # A mean is the round-to-nearest division (``div.rn.f32``), a quotient
    # rounded once: the difference from it pairs, as a LayerNorm's centring
    # did while its mean was a ``/`` by 768.  Without a rounding mode, with
    # none (``rounding=None``, the plain division) or with a flag the DSL
    # obeys before the mode (``approx``, ``full``, by keyword or by
    # position) the call may end in a product.
    source = """\
        m = cute.math.div(cutlass.Float32(total), cutlass.Float32({count}){rounding})
        packet = cute.arch.load(ptr, vector_type)
        vals = []
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(packet[v])
            d = x - m
            vals.append(cutlass.BFloat16(d))
        """
    rounded = ", rounding=cute.math.RoundingMode.NEAREST_EVEN"
    assert SUB_PAIR in _run(source.format(count="n", rounding=rounded))
    for flags in (
        "",
        ", rounding=None",
        f"{rounded}, approx=True",
        f"{rounded}, full=True",
        f", False, True{rounded}",
    ):
        assert SUB_PAIR not in _run(source.format(count="n", rounding=flags)), flags
    # At any count, and whichever division ``/`` is: the call is no ``/``,
    # which is a possible product by default and at a power of two under
    # ``cute_exact_division`` (``test_a_quotient_may_be_a_product``).
    for count in ("768", "256", "1"):
        for exact_division in (False, True):
            code = _run(
                source.format(count=count, rounding=rounded),
                exact_division=exact_division,
            )
            assert SUB_PAIR in code, (count, exact_division)
    module = source.format(count="_RDIM_SIZE_1", rounding=rounded)
    assert SUB_PAIR in _run(module, constants={"_RDIM_SIZE_1": 1024})
    assert SUB_PAIR in _run(module, parameters=frozenset({"total", "ptr"}))


@pytest.mark.parametrize(
    "store",
    [
        "    frag[v] *= w\n",
        "    view = frag[None]\n    view[v] = cutlass.Float32(src[v]) * w\n",
    ],
    ids=["augmented", "view"],
)
def test_a_product_stored_another_way_reaches_the_fragment(store: str) -> None:
    # ``frag[v] *= w`` stores ``frag[v] * w``, and a store through the view
    # ``view`` of ``frag`` lands in ``frag``: either way NVVM may contract
    # the product into the last loop's sum, which stays scalar.
    source = (
        "w = cutlass.Float32(wp)\n"
        "c = cutlass.Float32(cp)\n"
        "frag = cute.make_rmem_tensor(2, cutlass.Float32)\n"
        "for v in cutlass.range_constexpr(2):\n"
        "    frag[v] = cutlass.Float32(src[v])\n"
        "for v in cutlass.range_constexpr(2):\n"
        f"{store}"
        "vals = []\n"
        "for v in cutlass.range_constexpr(2):\n"
        "    t = frag[v] + c\n"
        "    vals.append(cutlass.BFloat16(t))\n"
    )
    assert ADD_PAIR not in _run(source)
    assert ADD_PAIR in _run(source.replace(store, "    out[v] = frag[v]\n"))


@pytest.mark.parametrize(
    "store",
    [
        (
            "for v in cutlass.range_constexpr(2):\n"
            "    frags[0][v] = cutlass.Float32(src[v]) * w\n"
        ),
        (
            "for frag in frags:\n"
            "    for v in cutlass.range_constexpr(2):\n"
            "        frag[v] = cutlass.Float32(src[v]) * w\n"
        ),
    ],
    ids=["index_chain", "loop_over_the_list"],
)
def test_a_product_stored_through_a_list_reaches_the_fragment(store: str) -> None:
    # Either store puts a product into ``c`` through the list it was
    # appended to: NVVM may contract it into the last loop's sum, which
    # stays scalar.  Without the list the sum pairs.
    source = (
        "w = cutlass.Float32(wp)\n"
        "b = cutlass.Float32(bp)\n"
        "c = cute.make_rmem_tensor(2, cutlass.Float32)\n"
        "for v in cutlass.range_constexpr(2):\n"
        "    c[v] = cutlass.Float32(src[v])\n"
        "frags = []\n"
        "frags.append(c)\n"
        f"{store}"
        "vals = []\n"
        "for v in cutlass.range_constexpr(2):\n"
        "    t = cutlass.Float32(c[v]) + b\n"
        "    vals.append(cutlass.BFloat16(t))\n"
    )
    assert ADD_PAIR not in _run(source)
    assert ADD_PAIR in _run(source.replace("frags.append(c)\n", "").replace(store, ""))


def test_a_shuffle_reduction_by_max_is_no_product() -> None:
    # A warp reduction ends in its combine: a max is no product, so the
    # difference reading it pairs; a reduction by product may end in one.
    source = """\
        m = cutlass.Float32(cute.arch.warp_reduction_max(acc, op=_cute_nan_max, threads_in_group=32))
        p = cutlass.Float32(cute.arch.warp_reduction(acc, lambda a, b: a * b, threads_in_group=32))
        vals = []
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(frag[v])
            d = x - m
            e = x - p
            vals.append(cutlass.BFloat16(d))
            vals.append(cutlass.BFloat16(e))
        """
    code = _run(source)
    assert code.count(SUB_PAIR) == 1 and "d, d_b = " in code, code


def test_a_difference_from_an_fp32_extremum_pairs() -> None:
    # A row's shift folded with a loop invariant (the maximum of a softmax
    # with a sink column): ``cute.math.max`` of fp32 operands is an fp32
    # value and no product, so the differences reading it pair.  With an
    # operand of unknown type the extremum's type is unknown too.
    source = """\
        peak = cute.math.max(cutlass.Float32(amax), cutlass.Float32(sink), propagate_nan=True)
        low = cute.math.min(cutlass.Float32(amax), 0.0)
        other = cute.math.max(cutlass.Float32(amax), unknown, propagate_nan=True)
        vals = []
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(frag[v])
            d = x - peak
            f = d - low
            e = x - other
            vals.append(cutlass.BFloat16(f))
            vals.append(cutlass.BFloat16(e))
        """
    code = _run(source)
    assert code.count(SUB_PAIR) == 2, code
    assert "d, d_b = " in code and "f, f_b = " in code, code
    # Without the extremum's type (a binding whose code an unversioned AOT
    # bundle may hold) the differences stay scalar, as they were.
    assert SUB_PAIR not in _run(source, typed_extrema=False)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _log1p_below_a_floored_maximum(
    x: torch.Tensor, top: torch.Tensor, floor: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        shift = torch.maximum(top[tile], floor[tile])
        out[tile, :] = torch.log1p(shift[:, None] - x[tile, :])
    return out


def test_an_unversioned_aot_bundle_pairs_no_log1p_by_an_extremums_type() -> None:
    # A paired log1p is a call of a helper that the standalone export of an
    # unversioned AOT bundle does not take.  The log1p of a difference from
    # the maximum of two row values pairs by the extremum's type: not in a
    # binding whose code such a bundle may hold, which keeps the scalar
    # log1p it had.
    args = (torch.empty(64, 256), torch.empty(64), torch.empty(64))
    helper = "_cute_log1p_f32x2"
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_log1p_below_a_floored_maximum, args)
        config = bound.config_spec.default_config().config | {"cute_vector_widths": [2]}
        config = bound.config_spec.normalized_config(helion.Config(**config))
        assert helper in bound.to_code(config)
        held = cpu_bind(_log1p_below_a_floored_maximum, args)
        held.config_spec.unversioned_aot_owner = True
        assert helper not in held.to_code(config)
        # A stage of that kernel is a binding of its own, rendered while the
        # kernel's environment waits: it keeps the scalar log1p as well.
        stage = cpu_bind(_log1p_below_a_floored_maximum, args)
        assert not stage.config_spec.unversioned_aot_code
        with held.env, held.env.suspend():
            assert helper not in stage.to_code(config)
        assert helper in stage.to_code(config)


@pytest.mark.parametrize(
    ("extremum", "pairs"),
    [
        # LLVM folds these to the product, which the scalar difference then
        # contracts into one FMA: a pair would subtract the rounded product.
        ("cute.math.max(prod, cutlass.Float32(float('-inf')))", False),
        ("cute.math.max(prod, -1e999, propagate_nan=True)", False),
        ("cute.math.min(cutlass.Float32(float('inf')), prod)", False),
        ("cute.math.max(prod, cutlass.Float32(float('nan')))", False),
        ("cute.math.max(prod, prod)", False),
        ("cute.math.max(prod, same)", False),
        ("cute.math.max(prod, cutlass.Float32(prod))", False),
        ("cute.math.max(prod, prod * 1.0)", False),
        ("cute.arch.fmax(prod - 0.0, prod)", False),
        ("cute.arch.fmax(-prod, prod * -1.0)", False),
        ("cute.math.max(prod, cutlass.Float32(cutlass.Float64(prod)))", False),
        # Two products may be one value, in a spelling nothing here matches.
        ("cute.math.max(prod, cutlass.Float32(c) * cutlass.Float32(d))", False),
        ("cute.arch.fmax(prod, cutlass.Float32(float('-inf')))", False),
        ("cute.arch.fmin(prod, prod)", False),
        # A module name of no known value may be such a constant ...
        ("cute.arch.fmax(prod, unknown)", False),
        # ... and a parameter the launch passes is a device value.
        ("cute.arch.fmax(prod, passed)", True),
        # These stay extrema: a select behind a compare, which no sum
        # contracts across, whatever its operands are.
        ("cute.math.max(prod, 0.0)", True),
        ("cute.math.max(prod, cutlass.Float32(float('inf')))", True),
        ("cute.math.max(prod, cutlass.Float32(sink))", True),
        ("cute.arch.fmax(prod, cutlass.Float32(sink))", True),
        # ... and one that folds to a value that is no product.
        ("cute.math.max(cutlass.Float32(amax), cutlass.Float32(float('-inf')))", True),
        ("cute.arch.fmax(cutlass.Float32(amax), unknown)", True),
    ],
)
def test_a_difference_from_an_extremum_llvm_folds_to_a_product_stays_scalar(
    extremum: str, pairs: bool
) -> None:
    source = f"""\
        prod = cutlass.Float32(a) * cutlass.Float32(b)
        same = prod
        peak = {extremum}
        vals = []
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(frag[v])
            d = x - peak
            vals.append(cutlass.BFloat16(d))
        """
    # (every other name the kernel reads is the module's: ``unknown``)
    parameters = frozenset({"a", "b", "c", "d", "amax", "sink", "passed"})
    code = _run(source, parameters=parameters)
    assert code.count(SUB_PAIR) == int(pairs), code


def test_a_scalar_load_of_an_fp32_tensor_is_a_plain_operand() -> None:
    # A partial row tile's row value, ``(t.iterator + i).load() if mask else
    # 0``: an fp32 value (the tensor is fp32) and a memory read, no product,
    # so the difference reading it pairs.  Of a tensor of another dtype the
    # load is no fp32 value, and the difference stays scalar.
    source = """\
        m = (row_amax.iterator + cutlass.Int32(row)).load() if mask_1 else cutlass.Float32(0)
        vals = []
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(frag[v])
            y = x - m
            vals.append(cutlass.BFloat16(y))
        """
    code = _run(source, tensor_dtypes={"row_amax": "cutlass.Float32"})
    assert SUB_PAIR in code, code
    assert _run(source) == _same(source)


def test_a_fragment_holds_what_its_store_assigned_in_the_store_s_loop() -> None:
    # Both loops assign ``load``.  ``frag`` holds the first loop's product,
    # whatever the second loop's ``load`` is, so the second loop's sum of
    # ``frag`` stays scalar (NVVM may fuse the product into it); ``held``
    # holds the first loop's loaded value, so the difference of it pairs.
    source = """\
        w = cutlass.Float32(wp)
        m = cutlass.Float32(mp)
        frag = cute.make_rmem_tensor(2, cutlass.Float32)
        held = cute.make_rmem_tensor(2, cutlass.Float32)
        for v in cutlass.range_constexpr(2):
            load = cutlass.Float32(src[v]) * w
            frag[v] = cutlass.Float32(load)
            load = cutlass.Float32(src[v])
            held[v] = cutlass.Float32(load)
        vals = []
        for v in cutlass.range_constexpr(2):
            load = cutlass.Float32(other[v])
            t = load + frag[v]
            u = held[v] - m
            vals.append(cutlass.BFloat16(t))
            vals.append(cutlass.BFloat16(u))
        """
    code = _run(source)
    assert "t = load + frag[2 * v_pair]" in code, code
    assert ADD_PAIR not in code and code.count(SUB_PAIR) == 1


def test_a_widened_bf16_lane_stays_in_its_scalar_add() -> None:
    # ptxas reads a bf16 lane straight into a scalar add (FHADD.BF16); a
    # packed add needs both lanes widened first.  So a difference of a
    # widened bf16 lane stays scalar, from a packet, an fp32 fragment holding
    # widened lanes or a scalar load of a bf16 tensor; the difference of an
    # fp32 lane and a widened bf16 loop invariant (``m``) pairs.
    source = """\
        held = cute.make_rmem_tensor(2, cutlass.Float32)
        for v in cutlass.range_constexpr(2):
            held[v] = cutlass.Float32(cutlass.Uint16(packet[v]).bitcast(cutlass.BFloat16))
        m = cutlass.Float32(cutlass.Uint16(row[0]).bitcast(cutlass.BFloat16))
        vals = []
        for v in cutlass.range_constexpr(2):
            load = cutlass.Uint16(packet[v]).bitcast(cutlass.BFloat16)
            x = cutlass.Float32(load)
            d = x - m
            e = held[v] - m
            s = cutlass.Float32((scores.iterator + v).load()) - m
            f = cutlass.Float32(frag[v]) - m
            vals.append(cutlass.BFloat16(d))
            vals.append(cutlass.BFloat16(e))
            vals.append(cutlass.BFloat16(s))
            vals.append(cutlass.BFloat16(f))
        """
    code = _run(source, tensor_dtypes={"scores": "cutlass.BFloat16"})
    assert code.count(SUB_PAIR) == 1 and "f, f_b = " in code, code


def test_a_quotient_may_be_a_product() -> None:
    # An fp32 ``/`` is ``div.full.f32``, which ptxas ends in a product with
    # the divisor's reciprocal and contracts into the sum that reads it (an
    # FFMA): the sum stays scalar, whatever the divisor.
    source = """\
        w = cutlass.Float32(wp)
        vals = []
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(frag[v])
            q = x / {divisor}
            y = q + w
            vals.append(cutlass.BFloat16(y))
        """
    module = source.format(divisor="cutlass.Float32(_RDIM_SIZE_1)")
    for divisor in ("2.0", "w", "cutlass.Float32(192)", "cutlass.Float32(256)"):
        assert ADD_PAIR not in _run(source.format(divisor=divisor)), divisor
    assert ADD_PAIR not in _run(module, constants={"_RDIM_SIZE_1": 192})

    # Under ``cute_exact_division`` the ``/`` is the IEEE division, which
    # rounds once.  LLVM still rewrites a division by a power of two as the
    # multiply by its exact reciprocal, which the sum fuses; a quotient by a
    # DSL value stays a division.
    # 192 has no exact reciprocal, so the quotient stays a division; 256
    # does.
    for divisor, paired in (
        ("2.0", False),
        ("w", True),
        ("cutlass.Float32(192)", True),
        ("cutlass.Float32(256)", False),
    ):
        code = _run(source.format(divisor=divisor), exact_division=True)
        assert (ADD_PAIR in code) is paired, divisor
    # So does the value of a module constant (an rdim of 1024 or 192); one of
    # unknown value, a name neither the body nor the kernel's parameters
    # bind, may be a power of two.
    for constants, paired in (
        ({"_RDIM_SIZE_1": 1024}, False),
        ({"_RDIM_SIZE_1": 192}, True),
    ):
        code = _run(module, constants=constants, exact_division=True)
        assert (ADD_PAIR in code) is paired, constants
    parameters = frozenset({"wp", "frag"})
    assert ADD_PAIR not in _run(module, parameters=parameters, exact_division=True)


def test_a_quotient_beside_a_mean_stays_scalar() -> None:
    # A statistic's rounded division is no product, but a quotient the
    # kernel writes with ``/`` beside it may be one: their difference stays
    # scalar at any count, and so does the difference of two such quotients.
    # Under ``cute_exact_division`` a ``/`` by a device value is the IEEE
    # quotient and the difference pairs, unless the mean is itself a ``/``
    # by a power of two, which LLVM turns into a product.
    source = """\
        m = {mean}
        w = cutlass.Float32(wp)
        packet = cute.arch.load(ptr, vector_type)
        vals = []
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(packet[v])
            q = x / w
            d = q - m
            vals.append(cutlass.BFloat16(d))
        """
    nearest = "rounding=cute.math.RoundingMode.NEAREST_EVEN"
    quotient = "cutlass.Float32(total) / cutlass.Float32({count})"
    rounded = (
        f"cute.math.div(cutlass.Float32(total), cutlass.Float32({{count}}), {nearest})"
    )
    for mean, pairs_when_exact in (
        (rounded.format(count=256), True),
        (rounded.format(count=768), True),
        (quotient.format(count=768), True),
        (quotient.format(count=256), False),
    ):
        assert SUB_PAIR not in _run(source.format(mean=mean)), mean
        code = _run(source.format(mean=mean), exact_division=True)
        assert (SUB_PAIR in code) is pairs_when_exact, mean


def test_a_quotient_beside_addcdivs_stays_scalar() -> None:
    # ``addcdiv``'s quotient is the rounded division too, computed in the
    # lane: its sum with a load pairs, its sum with a quotient the kernel
    # writes does not, whatever it divides by.
    source = """\
        w = cutlass.Float32(wp)
        packet = cute.arch.load(ptr, vector_type)
        other = cute.arch.load(ptr2, vector_type)
        vals = []
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(packet[v])
            y = cutlass.Float32(other[v])
            q = {first}
            m = cute.math.div(cutlass.Float32(x), cutlass.Float32({divisor}), rounding=cute.math.RoundingMode.NEAREST_EVEN)
            d = q + m
            vals.append(cutlass.BFloat16(d))
        """
    for divisor in ("y", "w", "3.0"):
        assert ADD_PAIR not in _run(source.format(first="x / w", divisor=divisor))
        assert ADD_PAIR in _run(source.format(first="y", divisor=divisor)), divisor


@pytest.mark.parametrize(
    ("behind", "paired"),
    [
        ("d = cutlass.Float32(base) - peak", False),
        ("out = cutlass.BFloat16(peak)", False),
        ("", True),
    ],
    ids=["a difference", "another reader", "no reader"],
)
def test_a_product_forwarded_to_a_name_read_behind_the_loop_feeds_a_sum(
    behind: str, paired: bool
) -> None:
    # ``peak`` forwards the product and is read behind the lane loop, where
    # a difference contracts the last lane's product: the multiply stays
    # scalar.  The loop body alone shows no sum, and a name that is read
    # behind the loop is carried whatever reads it there.  Forwarded to a
    # name that only the body reads, the product packs.
    source = f"""\
        vals = []
        for v in cutlass.range_constexpr(2):
            a = cutlass.Float32(frag[v])
            b = cutlass.Float32(other[v])
            prod = a * b
            peak = prod
            vals.append(cutlass.BFloat16(peak))
        {behind}
        """
    assert (MUL_PAIR in _run(source)) is paired


@pytest.mark.parametrize(
    ("constants", "paired"),
    [({"_BLOCK_SIZE_0": 1}, False), (None, False), ({"_BLOCK_SIZE_0": 32}, True)],
    ids=["one", "unknown", "thirty-two"],
)
def test_a_product_through_a_module_constant_of_one_feeds_its_sum(
    constants: dict[str, int] | None, paired: bool
) -> None:
    # NVVM folds ``m / _BLOCK_SIZE_0`` to ``m`` for a block size of 1 and
    # fuses ``m``'s product into the sum: ``m`` stays scalar, as it does for
    # a block size of unknown value.  32 folds nowhere.
    source = """\
        w = cutlass.Float32(wp)
        c = cutlass.Float32(cp)
        frag = cute.arch.load(ptr, vector_type)
        vals = []
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(frag[v])
            m = x * w
            n = m / _BLOCK_SIZE_0
            t = n + c
            vals.append(cutlass.BFloat16(t))
        """
    parameters = frozenset({"wp", "cp", "ptr", "vector_type"})
    code = _run(source, constants=constants, parameters=parameters)
    assert (MUL_PAIR in code) is paired


@pytest.mark.parametrize(
    ("extremum", "paired"),
    [
        # LLVM folds these to the product, which the scalar difference
        # behind them contracts: the multiply rounds nowhere and stays
        # scalar.
        ("cute.arch.fmax(prod, prod)", False),
        ("cute.arch.fmax(prod, cutlass.Float32(prod))", False),
        ("cute.arch.fmax(prod, prod * 1.0)", False),
        ("cute.arch.fmax(-prod, prod * -1.0)", False),
        # (another product may be this one)
        ("cute.arch.fmax(prod, a * a)", False),
        # (also beside an operand of no known type, which is ``prod``)
        ("cute.arch.fmax(prod * float(1), a * b)", False),
        ("cute.arch.fmax(prod, cutlass.Float32(float('-inf')))", False),
        ("cute.arch.fmin(cutlass.Float32(float('inf')), prod)", False),
        # (a module name of no known value may be the identity)
        ("cute.arch.fmax(prod, unknown)", False),
        # These stay extrema, which round the product they select.
        ("cute.arch.fmax(prod, passed)", True),
        ("cute.arch.fmax(prod, cutlass.Float32(sink))", True),
        ("cute.arch.fmax(prod, 0.0)", True),
    ],
)
def test_a_product_through_an_extremum_llvm_folds_feeds_its_sum(
    extremum: str, paired: bool
) -> None:
    source = f"""\
        vals = []
        for v in cutlass.range_constexpr(2):
            a = cutlass.Float32(frag[v])
            b = cutlass.Float32(other[v])
            prod = a * b
            peak = {extremum}
            d = cutlass.Float32(base) - peak
            vals.append(cutlass.BFloat16(d))
        """
    # (every other name the kernel reads is the module's: ``unknown``)
    code = _run(source, parameters=frozenset({"base", "sink", "passed"}))
    assert (MUL_PAIR in code) is paired, code
    # (the difference pairs where the extremum is no product)
    assert (SUB_PAIR in code) is paired, code


@pytest.mark.parametrize("form", ["ahead", "in the loop", "nested"])
def test_a_chain_of_extrema_of_products_is_classified_once_a_link(
    monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    # Each link is an extremum of the link before it and a product of its
    # own, so each may be a product.  An extremum is asked whether both of
    # its operands may be products and which of them it may fold to: were
    # each operand asked twice, the work would double with every link.  A
    # name is settled once (``_Fixpoint``), ahead of the loop for the
    # difference that reads the chain and inside it for the product that
    # feeds it, and an extremum asks each operand once, also where the
    # chain is one expression.
    def source(links: int) -> str:
        chain = ["t0 = cutlass.Float32(a0) * cutlass.Float32(b0)"]
        if form == "nested":
            nested = "t0"
            for i in range(1, links + 1):
                nested = (
                    f"cute.arch.fmax({nested}, "
                    f"cutlass.Float32(a{i}) * cutlass.Float32(b{i}))"
                )
            chain.append(f"t{links} = {nested}")
        else:
            chain += [
                f"t{i} = cute.arch.fmax(t{i - 1}, cutlass.Float32(a{i}) * cutlass.Float32(b{i}))"
                for i in range(1, links + 1)
            ]
        body = ["x = cutlass.Float32(frag[v])", f"d = x - t{links}"]
        if form == "in the loop":
            body, chain = [body[0], *chain, body[1]], []
        lines = [*chain, "vals = []", "for v in cutlass.range_constexpr(2):"]
        lines += [f"    {line}" for line in [*body, "vals.append(cutlass.BFloat16(d))"]]
        return "\n".join(lines) + "\n"

    asked = 0
    limit: int | None = None
    may_be_product = pair_lane_math._Products.may_be_product

    def counted(self: object, node: ast.expr) -> bool:
        nonlocal asked
        asked += 1
        # (at once: the doubled work of 24 links takes minutes)
        assert limit is None or asked <= limit, (asked, limit)
        return may_be_product(self, node)  # type: ignore[arg-type]

    monkeypatch.setattr(pair_lane_math._Products, "may_be_product", counted)
    for links in (6, 24):
        asked = 0
        code = _run(source(links))
        assert SUB_PAIR not in code and MUL_PAIR not in code, code
        # Four times the links, a few times the work (2**18 times with
        # every operand asked twice).
        limit = 8 * asked


def test_kernel_parameters_may_be_one_tensor() -> None:
    # Lane ``b``'s exp reads ``x`` after its own store into ``out``: two
    # parameters of the kernel may be one tensor, so the exp keeps its place.
    source = """\
        for v in cutlass.range_constexpr(2):
            out[v] = cutlass.Float32(1.0)
            e = cute.math.exp(cutlass.Float32(x[v]))
            vals.append(e)
        """
    assert _run(source, parameters=frozenset({"x", "out", "vals"})) == _same(source)
    # A fragment the kernel allocates is no parameter's storage.
    own = "x = cute.make_rmem_tensor(2, cutlass.Float32)\n" + textwrap.dedent(source)
    assert EXP_PAIR in _run(own, parameters=frozenset({"out", "vals"}))


@pytest.mark.parametrize(
    ("holder", "read"),
    # The ways a local name comes to hold the storage of a tensor ``{t}``
    # (``_parameter_holders``), one case each.
    [
        ("seen = {t}", "seen[v]"),
        ("seen = {t}[None]", "seen[v]"),
        ("seen = [{t}]", "seen[0][v]"),
        ("seen = [[{t}]]", "seen[0][0][v]"),
        ("seen = [{t} if flag else other]", "seen[0][v]"),
        ("seen = []\nseen.append({t})", "seen[0][v]"),
        ("seen = [None]\nseen[0] = {t}", "seen[0][v]"),
        ("held = {t}\nseen = [held]", "seen[0][v]"),
        ("seen = [[None]]\nslot = seen[0]\nslot[0] = {t}", "seen[0][0][v]"),
        ("seen = [cute.make_tensor({t}.iterator, {t}.layout)]", "seen[0][v]"),
        ("seen = [[{t}] * 1]", "seen[0][0][v]"),
        (
            "seen = []\nr = seen.append(cute.make_tensor({t}.iterator, {t}.layout))",
            "seen[0][v]",
        ),
        ("seen = [operator.mul([{t}], 1)]", "seen[0][0][v]"),
        (
            (
                "seen = [None]\n"
                "(seen,)[0][0] = cute.make_tensor({t}.iterator, {t}.layout)"
            ),
            "seen[0][v]",
        ),
    ],
    ids=[
        "alias",
        "view",
        "list",
        "nested-list",
        "choice",
        "appended",
        "stored",
        "through-a-name",
        "stored-through-an-element",
        "view-built-by-a-call",
        "repeated-list",
        "appended-in-an-assignment",
        "list-from-an-operator",
        "stored-through-a-display",
    ],
)
def test_a_name_holding_a_kernel_parameter_may_be_another_tensor_too(
    holder: str, read: str
) -> None:
    # The exp reads ``x`` through a local name: lane ``b``'s read still
    # follows its store into ``out``, which may be ``x``.  A fragment the
    # kernel fills itself stays scalar too when it is read through such a
    # name: the pass follows a fragment under its own name alone, where the
    # read pairs.
    loop = textwrap.dedent(
        f"""\
        for v in cutlass.range_constexpr(2):
            out[v] = cutlass.Float32(1.0)
            e = cute.math.exp(cutlass.Float32({read}))
            vals.append(e)
        """
    )
    source = holder.format(t="x") + "\n" + loop
    assert _run(source, parameters=frozenset({"x", "out", "vals"})) == _same(source)
    local = (
        "frag = cute.make_rmem_tensor(2, cutlass.Float32)\n"
        + holder.format(t="frag")
        + "\n"
        + loop
    )
    assert _run(local, parameters=frozenset({"out", "vals"})) == _same(local)
    own = "frag = cute.make_rmem_tensor(2, cutlass.Float32)\n" + loop.replace(
        read, "frag[v]"
    )
    assert EXP_PAIR in _run(own, parameters=frozenset({"out", "vals"}))


@pytest.mark.parametrize(
    ("setup", "write", "read"),
    [
        # A fragment in a list, written through a name for the element.
        (
            (
                "frag = cute.make_rmem_tensor(2, cutlass.Float32)\n"
                "frags = [frag]\n"
                "slot = frags[0]"
            ),
            "slot[v] = cutlass.Float32(1.0)",
            "frags[0][v]",
        ),
        # An inner list, written through a name for it.
        (
            "rows = [[cutlass.Float32(0), cutlass.Float32(0)]]\nrow = rows[0]",
            "row[v] = cutlass.Float32(1.0)",
            "rows[0][v]",
        ),
        # A fragment a resident load fills is written like an allocation.
        (
            (
                "frag = _cute_resident_load_vector(t, offset, 2)\n"
                "frags = [frag]\n"
                "slot = frags[0]"
            ),
            "slot[v] = cutlass.Float32(1.0)",
            "frags[0][v]",
        ),
        # A view of a fragment in a list, the fragment written by its name.
        (
            (
                "frag = cute.make_rmem_tensor(2, cutlass.Float32)\n"
                "view = frag[None]\n"
                "frags = [view]"
            ),
            "frag[v] = cutlass.Float32(1.0)",
            "frags[0][v]",
        ),
        (
            (
                "frag = _cute_resident_load_vector(t, offset, 2)\n"
                "frags = [frag[None]]\n"
                "slot = frags[0]"
            ),
            "slot[v] = cutlass.Float32(1.0)",
            "frags[0][v]",
        ),
        # The element taken through an alias of the list.
        (
            (
                "frag = cute.make_rmem_tensor(2, cutlass.Float32)\n"
                "frags = [frag]\n"
                "alias = frags\n"
                "slot = alias[0]"
            ),
            "slot[v] = cutlass.Float32(1.0)",
            "frags[0][v]",
        ),
        # A table the kernel does not assign: an element of it taken through
        # an alias, or as a view through ``operator.getitem``.
        (
            "alias = table\nslot = alias[0]",
            "slot[v] = cutlass.Float32(1.0)",
            "table[0][v]",
        ),
        (
            "slot = operator.getitem(table[0], None)",
            "slot[v] = cutlass.Float32(1.0)",
            "table[0][v]",
        ),
        # A view by an index that is no literal: a coordinate a call builds,
        # a name bound to ``None`` or to a tuple with one.
        (
            (
                "frag = cute.make_rmem_tensor((2, 1), cutlass.Float32)\n"
                "frags = [frag[cute.append((None,), 0)]]"
            ),
            "frag[v, 0] = cutlass.Float32(1.0)",
            "frags[0][v]",
        ),
        (
            (
                "frag = cute.make_rmem_tensor(2, cutlass.Float32)\n"
                "coord = None\n"
                "frags = [frag[coord]]"
            ),
            "frag[v] = cutlass.Float32(1.0)",
            "frags[0][v]",
        ),
        (
            (
                "frag = cute.make_rmem_tensor((2, 1), cutlass.Float32)\n"
                "idx = (None, 0)\n"
                "frags = [frag[idx]]"
            ),
            "frag[v, 0] = cutlass.Float32(1.0)",
            "frags[0][v]",
        ),
        (
            (
                "frag = cute.make_rmem_tensor(2, cutlass.Float32)\n"
                "coord = None\n"
                "view = frag[coord]"
            ),
            "view[v] = cutlass.Float32(1.0)",
            "frag[v]",
        ),
        # ``cutlass.Array`` allocates; it converts nothing to a scalar.
        (
            (
                "frag = cutlass.Array(cutlass.Float32, 2)\n"
                "frags = [frag]\n"
                "slot = frags[0]"
            ),
            "slot[v] = cutlass.Float32(1.0)",
            "frags[0][v]",
        ),
        # A fragment stored into a list that was a display of ``None``.
        (
            (
                "frag = cute.make_rmem_tensor(2, cutlass.Float32)\n"
                "holder = [None]\n"
                "holder[0] = frag\n"
                "frags = [holder[0]]"
            ),
            "frag[v] = cutlass.Float32(1.0)",
            "frags[0][v]",
        ),
        # A name the kernel does not assign, in a list.
        (
            "seen = [table]\nslot = seen[0][0]",
            "slot[v] = cutlass.Float32(1.0)",
            "seen[0][0][v]",
        ),
        # A name the kernel does not assign, as an index: it may be ``None``.
        (
            ("frag = cute.make_rmem_tensor(2, cutlass.Float32)\nview = frag[COORD]"),
            "view[v] = cutlass.Float32(1.0)",
            "frag[v]",
        ),
        # A slice of a list of packets is a list, not a packet.
        (
            (
                "p0 = cute.arch.load(ptr, vector_type)\n"
                "packets = []\n"
                "packets.append(p0)\n"
                "packets.append(cute.arch.load(ptr, vector_type))\n"
                "span = slice(None)\n"
                "copied = packets[span]\n"
                "seen = [copied]\n"
                "slot = seen[0]"
            ),
            "slot[v] = p0",
            "seen[0][v][0]",
        ),
        # A packet list's element replaced through an alias of the list, a
        # plain one or one taken out of a display.
        (
            (
                "frag = cute.make_rmem_tensor(2, cutlass.Float32)\n"
                "items = []\n"
                "alias = items\n"
                "alias.append(cute.arch.load(ptr, vector_type))\n"
                "items[0] = frag\n"
                "frags = [alias[0]]\n"
                "slot = frags[0]"
            ),
            "slot[v] = cutlass.Float32(1.0)",
            "frags[0][v]",
        ),
        (
            (
                "frag = cute.make_rmem_tensor(2, cutlass.Float32)\n"
                "items = []\n"
                "alias = (items,)[0]\n"
                "alias.append(cute.arch.load(ptr, vector_type))\n"
                "items[0] = frag\n"
                "frags = [alias[0]]\n"
                "slot = frags[0]"
            ),
            "slot[v] = cutlass.Float32(1.0)",
            "frags[0][v]",
        ),
        # A parameter is no integer index, though the kernel assigns it one
        # later (and though a host literal has its name: ``constants``
        # below).
        (
            (
                "frag = cute.make_rmem_tensor(2, cutlass.Float32)\n"
                "view = frag[vals_index]\n"
                "vals_index = 0"
            ),
            "view[v] = cutlass.Float32(1.0)",
            "frag[v]",
        ),
        # A list of packets taken out of a list and written under that name.
        (
            (
                "frag = cute.make_rmem_tensor(2, cutlass.Float32)\n"
                "items = [cute.arch.load(ptr, vector_type)]\n"
                "box = [items]\n"
                "alias = box[0]\n"
                "alias[0] = frag"
            ),
            "frag[v] = cutlass.Float32(1.0)",
            "items[0][v]",
        ),
    ],
    ids=[
        "listed-fragment",
        "inner-list",
        "resident-fragment",
        "listed-view",
        "listed-view-of-a-resident-fragment",
        "aliased-list",
        "aliased-table",
        "getitem-view-of-a-table",
        "view-by-a-call",
        "view-by-a-name",
        "view-by-a-tuple",
        "fragment-written-through-a-view-by-a-name",
        "array",
        "stored-into-a-display",
        "unassigned-name-in-a-list",
        "unassigned-name-as-an-index",
        "slice-of-a-packet-list",
        "packet-list-written-through-an-alias",
        "packet-list-written-through-a-display-alias",
        "parameter-as-an-index",
        "list-taken-out-of-a-list",
    ],
)
def test_an_element_of_a_list_written_under_another_name_keeps_its_place(
    setup: str, write: str, read: str
) -> None:
    # No parameter here: lane ``b``'s read of the list follows lane ``b``'s
    # store through the name that holds the list's element.
    source = f"""\
{setup}
for v in cutlass.range_constexpr(2):
    {write}
    e = cute.math.exp(cutlass.Float32({read}))
    vals.append(e)
"""
    parameters = frozenset({"vals", "vals_index"})
    assert _run(source, parameters=parameters) == _same(source)
    stale = {"vals_index": 0}
    assert _run(source, parameters=parameters, constants=stale) == _same(source)


@pytest.mark.parametrize("forward", ["p", "cutlass.Float32(p)"])
def test_a_product_forwarded_past_the_loop_may_feed_a_sum_there(forward: str) -> None:
    # ``last`` holds the final lane's product after the loop, where NVVM
    # contracts it into the sum: packed, it would round on its own.
    source = f"""\
        w = cutlass.Float32(wp)
        for v in cutlass.range_constexpr(2):
            p = cutlass.Float32(packet[v]) * w
            last = {forward}
        r = last + b
        """
    assert _run(source) == _same(source)
    # Forwarded to a name that dies with the lane, the product pairs.
    assert MUL_PAIR in _run(source.replace("r = last + b", "r = b"))


def test_an_exp_of_a_call_with_effects_is_evaluated_each_time() -> None:
    # Each exp runs its atomic: neither is taken out of its expression, and
    # the second is no reuse of the first.  The packet's exp still pairs.
    atomic = "cute.math.exp(cutlass.Float32(cute.arch.atomic_add(ptr, one)))"
    source = f"""\
        acc = cutlass.Float32(0)
        for v in cutlass.range_constexpr(2):
            old = {atomic}
            s = old + {atomic}
            e = cute.math.exp(cutlass.Float32(packet[v]))
            acc = acc + e + s
        """
    code = _run(source)
    assert code.count("cute.arch.atomic_add(ptr, one)") == 4, code
    assert code.count(EXP_PAIR) == 1 and "_helion_paired_call" not in code, code
    for lane in ("old", "old_b"):
        assert f"s{lane[3:]} = {lane} + {atomic}" in code, code


def test_an_assignment_with_effects_touches_what_its_call_sees() -> None:
    # ``buf.append`` in the value of an assignment changes what ``buf[-1]``
    # reads: the second exp is no reuse of the first, and neither read of
    # ``buf`` moves.  The packet's exp still pairs.
    source = """\
        buf = [cutlass.Float32(0)]
        acc = cutlass.Float32(0)
        for v in cutlass.range_constexpr(2):
            old = cute.math.exp(cutlass.Float32(buf[-1]))
            ignored = buf.append(cutlass.Float32(1))
            s = old + cute.math.exp(cutlass.Float32(buf[-1]))
            e = cute.math.exp(cutlass.Float32(packet[v]))
            acc = acc + e + s
        """
    code = _run(source)
    assert code.count("cute.math.exp(cutlass.Float32(buf[-1]))") == 4, code
    assert code.count(EXP_PAIR) == 1, code


def test_an_exp_of_storage_that_is_not_followed_is_not_reused() -> None:
    # ``seen`` holds a view of ``x`` that a call built: its storage is not
    # followed, so the second exp is no reuse of the first across the store
    # into ``out`` (which may be ``x``), as neither read of it moves.
    source = """\
        seen = [cute.make_tensor(x.iterator, x.layout)]
        acc = cutlass.Float32(0)
        for v in cutlass.range_constexpr(2):
            old = cute.math.exp(cutlass.Float32(seen[0][v]))
            out[v] = cutlass.Float32(1)
            s = old + cute.math.exp(cutlass.Float32(seen[0][v]))
            e = cute.math.exp(cutlass.Float32(packet[v]))
            acc = acc + e + s
        """
    code = _run(source, parameters=frozenset({"x", "out"}))
    assert code.count(EXP_PAIR) == 1, code
    for lane in ("2 * v_pair", "2 * v_pair + 1"):
        read = f"cute.math.exp(cutlass.Float32(seen[0][{lane}]))"
        assert code.count(read) == 2, code


def test_an_exp_stays_behind_an_effect_of_its_own_expression() -> None:
    # The atomic runs before the read of ``x[v]`` beside it: the exp is not
    # taken out ahead of the statement, where it would read ``x`` before
    # the increment.  One under the call with effects is (the append runs
    # after its operand either way), and the packet's exp still pairs.
    statement = (
        "{s} = cutlass.Float32(cute.arch.atomic_add(x.iterator + {at}, one))"
        " + cute.math.exp(cutlass.Float32(x[{v}]))"
    )
    source = f"""\
        acc = cutlass.Float32(0)
        vals = []
        for v in cutlass.range_constexpr(2):
            {statement.format(s="s", at="v", v="v")}
            vals.append(cute.math.exp(cutlass.Float32(frag[v])) + s)
            e = cute.math.exp(cutlass.Float32(packet[v]))
            acc = acc + e
        """
    code = _run(source)
    assert statement.format(s="s", at="2 * v_pair", v="2 * v_pair") in code, code
    assert statement.format(s="s_b", at="(2 * v_pair + 1)", v="2 * v_pair + 1") in code
    assert code.count(EXP_PAIR) == 2, code
    assert "vals.append(_helion_paired_call + s)" in code, code


@pytest.mark.parametrize(
    "fma",
    [
        "cute.math.fma(m, 1.0, c)",
        "cute.math.fma(cutlass.Float32(-1.0), m, c)",
        "cute.math.fma(m, v, c)",
    ],
)
def test_an_fma_by_one_is_a_sum_its_product_operand_fuses_into(fma: str) -> None:
    # LLVM folds an fma by 1 or -1 into a sum, and NVVM fuses ``m``'s
    # product into it: neither pairs.  The lane index is 1 in lane 1.  By
    # 2.0, the fma stays one and both pair.
    source = f"""\
        w = cutlass.Float32(wp)
        c = cutlass.Float32(cp)
        vals = []
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(frag[v])
            m = x * w
            u = {fma}
            vals.append(cutlass.BFloat16(u))
        """
    assert _run(source) == _same(source)
    code = _run(source.replace(fma, "cute.math.fma(m, 2.0, c)"))
    assert MUL_PAIR in code and "cute.arch.fma_packed_f32x2(" in code


@pytest.mark.parametrize("addend", ["-0.0", "cutlass.Float32(-0.0)"])
def test_an_fma_adding_minus_zero_is_a_product(addend: str) -> None:
    # LLVM folds ``fma(x, w, -0.0)`` into ``x * w``, which NVVM fuses into
    # the sum reading it: neither pairs.  Adding +0.0 is no fold (it turns
    # -0.0 into +0.0), and both pair.
    source = f"""\
        w = cutlass.Float32(wp)
        c = cutlass.Float32(cp)
        vals = []
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(frag[v])
            t = cute.math.fma(x, w, {addend})
            s = t + c
            vals.append(cutlass.BFloat16(s))
        """
    assert _run(source) == _same(source)
    code = _run(source.replace(addend, "0.0"))
    assert ADD_PAIR in code and "cute.arch.fma_packed_f32x2(" in code


@pytest.mark.parametrize("fold", ["x - 0.0", "x + -0.0", "-0.0 - x"])
def test_a_sum_nvvm_folds_away_stays_scalar(fold: str) -> None:
    # NVVM folds these to ``x`` or ``-x``, which keep a NaN's payload, where
    # a packed sum gives the canonical NaN.
    source = f"""\
        vals = []
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(frag[v])
            y = {fold}
            vals.append(cutlass.BFloat16(y))
        """
    assert _run(source) == _same(source)


def test_a_read_through_a_display_of_packets_pairs_unless_one_is_written() -> None:
    # The persistent-branch vectorizer reads lane ``v`` of its packets as
    # ``(vec0, vec1)[v // 2][v % 2]``: the display indexes loaded packets,
    # which no store reaches.  A fragment the body writes keeps it scalar.
    source = """\
        vec0 = cute.arch.load(ptr0, vector_type)
        vec1 = SECOND
        for v in cutlass.range_constexpr(4):
            WRITE
            e = cute.math.exp(cutlass.Float32((vec0, vec1)[v // 2][v % 2]))
            vals.append(e)
        """
    packets = (
        textwrap.dedent(source)
        .replace("SECOND", "cute.arch.load(ptr1, vector_type)")
        .replace("    WRITE\n", "")
    )
    assert EXP_PAIR in _run(packets)
    written = (
        textwrap.dedent(source)
        .replace("SECOND", "cute.make_rmem_tensor(2, cutlass.Float32)")
        .replace("WRITE", "vec1[v % 2] = cutlass.Float32(src[v])")
    )
    assert _run(written) == _same(written)


# --------------------------------------------------------------------------
# The forms of the input (the pass's module docstring)
# --------------------------------------------------------------------------

_READ = """\
SETUP
for v in cutlass.range_constexpr(2):
    e = cute.math.exp(cutlass.Float32(READ))
    vals.append(e)
"""


def _reading(setup: str, read: str) -> str:
    return _READ.replace("SETUP", setup).replace("READ", read)


@pytest.mark.parametrize(
    "statement",
    [
        "def fill():\n    frag[0] = cutlass.Float32(1.0)",
        "squares = [n * n for n in sizes]",
        "total = (count := 2) + 1",
        "count += 1",
        "del scratch",
        "with scope:\n    pass",
        "fill(*rows)",
        "fill(**options)",
        "first = second = cutlass.Float32(1.0)",
        "rows[0][0] = cutlass.Float32(1.0)",
        "(low, high)[0] = cutlass.Float32(1.0)",
        "for low, high in bounds:\n    pass",
        "cute = other_module",
        "abs, low = bounds()",
        "for cutlass in modules:\n    pass",
        "combine = lambda operator, b: b",
        "_cute_load_v16b_if = fill",
        "_cute_inline_asm_elementwise = fill",
        "float = fill",
        "combine = lambda a, b, lane=count: a + b",
        "combine = lambda a, *rest: a",
    ],
    ids=[
        "nested-function",
        "comprehension",
        "walrus",
        "augmented-assignment",
        "del",
        "with",
        "starred-argument",
        "double-starred-argument",
        "two-targets",
        "store-through-an-index-chain",
        "store-through-a-display",
        "unpacking-loop-target",
        "module-assigned",
        "builtin-unpacked",
        "module-as-a-loop-variable",
        "module-as-a-lambda-parameter",
        "helper-assigned",
        "producer-assigned",
        "conversion-assigned",
        "lambda-default",
        "lambda-starred-parameter",
    ],
)
def test_a_kernel_outside_the_forms_of_the_input_stays_as_it_is(statement: str) -> None:
    # The pass knows what a statement can change only for the statements
    # and expressions the printer emits: a kernel with any other, or one
    # that binds a name the pass reads as the module's, is returned as it
    # is.  The loop pairs beside a statement of the forms.
    setup = "frag = cute.make_rmem_tensor(2, cutlass.Float32)\n"
    source = _reading(setup + statement, "frag[v]")
    assert _run(source) == _same(source)
    assert EXP_PAIR in _run(_reading(setup + "fill(rows)", "frag[v]"))


_FRAGMENT = "frag = cute.make_rmem_tensor(2, cutlass.Float32)"
_PACKET = "vec = cute.arch.load(ptr, vector_type)"
_SCALARS = "loads = [cutlass.Float32(a), cutlass.Float32(b)]"


@pytest.mark.parametrize(
    ("setup", "read"),
    [
        (_FRAGMENT, "frag[v]"),
        ("frag = _cute_resident_load_vector(t, offset, 2)", "frag[v]"),
        (_FRAGMENT + "\nfrag[0] = cutlass.Float32(c)\nfirst = frag[0]", "frag[v]"),
        (_PACKET, "vec[v]"),
        (_PACKET + "\nalias = vec", "alias[v]"),
        (
            _PACKET + "\nother_vec = cute.arch.load(ptr, vector_type)",
            "(vec, other_vec)[0][v]",
        ),
        (_SCALARS, "loads[v]"),
        ("flags = [operator.eq(a, 0.0), operator.lt(b, c)]", "flags[v]"),
        (_SCALARS + "\nloads.append(cutlass.Float32(c))\nloads[0] = c > 0", "loads[v]"),
        (
            "packets = []\npackets.append(cute.arch.load(ptr, vector_type))\nvec = packets[0]",
            "vec[v]",
        ),
    ],
    ids=[
        "fragment",
        "resident-fragment",
        "fragment-stored-and-read",
        "packet",
        "packet-by-another-name",
        "display-of-packets",
        "list-of-scalars",
        "list-of-comparisons",
        "list-appended-and-stored",
        "packet-out-of-a-list",
    ],
)
def test_a_container_of_the_three_kinds_is_read_early(setup: str, read: str) -> None:
    assert EXP_PAIR in _run(_reading(setup, read), parameters=frozenset({"vals"}))


@pytest.mark.parametrize(
    ("setup", "read"),
    [
        # A name the kernel does not bind, or binds to something else.
        ("pass", "table[v]"),
        ("table = make_table()", "table[v]"),
        (_FRAGMENT + "\nfrag = spare", "frag[v]"),
        ("for frag in fragments:\n    pass", "frag[v]"),
        ("frag, rest = split()", "frag[v]"),
        # A fragment that occurs other than as an element read or store.
        (_FRAGMENT + "\nfill(frag)", "frag[v]"),
        (_FRAGMENT + "\nkeep = frag", "frag[v]"),
        (_FRAGMENT + "\nshape = frag.shape", "frag[v]"),
        (_FRAGMENT + "\nfrags = [frag]", "frag[v]"),
        (_FRAGMENT + "\nrow = frag[0][0]", "frag[v]"),
        (_FRAGMENT + "\nhalf = frag[span]", "frag[v]"),
        (_FRAGMENT + "\nrow = operator.getitem(frag, 0)", "frag[v]"),
        (_FRAGMENT + "\npick = lambda v: frag[v]", "frag[v]"),
        # A packet that is stored through, or bound to what is none.
        (_PACKET + "\nvec[0] = cutlass.Float32(c)", "vec[v]"),
        (_PACKET + "\nvec = spare", "vec[v]"),
        (_FRAGMENT + "\nvec = frag", "vec[v]"),
        (
            "mixed = [cute.arch.load(ptr, vector_type), cutlass.Float32(c)]\nvec = mixed[0]",
            "vec[v]",
        ),
        # A list that occurs another way, or holds storage.
        (_SCALARS + "\ncount = len(loads)", "loads[v]"),
        (_SCALARS + "\nmore = loads + loads", "loads[v]"),
        (_SCALARS + "\nfirst = loads[0][0]", "loads[v]"),
        (_SCALARS + "\nr = loads.append(cutlass.Float32(c))", "loads[v]"),
        (_FRAGMENT + "\nloads = [cutlass.Float32(a), frag[0:1]]", "loads[v]"),
    ],
    ids=[
        "unbound",
        "bound-to-a-call",
        "also-bound-to-a-name",
        "loop-variable",
        "unpacked",
        "passed-to-a-call",
        "aliased",
        "attribute",
        "listed",
        "element-indexed-further",
        "index-of-unknown-kind",
        "read-by-a-function",
        "read-in-a-lambda",
        "packet-stored-through",
        "packet-also-bound-to-a-name",
        "name-of-a-fragment",
        "element-of-a-mixed-list",
        "list-passed-to-a-call",
        "list-in-arithmetic",
        "list-element-indexed-further",
        "list-appended-in-an-assignment",
        "list-holding-a-view",
    ],
)
def test_a_container_outside_the_three_kinds_is_read_in_place(
    setup: str, read: str
) -> None:
    # Each is a container some name, call or closure other than its own may
    # reach, or may be for all the kernel shows: lane ``b``'s read of it
    # does not move, so nothing pairs.
    source = _reading(setup, read)
    assert _run(source, parameters=frozenset({"vals"})) == _same(source)


@pytest.mark.parametrize(
    ("setup", "change", "operand"),
    # What lane ``a``'s last statement changes, and how ``x`` reads it
    # without an element read: an attribute, a list as a whole, the ways a
    # name comes to hold that list, and the ways the list is written under
    # another name (one case each).
    [
        ("pass", "adjust(holder)", "cutlass.Float32(holder.scale)"),
        ("pass", "done.append(c)", "cutlass.Float32(operator.eq(done, todo))"),
        ("pass", "done.append(c)", "cutlass.Float32(done == todo)"),
        ("pass", "table[0] = c", "cutlass.Float32(table == todo)"),
        ("keep = done", "done.append(c)", "cutlass.Float32(keep == todo)"),
        ("keep = (done,)[0]", "done.append(c)", "cutlass.Float32(keep == todo)"),
        (
            "keep = done if flag else todo",
            "done.append(c)",
            "cutlass.Float32(keep == todo)",
        ),
        ("keep = flag and done", "done.append(c)", "cutlass.Float32(keep == todo)"),
        ("keep = pick(done)", "done.append(c)", "cutlass.Float32(keep == todo)"),
        (
            "keep = cute.arch.warp_reduction(done, pick, threads_in_group=1)",
            "done.append(c)",
            "cutlass.Float32(keep == todo)",
        ),
        (
            "keep = holder.items",
            "holder.items.append(c)",
            "cutlass.Float32(keep == todo)",
        ),
        ("keep, spare = done, c", "done.append(c)", "cutlass.Float32(keep == todo)"),
        (
            "for keep in (done,):\n    pass",
            "done.append(c)",
            "cutlass.Float32(keep == todo)",
        ),
        (
            "keep = done + done\nmore = keep",
            "keep.append(c)",
            "cutlass.Float32(more == todo)",
        ),
        (
            "keep = [] + []\nwriter = keep",
            "writer.append(c)",
            "cutlass.Float32(keep == todo)",
        ),
        (
            "keep = list()\nwriter = keep",
            "writer.append(c)",
            "cutlass.Float32(keep == todo)",
        ),
        (
            "keep = make()\nwriter = keep if flag else done",
            "writer.append(c)",
            "cutlass.Float32(keep == todo)",
        ),
        (
            "keep = make()\nwriter = pick(keep)",
            "writer.append(c)",
            "cutlass.Float32(keep == todo)",
        ),
        (
            "keep = make()\nboxes = (keep,)\nwriter = boxes[0]",
            "writer.append(c)",
            "cutlass.Float32(keep == todo)",
        ),
        (
            "keep = make()\nmore = keep + keep\nwriter = more[0]",
            "writer.append(c)",
            "cutlass.Float32(keep == todo)",
        ),
        (
            "keep = make()\nbox = [None]\nbox[0] = keep\nwriter = box[0]",
            "writer.append(c)",
            "cutlass.Float32(keep == todo)",
        ),
        (
            "keep = make()\nbox = []\nbox.append(keep)\nwriter = box[0]",
            "writer.append(c)",
            "cutlass.Float32(keep == todo)",
        ),
        (
            (
                "keep = make()\nbox = [None]\nalias = box\nalias[0] = keep\n"
                "writer = box[0]"
            ),
            "writer.append(c)",
            "cutlass.Float32(keep == todo)",
        ),
        (
            (
                "keep = make()\nbox = [None]\nfirst = box\nsecond = box\n"
                "first[0] = keep\nwriter = second[0]"
            ),
            "writer.append(c)",
            "cutlass.Float32(keep == todo)",
        ),
        ("writer = TABLE", "writer.append(c)", "cutlass.Float32(TABLE == todo)"),
    ],
    ids=[
        "attribute",
        "list-in-a-call",
        "list-compared",
        "module-table-stored-into",
        "alias",
        "element-of-a-display",
        "arm-of-a-selection",
        "operand-of-a-boolean",
        "result-of-a-call",
        "result-of-a-reduction-over-one-lane",
        "attribute-of-storage",
        "unpacked",
        "loop-variable",
        "alias-of-a-sum-of-lists",
        "written-through-an-alias",
        "call-result-written-through-an-alias",
        "written-through-an-arm-of-a-selection",
        "written-through-the-result-of-a-call",
        "written-through-an-element-of-a-display",
        "written-through-an-element-of-a-sum",
        "written-through-an-element-it-was-stored-into",
        "written-through-an-element-it-was-appended-to",
        "written-through-an-element-an-alias-stored-it-into",
        "written-through-an-element-of-another-alias",
        "module-table-written-through-an-alias",
    ],
)
def test_a_statement_that_reads_more_than_names_and_elements_keeps_its_place(
    setup: str, change: str, operand: str
) -> None:
    # Lane ``b``'s ``x`` reads what lane ``a``'s last statement has just
    # changed, and no element read shows it.
    source = f"""\
frag = cute.make_rmem_tensor(2, cutlass.Float32)
done = []
{setup}
for v in cutlass.range_constexpr(2):
    x = cutlass.Float32(frag[v]) * {operand}
    e = cute.math.exp(cutlass.Float32(x))
    vals.append(e)
    {change}
"""
    assert _run(source) == _same(source)
    assert EXP_PAIR in _run(source.replace(operand, "cutlass.Float32(scale)"))


def test_an_exp_of_more_than_names_and_elements_is_not_reused() -> None:
    # ``adjust(spare)`` may change what ``holder.scale`` reads, so the second
    # exp is no repeat of ``old``, and neither moves; the sum beside them
    # pairs and rewrites the loop.  An exp of a name pairs and is reused.
    source = """\
        c = cutlass.Float32(cp)
        frag = cute.make_rmem_tensor(2, cutlass.Float32)
        for v in cutlass.range_constexpr(2):
            old = cute.math.exp(cutlass.Float32(OPERAND))
            adjust(spare)
            y = old + cute.math.exp(cutlass.Float32(OPERAND))
            s = cutlass.Float32(frag[v]) + c
            vals.append(y)
            vals.append(s)
        """
    held = _run(source.replace("OPERAND", "holder.scale"))
    assert ADD_PAIR in held, held
    assert held.count("cute.math.exp(cutlass.Float32(holder.scale))") == 4, held
    plain = _run(source.replace("OPERAND", "scale"))
    assert ADD_PAIR in plain and "cute.math.exp(" not in plain, plain


def test_a_parameter_is_not_the_host_literal_of_its_name() -> None:
    # ``constants`` may hold a literal the host assigns to a name that is
    # also a parameter of the kernel, after the launch as well: the
    # parameter is what the launch passes.  Taken for the literal 1, ``t``
    # would be ``x`` and its sum would pair, where NVVM fuses the product
    # ``x * n`` into it.
    source = """\
        c = cutlass.Float32(cp)
        frag = cute.arch.load(ptr, vector_type)
        for v in cutlass.range_constexpr(2):
            x = cutlass.Float32(frag[v])
            t = x * cutlass.Float32(n)
            s = t + c
            vals.append(cutlass.BFloat16(s))
        """
    parameters = frozenset({"cp", "ptr", "vector_type", "n", "vals"})
    stale = {"n": 1}
    assert _run(source, parameters=parameters, constants=stale) == _same(source)
    # A constexpr parameter is a number of unknown value when the kernel is
    # traced, whatever ``constants`` says: 1, for all the pass knows.
    assert _run(
        source,
        parameters=parameters,
        constexpr_parameters=frozenset({"n"}),
        constants={"n": 3},
    ) == _same(source)
    # The module's constant of that name is the literal: 3 folds nowhere, so
    # the product feeds its sum as a product and neither pairs; 1 folds, and
    # the sum of the loaded lane pairs.
    module = parameters - {"n"}
    assert _run(source, parameters=module, constants={"n": 3}) == _same(source)
    assert ADD_PAIR in _run(source, parameters=module, constants={"n": 1})


@pytest.mark.parametrize(
    ("setup", "parameter", "paired"),
    [
        ("factor = 1", True, False),
        ("factor = 1", False, False),
        (
            "if flag:\n    factor = 1\nelse:\n    factor = cutlass.Float32(fp)",
            False,
            False,
        ),
        ("factor = 1 if flag else cutlass.Float32(fp)", False, False),
        ("factor = flag and 1", False, False),
        ("factor = (1.0, cutlass.Float32(fp))[choice]", False, False),
        ("factor = 1 if True else cutlass.Float32(fp)", False, False),
        ("factor = 1.0 if mask else cutlass.Float32(1)", False, False),
        ("factor = cutlass.Int32(1)", False, False),
        ("factor = float(1)", False, False),
        ("factor = min(1, 2)", False, False),
        ("factor = cute.size(table)", False, False),
        ("factor = table.scale", False, False),
        ("factor, spare = 1, 2", False, False),
        ("for factor in (1.0, 2.0):\n    pass", False, False),
        ("factors = [1.0, 2.0]\nfactor = factors[0]", False, False),
        (
            (
                "ones = cute.make_rmem_tensor(1, cutlass.Float32)\n"
                "ones[0] = cutlass.Float32(1.0)\n"
                "factor = ones[0]"
            ),
            False,
            False,
        ),
        ("factor = TABLE[0]", False, False),
        ("factor = len([cutlass.Float32(fp)])", False, False),
        ("factor = True or mask or 0", False, False),
        ("factor = mask or 1", False, False),
        ("factor = mask and 1", False, False),
        ("factor = cutlass.Boolean(2)", False, False),
        ("factor = 1e-50 / 1e-50", False, False),
        ("factor = cutlass.Float32(fp) ** 0", False, False),
        ("factor = 1 + (cute.arch.lane_idx() & 0)", False, False),
        ("factor = cute.arch.lane_idx() * 0 + 1", False, False),
        ("factor = 1 + cute.arch.lane_idx() % 1", False, False),
        ("factor = cute.arch.lane_idx() == cute.arch.lane_idx()", False, False),
        ("for factor in range(1, 2):\n    pass", False, False),
        (
            (
                "factor = cutlass.Float32(fp)\n"
                "for factor in cutlass.range_constexpr(1, 2):\n    pass"
            ),
            False,
            False,
        ),
        ("items = (1.0, cutlass.Float32(fp))\nfactor, spare = items", False, False),
        (
            "items = (1.0, cutlass.Float32(fp))\nfor factor in items:\n    pass",
            False,
            False,
        ),
        ("factor = 3", False, True),
        ("factor = float('inf')", False, True),
        (
            (
                "total = cutlass.Float32(0)\n"
                "for step in cutlass.range_constexpr(2):\n"
                "    total = total + cutlass.Float32(fp)\n"
                "factor = total / cutlass.Float32(8)"
            ),
            False,
            True,
        ),
        ("factor = cutlass.Float32(vector[0])", False, True),
        ("factor = 0.0 if flag else cutlass.Float32(fp)", False, True),
        ("factor = 1 if mask else cutlass.Float32(fp)", False, True),
        ("factor = cutlass.Float32(fp)", True, True),
    ],
    ids=[
        "parameter-assigned-one",
        "local-of-one",
        "one-on-one-path",
        "one-in-a-conditional-expression",
        "one-in-a-boolean-expression",
        "item-of-an-indexed-display",
        "one-behind-a-literal-test",
        "one-in-both-arms-of-a-select",
        "conversion-of-one",
        "builtin-of-one",
        "builtin-of-constants",
        "call-of-unknown-result",
        "attribute",
        "unpacked-one",
        "loop-over-a-display",
        "element-of-a-list-holding-one",
        "element-of-a-fragment-holding-one",
        "element-of-the-module-s-data",
        "builtin-that-ignores-its-operand",
        "boolean-its-first-operand-decides",
        "one-behind-a-device-value-in-a-boolean",
        "one-in-a-boolean-of-a-device-value",
        "truth-value-of-two",
        "quotient-of-numbers-that-round-to-zero",
        "power-of-zero",
        "one-more-than-a-device-value-masked-by-zero",
        "one-more-than-a-device-value-times-zero",
        "one-more-than-a-device-value-modulo-one",
        "device-value-compared-with-itself",
        "index-of-a-device-loop",
        "index-of-a-traced-loop-beside-a-device-value",
        "unpacked-from-a-name",
        "loop-over-a-name",
        "local-of-three",
        "local-of-infinity",
        "running-sum-from-zero",
        "lane-of-a-packet",
        "zero-in-a-conditional-expression",
        "one-in-a-select-on-a-device-value",
        "parameter-assigned-a-lane",
    ],
)
def test_a_name_that_may_be_one_may_fold_a_product_away(
    setup: str, parameter: bool, paired: bool
) -> None:
    # Where ``factor`` is the Python 1 when the kernel is traced, NVVM
    # folds ``m * 1`` to ``m`` and fuses ``m``'s product into the sum, so
    # ``m`` stays scalar wherever a value of ``factor`` may be such a
    # constant: also beside the caller's value of a parameter the kernel
    # assigns, beside the value of another path or arm (``flag`` is a
    # constexpr parameter), behind a conversion or a builtin, read back
    # from a container, and wherever the pass cannot show a device value (a
    # call it does not know, an attribute, the module's data).  An operand
    # that does not decide the result hides no constant: a builtin of a
    # list's length, a boolean expression (one of its operands, whichever
    # stand before it), a truth value (1 for any nonzero constant), Python
    # arithmetic of numbers that fp32 rounds to zero, a power of zero.  The
    # index of a loop is a number in each trip that is traced or unrolled,
    # and a name unpacked from or looping over a name is an item of what
    # that holds.  A constant that is plainly no 1 folds nowhere, a running
    # sum that starts at zero among them, nor does a device value: a lane
    # of a packet, a select on a device value (``mask``) with a device arm.
    assert _factor_pairs(setup, parameter=parameter) is paired


_FACTOR_PARAMETERS = frozenset(
    {"wp", "bp", "fp", "flag", "mask", "choice", "ptr", "vector_type", "vals"}
    | {"xs", "lane"}
)


def _factor_pairs(setup: str, *, parameter: bool = False) -> bool:
    """Whether the product ``m`` pairs where the lane loop multiplies it by
    ``factor``, which ``setup`` binds, ahead of a sum: it does unless
    ``factor`` may be a 1 that folds the multiply away."""
    source = f"""\
w = cutlass.Float32(wp)
b = cutlass.Float32(bp)
frag = cute.arch.load(ptr, vector_type)
vector = cute.arch.load(ptr, vector_type)
{setup}
for v in cutlass.range_constexpr(2):
    x = cutlass.Float32(frag[v])
    m = x * w
    z = m * cutlass.Float32(factor)
    t = z + b
    vals.append(cutlass.BFloat16(t))
"""
    code = _run(
        source,
        parameters=_FACTOR_PARAMETERS | ({"factor"} if parameter else set()),
        constexpr_parameters=frozenset({"flag", "choice"}),
    )
    return "m, m_b = " + MUL_PAIR in code


_ONES = "ones = cute.make_rmem_tensor(2, cutlass.Float32)\n"
_SHARED = (
    "buf = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 4), "
    "cute.make_layout(4))\n"
)


@pytest.mark.parametrize(
    ("setup", "paired"),
    # One case for each call or container the pass took for a device value
    # without knowing what it returns or holds, and the producers it does
    # know, each on a constant operand.
    [
        (
            (
                "factor = cute.arch.warp_reduction_sum(cutlass.Float32(1), "
                "threads_in_group=1)"
            ),
            False,
        ),
        (
            "factor = cute.arch.warp_reduction(cutlass.Float32(1), lambda a, b: a)",
            False,
        ),
        (
            (
                "factor = _cute_grouped_reduce_warp(cutlass.Float32(1), 'sum', "
                "cutlass.Float32(0), lane, pre=1, group_span=1)"
            ),
            False,
        ),
        (
            (
                "cols = _cute_grouped_reduce_shared_columns([cutlass.Float32(1)], 'sum', "
                "cutlass.Float32(1), lane, lane, pre=1, group_span=span, group_count=1)\n"
                "factor = cols[0]"
            ),
            False,
        ),
        ("factor = _cute_python_mod(7, 3)", False),
        ("first, span, factor = _helion_k_uniform_cutoff(0.0)", False),
        ("factor = cute.arch.block_dim()[0]", False),
        ("factors = list((1.0,))\nfactor = factors[0]", False),
        (_ONES + "ones.fill(1.0)\nfactor = ones[0]", False),
        (_ONES + "fill_ones(ones)\nfactor = ones[0]", False),
        (_ONES + "ones[0] = cutlass.Float32(1.0)\nfactor = ones.load()[0]", False),
        (
            _ONES + "ones[0] = cutlass.Float32(1.0)\n"
            "sums = _cute_resident_sums(ones, 1)\nfactor = sums[0]",
            False,
        ),
        (
            _SHARED + "view = cute.make_tensor(buf.iterator, (4,))\n"
            "buf[0] = cutlass.Float32(1.0)\nfactor = view[0]",
            False,
        ),
        ("alias = xs\nalias[0] = cutlass.Float32(1.0)\nfactor = xs[0]", False),
        ("xs[0] = cutlass.Float32(1.0)\nfactor = (xs if flag else xs)[0]", False),
        ("xs[0] = cutlass.Float32(1.0)\nfactor = (xs.iterator + 0).load()", False),
        (
            (
                "(xs.iterator + 0).store(cutlass.Float32(1.0))\n"
                "factor = (xs.iterator + 0).load()"
            ),
            False,
        ),
        (
            (
                "first = xs.iterator + 0\nfirst.store(cutlass.Float32(1.0))\n"
                "factor = (xs.iterator + 0).load()"
            ),
            False,
        ),
        (
            (
                "cute.make_ptr(cutlass.Float32, address).store(cutlass.Float32(1.0))\n"
                "factor = (xs.iterator + 0).load()"
            ),
            False,
        ),
        ("factor = cute.arch.warp_reduction_sum(cutlass.Float32(1))", True),
        (
            (
                "factor = cute.arch.warp_reduction_sum(cutlass.Float32(1), "
                "threads_in_group=2)"
            ),
            True,
        ),
        (
            (
                "factor = cute.arch.warp_reduction_max(cutlass.Float32(1), "
                "op=_cute_nan_max, threads_in_group=32)"
            ),
            True,
        ),
        ("factor = cutlass.Float32(cute.arch.thread_idx()[0])", True),
        ("tid = cute.arch.thread_idx()\nfactor = cutlass.Float32(tid[0])", True),
        (
            (
                "factor = _cute_grouped_reduce_shared_two_stage(cutlass.Float32(1), "
                "'sum', cutlass.Float32(0), lane, lane, lane, pre=1, group_span=64, "
                "group_count=1)"
            ),
            True,
        ),
        (
            (
                "factor = _cute_inline_asm_elementwise((cutlass.Float32(1),), "
                "asm='mov.b32 $0, $1;', constraints='=r,r', dtype=cutlass.Float32)"
            ),
            True,
        ),
        (
            (
                "cols = _cute_grouped_reduce_shared_columns([cutlass.Float32(1)], 'sum', "
                "cutlass.Float32(1), lane, lane, pre=8, group_span=16, group_count=1)\n"
                "factor = cols[0]"
            ),
            True,
        ),
        (_SHARED + "buf[0] = cutlass.Float32(fp)\nfactor = buf[0]", True),
        (
            _ONES + "ones[0] = cutlass.Float32(fp)\n"
            "sums = _cute_resident_sums(ones, 256)\nfactor = sums[0]",
            True,
        ),
        (
            _ONES + "ones.fill(cutlass.Float32(0))\n"
            "ones[0] = cutlass.Float32(fp)\nfactor = ones[0]",
            True,
        ),
        ("factor = (xs.iterator + 0).load()", True),
    ],
    ids=[
        "reduction-over-one-lane",
        "reduction-by-an-unknown-combine",
        "grouped-reduction-over-one-lane",
        "column-reduction-over-an-unknown-span",
        "helper-of-constants",
        "helper-result-unpacked",
        "function-of-cute-arch-off-the-list",
        "element-of-a-list-a-call-returns",
        "element-of-a-filled-fragment",
        "element-of-a-fragment-given-to-a-call",
        "vector-load-of-a-fragment",
        "sums-over-one-thread-of-a-fragment-holding-one",
        "view-of-shared-memory-written-under-another-name",
        "tensor-parameter-stored-through-an-alias",
        "tensor-parameter-read-through-a-selection",
        "scalar-load-behind-an-element-store",
        "scalar-load-behind-a-scalar-store",
        "scalar-load-behind-a-store-through-a-named-pointer",
        "scalar-load-behind-a-store-through-a-made-pointer",
        "reduction-over-a-warp",
        "reduction-over-two-lanes",
        "maximum-over-a-warp",
        "thread-index",
        "thread-index-of-a-named-tuple",
        "reduction-read-from-shared-memory",
        "inline-ptx",
        "column-reduction-over-two-siblings",
        "element-of-shared-memory-holding-a-lane",
        "sums-over-threads",
        "element-of-a-fragment-filled-with-zero",
        "scalar-load-of-a-tensor-parameter",
    ],
)
def test_a_call_or_a_container_is_a_device_value_only_where_it_is_known_to_be(
    setup: str, paired: bool
) -> None:
    # The device producers are a closed list: loads, the thread's indices,
    # shuffles (a reduction over more than one lane by a combine of both
    # lanes), the reductions read from shared memory, inline PTX, and the
    # elements of a tensor parameter and of a container that holds only
    # what the kernel stores under its own name.  Any other call may
    # return a constant or its operand (a reduction over one lane, a
    # helper of numbers), and any other container may hold what a call, a
    # method or another name put there; what the kernel does store, by
    # element, by ``fill`` or by a scalar store, counts wherever it is read
    # back.  So ``m`` stays scalar beside each of those.
    assert _factor_pairs(setup) is paired


@pytest.mark.parametrize(
    ("setup", "paired"),
    [
        (
            (
                "zeros = cute.make_rmem_tensor(2, cutlass.Float32)\n"
                "zeros.fill(0.0)\nzero = cutlass.Float32(zeros[0])"
            ),
            False,
        ),
        ("n0 = 0 if flag else 0\nzero = -n0", False),
        ("zero = cutlass.Float16(9.313225746154785e-10)", False),
        ("zero = 1 - cutlass.Int32(cutlass.Boolean(1e-50))", False),
        ("zero = int(0.99999999)", False),
        ("tid = cutlass.Int32(cute.arch.thread_idx()[0])\nzero = tid - tid", False),
        ("zero = cutlass.Float32(fp)", True),
    ],
    ids=[
        "element-of-a-fragment-filled-with-zero",
        "negated-integer-zero",
        "half-of-a-power-of-two-below-its-range",
        "one-less-the-truth-value-of-a-tiny-number",
        "integer-part-of-a-number-that-rounds-to-one",
        "device-value-less-itself",
        "device-value",
    ],
)
def test_a_subtrahend_that_may_be_zero_may_fold_a_difference_away(
    setup: str, paired: bool
) -> None:
    # ``p - 0.0`` is ``p``, the product NVVM fuses into the sum, so the sum
    # stays scalar wherever ``zero`` may be +0.0: read back from a fragment
    # a method filled, as the negation of an integer zero (which is that
    # zero, where the negation of 0.0 is -0.0), as a power of two that a
    # 16-bit float underflows, as 1 less the truth value of a number that
    # fp32 rounds to zero, as the integer part of one that it rounds to 1,
    # and as an integer less itself.
    source = f"""\
w = cutlass.Float32(wp)
b = cutlass.Float32(bp)
frag = cute.arch.load(ptr, vector_type)
{setup}
for v in cutlass.range_constexpr(2):
    x = cutlass.Float32(frag[v])
    p = x * w
    q = p - cutlass.Float32(zero)
    r = q + b
    vals.append(cutlass.BFloat16(r))
"""
    code = _run(
        source,
        parameters=_FACTOR_PARAMETERS,
        constexpr_parameters=frozenset({"flag"}),
    )
    assert ("r, r_b = " + ADD_PAIR in code) is paired, code


@pytest.mark.parametrize(
    ("reduction", "paired"),
    [
        ("cute.arch.warp_reduction_sum(p0, threads_in_group=1)", False),
        (
            (
                "_cute_grouped_reduce_warp(p0, 'sum', cutlass.Float32(0), lane, "
                "pre=1, group_span=1)"
            ),
            False,
        ),
        ("cute.arch.warp_reduction_sum(p0, threads_in_group=32)", True),
    ],
    ids=["one-lane", "grouped-over-one-lane", "a-warp"],
)
def test_a_shuffle_reduction_over_one_lane_is_its_operand(
    reduction: str, paired: bool
) -> None:
    # Over one lane a shuffle reduction returns its operand, here a
    # product, which NVVM fuses into the lane's sum; over more it ends in
    # its combine, a sum, and the lane's sum pairs.
    source = f"""\
a = cutlass.Float32(ap)
w = cutlass.Float32(wp)
p0 = a * w
s = cutlass.Float32({reduction})
frag = cute.arch.load(ptr, vector_type)
for v in cutlass.range_constexpr(2):
    x = cutlass.Float32(frag[v])
    t = x + s
    vals.append(cutlass.BFloat16(t))
"""
    parameters = frozenset({"ap", "wp", "ptr", "vector_type", "vals", "lane"})
    code = _run(source, parameters=parameters)
    assert ("t, t_b = " + ADD_PAIR in code) is paired, code


def test_a_long_chain_of_selections_between_constants_is_decided_once() -> None:
    # Each ``f`` is the one before it or its negation, as a constexpr
    # ``flag`` decides: 2**60 paths, each of them 1 or -1.  What a name may
    # be is kept by kind and settled once per name, so ``m`` stays scalar
    # without the paths being walked.
    chain = "\n".join(f"f{i} = f{i - 1} if flag else -f{i - 1}" for i in range(1, 61))
    source = f"""\
w = cutlass.Float32(wp)
b = cutlass.Float32(bp)
frag = cute.arch.load(ptr, vector_type)
f0 = 1.0
{chain}
for v in cutlass.range_constexpr(2):
    x = cutlass.Float32(frag[v])
    m = x * w
    z = m * cutlass.Float32(f60)
    t = z + b
    vals.append(cutlass.BFloat16(t))
"""
    parameters = frozenset({"wp", "bp", "flag", "ptr", "vector_type", "vals"})
    code = _run(source, parameters=parameters, constexpr_parameters=frozenset({"flag"}))
    assert MUL_PAIR not in code, code
    # Read through a list, where the item check of the list (a scalar no
    # store changes) meets the chain before the constants do.
    listed = source.replace("for v in", "factors = [f60]\nfor v in")
    listed = listed.replace("cutlass.Float32(f60)", "cutlass.Float32(factors[0])")
    code = _run(listed, parameters=parameters, constexpr_parameters=frozenset({"flag"}))
    assert MUL_PAIR not in code, code
    # As an operand of a sum, where the chain is asked for a product.
    summed = source.replace("f0 = 1.0", "f0 = 3.0")
    summed = summed.replace("t = z + b", "t = x + cutlass.Float32(f60)")
    code = _run(summed, parameters=parameters, constexpr_parameters=frozenset({"flag"}))
    assert "t, t_b = " + ADD_PAIR in code, code


def test_a_long_chain_of_packet_names_is_decided_once() -> None:
    # Each ``p`` is the packet before it on either path of an ``if``: 2**60
    # paths to the one load, which every walk over the names of a packet
    # decides once per name.
    chain = "\n".join(
        f"if flag:\n    p{i} = p{i - 1}\nelse:\n    p{i} = p{i - 1}"
        for i in range(1, 61)
    )
    source = f"""\
p0 = cute.arch.load(ptr, vector_type)
{chain}
for v in cutlass.range_constexpr(2):
    x = cutlass.Float32(p60[v])
    t = cute.math.exp(cutlass.Float32(x))
    vals.append(cutlass.BFloat16(t))
"""
    parameters = frozenset({"flag", "ptr", "vector_type", "vals"})
    code = _run(source, parameters=parameters, constexpr_parameters=frozenset({"flag"}))
    assert EXP_PAIR in code, code


def test_a_long_chain_of_fragments_of_widened_lanes_is_decided_once() -> None:
    # Each fragment holds the two elements of the one before it, and the
    # first two widened bf16 values: 2**60 paths from the last to the first,
    # which the walk for widened lanes decides once per fragment.  The sum
    # of such a lane stays scalar; of a fragment of fp32 values it pairs.
    first = "cutlass.Float32(cutlass.BFloat16(fp))"
    chain = "\n".join(
        f"f{i} = cute.make_rmem_tensor(2, cutlass.Float32)\n"
        f"f{i}[0] = cutlass.Float32(f{i - 1}[0])\n"
        f"f{i}[1] = cutlass.Float32(f{i - 1}[1])"
        for i in range(1, 61)
    )
    source = f"""\
c = cutlass.Float32(cp)
f0 = cute.make_rmem_tensor(2, cutlass.Float32)
f0[0] = {first}
f0[1] = {first}
{chain}
for v in cutlass.range_constexpr(2):
    t = cutlass.Float32(f60[v]) + c
    vals.append(cutlass.BFloat16(t))
"""
    parameters = frozenset({"cp", "fp", "vals"})
    assert ADD_PAIR not in _run(source, parameters=parameters)
    plain = source.replace(first, "cutlass.Float32(fp)")
    assert ADD_PAIR in _run(plain, parameters=parameters)


def test_a_parameter_the_kernel_rebinds_holds_what_it_is_bound_to() -> None:
    # ``box`` is a parameter that the kernel binds to a list of its own:
    # what the kernel stores into that list is storage that ``writer`` may
    # write, so lane ``b``'s read of ``keep`` keeps its place behind lane
    # ``a``'s append.  A tensor the caller passes holds scalars.
    source = """\
frag = cute.make_rmem_tensor(2, cutlass.Float32)
keep = make()
box = [None]
box[0] = keep
writer = box[0]
for v in cutlass.range_constexpr(2):
    x = cutlass.Float32(frag[v]) * cutlass.Float32(keep == todo)
    e = cute.math.exp(cutlass.Float32(x))
    vals.append(e)
    writer.append(c)
"""
    parameters = frozenset({"box", "vals", "c", "todo", "scale"})
    assert _run(source, parameters=parameters) == _same(source)
    plain = source.replace("cutlass.Float32(keep == todo)", "cutlass.Float32(scale)")
    assert EXP_PAIR in _run(plain, parameters=parameters)


def test_a_parameter_is_no_integer_index() -> None:
    # A parameter has the caller's value, which may be a coordinate that
    # takes a view, so ``frag[block * v]`` is no element for the pass:
    # also where a host literal has the parameter's name, and where the
    # parameter is a ``cutlass.Constexpr`` one.  A constant of the module or
    # a local of that name is the int.
    source = _reading(
        "frag = cute.make_rmem_tensor(4, cutlass.Float32)", "frag[block * v]"
    )
    parameters = frozenset({"vals", "block"})
    literal = {"block": 2}
    assert _run(source, parameters=parameters) == _same(source)
    assert _run(source, parameters=parameters, constants=literal) == _same(source)
    code = _run(
        source,
        parameters=parameters,
        constexpr_parameters=frozenset({"block"}),
        constants=literal,
    )
    assert code == _same(source)
    assert EXP_PAIR in _run(source, parameters=frozenset({"vals"}), constants=literal)
    assert EXP_PAIR in _run("block = 2\n" + source, parameters=frozenset({"vals"}))


# --------------------------------------------------------------------------
# Renders
# --------------------------------------------------------------------------


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _softmax_stats(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, n = x.shape
    row_max_out = torch.empty([m], dtype=torch.float32, device=x.device)
    row_sum_out = torch.empty([m], dtype=torch.float32, device=x.device)
    prob_sums = torch.empty([m], dtype=torch.float32, device=x.device)
    block_n = hl.register_block_size(32, n)
    for tile_m in hl.tile(m):
        row_max = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        row_sum = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            vals = x[tile_m, tile_n].to(torch.float32)
            block_max = torch.amax(vals, dim=-1)
            delta = torch.where(
                block_max[:, None] == float("-inf"), 0.0, vals - block_max[:, None]
            )
            block_sum = torch.sum(torch.exp(delta), dim=-1)
            new_max = torch.maximum(row_max, block_max)
            scale = torch.exp(-torch.abs(row_max - block_max))
            row_scale = torch.where(row_max == new_max, 1.0, scale)
            block_scale = torch.where(block_max == new_max, 1.0, scale)
            row_sum = row_sum * row_scale + block_sum * block_scale
            row_max = new_max
        row_max_out[tile_m] = row_max
        row_sum_out[tile_m] = row_sum
        acc = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            acc = acc + (
                torch.exp(x[tile_m, tile_n].to(torch.float32) - row_max[:, None])
                / row_sum[:, None]
            )
        prob_sums[tile_m] = torch.sum(acc, dim=-1)
    return row_max_out, row_sum_out, prob_sums


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_softmax(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        e = torch.exp(row - torch.amax(row, dim=-1, keepdim=True))
        out[tile, :] = (e / torch.sum(e, dim=-1, keepdim=True)).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _exp(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.exp(x[tile])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _log1p_with_signed_zeros(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    magnitude = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        value = torch.log1p(x[tile])
        out[tile] = value
        magnitude[tile] = torch.copysign(value, 0.0)
    return out, magnitude


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _erf(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.erf(x[tile])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _log1p(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.log1p(x[tile])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tanh(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.tanh(x[tile])
    return out


_LIBRARY_KERNELS = {"erf": _erf, "log1p": _log1p, "tanh": _tanh}


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sigmoid(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.sigmoid(x[tile])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + y[tile]
    return out


def _divide(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] / y[tile]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile].to(torch.float32)
        inner = 0.7978845608028654 * (v + 0.044715 * v * v * v)
        out[tile] = (0.5 * v * (1.0 + torch.tanh(inner))).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sums_of_folded_products(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sums of a product NVVM gets back from ``m - 0.0``, ``m + -0.0`` and an
    fp64 round trip, and a sum with nothing to fuse."""
    minus_zero = torch.empty_like(x)
    plus_negative_zero = torch.empty_like(x)
    round_trip = torch.empty_like(x)
    plain = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        m = x[tile] * w[tile]
        minus_zero[tile] = (m - 0.0) + b[tile]
        plus_negative_zero[tile] = (m + (-0.0)) + b[tile]
        round_trip[tile] = m.to(torch.float64).to(torch.float32) + b[tile]
        plain[tile] = x[tile] + b[tile]
    return minus_zero, plus_negative_zero, round_trip, plain


_STATS = {
    "block_sizes": [512, 1],
    "num_threads": [32, 0],
    "cute_vector_widths": [16, 8],
}
_EXP = {"block_sizes": [1024], "num_threads": [128], "cute_vector_widths": [8]}


def _config(values: dict[str, object], paired: bool = True) -> helion.Config:
    return helion.Config(**values, cute_pair_lane_math=paired)


def _bind(
    kernel: helion.Kernel,
    args: tuple[object, ...],
    *,
    capability: tuple[int, int] = (10, 0),
) -> BoundKernel:
    with mock_cuda_unavailable(), forbid_native_compile():
        return cpu_bind(kernel, args, capability=capability)


def _render(
    kernel: helion.Kernel,
    args: tuple[object, ...],
    config: helion.Config,
    *,
    capability: tuple[int, int] = (10, 0),
) -> str:
    with mock_cuda_unavailable(), forbid_native_compile():
        return cpu_bind(kernel, args, capability=capability).to_code(config)


def _stats_args() -> tuple[torch.Tensor]:
    return (torch.empty(4, 2048, dtype=torch.bfloat16),)


def test_softmax_stats_pair_in_both_sweeps() -> None:
    code = _render(_softmax_stats, _stats_args(), _config(_STATS))
    # The block sums' exps and the probability sweep's; its quotients are
    # the plain ``/`` (``div.full``), one per lane.
    assert code.count(EXP_PAIR) == 2
    assert DIV_PAIR not in code
    assert code.count("cutlass.range_constexpr(8)") == 2
    # Under ``cute_exact_division``: the probability sweep's exact divisions
    # pair too, and so do the exps of its exact-division redo copy.
    code = _render(with_exact_division(_softmax_stats), _stats_args(), _config(_STATS))
    assert code.count(EXP_PAIR) == 3
    assert code.count(DIV_PAIR) == 1
    assert code.count("cutlass.range_constexpr(8)") == 3
    # A config that leaves the knob out has it on, as its default is.
    implied = _render(_softmax_stats, _stats_args(), helion.Config(**_STATS))
    assert implied.count(EXP_PAIR) == 2
    # Turned off, the scalar code.
    plain = _render(_softmax_stats, _stats_args(), _config(_STATS, paired=False))
    assert EXP_PAIR not in plain and DIV_PAIR not in plain
    assert "_exp_f32x2_parts as _cute_exp_f32x2_parts" not in plain


def test_the_knob_is_offered_where_the_pass_can_apply() -> None:
    """Searchable for exp (and sigmoid), erf, log1p, tanh, fp32-division and
    fp32-arithmetic kernels on sm_100 without ``fast_math``; elsewhere absent,
    and dropped from a config that names it."""
    key = "cute_pair_lane_math"

    def flat_keys(bound: BoundKernel) -> set[str]:
        return {name for name, _, _ in bound.config_spec.flat_key_layout()}

    assert key in flat_keys(_bind(_softmax_stats, _stats_args()))
    assert key in flat_keys(_bind(_exp, (torch.empty(1 << 14),)))
    # A lone sigmoid, which the FastMathUnused warning does not count on
    # this backend (its lowering ignores fast_math), still has an exp.
    assert key in flat_keys(_bind(_sigmoid, (torch.empty(1 << 14),)))
    for kernel in _LIBRARY_KERNELS.values():
        for dtype in (torch.float32, torch.bfloat16):
            assert key in flat_keys(_bind(kernel, (torch.empty(1 << 14, dtype=dtype),)))
    assert key in flat_keys(_bind(_add, (torch.empty(1 << 14), torch.empty(1 << 14))))
    # A division pairs only as the exact division's fast path: with the
    # default ``div.full.f32`` a kernel that only divides has nothing to
    # pair, and a knob there would change no code.
    for exact in (False, True):
        divide = helion.kernel(
            _divide,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
            cute_exact_division=exact,
        )
        bound = _bind(divide, (torch.empty(1 << 14), torch.empty(1 << 14)))
        assert (key in flat_keys(bound)) is exact
    integers = torch.empty(1 << 14, dtype=torch.int32)
    fast = helion.kernel(
        _softmax_stats.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        fast_math=True,
    )
    for bound in (
        *(
            _bind(kernel, (torch.empty(1 << 14, dtype=torch.float64),))
            for kernel in _LIBRARY_KERNELS.values()
        ),
        _bind(_softmax_stats, _stats_args(), capability=(9, 0)),
        _bind(fast, _stats_args()),
        _bind(_add, (integers, integers)),
    ):
        assert key not in flat_keys(bound)
        # A config tuned where the knob is offered spells it out, on or
        # off: either is dropped here, so the config still loads.
        for value in (True, False):
            one_axis = bound.kernel in (_add, *_LIBRARY_KERNELS.values())
            values = _EXP if one_axis else _STATS
            config = _config(values, paired=value)
            bound.config_spec.normalize(config)
            assert key not in config.config
        config = helion.Config(**values, cute_pair_lane_math=1)
        with pytest.raises(helion.exc.InvalidConfig, match=key):
            bound.config_spec.normalize(config)


def test_an_absent_knob_stays_absent() -> None:
    """Normalizing a config without the knob (a compiler seed) adds
    nothing, and the knob is then on; an explicit value stays."""
    spec = _bind(_softmax_stats, _stats_args()).config_spec
    key = "cute_pair_lane_math"
    assert key not in spec.normalized_config(helion.Config(**_STATS)).config
    for value in (False, True):
        normalized = spec.normalized_config(_config(_STATS, paired=value))
        assert normalized.config[key] is value


def test_an_elementwise_exp_pairs_around_its_packet_appends() -> None:
    code = _render(_exp, (torch.empty(1 << 14, dtype=torch.float32),), _config(_EXP))
    assert code.count(EXP_PAIR) == 1
    assert "cutlass.range_constexpr(4)" in code
    assert "cute.math.exp(" not in code


@_library_calls
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_an_elementwise_library_call_pairs_its_lanes(
    dtype: torch.dtype, name: str
) -> None:
    args, kernel = (torch.empty(1 << 14, dtype=dtype),), _LIBRARY_KERNELS[name]
    # A config that leaves the knob out has it on.
    for config in (_config(_EXP), helion.Config(**_EXP)):
        code = _render(kernel, args, config)
        assert code.count(f"= _cute_{name}_f32x2(") == 1
        assert "cutlass.range_constexpr(4)" in code
        assert f"cute.math.{name}(" not in code
    plain = _render(kernel, args, _config(_EXP, paired=False))
    assert f"_cute_{name}_f32x2" not in plain and f"cute.math.{name}(" in plain


def test_gelu_pairs_its_products_and_fma_but_not_what_could_contract() -> None:
    # ``0.044715 * v * v`` and ``0.5 * v`` feed products, the cube term the
    # emitted fma, and the result a conversion: they pair, and so does the tanh.
    # The product the tanh reads (it may contract inside an inlined tanh) and the
    # sum of the tanh's result stay scalar in each lane.
    args = (torch.empty(1 << 14, dtype=torch.bfloat16),)
    code = _render(_gelu_tanh, args, _config(_EXP))
    assert code.count(MUL_PAIR) == 4
    assert code.count("cute.arch.fma_packed_f32x2(") == 1
    assert code.count("= _cute_tanh_f32x2(") == 1
    assert "cute.math.tanh(" not in code
    assert "_packed_f32x2(" not in _render(_gelu_tanh, args, _config(_EXP, False))
    code = _render(_add, (torch.empty(1 << 14), torch.empty(1 << 14)), _config(_EXP))
    assert code.count(ADD_PAIR) == 1
    # Only the plain sum: the others read a product NVVM folds them back to.
    args = tuple(torch.empty(1 << 14) for _ in range(3))
    code = _render(_sums_of_folded_products, args, _config(_EXP))
    assert code.count(ADD_PAIR) == 1, code


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    cute_exact_division=False,
)
def _quotient_plus(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] / y[tile] + z[tile]
    return out


def test_the_sum_of_a_quotient_pairs_under_the_exact_division_only() -> None:
    # The default ``/`` (``div.full.f32``) ends in a product, which ptxas
    # contracts into the sum that reads it: that sum stays scalar.  The
    # IEEE ``/`` of ``cute_exact_division`` rounds once and its sum pairs;
    # the pipeline tells the pass which of the two the kernel has.
    args = tuple(torch.empty(1 << 14) for _ in range(3))
    assert ADD_PAIR not in _render(_quotient_plus, args, _config(_EXP))
    exact = with_exact_division(_quotient_plus)
    assert _render(exact, args, _config(_EXP)).count(ADD_PAIR) == 1


@helion.kernel(backend="cute", autotune_effort="none")
def _scaled_by_a_tunable_and_an_argument(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    factor = hl.register_tunable("factor", EnumFragment((3, 5)))
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * factor + n
    # Host literals of the parameters' names, after the launch.
    factor = 1
    n = 1
    return out


@helion.kernel(backend="cute", autotune_effort="none")
def _scaled_by_a_tunable(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    factor = hl.register_tunable("factor", EnumFragment((3, 5)))
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * factor
    return out


def test_a_tunable_bound_once_has_its_choice_for_a_static_value() -> None:
    with (
        mock_cuda_unavailable(),
        forbid_native_compile(),
        patch.object(
            pair_lane_math, "pair_lane_math", wraps=pair_lane_math.pair_lane_math
        ) as wrapped,
    ):
        bound = cpu_bind(_scaled_by_a_tunable, (torch.empty(1 << 14),))
        code = bound.to_code(bound.config_spec.default_config())
    assert "factor: cutlass.Constexpr" in code and "factor = 3\n" in code, code
    (call,) = wrapped.call_args_list
    assert call.kwargs["constants"]["factor"] == 3


@helion.kernel(backend="cute", autotune_effort="none")
def _scaled_beside_a_literal_of_a_generated_name(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * 3.0
    _NUM_SM = 0
    return out


def test_a_literal_beside_a_generated_binding_is_no_static_value() -> None:
    # A persistent kernel takes ``_NUM_SM`` as a constexpr parameter, which
    # the generated host code binds to the device's SM count ahead of the
    # launch: the kernel's own literal for that name is a second binding.
    with (
        mock_cuda_unavailable(),
        forbid_native_compile(),
        patch.object(
            pair_lane_math, "pair_lane_math", wraps=pair_lane_math.pair_lane_math
        ) as wrapped,
    ):
        bound = cpu_bind(
            _scaled_beside_a_literal_of_a_generated_name, (torch.empty(1 << 14),)
        )
        config = bound.config_spec.default_config().config
        code = bound.to_code(
            bound.config_spec.normalized_config(
                helion.Config(**(dict(config) | {"pid_type": "persistent_interleaved"}))
            )
        )
    assert "_NUM_SM: cutlass.Constexpr" in code, code
    assert "_NUM_SM = helion.runtime.get_num_sm(" in code, code
    (call,) = wrapped.call_args_list
    assert "_NUM_SM" not in call.kwargs["constants"]


def test_the_pass_is_told_which_parameters_are_constexpr() -> None:
    # The tunable reaches the kernel as a ``cutlass.Constexpr`` parameter
    # and ``n`` as a runtime one.  The host's last literal for both names
    # (1) is not what the launch passes: ``constexpr_values`` has neither
    # (the kernel binds the tunable twice, and a runtime parameter has no
    # static value), and the pass is given the kinds of the parameters and
    # takes no value for either.
    args = (torch.empty(1 << 14), 2)
    with (
        mock_cuda_unavailable(),
        forbid_native_compile(),
        patch.object(
            pair_lane_math, "pair_lane_math", wraps=pair_lane_math.pair_lane_math
        ) as wrapped,
    ):
        bound = cpu_bind(_scaled_by_a_tunable_and_an_argument, args)
        code = bound.to_code(bound.config_spec.default_config())
    assert "factor: cutlass.Constexpr" in code and "factor = 3\n" in code, code
    (call,) = wrapped.call_args_list
    assert {"factor", "n"} <= call.kwargs["parameters"]
    assert call.kwargs["constexpr_parameters"] == frozenset({"factor"})
    assert not {"factor", "n"} & call.kwargs["constants"].keys()


def _cute_exp_f32x2_parts(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.exp(x[tile])
    return out


def _cute_log1p_f32x2(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.exp(torch.log1p(x[tile]))
    return out


def _cute_tanh_f32x2(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.exp(torch.tanh(x[tile]))
    return out


def _cute_half_packet_extremum_f32(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.exp(x[tile])
    return out


@pytest.mark.parametrize(
    "fn",
    [
        _cute_exp_f32x2_parts,
        _cute_log1p_f32x2,
        _cute_tanh_f32x2,
        _cute_half_packet_extremum_f32,
    ],
    ids=["paired-exp", "paired-log1p", "paired-tanh", "half-fold"],
)
def test_a_kernel_named_as_a_helper_of_the_two_passes_runs_neither(
    fn: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    # The module defines the host function, by the user's name for it,
    # after the imports of the helpers the kernel calls: under the name of
    # a helper, a call the passes emit would reach the host function.  So
    # neither pass runs for such a kernel, which renders its scalar exps.
    decorator = helion.kernel(
        backend="cute", static_shapes=True, autotune_effort="none"
    )
    args = (torch.empty(1 << 14, dtype=torch.float32),)

    def render(kernel: helion.Kernel) -> tuple[str, int, int]:
        with (
            patch.object(
                pair_lane_math, "pair_lane_math", wraps=pair_lane_math.pair_lane_math
            ) as pairs,
            patch.object(
                half_extremum_folds,
                "pack_half_extremum_folds",
                wraps=half_extremum_folds.pack_half_extremum_folds,
            ) as folds,
        ):
            code = _render(kernel, args, _config(_EXP))
        return code, pairs.call_count, folds.call_count

    code, pairs, folds = render(decorator(fn))
    assert (pairs, folds) == (0, 0)
    assert "= " + EXP_PAIR not in code and "cute.math.exp(" in code, code
    code, pairs, folds = render(_exp)
    assert (pairs, folds) == (1, 1)
    assert "= " + EXP_PAIR in code, code


# --------------------------------------------------------------------------
# GPU: the paired kernels against the pass switched off, bit for bit
# --------------------------------------------------------------------------


def _exp_inputs() -> torch.Tensor:
    """Every fp32 exponent with random significands and signs, a dense
    sweep of the arguments where ``exp`` overflows or goes subnormal, and
    the specials; 1024-element aligned."""
    generator = torch.Generator().manual_seed(0)
    exponents = torch.arange(256, dtype=torch.int32).repeat_interleave(256)
    significands = torch.randint(
        0, 1 << 23, exponents.shape, generator=generator, dtype=torch.int32
    )
    signs = torch.randint(0, 2, exponents.shape, generator=generator, dtype=torch.int32)
    patterns = ((signs << 31) | (exponents << 23) | significands).view(torch.float32)
    edges = torch.empty(1 << 16).uniform_(-110.0, 95.0, generator=generator)
    specials = torch.tensor(
        [
            *(0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1e-45, -1e-45),
            *(88.72283, 88.72284, -87.33654, -87.33655, -103.27893, -103.97208),
            *(-103.97209, 1.0, -1.0, 0.5, -0.5, 2.0**-24, -(2.0**-24)),
        ]
    )
    values = torch.cat([patterns, edges, specials])
    pad = -values.numel() % 1024
    return torch.cat([values, torch.zeros(pad)])


def _library_inputs() -> torch.Tensor:
    """Every fp32 exponent with random significands and signs, the values
    next to -1, 0, overflow and the bounds of the libraries' pieces, and the
    specials; 1024-element aligned."""
    patterns = _exp_inputs().view(torch.int32)
    pieces = (0.6, -0.6, 1.0037584, -1.0037584, 9.010914, -9.010914)
    around = torch.tensor([-1.0, 0.0, -0.0, 1.0, float("inf"), float("-inf"), *pieces])
    steps = torch.arange(-512, 512, dtype=torch.int32)
    near = (around.view(torch.int32)[:, None] + steps).flatten()
    return torch.cat([patterns, near]).view(torch.float32)


def _stats_inputs() -> torch.Tensor:
    """Rows of normal values, of values spread wide enough that the
    probabilities leave the exact-division window (the redo fires), with
    -inf entries, and all -inf."""
    generator = torch.Generator().manual_seed(0)
    rows = torch.randn(8, 4096, generator=generator)
    rows[1] *= 40.0
    rows[2] = torch.empty(4096).uniform_(-120.0, 0.0, generator=generator)
    rows[3, ::7] = float("-inf")
    rows[4] = float("-inf")
    rows[5] *= 1e-3
    return rows.to(torch.bfloat16)


def _run_both(
    kernel: helion.Kernel,
    args: tuple[torch.Tensor, ...],
    values: dict[str, object],
    marker: str = EXP_PAIR,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """``kernel``'s outputs with the knob on and off (``marker`` in the code
    only with it on)."""

    def outputs(paired: bool) -> list[torch.Tensor]:
        bound = kernel._bind_isolated(args)
        config = _config(values, paired)
        assert (marker in bound.to_code(config)) is paired
        result = bound.compile_config(config)(*args)
        return list(result) if isinstance(result, tuple) else [result]

    return outputs(True), outputs(False)


def _assert_same_bits(left: list[torch.Tensor], right: list[torch.Tensor]) -> None:
    for a, b in zip(left, right, strict=True):
        bits = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
        assert torch.equal(a.view(bits), b.view(bits))


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_cuda_paired_exp_matches_the_scalar_exp_bit_for_bit() -> None:
    x = _exp_inputs().to(DEVICE)
    paired, plain = _run_both(_exp, (x,), _EXP)
    _assert_same_bits(paired, plain)
    # The sweep reaches overflow, subnormal results and zero.
    (out,) = plain
    assert torch.isinf(out).any() and (out == 0).any()
    assert ((out > 0) & (out < torch.finfo(torch.float32).tiny)).any()


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
@_library_calls
def test_cuda_paired_library_calls_match_the_scalar_and_eager_ones_bit_for_bit(
    name: str,
) -> None:
    kernel = _LIBRARY_KERNELS[name]
    fp32 = _library_inputs()
    bf16 = torch.arange(-(1 << 15), 1 << 15, dtype=torch.int16).view(torch.bfloat16)
    for x in (fp32.to(DEVICE), bf16.to(DEVICE)):
        # The neighbors swapped, each value takes the other lane of its pair.
        lanes = torch.cat([x, x.view(-1, 2).flip(1).flatten()])
        paired, plain = _run_both(kernel, (lanes,), _EXP, f"_cute_{name}_f32x2(")
        _assert_same_bits(paired, plain)
        (out,) = plain
        eager = getattr(torch, name)(lanes)
        if name == "erf" and x.dtype == torch.float32:
            # Eager's is that of the CUDA toolkit PyTorch was built with, and 13.2's is
            # one spacing from those of 12.8 and 13.0 at 5% of these inputs.  Zeros and
            # NaNs are the same.
            near = (out.view(torch.int32) - eager.view(torch.int32)).abs() == 1
            near &= (out.abs() > 0) & (eager.abs() > 0)
            eager = torch.where(near, out, eager)
        _assert_same_bits([out], [eager])
        assert out.isnan().any() and (out == 0).any()
        # Only log1p has an infinite result.
        assert out.isinf().any() == (name == "log1p")


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_cuda_paired_log1p_keeps_the_sign_of_the_kernels_zeros() -> None:
    # The DSL caches constants by their Python value, and -0.0 == 0.0.
    x = _library_inputs().to(DEVICE)
    marker = "_cute_log1p_f32x2("
    paired, plain = _run_both(_log1p_with_signed_zeros, (x,), _EXP, marker)
    _assert_same_bits(paired, plain)
    expected = torch.log1p(x)
    _assert_same_bits(paired, [expected, expected.abs()])


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
@_library_calls
def test_cuda_a_zero_of_the_kernel_keeps_the_signs_of_paired_library_calls(
    name: str,
) -> None:
    """The DSL caches constants by their Python value, and -0.0 == 0.0: a constant 0.0 of
    a paired sequence would be the -0.0 that the kernel has made before."""
    cutlass = pytest.importorskip("cutlass")
    cute = pytest.importorskip("cutlass.cute")
    from helion._compiler.cute import epilogue_helpers

    @cute.kernel
    def kernel(x: object, out: object, made: object) -> None:
        lane = cutlass.Int32(cute.arch.thread_idx()[0]) * 2
        made[lane] = cutlass.Float32(-0.0)
        pair = getattr(epilogue_helpers, f"{name}_f32x2")(x[lane], x[lane + 1])
        out[lane], out[lane + 1] = pair

    x = torch.tensor([0.0, -0.0, -0.0, 0.0, 0.5, 2.0], device=DEVICE).repeat(32)
    out, made = torch.zeros_like(x), torch.zeros_like(x)
    default_cute_launcher(kernel, (1,), x, out, made, block=(96, 1, 1))
    _assert_same_bits([out], [getattr(torch, name)(x)])


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_cuda_paired_softmax_stats_match_the_scalar_kernel_bit_for_bit() -> None:
    x = _stats_inputs().to(DEVICE)
    paired, plain = _run_both(_softmax_stats, (x,), _STATS)
    _assert_same_bits(paired, plain)


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_cuda_paired_arithmetic_matches_the_scalar_kernels_bit_for_bit() -> None:
    generator = torch.Generator().manual_seed(0)
    x = (torch.randn(1 << 16, generator=generator) * 8).to(torch.bfloat16)
    paired, plain = _run_both(_gelu_tanh, (x.to(DEVICE),), _EXP, MUL_PAIR)
    _assert_same_bits(paired, plain)
    a, b = (torch.randn(1 << 16, generator=generator).to(DEVICE) for _ in range(2))
    paired, plain = _run_both(_add, (a, b), _EXP, ADD_PAIR)
    _assert_same_bits(paired, plain)


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_cuda_sums_of_folded_products_match_the_scalar_kernel_bit_for_bit() -> None:
    # 4097 * 4097 = 16785409 rounds to 16785408 in fp32: added to -16785408,
    # the fused product gives 1 and the rounded one 0.  The scalar kernel
    # fuses each folded spelling of the product into its sum, so only the
    # plain sum may pair.
    x = torch.full((1 << 14,), 4097.0, device=DEVICE)
    args = (x, x.clone(), torch.full_like(x, -16785408.0))
    paired, plain = _run_both(_sums_of_folded_products, args, _EXP, ADD_PAIR)
    _assert_same_bits(paired, plain)


def test_the_first_seeds_with_vector_lanes_cover_the_knob() -> None:
    """The compiler seeds leave the knob out, which is the knob on (its
    default); the first four with lanes to pair carry the coverage
    witnesses, the controls with it off."""
    spec = _bind(_softmax_stats, _stats_args()).config_spec
    assert not any(
        "cute_pair_lane_math" in seed.config for seed in spec.compiler_seed_configs
    )
    assert spec.default_config()["cute_pair_lane_math"] is True
    # The carriers are the seeds as the search canonicalizes them.
    seeds = [
        seed for _, seed in spec.create_config_generation().seed_flat_config_pairs()
    ]
    pairable = [
        seed
        for seed in seeds
        if any(width >= 2 for width in seed.config.get("cute_vector_widths", ()))
        or seed.config.get("cute_lane_unroll", 1) >= 2
    ]
    (group,) = [
        group
        for group in spec.compiler_coverage_groups
        if group.key == "cute_pair_lane_math"
    ]
    assert (group.domain, group.legacy) == ((True, False), True)
    assert [witness.value for witness in group.witnesses] == [False] * 4
    assert [witness.carrier for witness in group.witnesses] == pairable[:4]
    fast = helion.kernel(
        _softmax_stats.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        fast_math=True,
    )
    assert not any(
        group.key == "cute_pair_lane_math"
        for group in _bind(fast, _stats_args()).config_spec.compiler_coverage_groups
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _softmax_topk(x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A top-k kernel with exps to pair: its search surface is the top-k
    one, which has no ``cute_pair_lane_math``."""
    k = hl.specialize(k)
    values = torch.empty((x.size(0), k), dtype=x.dtype, device=x.device)
    indices = torch.empty((x.size(0), k), dtype=torch.int64, device=x.device)
    for row in hl.tile(x.size(0)):
        vals, idx = torch.topk(x[row, :], k, dim=-1)
        values[row, :] = torch.softmax(vals.to(torch.float32), dim=-1).to(x.dtype)
        indices[row, :] = idx
    return values, indices


def test_a_kernel_on_another_search_surface_keeps_the_knob_off() -> None:
    """The default follows the search surface.  A top-k kernel has exps but
    no field for the knob (nor a coverage group, nor a place for it in its
    cache key): a config that leaves the knob out runs neither pass, as
    before, and one that sets it still runs both."""
    key = "cute_pair_lane_math"
    bound = _bind(_softmax_topk, (torch.empty(5, 64, dtype=torch.bfloat16), 8))
    spec = bound.config_spec
    assert spec.cute_pair_lane_math_sites
    assert key not in spec._flat_fields()
    assert not any(group.key == key for group in spec.compiler_coverage_groups)
    default = spec.default_config()
    assert key not in default.config
    for value, runs in ((None, False), (True, True), (False, False)):
        config = default if value is None else helion.Config(**default.config)
        if value is not None:
            config.config[key] = value
        with (
            mock_cuda_unavailable(),
            forbid_native_compile(),
            patch.object(
                pair_lane_math, "pair_lane_math", wraps=pair_lane_math.pair_lane_math
            ) as pairs,
            patch.object(
                half_extremum_folds,
                "pack_half_extremum_folds",
                wraps=half_extremum_folds.pack_half_extremum_folds,
            ) as folds,
        ):
            bound.to_code(config)
        assert (pairs.called, folds.called) == (runs, runs), value


def test_a_dependent_group_of_the_knob_keeps_the_carriers_that_have_it_on() -> None:
    """``_register_knob_witnesses`` holds the carriers of a group with
    dependencies to the legacy mode of every other covered field and of its
    own (``CompilerCoverageGroup.validate_dependencies``).  For a knob
    covered with knob-off witnesses that mode is on, which the seeds hold
    as the search canonicalizes them: the group registered again, behind a
    group it then depends on, keeps its carriers."""
    key = "cute_pair_lane_math"
    bound = _bind(_softmax_stats, _stats_args())
    spec = bound.config_spec
    groups = spec.compiler_coverage_groups
    (group,) = [g for g in groups if g.key == key]
    (other,) = [g for g in groups if g.key == "cute_uniform_lane_compares"]
    carriers = [witness.carrier for witness in group.witnesses]
    assert carriers
    for carrier in carriers:
        assert carrier.config[key] is True
        assert carrier.config[other.key] is False
    spec._compiler_coverage_groups = tuple(g for g in groups if g.key != key)
    assert _register_knob_witnesses(
        bound.env,
        key=key,
        mechanism=group.mechanism,
        carries=_has_lanes_to_pair,
        candidates=carriers,
        dependencies=(CoverageDependency(other.mechanism, other.key, False),),
        witness=False,
    )
    again = spec.compiler_coverage_groups[-1]
    assert (again.key, again.legacy) == (key, True)
    assert [witness.carrier for witness in again.witnesses] == carriers
    assert [witness.value for witness in again.witnesses] == [False] * len(carriers)


def test_a_kernel_reducing_a_full_slice_is_witnessed_too() -> None:
    """Witnesses go wherever a V-loop can pair: a softmax over ``x[tile, :]``
    rows carries them like an elementwise kernel, and no ordinary seed
    turns the knob off."""
    key = "cute_pair_lane_math"
    for kernel, args in (
        (_row_softmax, (torch.empty(64, 512, dtype=torch.bfloat16),)),
        (_exp, (torch.empty(1 << 14),)),
    ):
        spec = _bind(kernel, args).config_spec
        (group,) = [g for g in spec.compiler_coverage_groups if g.key == key]
        assert group.witnesses and all(w.value is False for w in group.witnesses)
        assert not any(
            seed.config.get(key) is False for seed in spec.compiler_seed_configs
        )
