"""Static shape evaluations see every guard added before them.

``ShapeEnv._maybe_evaluate_static``, the ``simplify`` it starts from and
``get_axioms`` cache their answers keyed on a version counter that a new guard
does not advance, although the guard's axioms can decide the answer.  The
CompileEnvironment's ShapeEnv advances that counter when a guard adds axioms.
"""

from __future__ import annotations

import pytest
import sympy
import torch
from torch._dynamo.source import ConstantSource
from torch.fx.experimental.symbolic_shapes import DimDynamic
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils._sympy.functions import Max

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.compile_environment import _holds_for_sizes
from helion._compiler.type_info import NumericType
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = pytest.mark.cpu_only


def _symint(shape_env: ShapeEnv, name: str, hint: int) -> torch.SymInt:
    source = ConstantSource(name)
    symbol = shape_env.create_symbol(
        hint, source=source, dynamic_dim=DimDynamic.DYNAMIC
    )
    symint = shape_env.create_symintnode(symbol, hint=hint, source=source)
    assert isinstance(symint, torch.SymInt)
    return symint


def test_a_guard_decides_a_query_repeated_after_it() -> None:
    env = CompileEnvironment(torch.device("cpu"), helion.Settings(backend="triton"))
    a = _symint(env.shape_env, "a", 5)
    b = _symint(env.shape_env, "b", 6)
    query = sympy.Eq(a.node.expr, b.node.expr)
    assert env.shape_env._maybe_evaluate_static(query) is None
    # Installs the guard Ne(a, b): its axioms decide the query, though the
    # ShapeEnv's version, and so its cache, stays as it was.
    assert a != b
    assert env.shape_env._maybe_evaluate_static(query) is sympy.false


def test_a_guard_decides_a_query_whose_simplification_it_decides() -> None:
    env = CompileEnvironment(torch.device("cpu"), helion.Settings(backend="triton"))
    a = _symint(env.shape_env, "a", 6)
    b = _symint(env.shape_env, "b", 5)
    difference = a.node.expr - b.node.expr
    query = sympy.Eq(Max(0, difference), difference)
    assert env.shape_env._maybe_evaluate_static(query) is None
    # ``ShapeEnv.simplify``, cached on the same version, decides
    # ``Max(0, a - b)`` by the guard ``a >= b``.
    assert a >= b
    assert env.shape_env._maybe_evaluate_static(query) is sympy.true


def test_statically_known_true_sees_a_guard_added_after_it() -> None:
    # The CuTe passes and Inductor's size checks ask the ShapeEnv directly.
    env = CompileEnvironment(torch.device("cpu"), helion.Settings(backend="triton"))
    a = _symint(env.shape_env, "a", 5)
    b = _symint(env.shape_env, "b", 6)
    assert not statically_known_true(a != b)
    assert a != b
    assert statically_known_true(a != b)


def test_simplify_sees_a_guard_added_after_it() -> None:
    # ``known_nonnegative`` simplifies before it evaluates.
    env = CompileEnvironment(torch.device("cpu"), helion.Settings(backend="triton"))
    a = _symint(env.shape_env, "a", 6)
    b = _symint(env.shape_env, "b", 5)
    difference = a.node.expr - b.node.expr
    assert env.shape_env.simplify(Max(0, difference)) != difference
    assert a >= b
    assert env.shape_env.simplify(Max(0, difference)) == difference


def test_get_axioms_sees_a_guard_added_after_it() -> None:
    # Inductor's index propagation reads the axioms without asking a static
    # query first.
    env = CompileEnvironment(torch.device("cpu"), helion.Settings(backend="triton"))
    a = _symint(env.shape_env, "a", 5)
    b = _symint(env.shape_env, "b", 6)
    assert env.shape_env.get_axioms() == ()
    assert a != b
    guards = tuple(guard.expr for guard in env.shape_env.guards)
    assert guards and env.shape_env.get_axioms() == guards


def test_a_guard_records_the_frame_that_compared() -> None:
    # A guard records as its location the first frame outside torch, by which
    # Helion tells a kernel's comparisons from its compiler's: the refresh
    # puts no frame of its own there.
    env = CompileEnvironment(torch.device("cpu"), helion.Settings(backend="triton"))
    a = _symint(env.shape_env, "a", 5)
    b = _symint(env.shape_env, "b", 6)
    assert a != b
    location = env.shape_env.guards[-1].sloc.framework_loc
    assert not isinstance(location, str)
    assert location.filename == __file__


@pytest.mark.parametrize("literal_first", [False, True])
def test_a_guard_makes_a_symbol_known_equal_to_a_literal(literal_first: bool) -> None:
    env = CompileEnvironment(torch.device("cpu"), helion.Settings(backend="triton"))
    with env:
        a = _symint(env.shape_env, "a", 5)
        assert a == 5
        operands = (5, a) if literal_first else (a, 5)
        assert NumericType.known_equal(*operands)


def add_row_slice_twice(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    k = a.size(2)
    out = torch.empty_like(a)
    out2 = torch.empty_like(a)
    for tile0, tile1 in hl.tile([a.size(0), a.size(1)]):
        v = a[tile0, tile1, 0:k] + b[tile0, 0:k]
        out[tile0, tile1, 0:k] = v
        out2[tile0, tile1, 0:k] = v
    return out, out2


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("Config tests not applicable in ref eager mode")
def test_a_slice_operand_broadcasts_by_the_guards_of_the_bind() -> None:
    # Placing ``b[tile0, 0:k]``'s dims beside ``[tile0, tile1, 0:k]`` asks
    # ``known_equal`` after the bind added the guards that decide it; the
    # cached, undecided answers broadcast it against the wrong dims
    # (ShapeMismatch "[u0, u1, u2] and [1, u0, u2]").
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(add_row_slice_twice),
            (torch.empty(8, 16, 2), torch.empty(8, 4)),
        )
        config = helion.Config(
            **(bound.config_spec.default_config().config | {"block_sizes": [8, 16]})
        )
        assert "out2" in bound.to_code(config)


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("The reduction schedule is selected during binding")
@pytest.mark.parametrize("computed", [False, True])
def test_a_reshape_cancels_both_tile_factors(computed: bool) -> None:
    @helion.kernel(static_shapes=True)
    def row_sum(x: torch.Tensor, use_block: hl.constexpr) -> torch.Tensor:
        out = torch.empty([x.size(0), x.size(1), 1], device=x.device, dtype=x.dtype)
        width = 2 * hl.register_block_size(1, 16) if use_block else None
        for batch, row in hl.tile(x.shape[:2], block_size=[1, width]):
            out[batch, row, :] = x[batch, row, :].reshape(batch, row, 1, 64).sum(-1)
        return out

    with cpu_render_target():
        bound = cpu_bind(row_sum, (torch.empty(3, 37, 64), computed))
        # The literal 64 fixes the whole reduction. Splitting it into
        # smaller blocks would change the number of elements in the view.
        assert not bound.config_spec.reduction_loops.valid_block_ids()


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("The reduction schedule is selected during binding")
def test_a_reshape_cancels_a_host_block_width() -> None:
    @helion.kernel(static_shapes=False)
    def row_sum(x: torch.Tensor, width: int) -> torch.Tensor:
        hl.specialize(x.size(2))
        out = torch.empty([x.size(0), x.size(1), 1], device=x.device, dtype=x.dtype)
        # A second literal block can make ShapeEnv resolve the first block
        # to the host argument. Both symbols must have a positive range.
        for batch, row in hl.tile(x.shape[:2], block_size=[width, 2]):
            out[batch, row, :] = x[batch, row, :].reshape(batch, row, 1, 64).sum(-1)
        return out

    with cpu_render_target():
        bound = cpu_bind(row_sum, (torch.empty(8, 6, 64), 4))
        assert not bound.config_spec.reduction_loops.valid_block_ids()


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEager("Shape assertions are applied during binding")
def test_equal_filtered_lists_do_not_unify_input_sizes() -> None:
    @helion.kernel(static_shapes=False)
    def add_difference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        assert [n for n in (a.size(0),) if n > 8] == [n for n in (b.size(0),) if n > 8]
        out = torch.empty_like(a)
        for tile in hl.tile(a.size(0)):
            out[tile] = a[tile] + (b.size(0) - a.size(0))
        return out

    with cpu_render_target():
        bound = cpu_bind(add_difference, (torch.zeros(3), torch.zeros(5)))
        a, b = bound.fake_args
        assert isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
        assert not bound.env.known_equal(a.size(0), b.size(0))


def test_a_relation_of_sizes_is_proved_by_the_difference_of_its_sides() -> None:
    """What torch records about ``cos[t, :][None, None]`` holds no tile.  Two truth values,
    as in ``(t.block_size > 64) != (t.block_size > 16)``, have no difference."""
    tile, columns = (sympy.Symbol(name, integer=True) for name in ("tile", "columns"))
    assert _holds_for_sizes(sympy.Ne(columns, tile * columns))
    assert _holds_for_sizes(tile * columns >= columns)
    assert not _holds_for_sizes(tile * columns >= 2 * tile + 1)
    assert not _holds_for_sizes(sympy.Ne(tile > 64, tile > 16))
