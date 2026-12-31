"""Static shape evaluations see every guard added before them.

``ShapeEnv._maybe_evaluate_static``, the ``simplify`` it starts from and
``get_axioms`` cache their answers keyed on a version counter that a new guard
does not advance, although the guard's axioms can decide the answer.  The
CompileEnvironment's ShapeEnv advances that counter when a guard adds axioms.
"""

from __future__ import annotations

from contextlib import nullcontext
from unittest.mock import patch

import pytest
import sympy
import torch
from torch._dynamo.source import ConstantSource
from torch._subclasses import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import DimDynamic
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils._sympy.functions import Max

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.compile_environment import _holds_for_sizes
from helion._compiler.host_function import HostFunction
from helion._compiler.type_info import NumericType
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.tunable_fragments import load_host_function
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@skipIfRefEager("checks the generated block size")
@skipUnlessBackends(["cute"])
def test_host_offset_read_keeps_the_device_block_size_check() -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def fill(x, y, z):
        out = torch.zeros_like(y)
        bs = hl.register_block_size(y.size(0))
        for tile in hl.tile(x.storage_offset() + 14, block_size=bs):
            out[tile] = y[tile] + z[int(tile.block_size + x.storage_offset()) % 16]
        return out

    with cpu_render_target():
        # The header can read the offset. The device-side int() still
        # rewrites the registered block size using its hint.
        bound = cpu_bind(fill, (torch.arange(8)[2], torch.arange(16), torch.arange(32)))
        default = bound.config_spec.default_config()
        with pytest.raises(
            helion.exc.BackendUnsupported, match="block size that stands"
        ):
            bound.to_code(helion.Config(**{**default.config, "block_sizes": [2]}))


@skipIfRefEager("checks the generated grid across layouts")
@skipUnlessBackends(["triton"])
def test_sliced_storage_offset_in_grid() -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def fill(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        for i in hl.grid(torch.Tensor.storage_offset(x[1]) + 1):
            out[i] = 1
        return out

    storage, out = torch.arange(24), torch.empty(8)
    grids = []
    with cpu_render_target():
        bound = fill.bind((storage[:8], out))
        host = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda kernel, grid, *args, **kwargs: grids.append(grid),
        )
        # The scalar view's offset uses the stride of the current call.
        for x in (storage[:8], storage[::3]):
            assert fill.bind((x, out)) is bound
            host(x, out)
    assert grids == [(2,), (4,)]


def _offset_of(x: torch.Tensor) -> int:
    return x.storage_offset()


def _identity(x: torch.Tensor) -> torch.Tensor:
    return x


@skipIfRefEager("checks dynamic binding and the generated grid")
@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize(
    "form", ["direct", "helper", "temporary", "dispatcher", "concrete", "skipped"]
)
def test_scalar_storage_offset_in_grid(form: str) -> None:
    def direct(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        for i in hl.grid(x.storage_offset() + 1):
            out[i] = 1
        return out

    def helper(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        for i in hl.grid(_offset_of(x) + 1):
            out[i] = 1
        return out

    def temporary(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        for i in hl.grid(_identity(x).storage_offset() + 1):
            out[i] = 1
        return out

    def dispatcher(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        for i in hl.grid(torch.ops.aten.sym_storage_offset.default(x) + 1):
            out[i] = 1
        return out

    def concrete(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        for i in hl.grid(torch.ops.aten.storage_offset.default(x) + 1):
            out[i] = 1
        return out

    def skipped(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        for i in hl.grid(x.storage_offset() + 2 if x.ndim else x.storage_offset() + 1):
            out[i] = 1
        return out

    functions = {
        "skipped": skipped,
        "direct": direct,
        "helper": helper,
        "temporary": temporary,
        "dispatcher": dispatcher,
        "concrete": concrete,
    }
    fill = helion.kernel(
        functions[form],
        static_shapes=False,
        autotune_effort="none",
    )
    storage, out = torch.arange(12), torch.empty(12)
    grids = []
    with cpu_render_target():
        bound = fill.bind((storage[4], out))
        host = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda kernel, grid, *args, **kwargs: grids.append(grid),
        )
        # Keep CuTe's pointer residue modulo 32 fixed across views.
        for offset in (4, 0, 8):
            args = (storage[offset], out)
            assert fill.bind(args) is bound
            host(*args)
    assert grids == [(5,), (1,), (9,)]


@skipIfRefEager("checks the zero decision in a generated grid")
@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("helper", [False, True])
@pytest.mark.parametrize("suppress", [False, True])
def test_storage_offset_zero_in_grid(helper: bool, suppress: bool) -> None:
    def direct(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        for i in hl.grid(2 + int(x.storage_offset() == 0)):
            out[i] = 1
        return out

    def forwarded(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        for i in hl.grid(4 if _offset_of(x) == 0 else 2):
            out[i] = 1
        return out

    fill = helion.kernel(
        forwarded if helper else direct, static_shapes=False, autotune_effort="none"
    )
    storage, out = torch.arange(12), torch.empty(4)
    offsets = (4, 0, 8, 0) if suppress else (0, 4, 0, 8)
    grids = []
    with (
        cpu_render_target(),
        patch.object(
            HostFunction,
            "_suppress_guards_if_profiler_enabled",
            lambda env: env.shape_env.suppress_guards(),
        )
        if suppress
        else nullcontext(),
    ):
        hosts = {}
        for offset in offsets:
            args = (storage[offset], out)
            bound = fill.bind(args)
            if bound not in hosts:
                hosts[bound] = load_host_function(
                    bound,
                    bound.config_spec.default_config(),
                    lambda kernel, grid, *args, **kwargs: grids.append(grid),
                )
            hosts[bound](*args)
    full = 4 if helper else 3
    assert grids == [(full if offset == 0 else 2,) for offset in offsets]
    assert len(hosts) == 2


def _offset_grid_shape(x: torch.Tensor) -> tuple[int]:
    return (2,) if x.storage_offset() == 8 else (1,)


@skipIfRefEager("checks the generated grid for offset-dependent decisions")
@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("suppress", [False, True])
@pytest.mark.parametrize("decision", ["constant", "pair", "conditional", "helper"])
def test_storage_offset_grid_decision(decision: str, suppress: bool) -> None:
    def constant(x, y, out):
        for i in hl.grid(1 + int(x.storage_offset() == 8)):
            out[i] = 1
        return out

    def pair(x, y, out):
        for i in hl.grid(1 + int(x.storage_offset() == y.storage_offset())):
            out[i] = 1
        return out

    def conditional(x, y, out):
        for i in hl.grid(int(4 if x.storage_offset() == 0 else 2)):
            out[i] = 1
        return out

    def helper(x, y, out):
        for i in hl.grid(_offset_grid_shape(x)):
            out[i] = 1
        return out

    functions = {
        "constant": constant,
        "pair": pair,
        "conditional": conditional,
        "helper": helper,
    }
    fill = helion.kernel(
        functions[decision], static_shapes=False, autotune_effort="none"
    )
    storage, other, out = torch.arange(24), torch.arange(24), torch.empty(4)
    grids = []
    with (
        cpu_render_target(),
        patch.object(
            HostFunction,
            "_suppress_guards_if_profiler_enabled",
            lambda env: env.shape_env.suppress_guards(),
        )
        if suppress
        else nullcontext(),
    ):
        hosts = {}
        for a, b in ((8, 8), (16, 8), (8, 16), (16, 16), (0, 8), (8, 8)):
            x = storage[a] if decision == "conditional" else storage[a : a + 8]
            args = (x, other[b : b + 8], out)
            expected = {
                "constant": 1 + int(a == 8),
                "pair": 1 + int(a == b),
                "conditional": 4 if a == 0 else 2,
                "helper": _offset_grid_shape(x)[0],
            }[decision]
            bound = fill.bind(args)
            if bound not in hosts:
                if decision == "conditional":
                    assert (
                        bound.env.size_hint(bound.env.block_sizes[0].size) == expected
                    )
                hosts[bound] = load_host_function(
                    bound,
                    bound.config_spec.default_config(),
                    lambda kernel, grid, *args, **kwargs: grids.append(grid),
                )
            hosts[bound](*args)
            assert grids.pop() == (expected,)


@skipIfRefEager("checks the offset passed to the device")
@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("load", [False, True])
def test_input_offset_with_aliased_capture(load: bool) -> None:
    def rank(x, fn, out):
        for i in hl.grid(out.size(0)):
            out[i] = x.storage_offset() + fn()
        return out

    def values(x, fn, out):
        # The live name of the input can change. A load in the helper
        # still needs the tensor from its own cell.
        source = x
        x = out
        for i in hl.grid(x.size(0)):
            x[i] = source.storage_offset() + fn(i)
        return x

    def capture(y):
        if load:
            return lambda i: hl.load(y, [i])
        return lambda: y.ndim

    fill = helion.kernel(
        values if load else rank, static_shapes=False, autotune_effort="none"
    )
    storage, out = torch.arange(32), torch.empty(2, dtype=torch.int32)
    x = storage[8:16]
    launches = []
    with cpu_render_target():
        bound = fill.bind((x, capture(x), out))
        host = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda kernel, grid, *args, **kwargs: launches.append(args),
        )
        other = storage[16:24]
        for source, y in ((x, x), (x, other), (other, x)):
            args = (source, capture(y), out)
            assert fill.bind(args) is bound
            host(*args)
            inputs = launches.pop()
            if load:
                assert any(value is y for value in inputs)
            numbers = [value for value in inputs if type(value) is int]
            assert source.storage_offset() in numbers
            if source is not y:
                assert y.storage_offset() not in numbers


@skipIfRefEager("checks both uses of a captured offset")
@skipUnlessBackends(["triton", "cute"])
def test_grid_decision_keeps_captured_device_offset_live() -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def fill(fn, out):
        for i in hl.grid(1 + int(fn() == 8)):
            out[i] = fn()
        return out

    def capture(y):
        return lambda: y.storage_offset()

    storage, out = torch.arange(24), torch.empty(2, dtype=torch.int32)
    launches = []
    with cpu_render_target():
        bound = fill.bind((capture(storage[8:16]), out))
        host = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda kernel, grid, *args, **kwargs: launches.append((grid, args)),
        )
        for offset in (8, 16):
            args = (capture(storage[offset : offset + 8]), out)
            assert fill.bind(args) is bound
            host(*args)
            grid, values = launches.pop()
            assert grid == (1 + int(offset == 8),)
            assert offset in [value for value in values if type(value) is int]


_GLOBAL_VIEW = torch.arange(12)[4]


@skipIfRefEager("checks the generated grid and device arguments")
@skipUnlessBackends(["triton", "cute"])
def test_global_storage_offset_in_grid_and_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def fill(out: torch.Tensor) -> torch.Tensor:
        for i in hl.grid(_GLOBAL_VIEW.storage_offset() + 1):
            out[i] = _GLOBAL_VIEW.storage_offset()
        return out

    out = torch.empty(12)
    launches = []
    with cpu_render_target():
        bound = fill.bind((out,))
        host = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda kernel, grid, *args, **kwargs: launches.append((grid, args)),
        )
        for offset in (4, 0, 8):
            monkeypatch.setitem(globals(), "_GLOBAL_VIEW", torch.arange(12)[offset])
            host(out)
            grid, args = launches[-1]
            assert grid == (offset + 1,)
            assert offset in [value for value in args if type(value) is int]


@skipIfRefEager("checks dynamic binding and the generated host wrapper")
@skipUnlessBackends(["triton", "cute"])
def test_dynamic_view_with_an_empty_factor() -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def copy_rows(x: torch.Tensor) -> torch.Tensor:
        w = x.view(x.size(0) * x.size(1), x.size(2))
        out = torch.empty_like(w)
        for tile in hl.tile(w.size()):
            out[tile] = w[tile]
        return out

    with cpu_render_target():
        bindings = {}
        hosts = {}
        for shape in ((0, 2, 64), (3, 2, 64), (3, 0, 64), (0, 0, 64), (0, 1, 64)):
            x = torch.empty(shape)
            bound = copy_rows.bind((x,))
            if bound not in hosts:
                hosts[bound] = load_host_function(
                    bound,
                    bound.config_spec.default_config(),
                    lambda *args, **kwargs: None,
                )
            assert hosts[bound](x).shape == (shape[0] * shape[1], shape[2])
            bindings[shape] = bound
        assert len({bindings[m, n, 64] for m in (3, 0) for n in (2, 0)}) == 4
        for shape, bound in bindings.items():
            assert copy_rows.bind((torch.empty(shape),)) is bound


def _symint(shape_env: ShapeEnv, name: str, hint: int) -> torch.SymInt:
    source = ConstantSource(name)
    symbol = shape_env.create_symbol(
        hint, source=source, dynamic_dim=DimDynamic.DYNAMIC
    )
    symint = shape_env.create_symintnode(symbol, hint=hint, source=source)
    assert isinstance(symint, torch.SymInt)
    return symint


@pytest.mark.parametrize("factor", [1, 2])
def test_foreign_symbol_that_admits_zero_keeps_its_range(factor: int) -> None:
    outer = ShapeEnv(specialize_zero_one=False)
    original = _symint(outer, "size", 4) * factor
    env = CompileEnvironment(torch.device("cpu"), helion.Settings(static_shapes=False))
    mirror = env._maybe_recreate_symint(original, ConstantSource("size"))
    assert isinstance(mirror, torch.SymInt)
    symbol = mirror.node.expr
    assert isinstance(symbol, sympy.Symbol)
    assert env.shape_env.var_to_range[symbol].lower == 0
    assert sympy.Max(1, symbol).subs(symbol, 0) == 1


@skipIfRefEager("checks capture-time stride symbols")
@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("shift", [1, 2])
def test_foreign_stride_without_a_mirrored_size(shift: int) -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def read_stride(x, out):
        for i in hl.grid(out.size(0)):
            out[i] = max(x.stride(0), 1)
        return out

    outer = ShapeEnv()
    # Same hint in both cases. Only s - 2 admits zero.
    stride = _symint(outer, "s", 4 + shift) - shift
    with FakeTensorMode(shape_env=outer):
        x = torch.empty_strided((3,), (stride,))
        out = torch.empty(4)
    assert outer.bound_sympy(stride.node.expr).lower == 2 - shift
    with cpu_render_target():
        bound = cpu_bind(read_stride, (x, out))
        fake = bound.fake_args[0]
        assert isinstance(fake, torch.Tensor)
        for value in (fake.stride(0), bound.env.input_stride_symbol(fake, 0)):
            assert isinstance(value, torch.SymInt)
            symbol = value.node.expr
            assert isinstance(symbol, sympy.Symbol)
            if shift == 2:
                assert bound.env.shape_env.var_to_range[symbol].lower == 0
                assert sympy.Max(1, symbol).subs(symbol, 0) == 1
            else:
                assert sympy.Max(1, symbol) == symbol


@skipIfRefEager("checks capture-time code generation")
@skipUnlessBackends(["triton"])
def test_foreign_stride_can_prove_a_constant_exponent() -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def power(x, out):
        for i in hl.grid(out.size(0)):
            out[i] = 3 ** min(x.stride(0), 1)
        return out

    mode = FakeTensorMode(shape_env=ShapeEnv())
    out = mode.from_tensor(torch.empty(3))
    with cpu_render_target():
        for x, expected in (
            (torch.empty(4, 8), 3),
            (torch.empty(1, 8).expand(4, 8), 1),
        ):
            bound = cpu_bind(power, (mode.from_tensor(x), out))
            code = bound.to_code(bound.config_spec.default_config())
            assert f", {expected}, None)" in code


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
