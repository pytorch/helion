from __future__ import annotations

import ast
from contextlib import contextmanager
import json
import math
from types import FunctionType
from types import ModuleType
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import sympy
import torch
from torch.utils._sympy.functions import CeilToInt
from torch.utils._sympy.functions import TruncToInt

import helion
from helion import exc
from helion._compiler.backend_registry import get_backend
from helion._compiler.device_function import DeviceFunction
from helion._compiler.inductor_lowering import APIFuncLowering
from helion._compiler.inductor_lowering import SympyExprLowering
from helion._testing import EXAMPLES_DIR
from helion._testing import cpu_render_target
from helion._testing import import_path
from helion._testing import matchesBackends
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion._testing.cpu_generated_code import run_on_cpu
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_scalar_threads import run_scalar_threads
from helion._testing.selected_tunable import emitted_device_arguments
from helion._testing.selected_tunable import nested_selected_float_results
from helion._testing.selected_tunable import render_scalar_operands
from helion._testing.triton_codegen import compile_ttgir
from helion._testing.triton_codegen import compiles_for_nvidia
from helion._testing.triton_codegen import interpret_triton_selection
from helion._testing.tunable_fragments import IdentityFragment
from helion._testing.tunable_fragments import single_tunable_value
from helion.autotuner import EnumFragment
from helion.autotuner import LocalAutotuneCache
from helion.autotuner.base_search import BaseSearch
from helion.autotuner.config_fragment import BooleanFragment
from helion.autotuner.config_fragment import IntegerFragment
from helion.autotuner.external import _ExternalKernelAdapter
from helion.autotuner.external import create_user_config_spec
import helion.language as hl
from helion.language._tracing_ops import _get_symnode
from helion.language.tunable_ops import _get_tunable
from helion.runtime.kernel import _SEARCHING_CANDIDATES

pytestmark = pytest.mark.cpu_only


@helion.kernel(autotune_effort="none")
def host_selected_float(x):
    value = hl.register_tunable("value", EnumFragment((-0.0, 2.5)))
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] * value
    return out, value


@helion.kernel(autotune_effort="none", fast_math=False)
def device_selected_default(x, fragment: hl.constexpr):
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        value = hl.register_tunable("value", fragment)
        out[tile] = x[tile] * value
    return out


@pytest.mark.parametrize(
    "kind", ["host", "nested", "integer", "boolean", "fraction", "custom"]
)
@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_omitted_registered_default_matches_explicit_render(kind):
    with cpu_render_target():
        if kind == "host":
            bound = cpu_bind(host_selected_float, (torch.empty(17),))
        elif kind == "nested":
            bound = cpu_bind(nested_selected_float_results, (torch.empty(17, 19),))
        else:
            fragment = {
                "integer": IntegerFragment(1, 8, 3),
                "boolean": BooleanFragment(),
                "fraction": EnumFragment((0.5, 1.0)),
                "custom": IdentityFragment(-0.0),
            }[kind]
            bound = cpu_bind(device_selected_default, (torch.empty(17), fragment))
        full = bound.config_spec.default_config()
        expected = full.config["value"]
        sparse = full.minimize(bound.config_spec)
        if kind == "custom":
            # Minimization cannot prove an arbitrary default protocol pure.
            # Explicit omission remains supported by normal compilation.
            assert sparse.config["value"].hex() == expected.hex()
            assert len(sparse.config) < len(full.config)
            sparse.config.pop("value")
        before = sparse.to_json()
        assert "value" not in sparse.config
        explicit = helion.Config.from_dict({**sparse.config, "value": expected})
        assert bound.to_code(sparse) == bound.to_code(explicit)
        normalized = bound._normalized_config_copy(sparse)
        actual = normalized.config["value"]
        assert type(actual) is type(expected)
        if type(expected) is float:
            assert actual.hex() == expected.hex()
        else:
            assert actual == expected
        with _capture_compiled_modules(bound) as loaded:
            first = bound.compile_config(sparse, allow_print=False)
            assert bound.compile_config(explicit, allow_print=False) is first
        assert len(loaded) == 1 and sparse.to_json() == before


@pytest.mark.parametrize("value", [0, False, -0.0])
@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_explicit_registered_value_does_not_call_default(value):
    with cpu_render_target():
        fragment = IdentityFragment(2.5)
        bound = cpu_bind(device_selected_default, (torch.empty(17), fragment))
        sparse = helion.Config(block_sizes=[16], value=value)
        with patch.object(
            fragment, "default", side_effect=AssertionError("explicit selection")
        ):
            normalized = bound._normalized_config_copy(sparse)
        actual = normalized.config["value"]
        assert type(actual) is type(value)
        assert actual.hex() == value.hex() if type(value) is float else actual == value


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_minimize_keeps_custom_selection_and_removes_schedule_defaults():
    with cpu_render_target():
        fragment = IdentityFragment(-0.0)
        bound = cpu_bind(device_selected_default, (torch.empty(17), fragment))
        full = bound.config_spec.default_config()
        before = full.to_json()
        with patch.object(fragment, "default", wraps=fragment.default) as default:
            minimal = full.minimize(bound.config_spec)
        default.assert_called_once_with()
        assert minimal.config["value"].hex() == (-0.0).hex()
        assert len(minimal.config) < len(full.config)
        assert bound.to_code(minimal) == bound.to_code(full)
        assert full.to_json() == before

        # An omitted arbitrary default may change on each call. Minimization
        # must not evaluate it again to prove a smaller spelling equivalent.
        omitted = helion.Config.from_dict(full.config)
        omitted.config.pop("value")
        with patch.object(fragment, "default", wraps=fragment.default) as default:
            unchanged = omitted.minimize(bound.config_spec)
        default.assert_called_once_with()
        assert unchanged.to_json() == omitted.to_json()


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_host_selected_float_executes_without_device_context():
    x = torch.empty(17)
    with cpu_render_target():
        bound = cpu_bind(host_selected_float, (x,))
        for selected in (-0.0, 0.0, 2.5):
            config = bound.config_spec.default_config()
            config.config["value"] = selected
            source = ast.parse(bound.to_code(config))
            functions = [n for n in source.body if isinstance(n, ast.FunctionDef)]
            host = next(n for n in functions if n.name == "host_selected_float")
            launcher = Mock()
            namespace = {"torch": torch, "hl": hl}
            if bound.settings.backend == "cute":
                import cutlass

                namespace["cutlass"] = cutlass
            namespace.update({n.name: object() for n in functions if n is not host})
            for default in host.args.kw_defaults:
                if isinstance(default, ast.Name):
                    namespace[default.id] = launcher
            module = ast.Module(
                [ast.ImportFrom("__future__", [ast.alias("annotations")], 0), host],
                [],
            )
            # Execute the real Python wrapper; replace only the device launch.
            # A device-only SDK expression here must fail without an IR context.
            exec(
                compile(ast.fix_missing_locations(module), "<selected_host>", "exec"),
                namespace,
            )
            output, actual = namespace[host.name](x)
            assert output.shape == x.shape
            assert type(actual) is float and actual.hex() == selected.hex()
            launcher.assert_called_once()
            published = launcher.call_args.args[-1]
            assert type(published) is float and published.hex() == selected.hex()


def _evaluate_device_scalars(backend, expressions, dtype=torch.float32, *, runtime=()):
    if backend != "cute":
        import triton.language as tl
        from triton.runtime.interpreter import _patch_lang

        # Exercise Triton's scalar conversion on CPU, including its handling
        # of signed zero, instead of evaluating every literal as a Python float.
        scope = _patch_lang(FunctionType((lambda: None).__code__, {"tl": tl}))
        try:
            scalar_type = tl.float64 if dtype == torch.float64 else tl.float32
            return [
                float(
                    tl.full(
                        [], eval(code, {"tl": tl, **values}), scalar_type
                    ).handle.data.item()
                )
                for code, values in expressions
            ]
        finally:
            scope.restore()
    import cutlass
    from cutlass._mlir import ir
    from cutlass._mlir import passmanager
    from cutlass._mlir.dialects import func

    scalar_type = {
        torch.float16: cutlass.Float16,
        torch.bfloat16: cutlass.BFloat16,
        torch.float32: cutlass.Float32,
        torch.float64: cutlass.Float64,
    }[dtype]

    def device_arg(name, value):
        # Match the launcher's runtime signature. Constexpr arguments
        # stay Python numbers and can promote differently.
        if name not in runtime:
            return value
        if type(value) is int:
            return cutlass.Int64(cutlass.Int64(value).ir_value())
        if type(value) is float:
            if value == 0.0 and math.copysign(1, value) < 0:
                # The SDK's constant cache keys +0.0 and -0.0 alike.
                # Runtime arguments arrive with their original bits.
                return cutlass.Int32(-2147483648).bitcast(cutlass.Float32)
            return cutlass.Float32(cutlass.Float32(value).ir_value())
        return value

    # Evaluate all emitted expressions in one real SDK insertion point. A
    # Python-only model would miss SDK interning of opposite floating zeros.
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            function = func.FuncOp(
                "probe",
                ir.FunctionType.get([], [scalar_type.mlir_type] * len(expressions)),
            )
            block = function.add_entry_block()
            with ir.InsertionPoint(block):
                outputs = [
                    scalar_type(
                        eval(
                            code,
                            {
                                "cutlass": cutlass,
                                **{k: device_arg(k, v) for k, v in values.items()},
                            },
                        )
                    ).ir_value()
                    for code, values in expressions
                ]
                func.ReturnOp(outputs)
        passmanager.PassManager.parse("builtin.module(canonicalize)").run(
            module.operation
        )
        return [
            ir.FloatAttr(value.owner.attributes["value"]).value
            for value in list(block.operations)[-1].operands
        ]


@onlyBackends(["cute"])
def test_typed_scalar_constants_keep_both_zero_signs():
    overrides = get_backend("cute").inductor_op_overrides()
    # Check actual SDK conversions and folded IR for each floating width.
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        values = (-0.0, 0.0, -0.0)
        emitted = [(overrides.constant(value, dtype), {}) for value in values]
        actual = _evaluate_device_scalars("cute", emitted, dtype)
        assert [value.hex() for value in actual] == [value.hex() for value in values]


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@onlyBackends(["cute"])
def test_negative_zero_constant_has_requested_dtype(dtype):
    import cutlass
    from cutlass._mlir import ir

    scalar_type = {
        torch.float16: cutlass.Float16,
        torch.bfloat16: cutlass.BFloat16,
        torch.float32: cutlass.Float32,
        torch.float64: cutlass.Float64,
    }[dtype]
    expression = get_backend("cute").inductor_op_overrides().constant(-0.0, dtype)
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            # Inspect the emitted value before any caller conversion can hide
            # a typed Float32 operand in narrower or wider arithmetic.
            actual = eval(expression, {"cutlass": cutlass})
            assert actual.ir_value().type == scalar_type.mlir_type


@helion.kernel(autotune_effort="none")
def mixed_selected_scalar(x, nested: hl.constexpr, domain: hl.constexpr):
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        selected = hl.register_tunable("value", EnumFragment(domain))
        if nested:
            for column in hl.tile(x.size(1)):
                out[row, column] = x[row, column] * selected
        else:
            out[row, :] = x[row, :] * selected
    return out


@pytest.mark.parametrize("domain", [(2, 4.5), (4.5, 2)])
@pytest.mark.parametrize("nested", [False, True])
@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_mixed_selected_scalar_keeps_selected_type(domain, nested):
    with cpu_render_target():
        bound = cpu_bind(mixed_selected_scalar, (torch.empty(17, 19), nested, domain))
        symbol = single_tunable_value(bound, "value")._sympy_()
        original = APIFuncLowering.codegen
        for selected in domain:
            emitted = []

            def observe(self, ctx, node, *, emitted=emitted):
                result = original(self, ctx, node)
                if node.target is _get_tunable or (
                    node.target is _get_symnode
                    and isinstance(node.meta.get("val"), (torch.SymInt, torch.SymFloat))
                    and symbol in node.meta["val"]._sympy_().free_symbols
                ):
                    emitted.append(ast.unparse(result))
                return result

            config = bound.config_spec.default_config()
            config.config["value"] = selected
            with patch.object(APIFuncLowering, "codegen", observe):
                ast.parse(bound.to_code(config))
            assert emitted
            actual = [ast.literal_eval(code) for code in emitted]
            assert all(
                type(value) is type(selected) and value == selected for value in actual
            )


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_nested_boolean_capture_preserves_selected_scalar():
    with cpu_render_target():
        bound = cpu_bind(
            mixed_selected_scalar, (torch.empty(17, 19), True, (True, False, 2))
        )
        symbol = single_tunable_value(bound, "value")._sympy_()
        original = APIFuncLowering.codegen
        for selected in (True, False, 2, True):
            emitted = []

            def observe(self, ctx, node, *, emitted=emitted):
                result = original(self, ctx, node)
                value = node.meta.get("val")
                if node.target is _get_tunable or (
                    node.target is _get_symnode
                    and isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool))
                    and value._sympy_() == symbol
                ):
                    emitted.append(ast.literal_eval(ast.unparse(result)))
                return result

            config = bound.config_spec.default_config()
            config.config["value"] = selected
            with patch.object(APIFuncLowering, "codegen", observe):
                ast.parse(bound.to_code(config))
            assert emitted and all(
                type(value) is type(selected) and value == selected for value in emitted
            ), (selected, emitted)
            if type(selected) is bool:
                # A derived Boolean predicate still evaluates as a predicate;
                # only the expression for the direct declaration is a value.
                with bound.env:
                    actual = bound.host_function.resolve_tunable_expr(~symbol, config)
                assert actual is (not selected)


@helion.kernel(autotune_effort="none", static_shapes=False)
def nested_selected_float(x, operation: hl.constexpr):
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        selected = hl.register_tunable("value", EnumFragment((-0.0, 1.0)))
        if operation == "divide":
            value = selected / 2
        elif operation == "negate":
            value = -selected
        elif operation == "runtime":
            value = selected * x.size(0)
        else:
            value = selected
        for column in hl.tile(x.size(1)):
            out[row, column] = x[row, column] * value
    return out


@pytest.mark.parametrize("operation", ["direct", "divide", "negate"])
@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_nested_selected_float_preserves_signed_zero(operation):
    with cpu_render_target():
        bound = cpu_bind(nested_selected_float, (torch.empty(17, 19), operation))
        all_emitted = []
        all_expected = []
        for selected in (-0.0, 0.0, 1.0):
            config = bound.config_spec.default_config()
            config.config["value"] = selected
            _, operands = render_scalar_operands(bound, config)
            emitted = [ast.unparse(operand) for operand in operands]
            expected = (
                selected / 2
                if operation == "divide"
                else -selected
                if operation == "negate"
                else selected
            )
            assert emitted
            all_emitted.extend((code, {}) for code in emitted)
            all_expected.extend([expected] * len(emitted))
        actual = _evaluate_device_scalars(bound.settings.backend, all_emitted)
        assert [value.hex() for value in actual] == [
            value.hex() for value in all_expected
        ]


def _check_selected_runtime_expressions(x, selected_values):
    with cpu_render_target():
        bound = cpu_bind(nested_selected_float, (x, "runtime"))
        for selected in selected_values:
            config = bound.config_spec.default_config()
            config.config["value"] = selected
            source, expressions = render_scalar_operands(bound, config)
            inputs = emitted_device_arguments(bound, config, source, (x, "runtime"))
            for expression in expressions:
                code = ast.unparse(expression)
                names = {
                    node.id
                    for node in ast.walk(expression)
                    if isinstance(node, ast.Name)
                } - {"cutlass", "tl"}
                assert len(names) == 1, code
                (runtime_name,) = names
                assert inputs[runtime_name] == x.size(0)
                (actual,) = _evaluate_device_scalars(
                    bound.settings.backend,
                    [(code, {runtime_name: inputs[runtime_name]})],
                    dtype=x.dtype,
                    runtime=(runtime_name,),
                )
                assert actual.hex() == (selected * x.size(0)).hex(), code


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_selected_zero_keeps_runtime_expression_and_sign():
    _check_selected_runtime_expressions(torch.empty(17, 19), (-0.0, 0.0))


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_selected_nonzero_float_keeps_runtime_precision():
    _check_selected_runtime_expressions(
        torch.empty(17, 19, dtype=torch.float64),
        (0.1 + 0.2, 1.2345678901234567),
    )


@helion.kernel(autotune_effort="none")
def two_orders_of_one_sum(x):
    out = torch.empty([8, *x.shape], dtype=x.dtype, device=x.device)
    for row in hl.tile(x.size(0)):
        h = hl.register_tunable("value", EnumFragment((-0.3, 0.1)))
        zero = hl.register_tunable("zero", EnumFragment((-0.0, 1.0)))
        out[0, row, :] = x[row, :] * (h + 0.1 + 2.2)
        out[1, row, :] = x[row, :] * (h + (0.1 + 2.2))
        out[2, row, :] = x[row, :] * (math.ceil(h + 0.1 + 2.2) + 0.5)
        out[3, row, :] = x[row, :] * (math.ceil(h + (0.1 + 2.2)) + 0.5)
        out[4, row, :] = x[row, :] * (h * 0.0 + zero)
        out[5, row, :] = x[row, :] * ((-h) * 0.0 + zero)
        for column in hl.tile(x.size(1)):
            out[6, row, column] = x[row, column] * (h + (0.1 + 2.2))
            out[7, row, column] = x[row, column] * (h + 0.1 + 2.2)
    return out


def _double_factors(kernel, **selected) -> list[str]:
    """The numbers that the code multiplies the loaded elements by, as hex."""
    with cpu_render_target():
        bound = cpu_bind(kernel, (torch.empty(5, 7).double(),))
        config = bound.config_spec.default_config()
        config.config.update(selected)
        _source, expressions = render_scalar_operands(bound, config)
        emitted = [(ast.unparse(expression), {}) for expression in expressions]
        actual = _evaluate_device_scalars(
            bound.settings.backend, emitted, dtype=torch.float64
        )
    return [value.hex() for value in actual]


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_two_orders_of_one_sum_keep_their_numbers():
    # Combining the constants first would conflate these two doubles.
    first, second = -0.3 + 0.1 + 2.2, -0.3 + (0.1 + 2.2)
    assert (first, second) == (2.0, 2.0000000000000004)
    expected = [first, second, 2.5, 3.5, -0.0, 0.0, second, first]
    actual = _double_factors(two_orders_of_one_sum, value=-0.3, zero=-0.0)
    assert actual == [number.hex() for number in expected]


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads the generated scalar operands")
def test_cancelled_tunable_is_evaluated_for_each_config():
    @helion.kernel(autotune_effort="none", static_shapes=True)
    def apply(x):
        out = torch.empty([3, *x.shape], dtype=x.dtype, device=x.device)
        for row in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((0.3, 0.7)))
            q = h + 0.1
            out[0, row, :] = x[row, :] * ((h + 0.1) - h)
            for col in hl.tile(x.size(1)):
                out[1, row, col] = x[row, col] * (q - h)
                out[2, row, col] = x[row, col] * ((h + 0.1) - h)
        return out

    with cpu_render_target():
        bound = cpu_bind(apply, (torch.ones(3, 5, dtype=torch.float64),))
        for h in (0.3, 0.7):
            config = bound.config_spec.default_config()
            config.config["h"] = h
            _, operands = render_scalar_operands(bound, config)
            # The config settles the expression. No device math is needed.
            expected = (h + 0.1) - h
            assert expected != 0.1
            actual = _evaluate_device_scalars(
                bound.settings.backend,
                [(ast.unparse(arg), {}) for arg in operands],
                dtype=torch.float64,
            )
            assert actual == [expected] * 3


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads the generated scalar operands")
def test_captured_roundings_preserve_tunable_arithmetic():
    @helion.kernel(autotune_effort="none")
    def apply(x):
        out = torch.empty([4, *x.shape], dtype=x.dtype, device=x.device)
        for row in hl.tile(x.size(0)):
            g = hl.register_tunable("g", EnumFragment((0.4, 0.2)))
            n = hl.register_tunable("n", EnumFragment((3, 5)))
            h = hl.register_tunable("h", EnumFragment((-0.3, 0.1)))
            whole = math.floor(n * 0.29 * 100)
            left = math.ceil(h + 0.1 + 2.2)
            right = math.ceil(h + (0.1 + 2.2))
            shifted = math.floor((g + 1.0) - g) + n
            for col in hl.tile(x.size(1)):
                u = x[row, col]
                out[0, row, col] = u * ((g + whole) + g)
                out[1, row, col] = u * (left + g)
                out[2, row, col] = u * (right + g)
                out[3, row, col] = u * ((shifted + g) - shifted)
        return out

    g, h = 0.4, -0.3
    shifted = math.floor((g + 1.0) - g) + 3
    assert shifted == 3
    expected = [(g + 86) + g, 2 + g, 3 + g, (shifted + g) - shifted]
    assert _double_factors(apply, g=g, h=h, n=3) == [v.hex() for v in expected]


@onlyBackends(["triton", "cute"])
@skipIfRefEager("interprets generated code")
def test_tunable_sum_controls_value_condition_index_and_bound(tmp_path, monkeypatch):
    @helion.kernel(autotune_effort="none", static_shapes=True)
    def apply(x, m: int):
        out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((-0.3, 0.1)))
            n = math.ceil(h + 0.1 + 2.2)
            v = x[t]
            if h + 0.1 + 2.2 > 2.0:
                v = v + 1
            out[0, t] = x[t] * n
            out[1, t] = v
            out[2, t] = x[t] + x[n]
            total = torch.zeros_like(x[t])
            for _ in hl.tile(n, block_size=1):
                total = total + x[t]
            out[3, t] = total
            for _ in hl.grid(2):
                k = math.ceil(h + 0.1 + 2.2)
                # The innermost graph captures k by expression. The
                # middle loop's SSA copy of h can be removed as dead.
                for _ in hl.grid(2):
                    out[4, t] = x[t] + x[k + m]
        return out

    x = torch.arange(16, dtype=torch.int32)
    with cpu_render_target():
        bound = cpu_bind(apply, (x, 1))
        for h in (-0.3, 0.1):
            config = bound.config_spec.default_config()
            config.config["h"] = h
            code = bound.to_code(config)
            actual = (
                run_scalar_threads(code, (x, 1))
                if bound.settings.backend == "cute"
                else interpret_triton_selection(
                    code, (x, 1), tmp_path / "rounded.py", monkeypatch
                )
            )
            n = math.ceil(h + 0.1 + 2.2)
            expected = torch.stack(
                [x * n, x + (h + 0.1 + 2.2 > 2.0), x + x[n], x * n, x + x[n + 1]]
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=code)


@onlyBackends(["triton", "cute"])
@skipIfRefEager("interprets generated code")
def test_cancelled_tunable_read_in_a_branch_and_rounded_into_float(
    tmp_path, monkeypatch
):
    @helion.kernel(autotune_effort="none", static_shapes=True)
    def apply(x, m: int):
        out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((0.3, 0.7)))
            z = (h + 0.1) - h
            v = x[t]
            if m > 0:
                v = v * (z - 0.1)
            out[0, t] = v
            n = math.ceil(-h + (0.1 + 2.2))
            out[1, t] = n
            out[2, t] = x[t] * n
            out[3, t] = x[t] * (n + 1)
        return out

    x = torch.ones(16)
    with cpu_render_target():
        bound = cpu_bind(apply, (x, 1))
        code = bound.to_code(bound.config_spec.default_config())
    actual = (
        run_scalar_threads(code, (x, 1))
        if bound.settings.backend == "cute"
        else interpret_triton_selection(
            code, (x, 1), tmp_path / "branch.py", monkeypatch
        )
    )
    factor = ((0.3 + 0.1) - 0.3) - 0.1
    assert factor != 0 and math.ceil(-0.3 + (0.1 + 2.2)) == 3
    expected = torch.stack([x * factor, x * 3, x * 3, x * 4])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=code)


@onlyBackends(["triton", "cute"])
@skipIfRefEager("interprets generated code")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_tunable_sum_with_runtime_argument(dtype, tmp_path, monkeypatch):
    @helion.kernel(autotune_effort="none", static_shapes=True)
    def apply(x, m: int, s: float):
        out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((0.1, 0.7)))
            g = hl.register_tunable("g", EnumFragment((-1.1, 0.4)))
            u = x[t]
            out[0, t] = u * (((h + g) + h) + m)
            out[1, t] = u * ((h + m) - m)
            out[2, t] = u * (((m + h) + 1e18) - 1e18)
            out[3, t] = u * ((s + h) - s)
            shifted = (0.12345678901234567 + h) + m
            for _ in hl.grid(1):
                out[4, t] = u * (shifted - m)
        return out

    x = torch.ones(16, dtype=dtype)
    with cpu_render_target():
        bound = cpu_bind(apply, (x, 1, 1.0))
        config = bound.config_spec.default_config()
        if bound.settings.backend == "cute":
            code, operands = render_scalar_operands(bound, config)
        else:
            code = bound.to_code(config)
        # Include an integer beyond the range of a 32-bit launcher argument.
        for m, s in ((1, 1.0), (2**25 + 1, 2.0**25), (2**33 + 1, 2.0**33)):
            h, g = 0.1, -1.1
            expected = [
                ((h + g) + h) + m,
                (h + m) - m,
                ((m + h) + 1e18) - 1e18,
                (s + h) - s,
                ((0.12345678901234567 + h) + m) - m,
            ]
            if bound.settings.backend == "cute":
                inputs = emitted_device_arguments(bound, config, code, (x, m, s))
                values = _evaluate_device_scalars(
                    "cute",
                    [(ast.unparse(arg), inputs) for arg in operands],
                    dtype=torch.float64,
                    runtime=("m", "s"),
                )
                # Check each double before the consuming tensor narrows it.
                assert values == expected, code
                actual = torch.tensor(values, dtype=dtype)[:, None] * x
            else:
                actual = interpret_triton_selection(
                    code, (x, m, s), tmp_path / "mixed.py", monkeypatch
                )
            torch.testing.assert_close(
                actual, torch.stack([x * f for f in expected]), rtol=0, atol=0, msg=code
            )


def _compile_float_joins(kernel, args, tmp_path):
    # The interpreters alone accept a change of type across a join.
    with cpu_render_target():
        bound = cpu_bind(kernel, args)
        code = bound.to_code(bound.config_spec.default_config())
    source = tmp_path / "compiled.py"
    if bound.settings.backend == "cute":
        from helion._testing.cute_dsl_compile import compile_launches

        source.write_text(code)
        (module,) = compile_launches(source, kernel.name, args)
        assert module
    elif compiles_for_nvidia((9, 0)):
        compile_ttgir(code, args, source, capability=(9, 0))
    return bound.settings.backend, code


@onlyBackends(["triton", "cute"])
@skipIfRefEager("compiles generated branches and loops on CPU")
def test_tunable_float_joins_keep_double_until_the_tensor(tmp_path, monkeypatch):
    @helion.kernel(autotune_effort="none", static_shapes=True)
    def apply(x, m: int, s: float, r: float):
        out = torch.empty([7, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((0.25, 0.5)))
            q = s * 1.0
            if m > 0:
                q = q + h
            out[0, t] = x[t] * (q - s)
            if m > 0:
                b = h + m
            else:
                b = s * 1.0
            out[1, t] = x[t] * (b - m)
            c = s * 1.0
            for step in hl.grid(2):
                out[step + 4, t] = x[t] * (c - m)
                c = c + h
            out[2, t] = x[t] * (c - s)
            d = h + m
            i = s * 1.0
            while i > 0:
                d = s * 1.0
                i = -i
            out[3, t] = x[t] * (d - m)
            # The inner branch is traced before the enclosing loop
            # discovers that it needs a double-precision carry.
            f = s * 1.0
            for _ in hl.grid(2):
                if m > 0:
                    f = r * 1.0
                f = f + h
            out[6, t] = x[t] * (f - s)
        return out

    x = torch.ones(16)
    args = (x, 2**25 + 1, 2.0**25, 2.0**25 + 4)
    backend, code = _compile_float_joins(apply, args, tmp_path)
    for m, s in ((args[1], args[2]), (-2, -3.0)):
        actual = run_on_cpu(backend, code, (x, m, s, s + 4), tmp_path, monkeypatch)
        expected = [0.25, 0.25, 0.5, s - m] if m > 0 else [0.0, s - m, 0.5, 0.25]
        expected.extend([s - m, (s + 0.25) - m])
        expected.append(4.25 if m > 0 else 0.5)
        torch.testing.assert_close(
            actual, torch.tensor(expected)[:, None] * x, rtol=0, atol=0, msg=code
        )


@onlyBackends(["triton", "cute"])
@skipIfRefEager("compiles generated loops on CPU")
def test_wide_carry_initialized_from_a_grid_expression(tmp_path, monkeypatch):
    @helion.kernel(autotune_effort="none", static_shapes=True)
    def apply(x, m: int, s: float):
        out = torch.empty_like(x)
        for i in hl.grid(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((0.25, 0.5)))
            c = s + i
            acc = hl.zeros([x.size(1)], dtype=torch.float32)
            for _ in hl.grid(2):
                # Both derived scalars must narrow before the products.
                acc = acc + x[i, :] * (c - m)
                acc = acc + x[i, :] * ((c - s) * 2.0)
                c = c + h
            out[i, :] = acc
        return out

    x = torch.ones(4, 4)
    args = (x, 2**25 + 1, 2.0**25)
    backend, code = _compile_float_joins(apply, args, tmp_path)
    actual = run_on_cpu(backend, code, args, tmp_path, monkeypatch)
    expected = (6 * torch.arange(4) - 1.25)[:, None] * x
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=code)


@onlyBackends(["triton", "cute"])
@skipIfRefEager("interprets generated code")
def test_mixed_tunable_rounding_converted_back_to_float(tmp_path, monkeypatch):
    @helion.kernel(autotune_effort="none", static_shapes=True)
    def apply(x, m: int):
        out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((0.25, 0.5)))
            n = math.ceil((h + m) - m)
            out[0, t] = x[t] + (n > 0.5)
            out[1, t] = x[t] * (n + 0.5)
        return out

    x = torch.ones(16)
    args = (x, 2**25)
    with cpu_render_target():
        bound = cpu_bind(apply, args)
        code = bound.to_code(bound.config_spec.default_config())
    actual = (
        run_scalar_threads(code, args)
        if bound.settings.backend == "cute"
        else interpret_triton_selection(
            code, args, tmp_path / "rounding.py", monkeypatch, libdevice=True
        )
    )
    torch.testing.assert_close(
        actual, torch.stack([x + 1, x * 1.5]), rtol=0, atol=0, msg=code
    )


@onlyBackends(["triton", "cute", "pallas", "metal"])
@skipIfRefEager("checks device rounding of a preserved sum")
def test_rounding_a_preserved_tunable_sum(tmp_path, monkeypatch):
    def apply(x, s: float):
        out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((0.5, 0.25)))
            a = (s + h) - h
            out[0, t] = x[t] + math.ceil(a)
            out[1, t] = x[t] + math.floor(a)
            out[2, t] = x[t] + math.trunc(a)
            out[3, t] = x[t] + round(a)
            out[4, t] = x[t] + math.ceil(-((h - s) - h))
        return out

    x = torch.ones(16, dtype=torch.int32)
    args = (x, 2.5)
    if matchesBackends(["pallas"]):
        kernel = helion.kernel(
            apply,
            backend="pallas",
            static_shapes=True,
            pallas_interpret=True,
            config=helion.Config(block_sizes=[16], h=0.5),
        )
        actual = kernel(*args)
    else:
        with cpu_render_target():
            kernel = helion.kernel(apply, autotune_effort="none", static_shapes=True)
            bound = cpu_bind(kernel, args)
            code = bound.to_code(bound.config_spec.default_config())
        if bound.settings.backend == "metal":
            values = emitted_device_arguments(
                bound, bound.config_spec.default_config(), code, args
            ).values()
            assert [v for v in values if type(v) is int] == [3, 2, 2, 2, 3]
            return
        actual = (
            run_scalar_threads(code, args)
            if bound.settings.backend == "cute"
            else interpret_triton_selection(
                code, args, tmp_path / "rounded.py", monkeypatch, libdevice=True
            )
        )
    torch.testing.assert_close(actual, torch.stack([x + 3, x + 2, x + 2, x + 2, x + 3]))


@onlyBackends(["pallas"])
@skipIfRefEager("checks the Pallas integer store")
def test_store_a_rounding_settled_by_the_config():
    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        pallas_interpret=True,
        config=helion.Config(block_sizes=[16], h=0.5),
    )
    def apply(x, m: int):
        out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((0.5, 0.25)))
            n = math.ceil((h + 1.0) - h)
            out[0, t] = n
            out[1, t] = n + m
        return out

    x = torch.ones(16, dtype=torch.int32)
    torch.testing.assert_close(apply(x, 3), torch.stack([x, x + 3]))


@onlyBackends(["pallas", "metal", "triton"])
@skipIfRefEager("checks the host wrapper on targets without fp64")
def test_ordered_tunable_sum_before_fp32_launch(tmp_path, monkeypatch):
    def apply(x, s: float):
        out = torch.empty([11, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((33554432.0, 1e18)))
            a = (s + h) - h
            out[0, t] = x[t] * a
            out[1, t] = x[t] * math.ceil(a)
            out[2, t] = x[t] * round(a)
            # Rounding and comparing after the fp32 launch would
            # collapse a value just above the tie onto the tie.
            b = a + 2.9802322387695312e-08
            out[3, t] = x[t] * round(b)
            out[4, t] = x[t] * (b > 2.5)
            out[5, t] = x[t] * (math.ceil(a) + 0.5)
            out[6, t] = x[t] * (math.ceil(s + h) > 33554434)
            out[7, t] = x[t] * ((math.ceil(a) + 1) + 0.5)
            out[8, t] = x[t] * (math.ceil(a) * 2 + 0.5)
            out[9, t] = x[t] * (math.ceil(s + h) - 33554432)
            out[10, t] = x[t] * (math.ceil(s + h) + 1 > 33554435)
        return out

    x = torch.ones(16)
    args = (x, 2.5)
    # fp32 arithmetic gives 4.0 and algebraic cancellation would give
    # 2.5 for both configs. Python gives 2.5 and 0.0 respectively.
    for h in (33554432.0, 1e18):
        a = (args[1] + h) - h
        b = a + 2**-25
        factors = [
            a,
            math.ceil(a),
            round(a),
            round(b),
            b > 2.5,
            math.ceil(a) + 0.5,
            math.ceil(args[1] + h) > 33554434,
        ]
        factors.extend(
            [
                math.ceil(a) + 1.5,
                math.ceil(a) * 2 + 0.5,
                math.ceil(args[1] + h) - 33554432,
                math.ceil(args[1] + h) + 1 > 33554435,
            ]
        )
        expected = torch.stack([x * value for value in factors])
        config = helion.Config(block_sizes=[16], h=h)
        if matchesBackends(["pallas"]):
            kernel = helion.kernel(
                apply,
                backend="pallas",
                static_shapes=True,
                pallas_interpret=True,
                config=config,
            )
            torch.testing.assert_close(kernel(*args), expected, rtol=0, atol=0)
        elif matchesBackends(["triton"]):
            with (
                cpu_render_target(),
                patch("torch._inductor.utils.device_supports_fp64", return_value=False),
                patch(
                    "helion._compiler.triton.printer.device_supports_fp64",
                    return_value=False,
                ),
            ):
                kernel = helion.kernel(
                    apply, autotune_effort="none", static_shapes=True
                )
                bound = cpu_bind(kernel, args)
                code = bound.to_code(config)
            assert "tl.float64" not in code
            actual = interpret_triton_selection(
                code, args, tmp_path / "fp32.py", monkeypatch, libdevice=True
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=code)
        else:
            with cpu_render_target():
                kernel = helion.kernel(
                    apply, autotune_effort="none", static_shapes=True
                )
                bound = cpu_bind(kernel, args)
                code = bound.to_code(config)
                inputs = emitted_device_arguments(bound, config, code, args)
            assert sorted(
                v for v in inputs.values() if isinstance(v, (float, int))
            ) == sorted(
                [
                    *factors,
                    math.ceil(args[1] + h),
                    math.ceil(a) + 1,
                    math.ceil(a) * 2,
                    math.ceil(args[1] + h) + 1,
                ]
            )
            assert "metal.ceil(" not in code and "metal.rint(" not in code


@onlyBackends(["pallas"])
@skipIfRefEager("checks device-only operands in the Pallas interpreter")
def test_grid_index_and_config_subexpression_without_fp64():
    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        pallas_interpret=True,
        config=helion.Config(block_sizes=[], h=-0.3, g=33554432.0),
    )
    def apply(x):
        out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
        for i in hl.grid(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((-0.3, 0.1)))
            g = hl.register_tunable("g", EnumFragment((33554432.0, 0.25)))
            out[0, i] = i + ((h + 9007199254740992.0) - 9007199254740988.0)
            out[1, i] = (i + g) - g
        return out

    x = torch.arange(8, dtype=torch.float32)
    torch.testing.assert_close(apply(x), torch.stack([x + 4, x]), rtol=0, atol=0)


@onlyBackends(["triton", "cute", "pallas"])
@skipIfRefEager("checks that joining a scalar leaves a repeated expression alone")
def test_rebind_tunable_sum_in_one_branch(tmp_path, monkeypatch):
    def apply(x, s: float, m: int):
        out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((1.5, 0.5)))
            a = s + h
            if m > 0:
                a = a + h
            out[0, t] = x[t] * (s + h)
            out[1, t] = x[t] * a
        return out

    x = torch.ones(8)
    args = (x, 2.5, 1)
    if matchesBackends(["pallas"]):
        kernel = helion.kernel(
            apply,
            backend="pallas",
            static_shapes=True,
            pallas_interpret=True,
            config=helion.Config(block_sizes=[8], h=1.5),
        )
        actual = kernel(*args)
    else:
        with cpu_render_target():
            kernel = helion.kernel(apply, autotune_effort="none", static_shapes=True)
            bound = cpu_bind(kernel, args)
            code = bound.to_code(bound.config_spec.default_config())
        actual = run_on_cpu(bound.settings.backend, code, args, tmp_path, monkeypatch)
    torch.testing.assert_close(actual, torch.stack([x * 4, x * 5.5]), rtol=0, atol=0)


@onlyBackends(["triton", "cute"])
@skipIfRefEager("evaluates the generated scalar operands")
def test_signed_zero_in_mixed_tunable_arithmetic(tmp_path, monkeypatch):
    @helion.kernel(autotune_effort="none", static_shapes=True, fast_math=False)
    def apply(x, m: int, s: float):
        out = torch.empty([8, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((-0.0, 1.0)))
            out[0, t] = x[t] * ((h - 0.0) + s)
            out[1, t] = x[t] * (h * m - 0.0)
            out[2, t] = x[t] * (h * m + -0.0)
            out[3, t] = x[t] * (h * m + 0.0)
            out[4, t] = x[t] * (h * m - -0.0)
            out[5, t] = x[t] * (-0.0 + h * m)
            # Substituting an integer can produce a negative zero in
            # just one subtree of a still-dynamic expression.
            n = hl.register_tunable("n", EnumFragment((0, 2)))
            out[6, t] = x[t] * ((n * -1.0) * m)
            out[7, t] = x[t] * ((n * -1.0) * -m)
        return out

    x = torch.ones(16)
    args = (x, 2, -0.0)
    with cpu_render_target():
        bound = cpu_bind(apply, args)
        config = bound.config_spec.default_config()
        if bound.settings.backend == "cute":
            code, operands = render_scalar_operands(bound, config)
            values = emitted_device_arguments(bound, config, code, args)
            actual = _evaluate_device_scalars(
                "cute",
                [(ast.unparse(arg), values) for arg in operands],
                runtime=("m", "s"),
            )
        else:
            code = bound.to_code(config)
            actual = interpret_triton_selection(
                code, args, tmp_path / "signed.py", monkeypatch
            )[:, 0].tolist()
    expected = [-0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0, 0.0]
    assert torch.equal(
        torch.signbit(torch.tensor(actual)), torch.signbit(torch.tensor(expected))
    )
    assert [v.hex() for v in actual] == [v.hex() for v in expected], code


@onlyBackends(["triton", "cute"])
@skipIfRefEager("retypes the integer trace for a float selection")
def test_float_selection_retains_integer_default_arithmetic(tmp_path, monkeypatch):
    @helion.kernel(autotune_effort="none", static_shapes=True)
    def apply(x, m: int):
        out = torch.empty([9, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((2, 0.5, 1e18)))
            z = (h + 9007199254740992) - 9007199254740992
            w = (h + m) - m
            neg = (-h + m) - m
            pos = +(h + m) - m
            neg_sum = -(h + m) + m
            out[0, t] = x[t] * z
            out[1, t] = x[t] * h
            out[2, t] = x[t] * ((h + 1) - h)
            out[5, t] = x[t] * ((h + 0.1) - h)
            for _ in hl.grid(2):
                # Integers enter the nested graph by expression alone.
                out[3, t] = x[t] * z
                out[4, t] = x[t] * w
                out[6, t] = x[t] * neg
                out[7, t] = x[t] * pos
                out[8, t] = x[t] * neg_sum
        return out

    x = torch.ones(16)
    m = 2**53
    with cpu_render_target():
        bound = cpu_bind(apply, (x, m))
        for h in (0.5, 1e18, 2):
            config = bound.config_spec.default_config()
            config.config["h"] = h
            code = bound.to_code(config)
            actual = run_on_cpu(
                bound.settings.backend, code, (x, m), tmp_path, monkeypatch
            )
            rounded = (h + m) - m
            expected = torch.stack(
                [
                    x * rounded,
                    x * h,
                    x * ((h + 1) - h),
                    x * rounded,
                    x * rounded,
                    x * ((h + 0.1) - h),
                    x * ((-h + m) - m),
                    x * (+(h + m) - m),
                    x * (-(h + m) + m),
                ]
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=code)
            if h == 0.5:
                # Replaying the outer subtraction as addition of -m would
                # overflow the runtime int32 before conversion to double.
                edge = run_on_cpu(
                    bound.settings.backend, code, (x, -(2**31)), tmp_path, monkeypatch
                )
                torch.testing.assert_close(edge[4], x * h, rtol=0, atol=0, msg=code)


@onlyBackends(["triton", "cute"])
@skipIfRefEager("interprets generated code")
def test_grid_index_added_to_ordered_tunable_difference(tmp_path, monkeypatch):
    @helion.kernel(autotune_effort="none", static_shapes=True)
    def apply(x):
        out = torch.empty_like(x)
        for i in hl.grid(8):
            h = hl.register_tunable("h", EnumFragment((-0.3, 0.1)))
            out[i] = i + ((h + 9007199254740992.0) - 9007199254740988.0)
        return out

    x = torch.empty(8, dtype=torch.float64)
    with cpu_render_target():
        bound = cpu_bind(apply, (x,))
        code = bound.to_code(bound.config_spec.default_config())
    actual = run_on_cpu(bound.settings.backend, code, (x,), tmp_path, monkeypatch)
    torch.testing.assert_close(
        actual, torch.arange(8, dtype=x.dtype) + 4, rtol=0, atol=0
    )


@helion.kernel(autotune_effort="none")
def an_integer_that_a_nested_loop_reads(x):
    out = torch.empty([4, *x.shape], dtype=x.dtype, device=x.device)
    for row in hl.tile(x.size(0)):
        h = hl.register_tunable("value", EnumFragment((-0.3, 0.1)))
        whole = math.ceil(h + 0.1 + 2.2)
        outer = whole + 0.5
        shifted = math.floor(-h - 0.1 - 2.2) + 1
        product = shifted * -1.25
        for column in hl.tile(x.size(1)):
            out[0, row, column] = x[row, column] * (whole + 0.5)
            out[1, row, column] = x[row, column] * outer
            out[2, row, column] = x[row, column] * (shifted * -1.25)
            out[3, row, column] = x[row, column] * product
    return out


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_sum_of_an_integer_from_outside_has_the_outer_number():
    # Combining the constants first would give 3 and -3. Check a capture
    # of the rounded integer itself and one with further integer arithmetic.
    assert math.ceil(-0.3 + 0.1 + 2.2) == 2
    assert math.floor(0.3 - 0.1 - 2.2) == -2
    actual = _double_factors(an_integer_that_a_nested_loop_reads, value=-0.3)
    assert actual == [(2.5).hex()] * 2 + [(1.25).hex()] * 2


@helion.kernel(autotune_effort="none")
def sums_of_an_integer_tunable_in_a_nested_loop(x):
    out = torch.empty([2, *x.shape], dtype=x.dtype, device=x.device)
    for row in hl.tile(x.size(0)):
        h = hl.register_tunable("value", EnumFragment((-0.3, 0.1)))
        g = hl.register_tunable("other", EnumFragment((-1.1, 0.2)))
        whole = hl.register_tunable("whole", EnumFragment((2, 3)))
        half = whole // 2
        for column in hl.tile(x.size(1)):
            out[0, row, column] = x[row, column] * (((g + whole) + h) + 0.1)
            out[1, row, column] = x[row, column] * (((g + half) + h) + 0.4)
    return out


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_nested_loop_adds_an_integer_tunable_in_the_order_of_the_source():
    # The text of an expression adds the constants first: 2.1 + g + h, or 2.1 + h + g.
    h, g = -0.3, -1.1
    first, second = ((g + 2) + h) + 0.1, ((g + 1) + h) + 0.4
    assert first not in (2.1 + g + h, 2.1 + h + g)
    assert second not in (1.4 + g + h, 1.4 + h + g)
    actual = _double_factors(sums_of_an_integer_tunable_in_a_nested_loop, value=h)
    assert actual == [first.hex(), second.hex()]


@helion.kernel(autotune_effort="none")
def sums_of_rounded_tunables_in_a_nested_loop(x):
    out = torch.empty([2, *x.shape], dtype=x.dtype, device=x.device)
    for row in hl.tile(x.size(0)):
        g = hl.register_tunable("value", EnumFragment((0.4, 0.25)))
        whole = hl.register_tunable("whole", EnumFragment((2, 11)))
        rounded = math.ceil(g) + 5
        part = math.ceil(whole / 3)
        for column in hl.tile(x.size(1)):
            out[0, row, column] = x[row, column] * ((g + rounded) + g)
            out[1, row, column] = x[row, column] * ((g + part) + g)
    return out


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_nested_loop_adds_a_rounded_tunable_in_the_order_of_the_source():
    # The text of the expressions is 2 * g + 6 and 2 * g + 1.
    g = 0.4
    first, second = (g + (math.ceil(g) + 5)) + g, (g + math.ceil(2 / 3)) + g
    assert first != 2 * g + 6 and second != 2 * g + 1
    actual = _double_factors(sums_of_rounded_tunables_in_a_nested_loop, value=g)
    assert actual == [first.hex(), second.hex()]


@helion.kernel(autotune_effort="none")
def a_sum_of_a_tunable_rounded_in_a_middle_loop(x):
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        g = hl.register_tunable("value", EnumFragment((0.4, 0.25)))
        for column in hl.tile(x.size(1)):
            rounded = math.ceil(g) + 5
            for _ in hl.grid(2):
                out[row, column] = x[row, column] * ((g + rounded) + g)
    return out


@helion.kernel(autotune_effort="none")
def a_sum_of_an_integer_that_changes_with_the_loop(x):
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        g = hl.register_tunable("value", EnumFragment((0.4, 0.25)))
        moved = g
        for column in hl.grid(x.size(1)):
            rounded = math.ceil(moved)
            for _ in hl.grid(2):
                out[row, column] = x[row, column] * (rounded + 0.5)
            moved = moved + 1.0
    return out


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_nested_loop_adds_what_the_loop_around_it_has_rounded():
    # The middle loop reads a copy of the tunable, with a symbol of its own.
    first = (0.4 + (math.ceil(0.4) + 5)) + 0.4
    assert first != 2 * 0.4 + 6
    actual = _double_factors(a_sum_of_a_tunable_rounded_in_a_middle_loop, value=0.4)
    assert actual == [first.hex()]
    # Where a loop assigns the copy again, the integer has no one number.
    with cpu_render_target():
        bound = cpu_bind(
            a_sum_of_an_integer_that_changes_with_the_loop,
            (torch.empty(5, 7).double(),),
        )
        # Older torch keeps the rounding of an integer symbol. CuTe
        # refuses the runtime rounding there. Folding the initial value
        # would incorrectly bypass that refusal on a loop carry.
        if matchesBackends(["cute"]) and isinstance(
            CeilToInt(sympy.Symbol("n", integer=True)), CeilToInt
        ):
            with pytest.raises(
                exc.BackendUnsupported, match=r"'cute'.*scalar expression CeilToInt\("
            ):
                bound.to_code(bound.config_spec.default_config())
            return
        code = bound.to_code(bound.config_spec.default_config())
    assert ".ceil(" in code and "1.5" not in code, code


@helion.kernel(autotune_effort="none")
def an_integer_of_a_sum_in_a_nested_loop(x):
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        h = hl.register_tunable("value", EnumFragment((0.1, 0.7)))
        g = hl.register_tunable("other", EnumFragment((0.2, 0.4)))
        whole = math.floor(h + g)
        for _ in hl.grid(2):
            out[row, :] = x[row, :] * (whole + (g - whole))
    return out


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_nested_loop_with_an_integer_of_a_sum_still_compiles():
    # The sum has the expression of ``g``.  If it named that, the integer's text would
    # be ``floor(h + (whole + (g - whole)))``, which the backends refuse.
    actual = _double_factors(an_integer_of_a_sum_in_a_nested_loop, value=0.1)
    assert actual == [(0.2).hex()]


@helion.kernel(autotune_effort="none")
def a_branch_assigns_two_steps_of_one_expression(x):
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        h = hl.register_tunable("value", EnumFragment((-0.3, 0.1)))
        if row.block_size > 8:
            factor = ((h + 2.0) + 1.0) - 1.0
        else:
            factor = h + 3.0
        out[row, :] = x[row, :] * factor
    return out


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_branch_assigns_a_sum_whose_first_step_has_its_expression():
    # The text of the sum's expression is the number of its first step, h + 2.0.
    number = ((-0.3 + 2.0) + 1.0) - 1.0
    assert (-0.3 + 2.0, number) == (1.7, 1.7000000000000002)
    with cpu_render_target():
        bound = cpu_bind(
            a_branch_assigns_two_steps_of_one_expression,
            (torch.empty(64, 7).double(),),
        )
        code = bound.to_code(helion.Config(block_sizes=[32], value=-0.3))
    values = [
        node.value
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Constant) and isinstance(node.value, float)
    ]
    assert number in values and 1.7 not in values, code


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_combined_selected_expressions_do_not_reuse_inner_alias():
    x = torch.empty(17, 38)[:, ::2]
    with cpu_render_target():
        bound = cpu_bind(nested_selected_float_results, (x,))
        symbols = {
            symbol
            for value in bound.env.tunable_values.values()
            for symbol in value._sympy_().free_symbols
        }
        original = DeviceFunction.sympy_expr
        for selected in (-0.0, 0.0):
            printed = []

            def observe(self, expr, *, printed=printed):
                result = original(self, expr)
                if expr.free_symbols & symbols and expr.free_symbols - symbols:
                    printed.append(
                        (result, bool(symbols & self.expr_to_var_info.keys()))
                    )
                return result

            with patch.object(DeviceFunction, "sympy_expr", observe):
                code = bound.to_code(helion.Config(block_sizes=[8, 16], value=selected))
            ast.parse(code)
            assert printed
            for expression, cached_alias in printed:
                assert cached_alias, "Exercise reuse after a prior inner-loop use"
                names = {
                    node.id
                    for node in ast.walk(ast.parse(expression, mode="eval"))
                    if isinstance(node, ast.Name)
                }
                assert names.isdisjoint(map(str, symbols)), expression


@contextmanager
def _capture_compiled_modules(bound):
    loaded = []

    def load(source, **kwargs):
        module = ModuleType(f"selected_zero_{len(loaded)}")
        module.__file__ = f"selected_zero_{len(loaded)}.py"

        def compiled():
            return source

        compiled = FunctionType(
            compiled.__code__,
            compiled.__globals__
            | {
                f"_helion_{bound.kernel.name}": SimpleNamespace(
                    device_caches={0: object()}
                )
            },
            closure=compiled.__closure__,
        )
        setattr(module, bound.kernel.name, compiled)
        loaded.append(module)
        return module

    with (
        patch("torch._inductor.codecache.PyCodeCache.load", side_effect=load),
        patch.object(bound.env.backend, "setup_compile_cache_dir"),
        patch.object(bound.env.backend, "annotate_compiled_module"),
        patch.object(bound.env.backend, "after_compile"),
    ):
        yield loaded


@pytest.mark.parametrize("explicit_zero", [False, True])
@onlyBackends(["triton"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_legacy_minimized_winner_clears_effective_default_cache(explicit_zero):
    with cpu_render_target():
        bound = cpu_bind(host_selected_float, (torch.empty(17),))
        defaults = bound.config_spec.default_config()
        # Model a search default distinct from generic normalization. TileIR's
        # current heuristic otherwise happens to use the same num_warps=4.
        defaults.config["num_warps"] = 8
        selected = 0.0 if explicit_zero else -0.0
        full = helion.Config.from_dict(defaults.config | {"value": selected})
        other = helion.Config.from_dict(defaults.config | {"value": -selected})
        # Preserve the sparse spelling produced before minimization checked
        # normalization. This also covers old saved autotune configurations.
        minimized = helion.Config(block_sizes=full.block_sizes)
        if explicit_zero:
            minimized.config["value"] = selected
        normalized = bound._normalized_config_copy(minimized)
        assert normalized.num_warps != full.num_warps
        before = minimized.to_json()
        with _capture_compiled_modules(bound) as loaded:
            first = bound.compile_config(full, allow_print=False)
            second = bound.compile_config(other, allow_print=False)
        assert first is not second
        first_jit = first.__globals__[f"_helion_{bound.kernel.name}"]
        other_jit = second.__globals__[f"_helion_{bound.kernel.name}"]
        with patch.object(bound.config_spec, "default_config", return_value=defaults):
            bound.env.backend.finalize_ephemeral_cache(bound, minimized)
        assert not first_jit.device_caches
        assert other_jit.device_caches
        first_key = bound._normalized_config_copy(full)
        second_key = bound._normalized_config_copy(other)
        assert first_key not in bound._compile_cache
        assert first_key not in bound._cache_path_map
        assert bound._compile_cache[second_key] is second
        assert bound._cache_path_map[second_key] == loaded[1].__file__
        assert minimized.to_json() == before


@pytest.mark.parametrize("reverse", [False, True])
@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_compiled_selected_zero_keeps_both_signs(reverse):
    with cpu_render_target():
        bound = cpu_bind(nested_selected_float_results, (torch.empty(17, 19),))
        values = (0.0, -0.0) if reverse else (-0.0, 0.0)
        configs = [helion.Config(block_sizes=[8, 16], value=v) for v in values]
        # Public Config equality remains Python numeric equality. Compilation
        # must nevertheless distinguish the selected values' device behavior.
        assert configs[0] == configs[1]
        with _capture_compiled_modules(bound) as loaded:
            first = bound.compile_config(configs[0], allow_print=False)
            assert bound.compile_config(configs[0], allow_print=False) is first
            assert not bound.has_compiled_config(configs[1])
            assert bound.get_cached_path(configs[1]) is None
            second = bound.compile_config(configs[1], allow_print=False)
            assert second is not first
            assert bound.compile_config(configs[1], allow_print=False) is second
            assert bound.compile_config(configs[0], allow_print=False) is first
            assert bound.get_cached_path(configs[0]) != bound.get_cached_path(
                configs[1]
            )
            with patch.object(
                bound.env.backend, "compiled_cache_key", side_effect=lambda _, fn: fn()
            ):
                assert bound.backend_cache_key(configs[0]) == first()
                assert bound.backend_cache_key(configs[1]) == second()
        assert len(loaded) == 2
        assert first() != second()
        if matchesBackends(["triton"]):
            bound.env.backend.finalize_ephemeral_cache(bound, configs[0])
            assert not bound.has_compiled_config(configs[0])
            assert bound.has_compiled_config(configs[1])
        else:
            with patch.object(
                bound.env.backend, "_compiled_kernels", return_value=[]
            ) as kernels:
                bound.env.backend.finalize_ephemeral_cache(bound, configs[0])
                bound.env.backend.finalize_ephemeral_cache(bound, configs[1])
            assert [call.args[0] for call in kernels.call_args_list] == [first, second]


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_primed_selected_zero_keeps_source_and_render_state():
    with cpu_render_target():
        bound = cpu_bind(nested_selected_float_results, (torch.empty(17, 19),))
        # The render-only mark of a backend whose renders register
        # specializations: its primed configs are rendered again before they
        # run (Triton's would run as they were loaded).
        with patch.object(
            bound.env.backend, "render_registers_specializations", return_value=True
        ):
            configs = [helion.Config(block_sizes=[8, 16], value=v) for v in (-0.0, 0.0)]
            sources = [bound.to_code(config) for config in configs]
            assert sources[0] != sources[1]
            for config, source in zip(configs, sources, strict=True):
                bound.prime_rendered_code(config, source)
            with _capture_compiled_modules(bound) as loaded:
                token = _SEARCHING_CANDIDATES.set(True)
                try:
                    primed = [
                        bound.compile_config(config, allow_print=False)
                        for config in configs
                    ]
                    assert [fn() for fn in primed] == sources
                finally:
                    _SEARCHING_CANDIDATES.reset(token)
                # Each config must be rendered again once after leaving search;
                # the other sign's render-only mark must remain independent.
                rendered = [
                    bound.compile_config(config, allow_print=False)
                    for config in configs
                ]
                assert [fn() for fn in rendered] == sources
                assert all(a is not b for a, b in zip(primed, rendered, strict=True))
                assert len(loaded) == 4
                assert all(
                    bound.compile_config(config, allow_print=False) is fn
                    for config, fn in zip(configs, rendered, strict=True)
                )


def test_external_compile_cache_preserves_nested_float_types_and_paths():
    configs = [
        helion.Config(value=value)
        for value in (
            1,
            1.0,
            [-0.0, 1],
            [0.0, 1],
            {"left": (-0.0,), "right": (0.0,)},
            {"left": (0.0,), "right": (-0.0,)},
        )
    ]
    compiled = []

    def compile_fn(config):
        value = repr(config)

        def call():
            return value

        compiled.append(call)
        return call

    adapter = _ExternalKernelAdapter(
        create_user_config_spec({}), compile_fn, (), device=torch.device("cpu")
    )
    for config in configs:
        call = adapter.compile_config(config)
        assert call() == repr(config)
        assert adapter.compile_config(helion.Config.from_dict(config.config)) is call
    assert len(compiled) == len(configs)


@pytest.mark.parametrize("selected", [-0.0, 1.0])
@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_local_cache_persists_backend_key_for_minimized_config(tmp_path, selected):
    args = (torch.empty(17, 19),)
    with (
        cpu_render_target(),
        patch(
            "helion.autotuner.local_cache.extract_device",
            return_value=torch.device("cuda:0"),
        ),
        patch(
            "helion.autotuner.local_cache.get_device_name",
            return_value="cpu-test-target",
        ),
    ):
        bound = cpu_bind(nested_selected_float_results, args)
        config = bound._normalized_config_copy(
            helion.Config(block_sizes=[8, 16], value=selected)
        )
        minimized = config.minimize(bound.config_spec)
        assert len(minimized.config) < len(config.config)
        with patch("torch.cuda.is_available", return_value=True):
            cache = LocalAutotuneCache(BaseSearch(bound, args))
        path = tmp_path / "best_config"
        with patch.object(cache, "_get_local_cache_path", return_value=path):
            cache.put(minimized)
            assert "backend_cache_key" not in json.loads(path.read_text())
            with (
                _capture_compiled_modules(bound),
                patch.object(
                    bound.env.backend, "compiled_cache_key", return_value="compiled-key"
                ),
            ):
                bound.compile_config(config, allow_print=False)
                cache.put(minimized)
            data = json.loads(path.read_text())
            assert data["backend_cache_key"] == "compiled-key"
            assert data["config"] == minimized.to_json()


@pytest.mark.parametrize("selected", [None, -0.0, 0.0, 1.0])
@onlyBackends(["cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_minimized_winner_finalizes_existing_cute_launcher(selected):
    with cpu_render_target():
        if selected is None:
            kernel = import_path(EXAMPLES_DIR / "add.py").add
            bound = cpu_bind(kernel, (torch.empty(16, dtype=torch.bfloat16),) * 2)
        else:
            bound = cpu_bind(nested_selected_float_results, (torch.empty(17, 19),))
        config = bound.config_spec.default_config()
        if selected is not None:
            config.config["value"] = selected
        minimized = config.minimize(bound.config_spec)
        if selected is not None:
            # Preserve the explicit selection, including the sign of zero.
            # Resolving an omitted user default is a separate renderer path.
            minimized.config["value"] = selected
        before = minimized.to_json()
        assert len(minimized.config) < len(config.config)
        assert bound.to_code(config) == bound.to_code(minimized)
        with _capture_compiled_modules(bound) as loaded:
            compiled = bound.compile_config(config, allow_print=False)
        persist = Mock()
        device_kernel = SimpleNamespace(
            _helion_cute_compiled_launchers={
                "winner": SimpleNamespace(persist_compiled=persist)
            }
        )
        with (
            patch.object(
                bound.env.backend, "_compiled_kernels", return_value=(device_kernel,)
            ) as kernels,
            patch.object(bound.env.backend, "setup_compile_cache_dir"),
            patch(
                "torch._inductor.codecache.PyCodeCache.load",
                side_effect=AssertionError("finalization must not compile"),
            ),
        ):
            bound.env.backend.finalize_ephemeral_cache(bound, minimized)
        kernels.assert_called_once_with(compiled, bound.kernel.name)
        persist.assert_called_once_with()
        assert len(loaded) == 1 and minimized.to_json() == before


@helion.kernel(autotune_effort="none")
def selected_float_truncation(x, nested: hl.constexpr):
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        selected = hl.register_tunable("selected", EnumFragment((-4.5, 2.5)))
        value = math.trunc(selected)
        if nested:
            for column in hl.tile(x.size(1)):
                out[row, column] = x[row, column] * value
        else:
            out[row, :] = x[row, :] * value
    return out


@pytest.mark.parametrize("nested", [False, True])
@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_selected_float_truncation_emits_python_integer(nested):
    with cpu_render_target():
        bound = cpu_bind(selected_float_truncation, (torch.empty(3, 5), nested))
        originals = {
            APIFuncLowering: APIFuncLowering.codegen,
            SympyExprLowering: SympyExprLowering.codegen,
        }
        sources = []
        for selected in (-4.5, 2.5, -4.5):
            emitted = []

            def observe(self, ctx, node, *, emitted=emitted):
                code = originals[type(self)](self, ctx, node)
                value = node.meta.get("val")
                if isinstance(value, torch.SymInt) and value._sympy_().has(TruncToInt):
                    emitted.append(ast.literal_eval(code))
                return code

            config = bound.config_spec.default_config()
            config.config["selected"] = selected
            with (
                patch.object(APIFuncLowering, "codegen", observe),
                patch.object(SympyExprLowering, "codegen", observe),
            ):
                sources.append(bound.to_code(config))
            assert emitted
            assert all(
                type(value) is int and value == math.trunc(selected)
                for value in emitted
            )
        assert sources[0] == sources[2]


@onlyBackends(["triton"])
@skipIfRefEager("checks the type of generated Triton literals")
@pytest.mark.parametrize("kind", ["positive", "negative", "already_read"])
def test_initial_tunable_literal_reaches_a_double_join(tmp_path, kind):
    @helion.kernel(autotune_effort="none", static_shapes=True)
    def apply(x, m: int, mode: hl.constexpr):
        out = torch.empty((2, x.numel()), dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((1.0, 2.0)))
            q = h + 2.0**-30
            if mode == "negative":
                q = -q
            if mode == "already_read":
                if m > 0:
                    out[1, t] = x[t] * q
            if m > 0:
                q = q + m
            if mode == "negative":
                out[0, t] = x[t] + (q < -1.0)
            else:
                out[0, t] = x[t] + (q > 1.0)
        return out

    args = (torch.ones(32), -2, kind)
    with cpu_render_target():
        bound = cpu_bind(apply, args)
        code = bound.to_code(helion.Config(block_sizes=[16], h=1.0))
    sign = "-" if kind == "negative" else ""
    assert f"tl.full([], {sign}1.0000000009313226, tl.float64)" in code, code
    if compiles_for_nvidia((9, 0)):
        compile_ttgir(code, args, tmp_path / "initial.py", capability=(9, 0))


@onlyBackends(["pallas"])
@skipIfRefEager("checks arithmetic over a rounded tunable on device")
def test_rounded_tunable_times_a_grid_index_stays_floating_point():
    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        pallas_interpret=True,
        config=helion.Config(block_sizes=[], h=1.0),
    )
    def times_index(x, s: float):
        out = torch.empty_like(x)
        for i in hl.grid(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((1.0, 0.5)))
            n = math.ceil((s + h) - h)
            out[i] = n * i
        return out

    x = torch.arange(4, dtype=torch.float32)
    torch.testing.assert_close(times_index(x, 2.0**30), x * (2.0**30))


@onlyBackends(["triton", "metal", "pallas"])
@skipIfRefEager("checks arithmetic before an fp32 launch")
def test_integer_around_a_rounding_at_launch(tmp_path, monkeypatch):
    def apply(x, s: float, m: int, k: int):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((1.0, 0.5)))
            if m > 0:
                out[t] = x[t] * (math.ceil(s + h) * 10 + 0.5) + (h + k**36)
            else:
                out[t] = x[t]
        return out

    config = helion.Config(block_sizes=[16], h=1.0)
    x = torch.ones(16)
    args = (x, 1e308, -2, 3)
    if matchesBackends(["pallas"]):
        kernel = helion.kernel(
            apply,
            backend="pallas",
            pallas_interpret=True,
            static_shapes=True,
            config=config,
        )
        torch.testing.assert_close(kernel(*args), x)
        # The bare conversion of k**36 to float would overflow in the
        # wrapper, even though the device never enters that arm.
        torch.testing.assert_close(kernel(x, 1e308, -2, 2**30), x)
        return

    def integer(x, s: float):
        out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((1.0, 0.5)))
            n = math.ceil((s + h) - h) + 1
            out[0, t] = n
            out[1, t] = n & 1
            out[2, t] = math.ceil(s + h)
        return out

    args = (torch.ones(16, dtype=torch.int64), 16777216.0)
    config = helion.Config(block_sizes=[16], h=0.5)
    with (
        cpu_render_target(),
        patch("torch._inductor.utils.device_supports_fp64", return_value=False),
        patch(
            "helion._compiler.triton.printer.device_supports_fp64", return_value=False
        ),
    ):
        bound = cpu_bind(
            helion.kernel(integer, autotune_effort="none", static_shapes=True), args
        )
        code = bound.to_code(config)
    for value in (2**24, 2**40):
        args = (args[0], float(value))
        if matchesBackends(["metal"]):
            values = emitted_device_arguments(bound, config, code, args).values()
            assert sum(type(v) is int and v == value + 1 for v in values) == 2
        else:
            actual = interpret_triton_selection(
                code, args, tmp_path / "integer.py", monkeypatch, libdevice=True
            )
            row = torch.full_like(args[0], value + 1)
            torch.testing.assert_close(actual, torch.stack([row, args[0], row]))


@onlyBackends(["triton"])
@skipIfRefEager("checks the launch argument for a double quotient")
def test_tunable_expression_preserves_quotient_bits(tmp_path, monkeypatch):
    @helion.kernel(autotune_effort="none", static_shapes=True)
    def apply(x, n: int, m: int, s: float):
        out = torch.empty([6, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((0.25, 0.5)))
            q = n / m
            z = (q + h) - h
            out[0, t] = x[t] * z
            out[1, t] = x[t] + (z > 16777216.0)
            out[2, t] = x[t] * (z == s)
            out[3, t] = x[t] + (z - s)
            alias = z
            delta = z - s
            copied = delta
            out[4, t] = x[t] * (alias == s)
            out[5, t] = x[t] + copied
        return out

    x = torch.ones(16, dtype=torch.float64)
    args = (x, 33554434, 2, 16777217.0)
    with cpu_render_target():
        bound = cpu_bind(apply, args)
        code = bound.to_code(helion.Config(block_sizes=[16], h=0.25))
    actual = run_on_cpu("triton", code, args, tmp_path, monkeypatch)
    torch.testing.assert_close(
        actual, torch.stack([x * 16777217, x * 2, x, x, x, x]), rtol=0, atol=0
    )


@onlyBackends(["metal", "pallas"])
@skipIfRefEager("checks guarded launch expressions")
def test_skipped_quotient_before_a_tunable_addition():
    def apply(x, n: int, m: int):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((0.5, 0.25)))
            if x[0] > 0:
                out[t] = x[t] + (math.trunc(n / m) + h)
            else:
                out[t] = x[t]
        return out

    x = torch.ones(16)
    config = helion.Config(block_sizes=[16], h=0.5)
    if matchesBackends(["pallas"]):
        kernel = helion.kernel(
            apply,
            backend="pallas",
            pallas_interpret=True,
            static_shapes=True,
            config=config,
        )
        torch.testing.assert_close(kernel(x, 7, 3), x + 2.5)
        torch.testing.assert_close(kernel(-x, 7, 0), -x)
    else:
        with cpu_render_target():
            kernel = helion.kernel(apply, autotune_effort="none", static_shapes=True)
            bound = cpu_bind(kernel, (x, 7, 3))
            code = bound.to_code(config)
            emitted_device_arguments(bound, config, code, (-x, 7, 0))


@onlyBackends(["pallas"])
@skipIfRefEager("checks the arithmetic guards in the launcher")
def test_tunable_sum_over_a_guarded_quotient():
    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        pallas_interpret=True,
        config=helion.Config(block_sizes=[16], d=0, h=1e18),
    )
    def apply(x, n: int, m: int):
        d = hl.register_tunable("d", EnumFragment((1, 0)))
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((1e18, 0.5)))
            if x[0] > 0:
                out[t] = x[t] + ((7 / d + h) > 1.0)
            else:
                out[t] = x[t] * ((math.trunc(n / m) + h) - h)
        return out

    x = -torch.ones(16)
    torch.testing.assert_close(apply(x, 7, 3), torch.zeros_like(x))


@onlyBackends(["pallas"])
@skipIfRefEager("checks the different uses of a rounded host scalar")
def test_guarded_quotient_has_an_independent_float_read():
    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        pallas_interpret=True,
        config=helion.Config(block_sizes=[16], h=0.5),
    )
    def apply(x, n: int, m: int, s: float, flag: int):
        out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((0.5, 0.25)))
            k = math.trunc(n / m)
            out[0, t] = x[t] * (k + h)
            if flag > 0:
                out[1, t] = k + 1
            else:
                out[1, t] = x[t]
            out[2, t] = x[t] * ((s * s + h) - h)
        return out

    x = torch.ones(16)
    for s in (3.0, 1e200):
        torch.testing.assert_close(
            apply(x, 7, 3, s, -1), torch.stack([x * 2.5, x, x * (s * s)])
        )


@onlyBackends(["pallas"])
@skipIfRefEager("checks multiplication in the generated launcher")
def test_square_of_a_converted_integer_does_not_raise():
    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        pallas_interpret=True,
        config=helion.Config(block_sizes=[16], h=0.5),
    )
    def apply(x, k: int):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((0.5, 0.25)))
            u = torch.sym_float(k**20)
            out[t] = x[t] * (u * u + h)
        return out

    x = torch.ones(16)
    for k in (3, 2**30):
        u = float(k**20)
        torch.testing.assert_close(apply(x, k), x * (u * u + 0.5))


@onlyBackends(["pallas"])
@skipIfRefEager("checks the order of scalar products in the launcher")
def test_grouped_products_before_a_tunable_addition():
    k = 2**29 + 3
    v = float(k)
    offset = -((v * v) * (v * v))

    @helion.kernel(
        backend="pallas",
        static_shapes=True,
        pallas_interpret=True,
        config=helion.Config(block_sizes=[16], h=offset),
    )
    def apply(x, number: int, s: float):
        out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((-8.307675159346732e34, 0.5)))
            u = torch.sym_float(number)
            out[0, t] = x[t] * ((u * u) * (u * u) + h)
            alias = s
            out[1, t] = x[t] * ((alias * alias) * (alias * alias) + h)
            out[2, t] = x[t] * ((s * s) * (s * s) + h)
        return out

    x = torch.ones(16)
    torch.testing.assert_close(apply(x, k, v), torch.zeros(3, 16))
