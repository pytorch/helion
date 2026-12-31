from __future__ import annotations

import ast
import struct
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import sympy
import torch

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute.affine_vector_io import _split_chunked_lanes
from helion._compiler.cute.affine_vector_io import _unsplit_chunked_lanes
from helion._compiler.cute.affine_vector_io import _Vectorizer
from helion._compiler.cute.affine_vector_io import vectorize_affine_tile_lanes
from helion._compiler.cute.lane_invariant_division import LaunchExtents
from helion._compiler.cute.passes.pipeline import _float_scalar_names
from helion._compiler.cute.pure_lane_packets import _PacketVectorizer
from helion._compiler.cute.scalar_integer import _integer_expression
from helion._compiler.device_function import Argument
from helion._compiler.device_function import ConstExprArg
from helion._compiler.device_function import DeviceFunction
from helion._compiler.device_function import SymbolArgument
from helion._compiler.device_function import TensorArg
from helion._compiler.host_function import HostFunction
from helion._testing.cute_affine_vector_model import SOURCE as _SOURCE
from helion._testing.cute_affine_vector_model import Float32 as _ModelFloat32
from helion._testing.cute_affine_vector_model import Pointer as _ModelPointer
from helion._testing.cute_affine_vector_model import Tensor as _ModelTensor
from helion._testing.cute_affine_vector_model import Uint32 as _ModelUint32
from helion._testing.cute_affine_vector_model import execute as _execute
from helion._testing.cute_affine_vector_model import rewrite as _rewrite
from helion._testing.cute_affine_vector_model import vector_load as _model_vector_load
from helion._testing.cute_affine_vector_model import vector_store as _model_vector_store
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("length", [0, 1, 3, 4, 5, 17, 32])
@pytest.mark.parametrize("start", [0, 1, 4])
def test_vector_path_and_scalar_tails_preserve_memory_values(
    length: int, start: int
) -> None:
    transformed, changed = _rewrite(_SOURCE)
    assert changed == 1
    expected, before = _execute(ast.parse(_SOURCE), start, length)
    actual, after = _execute(transformed, start, length)
    assert actual == expected
    assert before["scalar_loads"] == length
    expected_vectors = length // 4 if start % 4 == 0 else 0
    assert after["vector_loads"] == after["vector_stores"] == expected_vectors
    assert after["scalar_loads"] == length - expected_vectors * 4


def _computed_row_source() -> str:
    source = _SOURCE.replace("vec_lane_1", "synthetic_lane_1").replace(
        "cutlass.Int32(tile_offset_1) + cutlass.Int32(lane_1) * 4",
        "cutlass.Int32(tile_offset_1 // 16) * 16 + cutlass.Int32(lane_1) * 4",
    )
    # This value DAG exceeds the address proof's expansion budget. Its values
    # are consumed, but neither the addresses nor their masks depend on it.
    values = ["fp_0 = value - 40.0"] + [
        f"fp_{i} = fp_{i - 1} * 0.5 + fp_{i - 1} * 0.5" for i in range(1, 15)
    ]
    return source.replace(
        "result = value * 1.25 + 2",
        "\n                ".join([*values, "result = abs(fp_14)"]),
    )


@pytest.mark.parametrize("start,length", [(0, 32), (1, 17), (4, 5), (0, 0)])
def test_implicit_computed_rows_keep_large_value_recipes_and_scalar_tails(
    start: int, length: int
) -> None:
    source = _computed_row_source()
    transformed, changed = _rewrite(source)
    assert changed == 1
    expected, before = _execute(ast.parse(source), start, length)
    actual, after = _execute(transformed, start, length)
    assert actual == expected
    assert before["scalar_loads"] == length
    vectors = length // 4 if start % 4 == 0 else 0
    assert after["vector_loads"] == after["vector_stores"] == vectors
    assert after["scalar_loads"] == length - vectors * 4


@pytest.mark.parametrize("failure", ["alignment", "alias", "effect", "address"])
def test_implicit_rows_keep_memory_and_effect_refusals(failure: str) -> None:
    source = _computed_row_source()
    if failure == "effect":
        source = source.replace("result = abs(fp_14)", "result = opaque(fp_14)")
    elif failure == "address":
        # Every lane points at the same element. Dropping the oversized
        # address dependency would falsely prove consecutive addresses.
        terms = ["term_0 = cutlass.Int32(synthetic_lane_1)"] + [
            f"term_{i} = term_{i - 1} + term_{i - 1}" for i in range(1, 14)
        ]
        source = source.replace(
            "address = cutlass.Int32(start) + indices_1",
            "\n                ".join(
                [
                    *terms,
                    "hidden = (term_13 - term_13) - cutlass.Int32(synthetic_lane_1)",
                    "address = cutlass.Int32(start) + indices_1 + hidden",
                ]
            ),
        )
    transformed, changed = _rewrite(
        source, aligned=failure != "alignment", disjoint=failure != "alias"
    )
    assert changed == 0
    assert ast.dump(transformed) == ast.dump(ast.parse(source))


@pytest.mark.parametrize(
    "call", ["abs()", "abs(value, value)", "abs(value=value)", "abs(*value)"]
)
def test_scalar_abs_requires_exact_builtin_signature(call: str) -> None:
    source = _SOURCE.replace("result = value * 1.25 + 2", f"result = {call}")
    transformed, changed = _rewrite(source)
    assert changed == 0
    assert ast.dump(transformed) == ast.dump(ast.parse(source))


@pytest.mark.parametrize("binding", ["argument", "assignment", "function", "global"])
def test_shadowed_abs_does_not_authorize_memory_motion(binding: str) -> None:
    source = _SOURCE.replace("result = value * 1.25 + 2", "result = abs(value)")
    if binding == "argument":
        source = source.replace("start, length):", "start, length, abs):")
    elif binding == "assignment":
        source += "    abs = replacement\n"
    elif binding == "function":
        source += "    def abs(value):\n        return value\n"
    elif binding == "global":
        source = source.replace(
            "    for tile_offset_1", "    global abs\n    for tile_offset_1", 1
        )
    transformed, changed = _rewrite(source)
    assert changed == 0
    assert ast.dump(transformed) == ast.dump(ast.parse(source))


def _generated_function(*, binding: str = "none"):
    arguments = [TensorArg(name, torch.empty(80), None) for name in ("src", "out")]
    arguments.extend([Argument("start"), Argument("length")])
    if binding == "argument":
        arguments.append(Argument("abs"))
    return SimpleNamespace(
        arguments=arguments,
        proven_tensor_stride_values=lambda: {("src", 0): 1, ("out", 0): 1},
        proven_disjoint_tensor_pairs=lambda: {frozenset(("src", "out"))},
        _variable_renames={},
        _expr_args={},
        cute_state=SimpleNamespace(element_packet_policies={}),
        codegen=SimpleNamespace(
            module_statements=ast.parse(
                "abs = replacement" if binding == "module" else ""
            ).body
        ),
    )


@pytest.mark.parametrize("binding", ["none", "argument", "module"])
def test_generated_caller_checks_abs_argument_and_module_bindings(binding: str) -> None:
    source = _SOURCE.replace("result = value * 1.25 + 2", "result = abs(value)")
    module = ast.parse(source)
    function = module.body[0]
    env = SimpleNamespace(
        input_sources=(),
        backend=SimpleNamespace(dtype_str=lambda dtype: "cutlass.Float32"),
        config_spec=SimpleNamespace(pointwise_facts=False),
    )
    with patch.object(CompileEnvironment, "current", return_value=env):
        function.body = vectorize_affine_tile_lanes(
            function.body, _generated_function(binding=binding), {}
        )
    if binding == "none":
        expected, _ = _execute(ast.parse(source), 0, 17)
        actual, stats = _execute(module, 0, 17)
        assert actual == expected
        assert stats["vector_loads"] == stats["vector_stores"] == 4
    else:
        assert ast.dump(module) == ast.dump(ast.parse(source))


@pytest.mark.parametrize("pointwise", [False, True])
def test_a_pointer_prefix_with_a_constexpr_float_keeps_its_source_guard(
    pointwise: bool,
) -> None:
    source = (
        _SOURCE.replace("vec_lane_1", "synthetic_lane_1")
        .replace("cutlass.Int32(start) + indices_1", "indices_1")
        .replace(
            "src.iterator + cutlass.Int32(address)",
            "src.iterator + cutlass.Int32(start) + cutlass.Int32(address)",
        )
        .replace(
            "if mask_1 else cutlass.Float32(0)",
            "if start == start and mask_1 else cutlass.Float32(0)",
        )
    )
    env = SimpleNamespace(
        input_sources=(),
        backend=SimpleNamespace(dtype_str=lambda dtype: "cutlass.Float32"),
        config_spec=SimpleNamespace(pointwise_facts=pointwise),
    )
    device = _generated_function()
    device.arguments = [arg for arg in device.arguments if arg.name != "start"]
    device.arguments.append(ConstExprArg("start", "start"))
    with patch.object(CompileEnvironment, "current", return_value=env):

        def compiled(constants, text=source):
            function = ast.parse(text).body[0]
            assert isinstance(function, ast.FunctionDef)
            function.body = vectorize_affine_tile_lanes(
                function.body, device, constants
            )
            return ast.unparse(function)

        assert "_helion_affine_load" not in compiled({})
        assert "_helion_affine_load" in compiled({"start": 0})
        after = source + "    for start in cutlass.range_constexpr(4):\n        pass\n"
        assert "_helion_affine_load" not in compiled({}, after)
        for expression in ("cutlass.Float32(start)", "start if start != 0 else 0.0"):
            local = source.replace(
                "    for tile_offset_1",
                f"    prefix = {expression}\n    for tile_offset_1",
                1,
            )
            local = local.replace(
                "src.iterator + cutlass.Int32(start)",
                "src.iterator + cutlass.Int32(prefix)",
            )
            assert "_helion_affine_load" not in compiled({}, local)
        runtime_row = source.replace(
            "src.iterator + cutlass.Int32(start)",
            "src.iterator + cutlass.Int32(tile_offset_1)",
        )
        assert "_helion_affine_load" in compiled({"start": 0}, runtime_row)
        negative = source.replace(
            "for tile_offset_1 in range(0, cutlass.Int32(length), 16):",
            "for tile_offset_1 in cutlass.range_constexpr(4):\n        prefix = tile_offset_1 - 1",
        ).replace(
            "src.iterator + cutlass.Int32(start)",
            "src.iterator + cutlass.Int32(prefix)",
        )
        assert "_helion_affine_load" in compiled({"start": 0}, negative)


@pytest.mark.parametrize(
    ("host_value", "comparison"), [("1e+20", "length < limit"), ("False", "not limit")]
)
def test_literal_comparison_operands_keep_their_packets(
    host_value: str, comparison: str
) -> None:
    source = _SOURCE.replace("if mask_1 else", f"if mask_1 and {comparison} else")
    assert comparison in source
    env = SimpleNamespace(
        input_sources=(),
        backend=SimpleNamespace(dtype_str=lambda dtype: "cutlass.Float32"),
        config_spec=SimpleNamespace(pointwise_facts=False),
    )
    device = _generated_function()
    device.arguments.append(ConstExprArg("limit", host_value))

    def compiled(text: str) -> str:
        function = ast.parse(text).body[0]
        assert isinstance(function, ast.FunctionDef)
        with patch.object(CompileEnvironment, "current", return_value=env):
            function.body = vectorize_affine_tile_lanes(function.body, device, {})
        return ast.unparse(function)

    assert "_helion_affine_load" in compiled(source)
    # A write to an alias can change what the name will hold once the
    # code generator merges both names. The literal is no longer evidence.
    device._variable_renames = {"other": ["limit"]}
    shadowed = source + "    other = 1 << 64\n"
    if host_value != "False":
        assert "_helion_affine_load" not in compiled(shadowed)


def test_promoted_host_float_keeps_its_type_in_packet_comparisons() -> None:
    device = _generated_function()
    symbol = sympy.Symbol("limit", real=True)
    argument = SymbolArgument("limit", "limit")
    device._expr_args[symbol] = argument
    device.arguments.append(argument)
    device._constexpr_exprs = set()
    DeviceFunction.promote_expr_arg_to_constexpr(device, symbol)
    promoted = device._expr_args[symbol]
    assert isinstance(promoted, ConstExprArg) and promoted.host_str() == "limit"

    host = SimpleNamespace(params=SimpleNamespace(arguments={"limit": 1e20}))
    with patch.object(HostFunction, "current", return_value=host):
        floats = _float_scalar_names(device)
    assert floats == {"limit"}
    env = SimpleNamespace(
        input_sources=(),
        backend=SimpleNamespace(dtype_str=lambda dtype: "cutlass.Float32"),
        config_spec=SimpleNamespace(pointwise_facts=False),
    )
    source = _SOURCE.replace(
        "if mask_1 else", "if mask_1 and length * 0.5 < limit else"
    )
    function = ast.parse(source).body[0]
    assert isinstance(function, ast.FunctionDef)
    with patch.object(CompileEnvironment, "current", return_value=env):
        function.body = vectorize_affine_tile_lanes(
            function.body, device, {}, float_names=floats
        )
    assert "_helion_affine_load" in ast.unparse(function)


# Each lane stores the element that it has loaded, and no other lane touches it.
_UPDATE_SOURCE = _SOURCE.replace("src.", "out.")


@pytest.mark.parametrize("program", [_SOURCE, _UPDATE_SOURCE], ids=["copy", "update"])
@pytest.mark.parametrize("start", [0, 1])
def test_pointwise_packet_pass_handles_synthetic_lanes_and_scalar_tails(
    start: int, program: str
) -> None:
    # The packet pass requires a proved integer offset before speculating its
    # alignment check. An arbitrary runtime scalar cast keeps its old refusal.
    source = program.replace("vec_lane_1", "synthetic_lane_1").replace(
        "cutlass.Int32(start)", f"cutlass.Int32({start})"
    )
    module = ast.parse(source)
    function = module.body[0]
    env = SimpleNamespace(
        input_sources=(),
        backend=SimpleNamespace(dtype_str=lambda dtype: "cutlass.Float32"),
        config_spec=SimpleNamespace(pointwise_facts=True),
    )
    packet_body = _PacketVectorizer.body
    changed = []

    def track_packet_body(packetizer, *args, **kwargs):
        result = packet_body(packetizer, *args, **kwargs)
        changed.append(packetizer.changed)
        return result

    with (
        patch.object(CompileEnvironment, "current", return_value=env),
        patch.object(_PacketVectorizer, "body", track_packet_body),
    ):
        function.body = vectorize_affine_tile_lanes(
            function.body, _generated_function(), {}, fixed_bases=True
        )
    assert max(changed) == 1
    expected, _ = _execute(ast.parse(source), start, 17)
    actual, stats = _execute(module, start, 17)
    assert actual == expected
    assert stats["vector_loads"] == stats["vector_stores"] == (4 if start == 0 else 0)


@pytest.mark.parametrize("pointwise", [True, False])
def test_a_value_carried_under_another_name_keeps_the_element_loop(
    pointwise: bool,
) -> None:
    # Each lane updates ``total`` under another name of its rename group and
    # stores under ``total > 0``: once the kernel's final rename makes the
    # two names one, the store's mask changes from lane to lane.  Both the
    # pointwise packet pass and the lane vectorizer behind it judge what the
    # loop writes by variables and leave it alone; read as two variables,
    # the same text takes its packets under a guard evaluated once.
    lane_loop = "            for vec_lane_1 in cutlass.range_constexpr(4):"
    address = "                address = cutlass.Int32(0) + indices_1\n"
    source = _SOURCE.replace("cutlass.Int32(start)", "cutlass.Int32(0)")
    assert source.count(lane_loop) == source.count(address) == 1
    assert source.count("                if mask_1:\n") == 1
    source = (
        source.replace(lane_loop, f"            total = 2\n{lane_loop}")
        .replace(address, f"{address}                total_1 = total - 1\n")
        .replace(
            "                if mask_1:\n", "                if mask_1 and total > 0:\n"
        )
        .replace("vec_lane_1", "synthetic_lane_1")
    )
    env = SimpleNamespace(
        input_sources=(),
        backend=SimpleNamespace(dtype_str=lambda dtype: "cutlass.Float32"),
        config_spec=SimpleNamespace(pointwise_facts=pointwise),
    )
    for group, unchanged in (({"total_1": ["total"]}, True), ({}, False)):
        module = ast.parse(source)
        function = module.body[0]
        generated = _generated_function()
        generated._variable_renames = group
        with patch.object(CompileEnvironment, "current", return_value=env):
            function.body = vectorize_affine_tile_lanes(function.body, generated, {})
        assert (ast.dump(module) == ast.dump(ast.parse(source))) is unchanged, group


# A sixteen-lane loop of a 4-byte dtype: four sixteen-byte packets per access
# site (``cute_vector_widths`` 16 on fp32, or 16 bf16 lanes as two packets).
_WIDE_SOURCE = (
    _SOURCE.replace(
        "range(0, cutlass.Int32(length), 16)", "range(0, cutlass.Int32(length), 64)"
    )
    .replace("cutlass.Int32(lane_1) * 4", "cutlass.Int32(lane_1) * 16")
    .replace("range_constexpr(4)", "range_constexpr(16)")
)


@pytest.mark.parametrize("length", [0, 1, 15, 16, 17, 32, 64])
@pytest.mark.parametrize("start", [0, 4, 16])
def test_wide_lane_loop_splits_into_sixteen_byte_packets(
    length: int, start: int
) -> None:
    transformed, changed = _rewrite(_WIDE_SOURCE)
    assert changed == 1
    text = ast.unparse(transformed)
    assert text.count("ir.VectorType.get([4]") == 4
    assert "ir.VectorType.get([16]" not in text
    assert "+ 12, ir.VectorType" in text and "_helion_affine_store[12:16]" in text
    expected, before = _execute(ast.parse(_WIDE_SOURCE), start, length)
    actual, after = _execute(transformed, start, length)
    assert actual == expected
    assert before["scalar_loads"] == length
    fragments = length // 16 if start % 16 == 0 else 0
    assert after["vector_loads"] == after["vector_stores"] == 4 * fragments
    assert after["scalar_loads"] == length - fragments * 16


@pytest.mark.parametrize(
    "predicate",
    [
        "indices_1 < cutlass.Int32(length) and indices_1 % 4 != 2",
        "indices_1 < cutlass.Int32(length) and indices_1 != 2",
    ],
)
def test_mask_with_holes_never_uses_endpoint_only_proof(predicate: str) -> None:
    source = _SOURCE.replace("indices_1 < cutlass.Int32(length)", predicate)
    tree, changed = _rewrite(source)
    assert changed == 1
    expected, _stats = _execute(ast.parse(source), 0, 17)
    actual, stats = _execute(tree, 0, 17)
    assert actual == expected
    assert stats["vector_loads"] == (3 if "%" not in predicate else 0)


def test_full_fragment_guard_removes_redundant_active_memory_masks() -> None:
    tree, changed = _rewrite(_SOURCE)
    assert changed == 1
    fast = next(
        node.body
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and any(
            isinstance(item, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id.startswith("_helion_affine_load")
                for target in item.targets
            )
            for item in node.body
        )
    )
    # The enclosing guard proves every lane active; selects in the fast body
    # must fold, while the existing partial-tail semantic tests cover fallback.
    assert not any(
        isinstance(item, ast.IfExp)
        for statement in fast
        for item in ast.walk(statement)
    )
    assert "mask_1 = True" in ast.unparse(ast.Module(body=fast, type_ignores=[]))


@pytest.mark.parametrize(
    "mask",
    ["cutlass.Int32(2)", "cutlass.Float32(2.5)", "cutlass.Float32(-0.0)"],
)
def test_numeric_mask_truthiness_preserves_its_arithmetic_value(mask: str) -> None:
    source = (
        _SOURCE.replace("indices_1 < cutlass.Int32(length)", mask)
        .replace("address = cutlass.Int32(start) + indices_1", "address = indices_1")
        .replace("result = value * 1.25 + 2", "result = value * mask_1 + 2")
        + "    (out.iterator + cutlass.Int32(79)).store(cutlass.Float32(mask_1))\n"
    )
    tree, changed = _rewrite(source)
    expected, _before = _execute(ast.parse(source), 0, 16)
    actual, _after = _execute(tree, 0, 16)
    assert changed == 1
    assert actual == expected
    assert struct.pack("f", actual[-1]) == struct.pack("f", expected[-1])


@pytest.mark.parametrize(("aligned", "disjoint"), [(False, True), (True, False)])
def test_missing_alignment_or_alias_proofs_preserve_scalar_loop(
    aligned: bool, disjoint: bool
) -> None:
    tree, changed = _rewrite(_SOURCE, aligned=aligned, disjoint=disjoint)
    assert changed == 0
    actual, stats = _execute(tree, 0, 17)
    expected, _stats = _execute(ast.parse(_SOURCE), 0, 17)
    assert actual == expected
    assert stats["vector_loads"] == stats["vector_stores"] == 0


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (
            "address = cutlass.Int32(start) + indices_1",
            "address = cutlass.Int32(start) + indices_1 * 2",
        ),
        (
            "address = cutlass.Int32(start) + indices_1",
            "address = cutlass.Int32(start) + indices_1 % 3",
        ),
        (
            "result = value * 1.25 + 2",
            "cute.arch.sync_threads()\n                result = value * 1.25 + 2",
        ),
        (
            "cutlass.Int32(address) * cutlass.Int32(src.layout.stride[0])",
            "cutlass.Int64(cutlass.Int32(address + 2)) - 2",
        ),
        (
            "result = value * 1.25 + 2",
            "(out.iterator + cutlass.Int32(address)).store(value)\n                result = value * 1.25 + 2",
        ),
    ],
)
def test_nonaffine_effectful_or_mixed_width_loops_are_unchanged(
    before: str, after: str
) -> None:
    tree, changed = _rewrite(_SOURCE.replace(before, after))
    assert changed == 0
    assert "_helion_affine_load" not in ast.unparse(tree)


def test_fast_math_call_forms_still_vectorize() -> None:
    # The fast_math setting rewrites exp and division into
    # ``exp2(fma(x, log2e, -m), fastmath=True)`` and
    # ``div(a, b, approx=True, ftz=True)``; both are pure elementwise calls,
    # so the loads and stores around them vectorize as before (the aot
    # row_softmax read 3x slower on B200 when they did not).
    source = _SOURCE.replace(
        "result = value * 1.25 + 2",
        "result = cute.math.div(cute.math.exp2(cute.math.fma(value, 1.25, -2.0), "
        "fastmath=True), 3.0, approx=True, ftz=True)",
    )
    tree, changed = _rewrite(source)
    assert changed == 1
    assert "_helion_affine_load" in ast.unparse(tree)


@pytest.mark.parametrize("length", [0, 1, 3, 4, 8])
def test_uniform_inactive_fragments_preserve_reduction_carries(length: int) -> None:
    source = _SOURCE.replace(
        "for tile_offset_1 in range(0, cutlass.Int32(length), 16):",
        "total = cutlass.Float32(-0.0)\n    for tile_offset_1 in range(0, 32, 16):",
    ).replace(
        "indices_1 < cutlass.Int32(length)", "indices_1 < cutlass.Int32(length) * 4"
    )
    source = source.replace(
        "address = cutlass.Int32(start) + indices_1", "address = indices_1"
    )
    source = source.replace(
        "result = value * 1.25 + 2",
        "total = total + (value if mask_1 else cutlass.Float32(0))\n                result = value * 1.25 + 2",
    )
    source += "    (out.iterator + cutlass.Int32(79)).store(cutlass.Float32(total))\n"
    tree, changed = _rewrite(source)
    assert changed == 1
    expected, _stats = _execute(ast.parse(source), 0, length)
    actual, stats = _execute(tree, 0, length)
    assert actual == expected
    # Even an entirely inactive loop must execute the original additions of
    # +0, which turn an incoming -0 carry into +0.
    assert struct.pack("f", actual[-1]) == struct.pack("f", expected[-1])
    assert stats["scalar_loads"] == 0
    vector_guards = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and "_helion_affine_load"
        in ast.unparse(ast.Module(body=node.body, type_ignores=[]))
    ]
    assert len(vector_guards) == 1
    inactive = ast.unparse(ast.Module(body=vector_guards[0].orelse, type_ignores=[]))
    assert ".load()" not in inactive and ".store(" not in inactive
    assert "total = total + cutlass.Float32(0)" in inactive


def test_different_uniform_masks_retain_scalar_fallback() -> None:
    source = _SOURCE.replace(
        "indices_1 < cutlass.Int32(length)", "indices_1 < cutlass.Int32(length) * 4"
    )
    source = source.replace(
        "address = cutlass.Int32(start) + indices_1", "address = indices_1"
    )
    source = source.replace(
        "if mask_1:", "if indices_1 < cutlass.Int32(length) * 4 - 4:"
    )
    tree, changed = _rewrite(source)
    assert changed == 1
    expected, _stats = _execute(ast.parse(source), 0, 4)
    actual, _stats = _execute(tree, 0, 4)
    assert actual == expected
    assert ".load()" in ast.unparse(tree)


def test_implicit_widening_does_not_hide_a_signed_mask_discontinuity() -> None:
    source = _SOURCE.replace(
        "indices_1 < cutlass.Int32(length)",
        "cutlass.Int64(2) + cutlass.Int32(2147483646 + cutlass.Int32(vec_lane_1)) < cutlass.Int64(2147483648)",
    ).replace("address = cutlass.Int32(start) + indices_1", "address = indices_1")
    tree, changed = _rewrite(source)
    assert changed == 1
    # The mask is false,false,true,true despite the aligned widened endpoints.
    # Real int32 wrapping followed by int64 promotion is essential to this case.
    with np.errstate(over="ignore"):
        expected, before = _execute(
            ast.parse(source), 0, 16, int32=np.int32, int64=np.int64
        )
        actual, after = _execute(tree, 0, 16, int32=np.int32, int64=np.int64)
    assert before["scalar_stores"] == after["scalar_stores"] == 8
    assert actual == expected
    assert after["vector_stores"] == 0


# No lane is on, a part of one packet, whole packets, whole packets and a tail; at a
# start that is no multiple of the packet every fragment stays scalar.
@pytest.mark.parametrize(
    ("start", "length"), [(0, 0), (0, 3), (0, 32), (4, 17), (1, 17)]
)
def test_an_update_in_place_has_packets(start: int, length: int) -> None:
    tree, changed = _rewrite(_UPDATE_SOURCE)
    assert changed == 1
    expected, _ = _execute(ast.parse(_UPDATE_SOURCE), start, length)
    actual, after = _execute(tree, start, length)
    assert actual == expected
    vectors = length // 4 if start % 4 == 0 else 0
    assert after["vector_loads"] == after["vector_stores"] == vectors
    assert after["scalar_loads"] == after["scalar_stores"] == length - 4 * vectors


def test_an_update_of_a_tensor_that_may_have_moved_stays_scalar() -> None:
    tree, changed = _rewrite(_UPDATE_SOURCE, fixed_bases=False)
    assert changed == 0
    assert ast.unparse(tree) == ast.unparse(ast.parse(_UPDATE_SOURCE))


@pytest.mark.parametrize("shift", [1, 3, 4])
def test_a_load_of_another_element_than_the_stored_one_stays_scalar(shift: int) -> None:
    source = _UPDATE_SOURCE.replace(
        "cutlass.Int32(address) * cutlass.Int32(out.layout.stride[0])).load()",
        f"cutlass.Int32(address - {shift}) * cutlass.Int32(out.layout.stride[0])).load()",
    )
    # Lane l reads the element of lane l - 1 or l - 3, after that lane's store.
    tree, changed = _rewrite(source)
    assert changed == 0
    assert ast.unparse(tree) == ast.unparse(ast.parse(source))


@pytest.mark.parametrize(
    ("update", "packets"),
    [
        # The second root loop of a kernel: its program id is another block's.
        ("base = base - cutlass.Int32(4)", True),
        (
            "base = base - cutlass.Int32(4)\n        base = base + cutlass.Int32(8)",
            True,
        ),
        # base was made of start, which is another number now.
        ("start = cutlass.Int32(16)\n        base = base - cutlass.Int32(4)", False),
    ],
)
def test_a_name_that_a_branch_updates_keeps_its_value(
    update: str, packets: bool
) -> None:
    source = _SOURCE.replace("cutlass.Int32(start) +", "base +")
    head, loop = source.split("    for tile_offset_1", 1)
    loop = "    for tile_offset_1" + loop.rstrip("\n").replace("\n", "\n    ")
    source = f"""{head}    base = cutlass.Int32(start)
    if length < 0:
        pass
    else:
        {update}
    {loop}
"""
    tree, changed = _rewrite(source)
    assert changed == packets
    for start in (4, 5):
        expected, _ = _execute(ast.parse(source), start, 17)
        actual, after = _execute(tree, start, 17)
        assert actual == expected
        assert (after["vector_stores"] == 4) == (packets and start == 4)


def test_a_large_definition_ahead_of_a_branch_stays_a_name() -> None:
    # Each step doubles the terms. The first loop of the branch reads the last one
    # twice, which is too much to be written out (_freeze_definition()). The second
    # loop has packets all the same.
    steps = "".join(f"    n_{i} = n_{i - 1} + n_{i - 1}\n" for i in range(1, 10))
    source = f"""
def kernel(src, out, start, length):
    n_0 = cutlass.Int32(start)
{steps}    if length < 0:
        pass
    else:
        offset = n_9 - n_9
        for vec_lane_1 in cutlass.range_constexpr(4):
            address = offset + cutlass.Int32(vec_lane_1)
            (out.iterator + cutlass.Int32(address)).store((src.iterator + cutlass.Int32(address)).load())
        for vec_lane_2 in cutlass.range_constexpr(4):
            place = cutlass.Int32(8) + cutlass.Int32(vec_lane_2)
            (out.iterator + cutlass.Int32(place)).store((src.iterator + cutlass.Int32(place)).load())
"""
    _, changed = _rewrite(source)
    assert changed


def test_a_parameter_that_is_updated_twice_keeps_the_scalar_loop() -> None:
    # start = Int32(start), written into the second line, would name the new start.
    source = _SOURCE.replace(
        "    for tile_offset_1",
        "    start = cutlass.Int32(start)\n    start = start + cutlass.Int32(4)\n"
        "    for tile_offset_1",
    )
    tree, changed = _rewrite(source)
    assert changed == 0
    assert ast.unparse(tree) == ast.unparse(ast.parse(source))


def test_a_load_after_the_store_of_its_element_stays_scalar() -> None:
    # A packet ahead of the loop would hold what was there before the store.
    source = """
def kernel(src, out, start, length):
    for vec_lane_1 in cutlass.range_constexpr(4):
        address = cutlass.Int32(4) + cutlass.Int32(vec_lane_1)
        (out.iterator + cutlass.Int32(address)).store(cutlass.Float32(vec_lane_1))
        (src.iterator + cutlass.Int32(address)).store((out.iterator + cutlass.Int32(address)).load())
"""
    tree, changed = _rewrite(source)
    assert changed == 0
    assert ast.unparse(tree) == ast.unparse(ast.parse(source))


@pytest.mark.parametrize("root", ["out", "alias"])
def test_tensor_subscripts_preserve_dependent_read_store_order(root: str) -> None:
    source = _SOURCE.replace(
        "for tile_offset_1 in range(0, cutlass.Int32(length), 16):",
        "alias = out\n    for tile_offset_1 in range(0, cutlass.Int32(length), 16):",
    ).replace(
        "(src.iterator + cutlass.Int32(address) * cutlass.Int32(src.layout.stride[0])).load()",
        f"{root}[(cutlass.Int32(address) + 3) % 4]",
    )
    tree, changed = _rewrite(source)
    expected, before = _execute(ast.parse(source), 0, 4)
    actual, after = _execute(tree, 0, 4)
    # Lanes 1..3 must read the value stored by their preceding lane, even when
    # the input is spelled as a tensor subscript or an alias of the output.
    assert len(set(expected[:4])) == 4
    assert actual == expected
    assert before == after
    assert changed == 0


@pytest.mark.parametrize(
    "replacement",
    [
        "for tile_offset_1 in range(0, 16, 16):\n        tile_offset_1 = cutlass.Int32(1)",
        "for tile_offset_1 in range(0, 16, 16):\n        for tile_offset_1 in range(1, 2):\n            pass",
    ],
)
def test_reassigned_induction_variable_loses_alignment_fact(replacement: str) -> None:
    source = (
        _SOURCE.replace(
            "for tile_offset_1 in range(0, cutlass.Int32(length), 16):", replacement
        )
        .replace("address = cutlass.Int32(start) + indices_1", "address = indices_1")
        .replace("indices_1 < cutlass.Int32(length)", "indices_1 < 4")
    )
    tree, changed = _rewrite(source)
    expected, before = _execute(ast.parse(source), 0, 4)
    actual, after = _execute(tree, 0, 4)
    assert changed == 1
    assert actual == expected
    assert before["scalar_stores"] == after["scalar_stores"] == 3
    assert after["vector_stores"] == 0


def test_loop_carried_offset_does_not_reuse_outer_definition() -> None:
    source = (
        _SOURCE.replace(
            "for tile_offset_1 in range(0, cutlass.Int32(length), 16):",
            "start = cutlass.Int32(0)\n    for tile_offset_1 in range(0, 32, 16):",
        ).replace("indices_1 < cutlass.Int32(length)", "indices_1 < 32")
        + "        start = cutlass.Int32(1)\n"
    )
    tree, changed = _rewrite(source)
    expected, before = _execute(ast.parse(source), 0, 32)
    actual, after = _execute(tree, 0, 32)
    assert changed == 1
    assert actual == expected
    assert before["scalar_stores"] == 32
    assert after["vector_stores"] == 4
    assert after["scalar_stores"] == 16


@pytest.mark.parametrize("start", [-0.5, 0.5])
def test_float_arithmetic_before_index_cast_preserves_scalar_addresses(start: float):
    source = _SOURCE.replace(
        "address = cutlass.Int32(start) + indices_1", "address = start + indices_1"
    )
    tree, changed = _rewrite(source)
    expected, before = _execute(ast.parse(source), start, 4)
    actual, after = _execute(tree, start, 4)
    # Truncation toward zero maps -0.5 + [0, 1, 2, 3] to [0, 0, 1, 2].
    # A final Int32 result does not prove adjacent input lane addresses.
    assert actual == expected
    assert after == before
    assert changed == 0
    assert ast.dump(tree) == ast.dump(ast.parse(source))


@pytest.mark.parametrize("operation", ["//", "%"])
@pytest.mark.parametrize("start", [0, 1, 2])
def test_final_offset_alignment_retains_original_mask_protection(
    operation: str, start: int
):
    source = _SOURCE.replace(
        "indices_1 < cutlass.Int32(length)",
        "indices_1 < cutlass.Int32(length) and start != 0",
    )
    for name in ("src", "out"):
        source = source.replace(
            f"cutlass.Int32(address) * cutlass.Int32({name}.layout.stride[0])",
            f"(cutlass.Int32(8 {operation} cutlass.Int32(start)) + cutlass.Int32(indices_1))",
        )
    # The fast arm's guard would check the offset's alignment beside the
    # mask, and the device evaluates every term of a dynamic ``and`` (this
    # module's ``_execute`` runs the guard as Python, whose ``and`` stops
    # at a false mask): the division would run at a ``start`` of zero.  A
    # masked access whose pointer divides by anything but a positive
    # literal keeps the element loop, where the mask is in front of it.
    original = ast.parse(source)
    before_ast = ast.dump(original)
    tree, changed = _rewrite(source)
    assert ast.dump(original) == before_ast
    assert changed == 0
    assert ast.dump(tree) == before_ast
    expected, before = _execute(original, start, 4)
    actual, after = _execute(tree, start, 4)
    assert actual == expected and after == before
    # The same offset over a literal divisor is defined for every value:
    # the loop moves in packets.
    literal = source.replace("cutlass.Int32(start))", "cutlass.Int32(2))")
    assert literal != source
    tree, changed = _rewrite(literal)
    assert changed == 1
    expected, before = _execute(ast.parse(literal), start, 4)
    actual, after = _execute(tree, start, 4)
    assert actual == expected
    if start == 0:
        assert not any(before.values())
        assert not any(after.values())
    else:
        assert before["scalar_loads"] == before["scalar_stores"] == 4
        assert after["vector_loads"] == after["vector_stores"] == 1


@pytest.mark.parametrize("operation", ["//", "%"])
def test_a_pointer_prefix_that_divides_under_its_mask_keeps_the_element_loop(
    operation: str,
):
    # The same in front of the lane's offset: the guard would check the
    # alignment of the pointer's prefix beside the mask.
    source = _SOURCE.replace(
        "indices_1 < cutlass.Int32(length)",
        "indices_1 < cutlass.Int32(length) and start != 0",
    )
    for name in ("src", "out"):
        pointer = (
            f"{name}.iterator + cutlass.Int32(address)"
            f" * cutlass.Int32({name}.layout.stride[0])"
        )
        assert pointer in source
        source = source.replace(
            pointer,
            f"({name}.iterator + cutlass.Int32(8 {operation} cutlass.Int32(start)))"
            " + cutlass.Int32(indices_1)",
        )
    tree, changed = _rewrite(source)
    assert changed == 0
    assert ast.dump(tree) == ast.dump(ast.parse(source))
    literal = source.replace("cutlass.Int32(start)))", "cutlass.Int32(2)))")
    assert literal != source
    assert _rewrite(literal)[1] == 1


@pytest.mark.parametrize("start", [float("nan"), float("inf"), -float("inf"), 0.0])
def test_final_offset_float_conversion_retains_original_mask_protection(start: float):
    source = _SOURCE.replace(
        "indices_1 < cutlass.Int32(length)",
        "indices_1 < cutlass.Int32(length) and start == start and start < 100 and start > -100",
    )
    # Keep the conversion inside the masked pointer, so the original program
    # never evaluates it for NaN/infinity. The address assignment is unused.
    for name in ("src", "out"):
        source = source.replace(
            f"cutlass.Int32(address) * cutlass.Int32({name}.layout.stride[0])",
            "(cutlass.Int32(start) + cutlass.Int32(indices_1))",
        )
    source = source.replace(
        "address = cutlass.Int32(start) + indices_1", "address = indices_1"
    )
    tree, changed = _rewrite(source)
    expected, before = _execute(ast.parse(source), start, 4)
    actual, after = _execute(tree, start, 4)
    assert changed == 1
    assert actual == expected
    if start == 0:
        assert after["vector_loads"] == after["vector_stores"] == 1
    else:
        assert not any(before.values())
        assert not any(after.values())


@pytest.mark.parametrize(
    "mask",
    [
        "cutlass.Int32(start * 4 + indices_1) < 4",
        "indices_1 < cutlass.Int32(start * 4)",
    ],
)
def test_float_arithmetic_cannot_prove_uniform_fragment_masks(mask: str):
    source = _SOURCE.replace("indices_1 < cutlass.Int32(length)", mask).replace(
        "address = cutlass.Int32(start) + indices_1", "address = indices_1"
    )
    tree, changed = _rewrite(source)
    expected, before = _execute(ast.parse(source), 0.5, 4)
    actual, after = _execute(tree, 0.5, 4)
    assert before["scalar_loads"] == before["scalar_stores"] == 2
    assert actual == expected
    assert after == before
    assert changed == 1


@pytest.mark.parametrize("rebind", [False, True])
def test_integer_parameter_facts_do_not_survive_writes(rebind: bool):
    source = _SOURCE.replace(
        "address = cutlass.Int32(start) + indices_1", "address = start + indices_1"
    )
    if rebind:
        source = source.replace(
            "    for tile_offset_1", "    start = -0.5\n    for tile_offset_1", 1
        )
    tree = ast.parse(source)
    function = tree.body[0]
    assert isinstance(function, ast.FunctionDef)
    rewriter = _Vectorizer(
        function.body,
        strides={("src", 0): 1, ("out", 0): 1},
        alignments={"src": 16, "out": 16},
        dtypes={"src": "cutlass.Float32", "out": "cutlass.Float32"},
        tensor_ranks={"src": 1, "out": 1},
        disjoint={frozenset(("src", "out"))},
        constexpr={},
        integer_parameters=frozenset({"start"}),
    )
    function.body = rewriter.body(function.body)
    tree = ast.fix_missing_locations(tree)
    changed = rewriter.changed
    expected, before = _execute(ast.parse(source), 0, 4)
    actual, after = _execute(tree, 0, 4)
    assert actual == expected
    if rebind:
        assert changed == 0
        assert after == before
        assert ast.dump(tree) == ast.dump(ast.parse(source))
    else:
        assert changed == 1
        assert after["vector_loads"] == after["vector_stores"] == 1


@pytest.mark.parametrize(
    ("typed", "offset"), ((True, 0), (True, 4), (False, 0), (False, 0.5))
)
def test_loaded_integer_offset_preserves_values_and_single_read(
    typed: bool, offset: float
) -> None:
    class OffsetPointer:
        reads = 0

        def __add__(self, index):
            assert index == 0
            return self

        def load(self):
            self.reads += 1
            return offset

    source = _SOURCE.replace(
        "def kernel(src, out, start, length):",
        "def kernel(src, out, start, length, offsets):\n"
        "    start = (offsets.iterator + cutlass.Int32(0)).load()",
    ).replace(
        "address = cutlass.Int32(start) + indices_1", "address = start + indices_1"
    )
    tree, changed = _rewrite(
        source, integer_tensors=frozenset({"offsets"}) if typed else frozenset()
    )
    before_pointer = OffsetPointer()
    after_pointer = OffsetPointer()
    expected, before = _execute(
        ast.parse(source), 0, 17, extra_args=(SimpleNamespace(iterator=before_pointer),)
    )
    actual, after = _execute(
        tree, 0, 17, extra_args=(SimpleNamespace(iterator=after_pointer),)
    )
    assert actual == expected
    assert before_pointer.reads == after_pointer.reads == 1
    assert changed == int(typed)
    if typed:
        assert after["vector_loads"] == after["vector_stores"] == 4
    else:
        assert after == before
        assert ast.dump(tree) == ast.dump(ast.parse(source))


@pytest.mark.parametrize(
    "prefix",
    (
        "offsets = other",
        "offsets.iterator = other.iterator",
        "if flag:\n        offsets = other",
    ),
)
def test_integer_tensor_facts_do_not_survive_binding_mutations(prefix: str) -> None:
    source = _SOURCE.replace(
        "    for tile_offset_1",
        f"    {prefix}\n"
        "    start = (offsets.iterator + cutlass.Int32(0)).load()\n"
        "    for tile_offset_1",
        1,
    ).replace(
        "address = cutlass.Int32(start) + indices_1", "address = start + indices_1"
    )
    tree, changed = _rewrite(source, integer_tensors=frozenset({"offsets"}))
    assert changed == 0
    assert ast.dump(tree) == ast.dump(ast.parse(source))


def test_tensor_integer_kind_does_not_authorize_load_replay_or_casts() -> None:
    node = ast.parse("(offsets.iterator + 1).load()", mode="eval").body
    assert not _integer_expression(node, "lane", frozenset())
    assert _integer_expression(
        node, "lane", frozenset(), integer_tensors=frozenset({"offsets"})
    )
    for source in (
        "(unknown.iterator + 1).load()",
        "reinterpret_float(offsets.iterator).load()",
        "(offsets.iterator + 1).load(dtype=cutlass.Float32)",
    ):
        node = ast.parse(source, mode="eval").body
        assert not _integer_expression(
            node, "lane", frozenset(), integer_tensors=frozenset({"offsets"})
        )


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("fallback", ["cutlass.Int64(0)", "cutlass.Float32(0)"])
def test_predicated_load_kind_preserves_mask_and_load_evaluations(
    active: bool, typed: bool, fallback: str
) -> None:
    class OffsetPointer:
        reads = 0
        predicates = 0

        def __add__(self, index):
            assert index == 0
            return self

        def load(self):
            self.reads += 1
            return 4

        def predicate(self):
            self.predicates += 1
            return active

    source = _SOURCE.replace(
        "def kernel(src, out, start, length):",
        "def kernel(src, out, start, length, offsets, predicate):\n"
        "    start = (offsets.iterator + cutlass.Int32(0)).load() "
        f"if predicate() else {fallback}",
    ).replace(
        "address = cutlass.Int32(start) + indices_1", "address = start + indices_1"
    )
    tree, changed = _rewrite(
        source, integer_tensors=frozenset({"offsets"}) if typed else frozenset()
    )
    before_pointer, after_pointer = OffsetPointer(), OffsetPointer()
    expected, before = _execute(
        ast.parse(source),
        0,
        17,
        extra_args=(SimpleNamespace(iterator=before_pointer), before_pointer.predicate),
    )
    actual, after = _execute(
        tree,
        0,
        17,
        extra_args=(SimpleNamespace(iterator=after_pointer), after_pointer.predicate),
    )
    assert actual == expected
    assert before_pointer.predicates == after_pointer.predicates == 1
    assert before_pointer.reads == after_pointer.reads == int(active)
    assert changed == int(typed and fallback == "cutlass.Int64(0)")
    if changed:
        assert after["vector_loads"] == after["vector_stores"] == 4
    else:
        assert ast.dump(tree) == ast.dump(ast.parse(source))
        assert before == after


def test_integer_conditional_kind_does_not_authorize_predicate_replay() -> None:
    node = ast.parse("1 if predicate() else 0", mode="eval").body
    assert not _integer_expression(node, "lane", frozenset())


def test_successful_vectorization_does_not_mutate_original_lane_loop():
    loop = ast.parse("""
for vec_lane_1 in cutlass.range_constexpr(4):
    value = (src.iterator + cutlass.Int32(vec_lane_1)).load() if vec_lane_1 < length else cutlass.Float32(0)
    if vec_lane_1 < length:
        (out.iterator + cutlass.Int32(vec_lane_1)).store(value)
""").body[0]
    assert isinstance(loop, ast.For)
    before = ast.dump(loop)
    rewriter = _Vectorizer(
        [loop],
        strides={},
        alignments={"src": 16, "out": 16},
        dtypes={"src": "cutlass.Float32", "out": "cutlass.Float32"},
        tensor_ranks={"src": 1, "out": 1},
        disjoint={frozenset(("src", "out"))},
        constexpr={},
    )
    assert rewriter.loop(loop, {}, {}, frozenset()) is not None
    assert rewriter.changed == 1
    assert ast.dump(loop) == before


@pytest.mark.parametrize(
    "source",
    [
        "value = argument + 1",
        "if condition:\n    value = argument + 1",
        "for vec_lane_0 in cutlass.range_constexpr(32):\n    value = argument + 1",
        "for scalar_lane in cutlass.range_constexpr(4):\n    value = argument + 1",
        "for vec_lane_0 in range(4):\n    value = argument + 1",
        "for vec_lane_0 in cutlass.range_constexpr(1):\n    value = argument + 1",
        "for left, right in pairs:\n    value = argument + 1",
        "\n".join(
            ["value0 = argument"]
            + [
                f"value{i} = (value{i - 1} * 1664525 + 1013904223) & 4294967295"
                for i in range(1, 128)
            ]
        ),
    ],
)
def test_snapshot_gate_skips_scopes_without_candidate_loops(source: str):
    body = ast.parse(source).body
    before = ast.dump(ast.Module(body=body, type_ignores=[]))
    vectorizer = _Vectorizer(
        body, strides={}, alignments={}, dtypes={}, disjoint=set(), constexpr={}
    )
    with patch.object(
        vectorizer, "snapshots", side_effect=AssertionError("unneeded snapshots")
    ):
        output = vectorizer.body(body)
    assert output is body
    assert ast.dump(ast.Module(body=output, type_ignores=[])) == before
    assert vectorizer.changed == 0


@pytest.mark.parametrize("length", [0, 1, 3, 4, 17, 32])
@pytest.mark.parametrize("disjoint", [False, True])
def test_snapshot_gate_preserves_nested_masks_and_alias_rejection(
    length: int, disjoint: bool
):
    # The candidate is behind runtime loops and a branch; the snapshots must
    # still preserve assignment-time address values and tail predicates.
    source = _SOURCE.replace(
        "            for vec_lane_1",
        "            saved_base = lane_base_1\n"
        "            alias_base = saved_base\n"
        "            saved_base = cutlass.Int32(123)\n"
        "            for vec_lane_1",
    ).replace("indices_1 = lane_base_1", "indices_1 = alias_base")
    source = source.replace(
        "    for tile_offset_1", "    if length >= 0:\n        for tile_offset_1"
    )
    lines = source.splitlines()
    loop_line = next(i for i, line in enumerate(lines) if "for tile_offset_1" in line)
    source = "\n".join(
        line if i <= loop_line else "    " + line for i, line in enumerate(lines)
    )
    transformed, changed = _rewrite(source, disjoint=disjoint)
    expected, _ = _execute(ast.parse(source), 0, length)
    actual, _ = _execute(transformed, 0, length)
    assert actual == expected
    if not disjoint:
        assert changed == 0
        assert ast.dump(transformed) == ast.dump(ast.parse(source))


# Two stores into one output from a lane loop: an interleaved operand writes
# rows ``2k`` and ``2k + 1`` (``out`` is (rows, 16), row stride 16).
_TWO_ROW_SOURCE = """
def kernel(src, out, start, length):
    for tile_offset_1 in range(0, cutlass.Int32(length), 16):
        row = cutlass.Int32(start)
        row_lo = row * 2 + 0
        row_hi = row * 2 + __HI_OFFSET__
        for lane_1 in range(4):
            lane_base_1 = cutlass.Int32(tile_offset_1) + cutlass.Int32(lane_1) * 4
            for vec_lane_1 in cutlass.range_constexpr(4):
                indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)
                mask_1 = indices_1 < cutlass.Int32(length)
                value = (src.iterator + cutlass.Int32(indices_1) * cutlass.Int32(src.layout.stride[0])).load() if mask_1 else cutlass.Float32(0)
                if mask_1:
                    (out.iterator + cutlass.Int32(row_lo) * cutlass.Int32(out.layout.stride[0]) + cutlass.Int32(indices_1) * cutlass.Int32(out.layout.stride[1])).store(cutlass.Float32(value * 2))
                if mask_1:
                    (out.iterator + cutlass.Int32(row_hi) * cutlass.Int32(out.layout.stride[0]) + cutlass.Int32(indices_1 + __COLUMN_SHIFT__) * cutlass.Int32(out.layout.stride[1])).store(cutlass.Float32(value + 1))
"""
_TWO_ROW_STRIDES = {("src", 0): 1, ("out", 0): 16, ("out", 1): 1}


def _two_row_source(hi_offset: int, column_shift: int = 0) -> str:
    return _TWO_ROW_SOURCE.replace("__HI_OFFSET__", str(hi_offset)).replace(
        "__COLUMN_SHIFT__", str(column_shift)
    )


@pytest.mark.parametrize("length", [0, 3, 4, 12, 16])
@pytest.mark.parametrize("start", [0, 1])
def test_two_provably_disjoint_stores_of_one_tensor_both_vectorize(
    length: int, start: int
) -> None:
    source = _two_row_source(1)
    transformed, changed = _rewrite(source, strides=_TWO_ROW_STRIDES)
    assert changed == 1
    expected, _ = _execute(ast.parse(source), start, length, out_stride=(16, 1))
    actual, after = _execute(transformed, start, length, out_stride=(16, 1))
    assert actual == expected
    # Rows 2k and 2k + 1 are 16 elements apart (>= the 4 lanes), so both
    # stores flush as packets after the lane loop.
    assert after["vector_stores"] == 2 * (length // 4)
    assert after["scalar_stores"] == 2 * (length - 4 * (length // 4))


@pytest.mark.parametrize(
    "hi_offset,column_shift",
    [
        (0, 0),  # the same row: lane l of both stores
        (0, 1),  # the same row, shifted by one lane: lane l against lane l - 1
        (0, 3),  # still inside the 4-lane packet
    ],
)
def test_two_stores_that_may_alias_keep_the_scalar_loop(
    hi_offset: int, column_shift: int
) -> None:
    source = _two_row_source(hi_offset, column_shift)
    transformed, changed = _rewrite(source, strides=_TWO_ROW_STRIDES)
    assert changed == 0
    assert ast.unparse(transformed) == ast.unparse(ast.parse(source))


def test_two_stores_need_proven_strides_to_separate_their_rows() -> None:
    # Without the proven row stride the constant distance is unknown.
    _, changed = _rewrite(_two_row_source(1), strides={("src", 0): 1, ("out", 1): 1})
    assert changed == 0


_REGISTER_DECLARATION = "    cache = cute.make_rmem_tensor(4, cutlass.Float32)\n"
_REGISTER_CACHE_SOURCE = _SOURCE.replace(
    "def kernel(src, out, start, length):\n",
    "def kernel(src, out, start, length):\n" + _REGISTER_DECLARATION,
).replace(
    "                result = value * 1.25 + 2",
    "                cache[vec_lane_1] = value\n                result = cache[vec_lane_1] * 1.25 + 2",
)


@pytest.mark.parametrize("start,length", [(0, 32), (1, 17), (4, 5)])
def test_register_cache_writes_do_not_block_the_packets(
    start: int, length: int
) -> None:
    # A lane loop that keeps its loads in the thread's register tensor (the
    # cache fuse_two_pass_loads fills in a reduction's first pass) touches
    # no memory another access sees: its loads become packets as without it,
    # and every value, cached and stored, is the same.
    transformed, changed = _rewrite(_REGISTER_CACHE_SOURCE, register_tensors=True)
    assert changed == 1
    expected, before = _execute(ast.parse(_REGISTER_CACHE_SOURCE), start, length)
    actual, after = _execute(transformed, start, length)
    assert actual == expected
    vectors = length // 4 if start % 4 == 0 else 0
    assert after["vector_loads"] == after["vector_stores"] == vectors
    assert before["scalar_loads"] == length


@pytest.mark.parametrize(
    ("declaration", "parameter"),
    [
        # Rebound: the name may stand for another tensor at the access.
        (_REGISTER_DECLARATION + "    cache = src\n", False),
        # Not a register tensor: a subscript may read global memory.
        ("    cache = make_tensor(4)\n", False),
        # An alias of a register tensor: the rule follows no names.
        (
            (
                "    registers = cute.make_rmem_tensor(4, cutlass.Float32)\n"
                "    cache = registers\n"
            ),
            False,
        ),
        # fuse_two_pass_loads's shared-memory cache: every thread's lanes
        # index the same four slots, which the other threads write too.
        (
            (
                "    cache_ptr = cute.arch.alloc_smem(cutlass.Float32, 4)\n"
                "    cache = cute.make_tensor(cache_ptr, (4,))\n"
            ),
            False,
        ),
        # A parameter bound to registers only after the loop: in the loop the
        # name is the parameter's tensor, in global memory.
        ("", True),
    ],
)
def test_other_subscripts_still_refuse(declaration: str, parameter: bool) -> None:
    source = _REGISTER_CACHE_SOURCE.replace(_REGISTER_DECLARATION, declaration)
    if parameter:
        source = (
            source.replace("start, length):", "start, length, cache):")
            + _REGISTER_DECLARATION
        )
    assert _rewrite(source, register_tensors=True)[1] == 0
    # Without the fact every register subscript refuses as before.
    assert _rewrite(_REGISTER_CACHE_SOURCE)[1] == 0


# A persistent reduction's chunked lane loop (reduction_emitter): a thread's 16
# lanes in four vectors of 4, the vectors {stride} apart, read runs of 8
# contiguous values gathered through // and % (Swin's patch merging in small),
# cache them in registers and sum them.
_CHUNKED_SOURCE = """
def kernel(src, out, start, length):
    cache = cute.make_rmem_tensor(16, cutlass.Float32)
    reduction_lane_base_2 = {base}
    acc = cutlass.Float32(0)
    for synthetic_lane_2 in cutlass.range_constexpr(16):
        indices_2 = reduction_lane_base_2 + cutlass.Int32(synthetic_lane_2 // 4 * {stride} + synthetic_lane_2 % 4)
        address = {address}
        value = (src.iterator + cutlass.Int32(address) * cutlass.Int32(src.layout.stride[0])).load()
        cache[synthetic_lane_2] = value
        acc = acc + value
    for lane in range(16):
        (out.iterator + cutlass.Int32(lane)).store(cache[lane] + acc)
"""
# The runs' gather with the printer's floor remainder (_cute_python_mod, the
# index % helion.inductor emits) and with CuTe's truncating %.
_FLOOR_GATHER = (
    "indices_2 // 16 * 8"
    " + _cute_python_mod(cutlass.Int32(indices_2 // 8), cutlass.Int32(2)) * 40"
    " + _cute_python_mod(cutlass.Int32(indices_2), cutlass.Int32(8))"
)
_TRUNCATING_GATHER = "indices_2 // 16 * 8 + indices_2 // 8 % 2 * 40 + indices_2 % 8"


def _chunked_source(
    base: str = "cutlass.Int32(start) * 4",
    stride: int = 16,
    address: str = _FLOOR_GATHER,
) -> str:
    return _CHUNKED_SOURCE.format(base=base, stride=stride, address=address)


def _vectorize_kernel(source: str, launch: LaunchExtents | None = None) -> ast.Module:
    """``source`` after the whole pass (vectorize_affine_tile_lanes: the
    chunked lane split, the divided vector loops, the register tensors) over
    _generated_function's src and out, under the launch's ``launch``."""
    module = ast.parse(source)
    function = module.body[0]
    assert isinstance(function, ast.FunctionDef)
    env = SimpleNamespace(
        input_sources=(),
        backend=SimpleNamespace(dtype_str=lambda dtype: "cutlass.Float32"),
        config_spec=SimpleNamespace(pointwise_facts=False),
    )
    with patch.object(CompileEnvironment, "current", return_value=env):
        function.body = vectorize_affine_tile_lanes(
            function.body, _generated_function(), {}, launch=launch
        )
    return module


@pytest.mark.parametrize("start", [0, 2, 3])
def test_chunked_gathered_runs_load_packets_and_keep_every_value(start: int) -> None:
    # Each vector's 4 lanes start at a multiple of 4 and read 4 values of one
    # run: the loop splits into its vectors (_split_chunked_lanes), each loads
    # one packet, and the cached values, their sum and the stores are the
    # scalar loop's, bit for bit (start 2 and 3 read the runs 40 apart).
    source = _chunked_source()
    module = _vectorize_kernel(source)
    text = ast.unparse(module)
    assert "for synthetic_lane_2_v in cutlass.range_constexpr(4):" in text
    assert "cache[synthetic_lane_2] = " in text
    expected, before = _execute(ast.parse(source), start, 16)
    actual, after = _execute(module, start, 16)
    assert actual == expected
    assert before["scalar_loads"] == 16
    assert after["vector_loads"] == 4 and after["scalar_loads"] == 0


@pytest.mark.parametrize(
    ("base", "stride", "packets"),
    [
        # Vectors 16 apart from a multiple of 4: split, and packed.
        ("cutlass.Int32(start) * 4", 16, True),
        # Vectors 18 apart: the width does not divide their stride, so they do
        # not all start at a multiple of 4: no split, no packet.
        ("cutlass.Int32(start) * 4", 18, False),
        # A lane base of unknown alignment (a run-time offset): a vector may
        # cross a run, nothing proves its lanes adjacent: no packet, and the
        # split is undone.
        ("cutlass.Int32(start)", 16, False),
    ],
)
def test_chunked_lanes_need_a_proven_mapping_and_base(
    base: str, stride: int, packets: bool
) -> None:
    source = _chunked_source(base=base, stride=stride)
    text = ast.unparse(_vectorize_kernel(source))
    assert ("_helion_affine_load" in text) is packets
    assert ("synthetic_lane_2_chunk" in text) is packets
    if not packets:
        assert text == ast.unparse(ast.parse(source))


_THREAD_BASE = "cutlass.Int32(cute.arch.thread_idx()[0]) * 4"
_WRAPPING_BASE = (
    f"cutlass.Int32(cute.arch.block_idx()[0]) * 1073741824 + {_THREAD_BASE}"
)
# 32 threads of 4 blocks: thread_idx()[0] * 4 lies in [0, 124].
_CHUNKED_LAUNCH = LaunchExtents(threads=(32, 1, 1), blocks=(4, 1, 1))


@pytest.mark.parametrize(
    ("address", "base", "stride", "launch", "packets"),
    [
        # A truncating remainder of a vector base proved nonnegative (the
        # launch bounds the thread index, and the vectors' offsets 0 to 48):
        # the base's remainder plus the lane, packed.
        (_TRUNCATING_GATHER, _THREAD_BASE, 16, _CHUNKED_LAUNCH, True),
        # Without the launch's extents nothing bounds the thread index.
        (_TRUNCATING_GATHER, _THREAD_BASE, 16, None, False),
        # A base that may wrap (block 2's 2**31 leaves Int32), where lane 1's
        # truncating remainder by 8 is -7 and the base's plus the lane 1 ...
        (_TRUNCATING_GATHER, _WRAPPING_BASE, 16, _CHUNKED_LAUNCH, False),
        # ... and its floor remainder (the printer's), the base's plus the
        # lane however the base wrapped.
        (_FLOOR_GATHER, _WRAPPING_BASE, 16, _CHUNKED_LAUNCH, True),
        # A negative base: CuTe's remainder takes the dividend's sign.
        (_TRUNCATING_GATHER, f"{_THREAD_BASE} - 64", 16, _CHUNKED_LAUNCH, False),
        # Vectors 2**30 apart: the third one's offset, Int32(2 * 2**30), wraps;
        # the floor remainder holds as above.
        (_TRUNCATING_GATHER, _THREAD_BASE, 1 << 30, _CHUNKED_LAUNCH, False),
        (_FLOOR_GATHER, _THREAD_BASE, 1 << 30, _CHUNKED_LAUNCH, True),
        # An unsigned operand: CuTe promotes the arithmetic around it to
        # unsigned, which no interval models.
        (
            _TRUNCATING_GATHER,
            "cutlass.Int32(cutlass.Uint32(cute.arch.thread_idx()[0]) * 4)",
            16,
            _CHUNKED_LAUNCH,
            False,
        ),
    ],
)
def test_chunked_vector_bases_take_the_flat_gather_wrap_rules(
    address: str,
    base: str,
    stride: int,
    launch: LaunchExtents | None,
    packets: bool,
) -> None:
    # A split vector loop's lane offset is base + Int32(chunk * stride) +
    # Int32(lane): its remainders divide that base under the rules of the flat
    # gather (lane_invariant_division), and a vector whose remainder stays per
    # lane loads no packet and keeps the loop unsplit.
    source = _chunked_source(base=base, stride=stride, address=address)
    text = ast.unparse(_vectorize_kernel(source, launch))
    assert ("_helion_affine_load" in text) is packets
    if not packets:
        assert text == ast.unparse(ast.parse(source))


# Swin's patch merging LayerNorm as helion.inductor emits it: the rdim of 512
# gathers 4 runs of 128 contiguous values through // and %, and the two-pass
# statistics cache the loads in a register tensor.
@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _patch_merge(in0: torch.Tensor, out0: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile([16, 4]):
        rdim = hl.zeros([tile_x, 512]).size(1)
        tmp0 = in0[
            128 * (hl.arange(rdim) // 256)
            + 256 * tile_x.index.reshape([tile_x, 1])
            + 7168 * ((hl.arange(rdim) // 128) % 2)
            + 14336 * tile_y.index.reshape([tile_y, 1, 1])
            + (hl.arange(rdim) % 128)
        ].to(torch.float32)
        tmp1 = torch.sum(tmp0, -1) / 512.0
        tmp2 = tmp0 - tmp1.reshape([tile_y, tile_x, 1])
        tmp3 = torch.sum(tmp2 * tmp2, -1) / 512.0
        tmp4 = torch.rsqrt(tmp3 + 1e-05).reshape([tile_y, tile_x, 1])
        out0[tile_y, tile_x, :] = (tmp2 * tmp4).to(torch.bfloat16)


@pytest.mark.parametrize(
    "widths",
    [
        # One vector of 16 lanes per thread: the gathered runs load as packets.
        [16, 16, 1],
        # Four chunks of 4 lanes (base + lane // 4 * 128 + lane % 4): split into
        # four vector loops of 4 lanes, each packed (_split_chunked_lanes).
        [4, 16, 1],
    ],
)
def test_gathered_runs_beside_a_register_cache_load_packets(widths: list[int]) -> None:
    args = (
        torch.empty([16 * 14336], dtype=torch.bfloat16),
        torch.empty([16, 4, 512], dtype=torch.bfloat16),
    )
    with mock_cuda_unavailable():
        bound = cpu_bind(_patch_merge, args)
        config = dict(bound.config_spec.default_config())
        config.update(
            block_sizes=[8, 1],
            num_threads=[4, 1, 32],
            cute_vector_widths=widths,
            cute_lane_layouts=["blocked", "strided", "blocked"],
        )
        code = bound.to_code(helion.Config(**config))
    assert "_fuse_cache_0[" in code
    assert "_helion_affine_load" in code


def test_chunked_lanes_split_only_where_a_load_packs() -> None:
    # A chunked lane loop whose vectors read nothing the vectorizer packs
    # (here: a per-channel parameter, one address for every lane) keeps its
    # one loop over all lanes: the split is undone.
    source = """
for synthetic_lane_2 in cutlass.range_constexpr(16):
    indices_2 = reduction_lane_base_2 + cutlass.Int32(synthetic_lane_2 // 4 * 128 + synthetic_lane_2 % 4)
    acc = acc + w[0]
"""
    body = ast.parse(source).body
    originals = _split_chunked_lanes(body)
    assert len(originals) == 1
    split = ast.unparse(body[0])
    assert "for synthetic_lane_2_chunk in cutlass.range_constexpr(4):" in split
    assert "for synthetic_lane_2_v in cutlass.range_constexpr(4):" in split
    assert "synthetic_lane_2 = synthetic_lane_2_chunk * 4 + synthetic_lane_2_v" in split
    assert (
        "indices_2 = reduction_lane_base_2 + cutlass.Int32(synthetic_lane_2_chunk * 128)"
        " + cutlass.Int32(synthetic_lane_2_v)" in split
    )
    _unsplit_chunked_lanes(body, originals)
    assert ast.unparse(body[0]) == ast.unparse(ast.parse(source).body[0])


@pytest.mark.parametrize(
    ("mapping", "read"),
    [
        # Width and remainder disagree.
        ("base + cutlass.Int32(lane_x // 4 * 128 + lane_x % 2)", "w[0]"),
        # One vector only: a plain vector loop already.
        ("base + cutlass.Int32(lane_x // 16 * 128 + lane_x % 16)", "w[0]"),
        # The kernel already uses a name the split would bind.
        ("base + cutlass.Int32(lane_x // 4 * 128 + lane_x % 4)", "lane_x_v"),
    ],
)
def test_other_lane_mappings_are_not_split(mapping: str, read: str) -> None:
    mapping = mapping.replace("lane_x", "synthetic_lane_2")
    read = read.replace("lane_x", "synthetic_lane_2")
    source = f"""
for synthetic_lane_2 in cutlass.range_constexpr(16):
    indices_2 = {mapping}
    acc = acc + {read}
"""
    body = ast.parse(source).body
    assert _split_chunked_lanes(body) == {}
    assert ast.unparse(body[0]) == ast.unparse(ast.parse(source).body[0])


def test_mixed_layout_pure_load_loop_vectorizes_contiguous_input() -> None:
    """In a pure-load loop (no stores or appends), a non-contiguous read-only
    load stays scalar inside the fast arm while a contiguous load in the same
    loop still vectorizes, while divided copies still take priority over
    partial vectorization and impure pointer calls decline the whole loop."""
    source = """
def kernel(src, other):
    for tile_offset_1 in range(cutlass.Int32(0), cutlass.Int32(128), cutlass.Int32(32)):
        for lane_1 in range(4):
            lane_base_1 = tile_offset_1 + cutlass.Int32(lane_1) * 4
            for vec_lane_1 in cutlass.range_constexpr(4):
                indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)
                a = (src.iterator + cutlass.Int32(indices_1) * cutlass.Int32(src.layout.stride[0])).load()
                b = (other.iterator + cutlass.Int32(indices_1) * cutlass.Int32(other.layout.stride[0])).load()
                acc = acc + a * b
"""
    tree = ast.parse(source)
    fn = tree.body[0]
    assert isinstance(fn, ast.FunctionDef)
    rewriter = _Vectorizer(
        fn.body,
        strides={("src", 0): 1, ("other", 0): 58},
        alignments={"src": 16, "other": 4},
        dtypes={"src": "cutlass.Float32", "other": "cutlass.Float32"},
        disjoint={frozenset(("src", "other"))},
        constexpr={},
    )
    fn.body = rewriter.body(fn.body)
    assert rewriter.changed == 1
    out = ast.unparse(tree)
    assert out.count("cute.arch.load(src.iterator") == 1
    assert "cute.arch.load(other.iterator" not in out
    assert "(other.iterator +" in out and ".load()" in out

    # An impure call inline inside a declining load's pointer (directly or in a
    # nested make_ptr dtype arg) must decline the entire loop rather than
    # hoisting a packet of src ahead of the call.
    for bad_offset in (
        "cutlass.Int32(opaque(vec_lane_1))",
        "(cute.make_ptr(opaque(), cutlass.Int64(0), cute.AddressSpace.gmem) + vec_lane_1).toint()",
    ):
        impure = f"""
def kernel(src, other):
    for vec_lane_1 in cutlass.range_constexpr(4):
        b = (other.iterator + {bad_offset}).load()
        a = (src.iterator + cutlass.Int32(vec_lane_1) * cutlass.Int32(src.layout.stride[0])).load()
        acc = acc + a * b
"""
        impure_tree = ast.parse(impure)
        impure_fn = impure_tree.body[0]
        assert isinstance(impure_fn, ast.FunctionDef)
        impure_rw = _Vectorizer(
            impure_fn.body,
            strides={("src", 0): 1, ("other", 0): 1},
            alignments={"src": 16, "other": 16},
            dtypes={"src": "cutlass.Float32", "other": "cutlass.Float32"},
            disjoint={frozenset(("src", "other"))},
            constexpr={},
        )
        impure_rw.body(impure_fn.body)
        assert impure_rw.changed == 0

    # Strict divided-copy vectorization takes priority over partial pure-load
    # fallback so an operand whose % unpacks via divided still vectorizes too.
    mod_src = """
def kernel(src, other):
    for lane_1 in range(4):
        lane_base_1 = cutlass.Int32(lane_1) * 4
        for vec_lane_1 in cutlass.range_constexpr(4):
            indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)
            a = (src.iterator + cutlass.Int32(indices_1) * cutlass.Int32(src.layout.stride[0])).load()
            b = (other.iterator + cutlass.Int32(_cute_python_mod(cutlass.Int32(indices_1), cutlass.Int32(32))) * cutlass.Int32(other.layout.stride[0])).load()
            acc = acc + a * b
"""
    mod_tree = ast.parse(mod_src)
    mod_fn = mod_tree.body[0]
    assert isinstance(mod_fn, ast.FunctionDef)
    # Build a matching divided copy where _cute_python_mod(indices_1, 32) is
    # rewritten to _cute_python_mod(lane_base_1, 32) + vec_lane_1.
    inner_loop = mod_fn.body[0].body[1]
    assert isinstance(inner_loop, ast.For)
    divided_loop = ast.parse(
        ast.unparse(inner_loop).replace(
            "_cute_python_mod(cutlass.Int32(indices_1), cutlass.Int32(32))",
            "_cute_python_mod(cutlass.Int32(lane_base_1), cutlass.Int32(32)) + cutlass.Int32(vec_lane_1)",
        )
    ).body[0]
    assert isinstance(divided_loop, ast.For)
    mod_rw = _Vectorizer(
        mod_fn.body,
        strides={("src", 0): 1, ("other", 0): 1},
        alignments={"src": 16, "other": 16},
        dtypes={"src": "cutlass.Float32", "other": "cutlass.Float32"},
        disjoint={frozenset(("src", "other"))},
        constexpr={},
        divided={id(inner_loop): divided_loop},
    )
    mod_fn.body = mod_rw.body(mod_fn.body)
    assert mod_rw.changed == 1
    mod_out = ast.unparse(mod_tree)
    assert "cute.arch.load(src.iterator" in mod_out
    assert "cute.arch.load(other.iterator" in mod_out


@helion.kernel(static_shapes=True)
def _interleaved_stride2_paired_kernel(
    gu: torch.Tensor, bias: torch.Tensor, sorted_e: torch.Tensor
) -> torch.Tensor:
    slots = gu.size(0)
    groups = bias.size(0)
    inter = gu.size(1) // 2
    gu3 = gu.view(slots, inter, 2)
    bias3 = bias.view(groups, inter, 2)
    out = torch.empty([slots, inter], dtype=gu.dtype, device=gu.device)
    for tile_s, tile_i in hl.tile([slots, inter]):
        expert = torch.clamp(sorted_e[tile_s], max=groups - 1)
        hg = gu3[tile_s, tile_i, 0].to(torch.float32) + bias3[expert, tile_i, 0].to(
            torch.float32
        )
        hu = gu3[tile_s, tile_i, 1].to(torch.float32) + bias3[expert, tile_i, 1].to(
            torch.float32
        )
        out[tile_s, tile_i] = (hg * hu).to(gu.dtype)
    return out


@helion.kernel(static_shapes=True)
def _interleaved_stride2_unpaired_kernel(gu: torch.Tensor) -> torch.Tensor:
    slots = gu.size(0)
    inter = gu.size(1) // 2
    gu3 = gu.view(slots, inter, 2)
    out = torch.empty([slots, inter], dtype=gu.dtype, device=gu.device)
    for tile_s, tile_i in hl.tile([slots, inter]):
        out[tile_s, tile_i] = gu3[tile_s, tile_i, 0]
    return out


def test_interleaved_stride2_paired_loads_vectorize_and_unpaired_stays_scalar() -> None:
    """Exact even/odd stride-2 load pairs share one 2*W-element 16-byte packet
    load (including with clamped integer row indices); an unpaired stride-2
    load remains scalar to avoid reading unaccessed odd elements."""
    S, E, inter = 512, 32, 2880
    gu = torch.empty((S, 2 * inter), dtype=torch.bfloat16)
    bias = torch.empty((E, 2 * inter), dtype=torch.bfloat16)
    se = torch.empty((S,), dtype=torch.int64)
    bk = cpu_bind(_interleaved_stride2_paired_kernel, (gu, bias, se))
    cfg = next(
        c
        for _, c in ConfigGeneration(bk.config_spec).seed_flat_config_pairs()
        if c.config.get("block_sizes") == [1, 512]
    )
    src = bk.to_triton_code(cfg)
    assert src.count("_cute_load_v16b_if(") == 2
    assert "[2 * vec_lane_1]" in src
    assert "[2 * vec_lane_1 + 1]" in src

    bk_unpaired = cpu_bind(_interleaved_stride2_unpaired_kernel, (gu,))
    cfg_unpaired = next(
        c
        for _, c in ConfigGeneration(bk_unpaired.config_spec).seed_flat_config_pairs()
        if c.config.get("block_sizes") == [1, 512]
    )
    src_unpaired = bk_unpaired.to_triton_code(cfg_unpaired)
    assert "_cute_load_v16b" not in src_unpaired
    assert "_helion_affine_load" not in src_unpaired


def test_prefix_divisible_rejects_floor_division() -> None:
    """``prefix_divisible`` must never treat ``a // c`` as divisible by ``width``
    just because ``a`` and ``c`` are both divisible by ``width``."""
    v = _Vectorizer(
        body=[],
        dtypes={"src": "cutlass.Float32"},
        alignments={"src": 16},
        strides={},
        constexpr={},
        disjoint=frozenset(),
    )
    expr_8 = ast.parse("cutlass.Int32(x) * 16 // 16", mode="eval").body
    assert not v.prefix_divisible(expr_8, 8, {}, frozenset({"x"}))
    expr_4 = ast.parse("cutlass.Int32(start) * 4 // 4", mode="eval").body
    assert not v.prefix_divisible(expr_4, 4, {}, frozenset({"start"}))
    # Meanwhile plain multiplication by a multiple of width still proves divisible.
    expr_mul = ast.parse("cutlass.Int32(x) * 16", mode="eval").body
    assert v.prefix_divisible(expr_mul, 8, {}, frozenset({"x"}))


@pytest.mark.parametrize("start,length", [(0, 16), (0, 13), (4, 12), (1, 9)])
def test_interleaved_stride2_multipacket_model_values_and_counts(
    start: int, length: int
) -> None:
    """CPU pointer-model check for multi-packet interleaved stride-2 paired
    loads (width=4 fp32 -> 8-element span split into two 4-element 16-byte
    packets), verifying exact values and reduced load counts."""
    source = """
def kernel(src, out, tile_offset_1, length):
    for lane_1 in range(4):
        lane_base_1 = cutlass.Int32(tile_offset_1) + cutlass.Int32(lane_1) * 4
        for vec_lane_1 in cutlass.range_constexpr(4):
            idx = lane_base_1 + cutlass.Int32(vec_lane_1)
            mask = idx < length
            a = (src.iterator + cutlass.Int32(idx) * cutlass.Int32(src.layout.stride[0]) + cutlass.Int32(0)).load() if mask else cutlass.Float32(0)
            b = (src.iterator + cutlass.Int32(idx) * cutlass.Int32(src.layout.stride[0]) + cutlass.Int32(1)).load() if mask else cutlass.Float32(0)
            result = cutlass.Float32(a * 2.0 + b)
            if mask:
                (out.iterator + cutlass.Int32(idx)).store(result)
"""
    transformed, changed = _rewrite(source, strides={("src", 0): 2})
    assert changed == 1
    rendered = ast.unparse(transformed)
    assert "// 4" in rendered and "% 4" in rendered
    stats_before = dict.fromkeys(
        ("scalar_loads", "scalar_stores", "vector_loads", "vector_stores"), 0
    )
    stats_after = dict.fromkeys(
        ("scalar_loads", "scalar_stores", "vector_loads", "vector_stores"), 0
    )

    def _run(tree: ast.Module, stats: dict[str, int]) -> list[float]:
        data = [float(i) for i in range(80)]
        output = [-123.0] * 40
        src_t = _ModelTensor(
            iterator=_ModelPointer(data, stats), layout=SimpleNamespace(stride=(2,))
        )
        out_t = _ModelTensor(
            iterator=_ModelPointer(output, stats), layout=SimpleNamespace(stride=(1,))
        )
        ns = {
            "cutlass": SimpleNamespace(
                Int32=int,
                Int64=int,
                Float32=_ModelFloat32,
                Uint32=_ModelUint32,
                Boolean=bool,
                range_constexpr=range,
            ),
            "cute": SimpleNamespace(
                arch=SimpleNamespace(load=_model_vector_load),
                make_rmem_tensor=lambda size, dtype: [None] * size,
            ),
            "ir": SimpleNamespace(
                VectorType=SimpleNamespace(get=lambda shape, dtype: (shape, dtype))
            ),
            "_cute_store_u32_vec": _model_vector_store,
        }
        _ModelUint32.mlir_type = "i32"
        exec(compile(tree, "<stride2-check>", "exec"), ns)
        ns["kernel"](src_t, out_t, start, length)
        return output

    exp_out = _run(ast.parse(source), stats_before)
    act_out = _run(transformed, stats_after)
    assert act_out == exp_out
    active = max(0, min(length, start + 16) - start)
    assert stats_before["scalar_loads"] == 2 * active
    full_frags = active // 4 if start % 4 == 0 else 0
    # Each 4-lane fragment loads 2x 4-element fp32 packets instead of 8 scalar loads.
    assert stats_after["vector_loads"] == 2 * full_frags
    assert stats_after["vector_stores"] == full_frags
    assert stats_after["scalar_loads"] == 2 * (active - 4 * full_frags)
