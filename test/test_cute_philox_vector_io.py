from __future__ import annotations

import ast
import itertools
import operator
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import sympy
import torch

from test.test_cute_philox_stream import _f32
from test.test_cute_philox_stream import _interpret
from test.test_cute_philox_stream import _oracle
from test.test_cute_philox_stream import _program
from test.test_cute_philox_stream import _signed
from test.test_cute_philox_stream import cpu_only  # noqa: F401

import helion
from helion._compiler.ast_read_writes import ast_rename
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute import affine_vector_io
from helion._compiler.cute.affine_vector_io import _Vectorizer
from helion._compiler.cute.passes import pipeline
from helion._compiler.cute.passes.pipeline import _lower_philox_packets
from helion._compiler.cute.philox_packets import lower_philox_packets
from helion._compiler.cute.philox_stream import PACKET_ASM
from helion._compiler.cute.philox_stream import SCALAR_ASM
from helion._compiler.cute.philox_stream import SCALAR_CONSTRAINTS
from helion._compiler.device_function import Argument
from helion._compiler.device_function import ConstExprArg
from helion._compiler.device_function import TensorArg
from helion._testing import import_example
from helion._testing.cute_affine_vector_model import Float32 as _Float32
from helion._testing.cute_affine_vector_model import Pointer as _Pointer
from helion._testing.cute_affine_vector_model import Tensor as _Tensor
from helion._testing.cute_affine_vector_model import Uint32 as _Uint32
from helion._testing.cute_affine_vector_model import vector_load as _vector_load
from helion._testing.cute_affine_vector_model import vector_store as _vector_store
from helion._testing.cute_affine_vector_model import vectorizer_env

pytestmark = pytest.mark.cpu_only


def _source(width=4, predicate="index < length", extra=""):
    return f"""def kernel(src, out, seed, start, length, p, scale, other):
    for vec_lane_0 in cutlass.range_constexpr({width}):
        index = cutlass.Int32(start) + cutlass.Int32(vec_lane_0)
        mask = {predicate}
        value = (src.iterator + cutlass.Int32(index) * cutlass.Int32(src.layout.stride[0])).load() if mask else cutlass.Float32(0)
        offset = cutlass.Int64(index)
        random = _cute_inline_asm_elementwise((cutlass.Int64(seed), offset), asm={SCALAR_ASM!r}, constraints={SCALAR_CONSTRAINTS!r}, dtype=cutlass.Float32, is_pure=True)
        {extra or "unused = 0"}
        keep = operator.gt(random, p)
        result = cutlass.Float32(value * scale) if keep else cutlass.Float32(0)
        if mask:
            (out.iterator + cutlass.Int32(index) * cutlass.Int32(out.layout.stride[0])).store(result)
"""


def _rewrite(source, *, aligned=True, disjoint=True, stride=1):
    tree = ast.parse(source)
    changed = []
    names = itertools.count()

    def vectorize(loop, read, known):
        rewriter = _Vectorizer(
            [loop],
            strides={("src", 0): stride, ("out", 0): stride},
            alignments={"src": 16 if aligned else 1, "out": 16},
            dtypes={"src": "cutlass.Float32", "out": "cutlass.Float32"},
            tensor_ranks={"src": 1, "out": 1},
            disjoint={frozenset(("src", "out"))} if disjoint else set(),
            constexpr={},
            integer_parameters=known,
            register_accesses=frozenset({ast.dump(read, include_attributes=False)}),
        )
        result = rewriter.body([loop])
        changed.append(rewriter.changed)
        return result

    tree.body[0].body = lower_philox_packets(
        tree.body[0].body,
        seed_exprs={"cutlass.Int64(seed)"},
        integer_names={"start", "length"},
        new_name=lambda prefix: f"{prefix}_{next(names)}",
        vectorize_packet=vectorize,
    )
    return ast.fix_missing_locations(tree), sum(changed)


def test_generated_philox_callback_preserves_float_and_induction_kinds():
    def emitted(
        outer_offset: str | None = None,
        *,
        predicate_override: str | None = None,
        rebound: bool = False,
        renamed_formal: bool = False,
    ) -> bool:
        predicate = (
            "index < length and p * 0.5 < limit"
            if outer_offset is None
            else "j == 0 and index < length"
        )
        if predicate_override is not None:
            predicate = predicate_override
        source = _source(predicate=predicate).replace(
            "cutlass.Int32(start)", "cutlass.Int32(0)"
        )
        source = source.replace("scale, other):", "scale, other, enabled, limit):")
        if outer_offset is not None:
            # Spell the base as a product of small constants, which the
            # affine parser recognizes before checking Python representability.
            source = source.replace(
                "cutlass.Int32(index) * cutlass.Int32(src.layout.stride[0])",
                f"(cutlass.Int32({outer_offset}) + cutlass.Int32(index)) * cutlass.Int32(src.layout.stride[0])",
            )
        if rebound:
            carried = "start" if renamed_formal else "d"
            source = source.replace(
                "cutlass.Int32(index) * cutlass.Int32(src.layout.stride[0])",
                f"cutlass.Int32({carried} + cutlass.Int32(index)) * cutlass.Int32(src.layout.stride[0])",
            )
        function = ast.parse(source).body[0]
        assert isinstance(function, ast.FunctionDef)
        if outer_offset is not None or rebound:
            outer = ast.parse("for j in cutlass.range_constexpr(2): pass").body[0]
            assert isinstance(outer, ast.For)
            outer.body, function.body = function.body, [outer]
            if rebound:
                if not renamed_formal:
                    function.body.insert(0, ast.parse("d = 0").body[0])
                target = "next_start" if renamed_formal else "d"
                assignment = ast.parse(f"{target} = scale").body[0]
                assert isinstance(assignment, ast.Assign)
                if renamed_formal:
                    # Compiler-created lvalues can have Load context before
                    # the final module is unparsed.
                    assert isinstance(assignment.targets[0], ast.Name)
                    assignment.targets[0].ctx = ast.Load()
                outer.body.append(assignment)
        args: list[Argument] = [
            TensorArg(name, torch.empty(16), None) for name in ("src", "out")
        ]
        args.extend(Argument(a.arg) for a in function.args.args[2:-2])
        args.extend((ConstExprArg("enabled", "False"), ConstExprArg("limit", "limit")))
        count = itertools.count()
        renames = {"next_start": "start"} if renamed_formal else {}
        fn = SimpleNamespace(
            arguments=args,
            _expr_args={sympy.Symbol("start", integer=True): Argument("start")},
            _variable_renames={name: [target] for name, target in renames.items()},
            proven_tensor_stride_values=lambda: {("src", 0): 1, ("out", 0): 1},
            proven_disjoint_tensor_pairs=lambda: {frozenset({"src", "out"})},
            unique_name=lambda s: f"{s}_{next(count)}",
            cute_state=SimpleNamespace(
                explicit_rng_seed_exprs={"cutlass.Int64(seed)"},
                element_packet_policies={},
                lanes=SimpleNamespace(uneven_tiles={}),
            ),
            codegen=SimpleNamespace(module_statements=[]),
        )
        env = vectorizer_env()
        state = SimpleNamespace(
            fn=fn,
            kernel_body=function.body,
            ctx=SimpleNamespace(
                config={},
                constexpr_values={},
                rename_groups=renames,
                float_scalar_names=frozenset({"limit", "p", "scale"}),
                env=env,
            ),
        )
        # (The lowering asks the binding which tensors the wrapper may have
        # moved and whether an AOT bundle may hold the code: neither here.)
        with (
            patch.object(CompileEnvironment, "current", return_value=env),
            patch.object(affine_vector_io, "_moved_tensors", return_value=frozenset()),
            patch.object(
                pipeline, "_unversioned_aot_holds_the_code", return_value=False
            ),
        ):
            _lower_philox_packets(state)
        text = ast.unparse(
            ast.fix_missing_locations(
                ast.Module(body=state.kernel_body, type_ignores=[])
            )
        )
        assert "philox_lanes" in text
        return "_helion_affine_load" in text

    assert emitted(None)
    assert emitted("j * 4")
    assert not emitted("j * 1073741824 * 1073741824 * 16")
    assert not emitted("j << 64")
    assert emitted(
        predicate_override="enabled and cutlass.Float32(p) >= 0 and index < length"
    )
    assert not emitted(
        predicate_override="enabled and cutlass.Float32(+p) >= 0 and index < length"
    )
    # With d = -0.5 the element offsets truncate to [0, 0, 1, 2].
    # The later write in the enclosing loop invalidates consecutive lanes.
    assert not emitted(predicate_override="index < length", rebound=True)
    assert not emitted(
        predicate_override="index < length", rebound=True, renamed_formal=True
    )


def _run(tree, *, start=0, length=4, seed=123, p=0.25, scale=4 / 3, stride=1):
    stats = dict.fromkeys(
        (
            "scalar_loads",
            "scalar_stores",
            "vector_loads",
            "vector_stores",
            "packet",
            "scalar",
        ),
        0,
    )
    data = [float(index - 11) for index in range(64)]
    output = [-123.0] * 64

    def asm(args, **kwargs):
        packet = kwargs["asm"] == PACKET_ASM
        stats["packet" if packet else "scalar"] += 1
        values = _interpret(_program(kwargs["asm"]), *args, 4 if packet else 1)
        return values if packet else values[0]

    namespace = {
        "operator": operator,
        "cutlass": SimpleNamespace(
            Int32=lambda value: _signed(int(value), 32),
            Int64=lambda value: _signed(int(value), 64),
            Float32=_Float32,
            Uint32=_Uint32,
            range_constexpr=range,
        ),
        "cute": SimpleNamespace(arch=SimpleNamespace(load=_vector_load)),
        "ir": SimpleNamespace(
            VectorType=SimpleNamespace(get=lambda shape, dtype: (shape, dtype))
        ),
        "_cute_store_u32_vec": _vector_store,
        "_cute_inline_asm_elementwise": asm,
    }
    _Uint32.mlir_type = "i32"
    exec(compile(tree, "<philox-vector-proof>", "exec"), namespace)
    src = _Tensor(
        iterator=_Pointer(data, stats), layout=SimpleNamespace(stride=(stride,))
    )
    out = _Tensor(
        iterator=_Pointer(output, stats), layout=SimpleNamespace(stride=(stride,))
    )
    namespace["kernel"](src, out, seed, start, length, p, scale, [2])
    # The imported pointer fixture stores Python floats. Model the actual
    # FP32 output storage on both paths; this corpus never rereads the output.
    return [_f32(value) for value in output], stats


@pytest.mark.parametrize(
    "renamed,generated_target", [(False, False), (True, False), (True, True)]
)
def test_loop_carried_fractional_offset_uses_the_scalar_philox_counters(
    renamed, generated_target
):
    source = _source().replace("cutlass.Int32(start)", "cutlass.Int32(0)")
    source = source.replace(
        "offset = cutlass.Int64(index)",
        "offset = cutlass.Int64(start + cutlass.Int32(vec_lane_0))",
    ).replace(
        "result = cutlass.Float32(value * scale) if keep else cutlass.Float32(0)",
        "result = random",
    )
    tree = ast.parse(source)
    function = tree.body[0]
    assert isinstance(function, ast.FunctionDef)
    outer = ast.parse("for step in cutlass.range_constexpr(2): pass").body[0]
    assert isinstance(outer, ast.For)
    target = "next_start" if renamed else "start"
    renames = {target: "start"}
    assignment = ast.parse(f"{target} = scale").body[0]
    assert isinstance(assignment, ast.Assign)
    if generated_target:
        assert isinstance(assignment.targets[0], ast.Name)
        assignment.targets[0].ctx = ast.Load()
    outer.body = [*function.body, assignment]
    ids = itertools.count()
    function.body = lower_philox_packets(
        [outer],
        seed_exprs={"cutlass.Int64(seed)"},
        integer_names={"start", "length"},
        rename_groups=renames,
        new_name=lambda prefix: f"{prefix}_{next(ids)}",
    )
    # The first iteration starts at zero. The second starts at -0.5:
    # converting each lane's counter to Int64 repeats counter zero.
    tree = ast_rename(tree, renames)
    result, stats = _run(
        ast.parse(ast.unparse(ast.fix_missing_locations(tree))), start=0, scale=-0.5
    )
    assert result[:4] == [_oracle(123, i) for i in (0, 0, 1, 2)]
    assert stats["scalar"] == 8 and stats["packet"] == 0


@pytest.mark.parametrize("write", ["counter alias", "lane", "lane alias"])
def test_philox_preserves_inner_rebindings_before_tuple_extraction(write):
    source = _source().replace(
        "result = cutlass.Float32(value * scale) if keep else cutlass.Float32(0)",
        "result = random",
    )
    if write == "counter alias":
        renames = {"next_base": "base"}
        counter_lines = [
            "base = 0",
            "next_base = 4",
            "offset = cutlass.Int64(base + vec_lane_0)",
        ]
        counters = range(4, 8)
    else:
        renames = {"next_lane": "vec_lane_0"} if write == "lane alias" else {}
        target = "next_lane" if renames else "vec_lane_0"
        counter_lines = ["offset = cutlass.Int64(index)", f"{target} = vec_lane_0 + 4"]
        counters = range(4)
    tree = ast.parse(
        source.replace(
            "offset = cutlass.Int64(index)", "\n        ".join(counter_lines)
        )
    )
    fn = tree.body[0]
    assert isinstance(fn, ast.FunctionDef)
    ids = itertools.count()
    fn.body = lower_philox_packets(
        fn.body,
        seed_exprs={"cutlass.Int64(seed)"},
        integer_names={"start", "length"},
        rename_groups=renames,
        new_name=lambda prefix: f"{prefix}_{next(ids)}",
    )
    tree = ast_rename(tree, renames)
    result, _stats = _run(ast.fix_missing_locations(tree))
    assert result[:4] == [_oracle(123, i) for i in counters]


@pytest.mark.parametrize("width", (4, 8))
def test_packet_vector_memory_and_exact_new_stream_with_tail_and_probability(width):
    source = _source(width)
    tree, changed = _rewrite(source)
    assert changed == 1
    for start in (0, 1, 4):
        for length in (0, 1, 3, 4, 5, 7, 8, 13):
            for seed in (123, -(2**63)):
                for p, scale in ((0.25, 4 / 3), (0.0, 1.0), (0.75, 4.0)):
                    args = {
                        "start": start,
                        "length": length,
                        "seed": seed,
                        "p": p,
                        "scale": scale,
                    }
                    expected, _ = _run(ast.parse(source), **args)
                    actual, stats = _run(tree, **args)
                    assert actual == expected
                    for i in range(start, min(start + width, length)):
                        assert actual[i] == (
                            _f32((i - 11) * scale) if _oracle(seed, i) > p else 0.0
                        )
                    vectors = (width // 4) * int(
                        start % width == 0 and start + width <= length
                    )
                    assert stats["vector_loads"] == stats["vector_stores"] == vectors
                    assert stats["packet"] == (width // 4 if start % 4 == 0 else 0)


@pytest.mark.parametrize(
    "predicate", ("index < length and index != 2", "index < length and index % 4 != 1")
)
def test_packet_hole_masks_do_not_speculate_vector_memory(predicate):
    source = _source(predicate=predicate)
    tree, changed = _rewrite(source)
    assert changed == 1
    expected, _ = _run(ast.parse(source))
    actual, stats = _run(tree)
    assert actual == expected
    assert stats["packet"] == 1 and stats["vector_loads"] == stats["vector_stores"] == 0


@pytest.mark.parametrize(
    "options", ({"aligned": False}, {"disjoint": False}, {"stride": 2})
)
def test_unproved_memory_keeps_packet_but_scalar_io(options):
    source = _source()
    tree, changed = _rewrite(source, **options)
    assert changed == 0
    args = {"stride": options.get("stride", 1)}
    expected, _ = _run(ast.parse(source), **args)
    actual, stats = _run(tree, **args)
    assert actual == expected
    assert stats["packet"] == 1 and stats["scalar_loads"] == stats["scalar_stores"] == 4


@pytest.mark.parametrize(
    "extra",
    (
        "unknown = other[0]",
        "unknown = observer(value)",
        "unknown = _cute_inline_asm_elementwise((value,), asm='opaque', constraints='=f,f', dtype=cutlass.Float32, is_pure=True)",
    ),
)
def test_packet_tuple_grant_does_not_allow_other_reads_or_calls(extra):
    tree, changed = _rewrite(_source(extra=extra))
    assert "philox_packet" in ast.unparse(tree)
    assert changed == 0 and "cute.arch.load" not in ast.unparse(tree)


@pytest.mark.parametrize(
    "geometry", ((1024, 128, 4), (512, 128, 4), (1024, 256, 4), (1024, 128, 8))
)
@pytest.mark.usefixtures("cpu_only")
def test_original_dynamic_cpu_emission_composes_packet_and_vector_io(geometry):
    low_mem_dropout = import_example("low_mem_dropout").low_mem_dropout

    block, threads, width = geometry
    bound = helion.kernel(
        low_mem_dropout.fn,
        backend="cute",
        static_shapes=False,
        cute_rng_stream="philox4",
    )._bind_isolated((0.25, torch.empty(1025), -(2**63)))
    config = helion.Config(
        block_sizes=[block],
        num_threads=[threads],
        cute_vector_widths=[width],
        cute_lane_layouts=["blocked"],
        cute_rng_packet=True,
    )
    source = bound.to_code(config)
    assert "cute.arch.load(" in source and "_cute_store_u32_vec(" in source
    assert "philox_packet_" in source and "cutlass.Int64(seed)" in source
    assert "_cute_stage_explicit_seed" not in source
    assert SCALAR_ASM in [
        node.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    expected_config = dict(config.config)
    bound.config_spec.normalize(config)
    assert config.config == expected_config | {"cute_proven_bounds": False}
