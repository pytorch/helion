from __future__ import annotations

import ast
from functools import cache
import itertools
import math
from types import CodeType
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import Mock
from unittest.mock import patch

import numpy as np
import pytest
import torch

import helion
from helion._compiler.cute.cluster_online_pair import fuse_cluster_online_pair
from helion._compiler.cute.duplicate_reduction_carries import (
    eliminate_duplicate_cluster_maxima,
)
from helion._compiler.cute.hoist_warp_reduce import validate_cluster_reduce_placement
from helion._compiler.tile_strategy import NDTileStrategy
from helion._testing import cpu_render_target
from helion._testing.cute_cluster_pair_kernels import softmax_shifted_by_max_of_negated
from helion._testing.cute_cluster_pair_kernels import softmax_two_pass_kernel
from helion._testing.cute_cluster_pair_kernels import (
    softmax_with_scalar_from_write_sweep,
)
from helion._testing.cute_cluster_pair_kernels import (
    softmax_with_scale_rebound_between_sweeps,
)
from helion.language._decorators import is_api_func
from helion.language.tile_ops import tile_begin

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion._compiler.inductor_lowering import CodegenState


@pytest.fixture(autouse=True)
def _cpu_only() -> Iterator[None]:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        assert is_api_func(tile_begin)
        assert callable(tile_begin._codegen["cute"])
        yield


def _emit_tile_begin(state: CodegenState) -> ast.expr:
    assert is_api_func(tile_begin)
    expression = tile_begin._codegen["cute"](state)
    assert isinstance(expression, ast.expr)
    return expression


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("active_loop", [False, True])
def test_nd_begin_uses_authoritative_offset_for_integer_lane_layouts(
    width: int, active_loop: bool
) -> None:
    # Exercise the real ND accessors without constructing a compiler/GPU state.
    # The lowering must not request a lane index solely to recover its boundary.
    strategy = object.__new__(NDTileStrategy)
    strategy.block_ids = [7]
    strategy.offset_vars = {7: "logical_begin"}
    strategy.index_vars = {7: "logical_index"}
    context = SimpleNamespace(strategy=strategy, block_thread_axes={7: 0})
    codegen = SimpleNamespace(
        active_device_loops={7: [context]} if active_loop else {},
        current_grid_state=context,
        index_var=Mock(side_effect=AssertionError("unused lane-index dependency")),
    )
    state = cast(
        "CodegenState", SimpleNamespace(codegen=codegen, proxy_arg=lambda _: 7)
    )
    with patch(
        "helion._compiler.cute.tile_ops._disable_flatten_get_tile", return_value=7
    ):
        expression = _emit_tile_begin(state)
    assert isinstance(expression, ast.expr)
    assert ast.unparse(expression) == "logical_begin"
    after = compile(
        ast.fix_missing_locations(ast.Expression(expression)), "<ND begin>", "eval"
    )
    before = compile(
        "logical_index - (logical_index - logical_begin)", "<old begin>", "eval"
    )
    dtype = np.int32 if width == 32 else np.int64

    def integer(value: int):
        return dtype((value + (1 << (width - 1))) % (1 << width) - (1 << (width - 1)))

    for layout, vector, cluster in itertools.product(
        ("blocked", "strided"), (1, 2, 8), (1, 2, 4)
    ):
        for offset in (0, 5, -7, (1 << (width - 1)) - 64, -(1 << (width - 1)) + 64):
            for cta, lane, element in itertools.product(
                range(cluster), range(32), range(vector)
            ):
                local = cta * 256 + (
                    lane * vector + element
                    if layout == "blocked"
                    else lane + element * 32
                )
                namespace = {
                    "logical_begin": integer(offset),
                    "logical_index": integer(offset + local),
                }
                with np.errstate(over="ignore"):
                    expected = eval(before, namespace)
                    actual = eval(after, namespace)
                assert actual == expected == integer(offset)
                assert type(actual) is dtype


@pytest.mark.parametrize("thread_axis", [None, 0, 2])
def test_non_nd_begin_retains_coordinate_subtraction(thread_axis: int | None) -> None:
    axes = {} if thread_axis is None else {7: thread_axis}
    codegen = SimpleNamespace(
        active_device_loops={},
        current_grid_state=SimpleNamespace(
            strategy=SimpleNamespace(tile_begin_var=lambda _: "fallback_offset"),
            block_thread_axes=axes,
        ),
        index_var=lambda _: "global_index",
        offset_var=lambda _: "per_element_offset",
        lift=Mock(side_effect=lambda value, **kwargs: value),
    )
    state = cast(
        "CodegenState", SimpleNamespace(codegen=codegen, proxy_arg=lambda _: 7)
    )
    with (
        patch(
            "helion._compiler.cute.tile_ops._disable_flatten_get_tile", return_value=7
        ),
        patch(
            "helion._compiler.cute.cute_reshape._grid_local_coord_expr",
            return_value="local_coordinate",
        ) as local,
    ):
        expression = _emit_tile_begin(state)
    if thread_axis is None:
        assert ast.unparse(expression) == "fallback_offset"
        local.assert_not_called()
        codegen.lift.assert_not_called()
    else:
        assert ast.unparse(expression) == "global_index - local_coordinate"
        local.assert_called_once_with(codegen, 7, thread_axis)
        assert codegen.lift.call_args.kwargs == {"dce": True, "prefix": "tile_begin"}


_DUPLICATE = """
buffer0 = cute.arch.alloc_smem(cutlass.Float32, 2)
barrier0 = cute.arch.alloc_smem(cutlass.Int64, 1)
if cutlass.Int32(cute.arch.thread_idx()[0]) == 0:
    cute.arch.mbarrier_init(barrier0, 1)
buffer1 = cute.arch.alloc_smem(cutlass.Float32, 2)
barrier1 = cute.arch.alloc_smem(cutlass.Int64, 1)
if cutlass.Int32(cute.arch.thread_idx()[0]) == 0:
    cute.arch.mbarrier_init(barrier1, 1)
maximum = cutlass.Float32(float('-inf'))
first = cutlass.Float32(float('-inf'))
for offset in range(cutlass.Int32(0), cutlass.Int32(N), cutlass.Int32(BLOCK)):
    acc0 = cutlass.Float32(float('-inf'))
    acc1 = cutlass.Float32(float('-inf'))
    for lane in range(2):
        packet = cute.arch.load(lane, ir.VectorType.get([4], cutlass.Float32.mlir_type))
        for v in cutlass.range_constexpr(4):
            value = cutlass.Float32(packet[v])
            acc0 = cute.arch.fmax(acc0, cutlass.Float32(value))
        first_tile = offset == 0
        predicate = cutlass.Boolean(first_tile)
        for v in cutlass.range_constexpr(4):
            value = cutlass.Float32(packet[v])
            selected = cutlass.Float32(value) if predicate else cutlass.Float32(float('-inf'))
            acc1 = cute.arch.fmax(acc1, cutlass.Float32(selected))
    lane0 = cutlass.Int32(cute.arch.thread_idx()[0])
    lane1 = cutlass.Int32(cute.arch.thread_idx()[0])
    r0 = _cute_grouped_reduce_cluster(acc0, 'max', cutlass.Float32(float('-inf')), lane0, buffer0, barrier0, group_span=32, cluster_n=2)
    typed0 = cutlass.Float32(r0)
    copy0 = maximum
    maximum = cute.math.max(cutlass.Float32(copy0), cutlass.Float32(typed0), propagate_nan=True)
    r1 = _cute_grouped_reduce_cluster(acc1, 'max', cutlass.Float32(float('-inf')), lane1, buffer1, barrier1, group_span=32, cluster_n=2)
    typed1 = cutlass.Float32(r1)
    copy1 = first
    first = cute.math.max(cutlass.Float32(copy1), cutlass.Float32(typed1), propagate_nan=True)
observe(maximum, first)
"""


def _eliminate(
    source: str, constants: dict[str, int] | None = None
) -> tuple[list[ast.stmt], list[ast.stmt]]:
    tree = ast.parse(source)
    before = ast.parse(ast.unparse(tree)).body
    return before, eliminate_duplicate_cluster_maxima(
        tree.body, {"N": 8, "BLOCK": 8} if constants is None else constants, {}
    )


def _execute(
    body: list[ast.stmt], values: np.ndarray
) -> tuple[tuple[np.float32, np.float32], int]:
    calls = 0
    result = []

    def collective(value, _op, _identity, _lane, _buffer, _barrier, **_keywords):
        nonlocal calls
        calls += 1
        return value

    def maximum(left, right, *, propagate_nan):
        assert propagate_nan
        return np.maximum(left, right)

    class Float32:
        mlir_type = "float32"

        def __call__(self, value):
            return np.float32(value)

    namespace = {
        "N": 8,
        "BLOCK": 8,
        "cutlass": SimpleNamespace(
            Float32=Float32(),
            Int32=int,
            Int64=int,
            Boolean=bool,
            range_constexpr=range,
        ),
        "cute": SimpleNamespace(
            arch=SimpleNamespace(
                alloc_smem=lambda _dtype, size: np.empty(size),
                mbarrier_init=lambda _barrier, _count: None,
                thread_idx=lambda: (0, 0, 0),
                load=lambda lane, _dtype: values[lane],
                fmax=np.fmax,
            ),
            math=SimpleNamespace(max=maximum),
        ),
        "ir": SimpleNamespace(VectorType=SimpleNamespace(get=lambda *args: args)),
        "_cute_grouped_reduce_cluster": collective,
        "observe": lambda *args: result.append(args),
    }
    exec(
        compile(ast.fix_missing_locations(ast.Module(body, [])), "<fold>", "exec"),
        namespace,
    )
    assert len(result) == 1
    return result[0], calls


@pytest.mark.parametrize("integer_type", ["Int32", "Int64"])
def test_one_trip_duplicate_reduction_preserves_ieee_values_and_private_ownership(
    integer_type: str,
) -> None:
    source = _DUPLICATE.replace(
        "cutlass.Int32(0), cutlass.Int32(N), cutlass.Int32(BLOCK)",
        f"cutlass.{integer_type}(0), cutlass.{integer_type}(N), cutlass.{integer_type}(BLOCK)",
    )
    before, after = _eliminate(source)
    assert (
        ast.unparse(ast.Module(after, [])).count("_cute_grouped_reduce_cluster(") == 1
    )
    assert "buffer1" not in ast.unparse(ast.Module(after, []))
    assert "barrier1" not in ast.unparse(ast.Module(after, []))
    patterns = (-math.inf, -1.0, -0.0, 0.0, 1.0, math.inf, math.nan)
    for row in itertools.product(patterns, repeat=3):
        values = np.asarray(
            [*row, -math.inf, *row, -math.inf], dtype=np.float32
        ).reshape(2, 4)
        expected, original_calls = _execute(before, values)
        actual, calls = _execute(after, values)
        np.testing.assert_array_equal(actual, expected)
        assert original_calls == 2 and calls == 1


@pytest.mark.parametrize(
    "old,new",
    [
        ("cutlass.Int32(N)", "cutlass.Int32(N * 2)"),
        ("cutlass.Int32(N)", "cutlass.Float32(N)"),
        ("cutlass.Int32(0), cutlass.Int32(N)", "cutlass.Int32(8), cutlass.Int32(16)"),
        ("first_tile = offset == 0", "first_tile = offset == 8"),
        ("first_tile = offset == 0", "first_tile = lane == 0"),
        ("first_tile = offset == 0", "first_tile = external_predicate()"),
        ("first = cutlass.Float32(float('-inf'))", "first = cutlass.Float32(0)"),
        ("acc1 = cutlass.Float32(float('-inf'))", "acc1 = cutlass.Float32(0)"),
        ("selected = cutlass.Float32(value)", "selected = cutlass.Float16(value)"),
        ("first_tile = offset == 0", "packet[0] = 3\n        first_tile = offset == 0"),
        (
            "first_tile = offset == 0",
            "external_effect()\n        first_tile = offset == 0",
        ),
        (
            "first_tile = offset == 0",
            "other_packet = cute.arch.load(lane, ir.VectorType.get([4], cutlass.Float32.mlir_type))\n        first_tile = offset == 0",
        ),
        (
            "acc1 = cute.arch.fmax(acc1, cutlass.Float32(selected))",
            "acc1 = cute.arch.fmax(acc1, cutlass.Float32(selected))\n            acc1 = acc1 + 1",
        ),
        (
            "typed1 = cutlass.Float32(r1)",
            "external_effect(r1)\n    typed1 = cutlass.Float32(r1)",
        ),
        ("observe(maximum, first)", "first = 0\nobserve(maximum, first)"),
        ("observe(maximum, first)", "observe(barrier1, first)"),
        (
            "lane1 = cutlass.Int32(cute.arch.thread_idx()[0])",
            "lane1 = cutlass.Int32(cute.arch.thread_idx()[1])",
        ),
        ("buffer1, barrier1, group_span=32", "buffer1, barrier1, group_span=16"),
        (
            "cute.arch.mbarrier_init(barrier1, 1)",
            "external_effect()\n    cute.arch.mbarrier_init(barrier1, 1)",
        ),
        ("range(2)", "range(2, unexpected=side_effect())"),
        ("range_constexpr(4)", "range_constexpr(4, 9)"),
        ("range_constexpr(4)", "range_constexpr(4, unroll=side_effect())"),
        ("range(2)", "range(True)"),
        ("cute.arch.load(lane,", "cute.arch.load(side_effect(lane),"),
        (
            "group_span=32, cluster_n=2",
            "group_span=32, cluster_n=2, ignored=side_effect()",
        ),
        ("cutlass.Float32, 2)", "cutlass.Float32, side_effect())"),
        (
            "cute.arch.mbarrier_init(barrier1, 1)",
            "cute.arch.mbarrier_init(barrier1, side_effect())",
        ),
        ("first_tile = offset == 0", "offset = 0\n        first_tile = offset == 0"),
        ("first_tile = offset == 0", "lane = 0\n        first_tile = offset == 0"),
        (
            "typed1 = cutlass.Float32(r1)",
            "typed1 = cutlass.Float32(r1)\n    typed1 = cutlass.Float32(typed1)",
        ),
    ],
)
def test_duplicate_proof_declines_unknown_or_observable_cases(
    old: str, new: str
) -> None:
    source = _DUPLICATE.replace(old, new)
    if "other_packet" in source:
        # Only the second fold uses the new load, despite the identical address.
        start = source.index("other_packet")
        source = source[:start] + source[start:].replace("packet[v]", "other_packet[v]")
    before, after = _eliminate(source)
    assert ast.dump(ast.Module(after, []), include_attributes=False) == ast.dump(
        ast.Module(before, []), include_attributes=False
    )


@pytest.mark.parametrize(
    "constants",
    [
        {"BLOCK": 8},
        {"N": 0, "BLOCK": 8},
        {"N": 16, "BLOCK": 8},
        {"N": 2**32 + 8, "BLOCK": 2**32 + 8},
    ],
)
def test_trip_proof_requires_exactly_one_positive_iteration(
    constants: dict[str, int],
) -> None:
    before, after = _eliminate(_DUPLICATE, constants)
    assert ast.dump(ast.Module(after, [])) == ast.dump(ast.Module(before, []))


def test_scalar_alias_captures_value_before_an_overwrite() -> None:
    source = _DUPLICATE.replace(
        "acc0 = cute.arch.fmax(acc0, cutlass.Float32(value))",
        "captured = value\n            value = cutlass.Float32(0)\n"
        "            acc0 = cute.arch.fmax(acc0, cutlass.Float32(captured))",
    ).replace("selected = cutlass.Float32(value)", "selected = cutlass.Float32(0)")
    before, after = _eliminate(source)
    assert ast.dump(ast.Module(after, [])) == ast.dump(ast.Module(before, []))
    output, calls = _execute(after, np.arange(8, dtype=np.float32).reshape(2, 4))
    assert output == (7, 0) and calls == 2


def test_last_lane_vector_cannot_replace_the_complete_iteration_domain() -> None:
    source = _DUPLICATE.replace(
        "        first_tile = offset == 0",
        "    for lane in range(2):\n        first_tile = offset == 0",
    )
    before, after = _eliminate(source)
    assert ast.dump(ast.Module(after, [])) == ast.dump(ast.Module(before, []))
    values = np.asarray([[9, 0, 0, 0], [1, 0, 0, 0]], dtype=np.float32)
    output, calls = _execute(after, values)
    assert output == (9, 1) and calls == 2


def test_parent_initializers_do_not_prove_loop_carried_scalar_inputs() -> None:
    source = _DUPLICATE.replace(
        "    for lane in range(2):",
        "    previous0 = cutlass.Float32(0)\n"
        "    previous1 = cutlass.Float32(0)\n"
        "    for lane in range(2):",
    )
    first_value = "value = cutlass.Float32(packet[v])"
    source = source.replace(first_value, "value = cutlass.Float32(previous0)", 1)
    source = source.replace(first_value, "value = cutlass.Float32(previous1)", 1)
    source = source.replace(
        "    lane0 =",
        "        previous0 = cutlass.Float32(packet[0])\n"
        "        previous1 = cutlass.Float32(packet[1])\n"
        "    lane0 =",
    )
    before, after = _eliminate(source)
    assert ast.dump(ast.Module(after, [])) == ast.dump(ast.Module(before, []))
    values = np.asarray([[9, 1, 0, 0], [0, 0, 0, 0]], dtype=np.float32)
    output, calls = _execute(after, values)
    assert output == (9, 1) and calls == 2


def test_future_scalar_rename_alias_keeps_original_collectives() -> None:
    tree = ast.parse(_DUPLICATE.replace("selected =", "renamed_value ="))
    before = ast.dump(tree)
    after = eliminate_duplicate_cluster_maxima(
        tree.body, {"N": 8, "BLOCK": 8}, {"renamed_value": "value", "selected": "value"}
    )
    assert ast.dump(ast.Module(after, [])) == before


def test_local_write_shadows_an_enclosing_constexpr_fact() -> None:
    source = _DUPLICATE.replace(
        "    for lane in range(2):",
        "    shadow = cutlass.Float32(9)\n    for lane in range(2):",
    ).replace(
        "value = cutlass.Float32(packet[v])", "value = cutlass.Float32(shadow)", 1
    )
    source = source.replace(
        "selected = cutlass.Float32(value)", "selected = cutlass.Float32(0)"
    )
    before, after = _eliminate(source, {"N": 8, "BLOCK": 8, "shadow": 0})
    assert ast.dump(ast.Module(after, [])) == ast.dump(ast.Module(before, []))
    output, calls = _execute(after, np.zeros((2, 4), dtype=np.float32))
    assert output == (9, 0) and calls == 2


def test_iteration_placeholders_are_fresh_for_existing_names() -> None:
    tree = ast.parse(_DUPLICATE)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "v":
            node.id = "_iteration_0"
    before, after = _eliminate(ast.unparse(tree))
    values = np.arange(8, dtype=np.float32).reshape(2, 4)
    assert _execute(before, values) == ((7, 7), 2)
    assert _execute(after, values) == ((7, 7), 1)


def test_duplicate_proof_preserves_backend_loop_metadata() -> None:
    tree = ast.parse(_DUPLICATE)
    loops = [node for node in ast.walk(tree) if isinstance(node, ast.For)]
    for loop in loops:
        # pyrefly: ignore [missing-attribute]
        loop._helion_test_metadata = object()
    # pyrefly: ignore [missing-attribute]
    tokens = {id(loop): loop._helion_test_metadata for loop in loops}
    after = eliminate_duplicate_cluster_maxima(tree.body, {"N": 8, "BLOCK": 8}, {})
    assert after is not tree.body
    for node in ast.walk(ast.Module(after, [])):
        if isinstance(node, ast.For):
            # pyrefly: ignore [missing-attribute]
            assert node._helion_test_metadata is tokens[id(node)]


@cache
def _cluster_source(
    dtype: torch.dtype, columns: int, cluster: int, *, fast_math: bool = True
) -> str:
    # The packed pair caches and rescales exponentials under fast_math.
    kernel = helion.kernel(
        softmax_two_pass_kernel.fn,
        backend="cute",
        static_shapes=True,
        fast_math=fast_math,
    )
    return kernel._bind_isolated((torch.empty(32, columns, dtype=dtype),)).to_code(
        helion.Config(
            block_sizes=[1, columns],
            num_threads=[0, 256],
            cute_vector_widths=[1, 8],
            cute_lane_layouts=["blocked", "strided"],
            cute_cluster_n=cluster,
        )
    )


@pytest.mark.parametrize(
    "dtype,columns,cluster", [(torch.bfloat16, 32768, 2), (torch.float16, 65536, 4)]
)
def test_static_cluster_keeps_one_exchange_with_global_first_tile_poison(
    dtype: torch.dtype, columns: int, cluster: int
) -> None:
    code = _cluster_source(dtype, columns, cluster)
    assert code.count("_cute_grouped_reduce_cluster_online_pair(") == 1
    assert "_cute_grouped_reduce_cluster(" not in code
    assert "_helion_first_tile_max" not in code
    assert "_pair_negative_inf_0" in code
    tree = ast.parse(code)
    kernel_body = next(
        node.body
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and any(
            ast.unparse(decorator) == "cute.kernel" for decorator in node.decorator_list
        )
    )
    validate_cluster_reduce_placement(kernel_body, {"_BLOCK_SIZE_1": columns})
    pair_index = code.index("mi = _pair_gmax_0")
    poison_index = code.index("operator.eq(mi,", pair_index)
    assert poison_index > pair_index
    assert f"cluster_n={cluster}, scale=1.4426950408889634, fastmath=True)" in code


def test_default_settings_pair_with_exact_exponentials() -> None:
    """Without fast_math the exchanges still pair, but every exponential
    keeps its exact form, the natural ``exp(x - max)``: sweep B's in the
    zero-guarded frame of the CTA maximum, sweep C's recomputed from the
    global one instead of rescaling cached values, and the pair rescales the
    CTA sums with the natural exponential too (``scale=None``)."""
    code = _cluster_source(torch.bfloat16, 32768, 2, fast_math=False)
    assert code.count("_cute_grouped_reduce_cluster_online_pair(") == 1
    assert "_cute_grouped_reduce_cluster(" not in code
    assert "cluster_n=2, scale=None, fastmath=False)" in code
    assert "_pair_frame_0 = cutlass.Float32(0) if _pair_negative_inf_0 else mi" in code
    assert "v_5 = v_4 - _pair_frame_0" in code
    assert "v_12 = v_11 - mi\n" in code
    # ``cute_pair_lane_math`` is on where a config leaves it out: the exact
    # exponential of two lanes a call.
    assert (
        "= _cute_exp_f32x2_parts(cutlass.Float32(v_12), cutlass.Float32(v_12_b))\n"
        in code
    )
    assert code.index("mi = _pair_gmax_0") < code.index("v_12 = v_11 - mi")
    for absent in (
        "_helion_scaled_",
        "_pair_exp_cache_",
        "_pair_rescale_",
        "fastmath=True",
    ):
        assert absent not in code


# The default-settings (exact exponent) form of a cluster-split softmax row.
_EXACT_ONLINE_PAIR = """
_cluster_red_buf = cute.arch.alloc_smem(cutlass.Float32, 16)
_cluster_red_mbar = cute.arch.alloc_smem(cutlass.Int64, 1)
if cutlass.Int32(cute.arch.thread_idx()[0]) == 0:
    cute.arch.mbarrier_init(_cluster_red_mbar, 1)
_cluster_red_buf_2 = cute.arch.alloc_smem(cutlass.Float32, 16)
_cluster_red_mbar_2 = cute.arch.alloc_smem(cutlass.Int64, 1)
if cutlass.Int32(cute.arch.thread_idx()[0]) == 0:
    cute.arch.mbarrier_init(_cluster_red_mbar_2, 1)
mi = cutlass.Float32(float('-inf'))
for tile in range(cutlass.Int32(0), cutlass.Int32(N), cutlass.Int32(BLOCK)):
    acc_max = cutlass.Float32(float('-inf'))
    for lane in range(8):
        for vec in cutlass.range_constexpr(8):
            acc_max = cute.arch.fmax(acc_max, cutlass.Float32(x[lane * 8 + vec]), nan=True)
    lane_id = cutlass.Int32(cute.arch.thread_idx()[0])
    result = _cute_grouped_reduce_cluster(acc_max, 'max', cutlass.Float32(float('-inf')), lane_id, _cluster_red_buf, _cluster_red_mbar, group_span=256, cluster_n=2)
    v_0 = cutlass.Float32(result)
    mi_copy_0 = mi
    mi = cute.math.max(cutlass.Float32(mi_copy_0), cutlass.Float32(v_0), propagate_nan=True)
di = cutlass.Float32(0.0)
for tile in range(cutlass.Int32(0), cutlass.Int32(N), cutlass.Int32(BLOCK)):
    acc = cutlass.Float32(0)
    for lane in range(8):
        mi_copy_1 = mi
        for vec in cutlass.range_constexpr(8):
            v_4 = cutlass.Float32(x[lane * 8 + vec])
            v_5 = v_4 - mi_copy_1
            v_6 = cute.math.exp2(cutlass.Float32(v_5) * 1.4426950408889634)
            acc = acc + cutlass.Float32(cute.math.exp2(cutlass.Float32(v_5) * 1.4426950408889634))
    lane_id_2 = cutlass.Int32(cute.arch.thread_idx()[0])
    result_2 = _cute_grouped_reduce_cluster(acc, 'sum', cutlass.Float32(0), lane_id_2, _cluster_red_buf_2, _cluster_red_mbar_2, group_span=256, cluster_n=2)
    sum_1 = cutlass.Float32(result_2)
    di = di + sum_1
for tile in range(cutlass.Int32(0), cutlass.Int32(N), cutlass.Int32(BLOCK)):
    for lane in range(8):
        for vec in cutlass.range_constexpr(8):
            v_11 = cutlass.Float32(x[lane * 8 + vec])
            v_12 = v_11 - mi
            v_13 = cute.math.exp2(cutlass.Float32(v_12) * 1.4426950408889634)
            out[lane * 8 + vec] = v_13 / di
"""


# The same row with ``torch.exp`` as lowered without fast_math: the natural
# exponential, which the pair rescales with ``exp(m_r - m)`` (``scale=None``).
_NATURAL_ONLINE_PAIR = _EXACT_ONLINE_PAIR.replace(
    "cute.math.exp2(cutlass.Float32(v_5) * 1.4426950408889634)",
    "cute.math.exp(cutlass.Float32(v_5))",
).replace(
    "cute.math.exp2(cutlass.Float32(v_12) * 1.4426950408889634)",
    "cute.math.exp(cutlass.Float32(v_12))",
)


def _fuse_exact(source: str, rename_groups: dict[str, str] | None = None) -> str:
    body = fuse_cluster_online_pair(
        ast.parse(source).body,
        {"N": 4096, "BLOCK": 4096},
        rename_groups=rename_groups,
        fast_math=False,
    )
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


@pytest.mark.parametrize(
    "source,scale",
    [(_EXACT_ONLINE_PAIR, "1.4426950408889634"), (_NATURAL_ONLINE_PAIR, "None")],
)
def test_exact_pair_moves_only_sweep_b_into_the_cta_frame(
    source: str, scale: str
) -> None:
    code = _fuse_exact(source)
    assert "_cute_grouped_reduce_cluster(" not in code
    assert "_cute_grouped_reduce_block(acc_max, 'max'" in code
    assert (
        "_pair_gmax_0, result_2 = _cute_grouped_reduce_cluster_online_pair(acc, mi, "
        "lane_id_2, _cluster_red_buf_2, _cluster_red_mbar_2, group_span=256, "
        f"cluster_n=2, scale={scale}, fastmath=False)\n    mi = _pair_gmax_0"
    ) in code
    assert "_pair_frame_0 = cutlass.Float32(0) if _pair_negative_inf_0 else mi" in code
    assert "v_5 = v_4 - _pair_frame_0" in code
    # Sweep C is untouched: it reads the global maximum.
    assert "v_12 = v_11 - mi\n" in code
    assert "_cluster_red_buf = " not in code


@pytest.mark.parametrize(
    "old,new",
    [
        # ``mi`` used other than as an exponent's subtrahend.
        (
            "v_4 = cutlass.Float32(x[lane * 8 + vec])",
            "v_4 = cutlass.Float32(x[lane * 8 + vec]) * mi_copy_1",
        ),
        # The shift used outside the exponent.
        (
            "acc = acc + cutlass.Float32(cute.math.exp2(",
            "acc = acc + v_5 + cutlass.Float32(cute.math.exp2(",
        ),
        # A term that does not scale with the frame.
        ("acc = acc + cutlass.Float32(", "acc = acc * 2.0 + cutlass.Float32("),
        # Two exponent scales, or an exponential in another base.
        (
            "v_6 = cute.math.exp2(cutlass.Float32(v_5) * 1.4426950408889634)",
            "v_6 = cute.math.exp2(cutlass.Float32(v_5) * 2.0)",
        ),
        (
            "v_6 = cute.math.exp2(cutlass.Float32(v_5) * 1.4426950408889634)",
            "v_6 = cute.math.exp(cutlass.Float32(v_5))",
        ),
        # An exponential that escapes into a store.
        (
            "acc = acc + cutlass.Float32(cute.math.exp2(",
            "out[vec] = cute.math.exp2(cutlass.Float32(v_5) * 1.4426950408889634)\n            acc = acc + cutlass.Float32(cute.math.exp2(",
        ),
        # A copy of the (now CTA-local) maximum read after the exchange.
        ("v_12 = v_11 - mi\n", "v_12 = v_11 - mi_copy_1\n"),
        # The CTA-frame accumulator read after the exchange.
        ("di = di + sum_1", "di = di + sum_1 + acc"),
        # A minuend other than the element the max reduced: another tensor,
        # a shifted or scaled element.  The CTA frame could overflow, and an
        # all--inf slice of x would drop finite terms.
        (
            "v_4 = cutlass.Float32(x[lane * 8 + vec])",
            "v_4 = cutlass.Float32(y[lane * 8 + vec])",
        ),
        (
            "v_4 = cutlass.Float32(x[lane * 8 + vec])",
            "v_4 = cutlass.Float32(x[lane * 8 + vec]) + bias",
        ),
        (
            "v_4 = cutlass.Float32(x[lane * 8 + vec])",
            "v_4 = cutlass.Float32(x[lane * 8 + vec]) * 2.0",
        ),
        (
            "v_4 = cutlass.Float32(x[lane * 8 + vec])",
            "v_4 = cutlass.Float32(x[lane * 8 + vec + 1])",
        ),
        # The max reduced over something else than the exponent's minuend.
        (
            "cutlass.Float32(x[lane * 8 + vec]), nan=True)",
            "cute.math.min(cutlass.Float32(x[lane * 8 + vec]), 0.0), nan=True)",
        ),
        # A NaN-dropping max.
        (
            "cutlass.Float32(x[lane * 8 + vec]), nan=True)",
            "cutlass.Float32(x[lane * 8 + vec]))",
        ),
        # An accumulator update the matcher does not model.
        (
            "acc = acc + cutlass.Float32(cute.math.exp2(",
            "acc += cutlass.Float32(1.0)\n            acc = acc + cutlass.Float32(cute.math.exp2(",
        ),
        # A named exponential with another use.
        (
            "v_6 = cute.math.exp2(cutlass.Float32(v_5) * 1.4426950408889634)",
            "v_6 = cute.math.exp2(cutlass.Float32(v_5) * 1.4426950408889634)\n            out[vec] = v_6",
        ),
    ],
)
def test_exact_pair_declines_frame_dependent_uses(old: str, new: str) -> None:
    assert old in _EXACT_ONLINE_PAIR
    code = _fuse_exact(_EXACT_ONLINE_PAIR.replace(old, new, 1))
    assert "_cute_grouped_reduce_cluster_online_pair(" not in code
    assert code.count("_cute_grouped_reduce_cluster(") == 2


# The same row over ``x * c`` with a row scalar ``c`` bound ahead of the sweeps.
_SCALED_ONLINE_PAIR = _EXACT_ONLINE_PAIR.replace(
    "cutlass.Float32(x[lane * 8 + vec])", "cutlass.Float32(x[lane * 8 + vec] * c)"
).replace(
    "mi = cutlass.Float32(float('-inf'))\n",
    "c = cutlass.Float32(2.0)\nmi = cutlass.Float32(float('-inf'))\n",
    1,
)
# Places for a statement, as the text it follows (with the indentation there).
_AHEAD_OF_SWEEP_A = ("c = cutlass.Float32(2.0)\n", "")
_IN_SWEEP_A_BEHIND_THE_FOLD = (
    "            acc_max = cute.arch.fmax(acc_max, cutlass.Float32(x[lane * 8 + vec] * c), nan=True)\n",
    "        ",
)
_BETWEEN_SWEEPS_A_AND_B = ("di = cutlass.Float32(0.0)\n", "")
_IN_SWEEP_B_AHEAD_OF_ITS_REDUCE = ("    acc = cutlass.Float32(0)\n", "    ")
_IN_SWEEP_B_BEHIND_ITS_REDUCE = ("    di = di + sum_1\n", "    ")
# ``c_1`` and ``c`` are one variable once ``ast_rename`` ran, as the names of
# a value that a loop carries or a branch joins are.
_ONE_VARIABLE = {"c_1": "c"}


@pytest.mark.parametrize(
    "place,statement,rename_groups,paired",
    [
        # Sweep B's ``x * c`` is the element sweep A max-reduced only while
        # nothing binds ``c`` from A's reads to B's: in sweep A, between the
        # sweeps, in sweep B ahead of its reduce.
        (_BETWEEN_SWEEPS_A_AND_B, "c_1 = c * -1.0", _ONE_VARIABLE, False),
        (_BETWEEN_SWEEPS_A_AND_B, "if flag:\n    c_1 = c * -1.0", _ONE_VARIABLE, False),
        (
            _BETWEEN_SWEEPS_A_AND_B,
            "for step in range(3):\n    c_1 = c * -1.0",
            _ONE_VARIABLE,
            False,
        ),
        (
            _BETWEEN_SWEEPS_A_AND_B,
            "while flag:\n    c_1 = c * -1.0",
            _ONE_VARIABLE,
            False,
        ),
        (_IN_SWEEP_A_BEHIND_THE_FOLD, "c_1 = c * -1.0", _ONE_VARIABLE, False),
        (_IN_SWEEP_B_AHEAD_OF_ITS_REDUCE, "c_1 = c * -1.0", _ONE_VARIABLE, False),
        # The name itself bound again, with no rename group.
        (_BETWEEN_SWEEPS_A_AND_B, "c = c * -1.0", None, False),
        # Both sweeps run once, so a binding behind sweep B's reduce follows
        # every read of sweep B; one ahead of sweep A precedes them all.
        (_IN_SWEEP_B_BEHIND_ITS_REDUCE, "c_1 = c * -1.0", _ONE_VARIABLE, True),
        (_AHEAD_OF_SWEEP_A, "c_1 = c * -1.0", _ONE_VARIABLE, True),
        # Another variable.
        (_BETWEEN_SWEEPS_A_AND_B, "c_1 = c * -1.0", {"c_1": "d"}, True),
    ],
)
def test_exact_pair_needs_the_element_names_unbound_between_the_reads(
    place: tuple[str, str],
    statement: str,
    rename_groups: dict[str, str] | None,
    paired: bool,
) -> None:
    after, indent = place
    assert _SCALED_ONLINE_PAIR.count(after) == 1
    lines = "".join(f"{indent}{line}\n" for line in statement.splitlines())
    code = _fuse_exact(_SCALED_ONLINE_PAIR.replace(after, after + lines), rename_groups)
    assert ("_cute_grouped_reduce_cluster_online_pair(" in code) == paired
    assert code.count("_cute_grouped_reduce_cluster(") == (0 if paired else 2)


@pytest.mark.parametrize(
    "old,new",
    [
        # Sweep B's element bound again ahead of its read, under another name
        # of the variable.
        (
            "            v_5 = v_4 - mi_copy_1\n",
            (
                "            v_4_1 = cutlass.Float32(y[lane * 8 + vec])\n"
                "            v_5 = v_4 - mi_copy_1\n"
            ),
        ),
        # Sweep A's index base bound again inside the loop that reads it,
        # which runs again without running the definition.
        (
            (
                "    for lane in range(8):\n"
                "        for vec in cutlass.range_constexpr(8):\n"
                "            acc_max = cute.arch.fmax(acc_max, cutlass.Float32(x[lane * 8 + vec]), nan=True)\n"
            ),
            (
                "    for lane in range(8):\n"
                "        base = lane * 8\n"
                "        for vec in cutlass.range_constexpr(8):\n"
                "            acc_max = cute.arch.fmax(acc_max, cutlass.Float32(x[base + vec]), nan=True)\n"
                "            base_1 = base + 1\n"
            ),
        ),
        # A value the element is computed from, bound again behind it.
        (
            "            v_4 = cutlass.Float32(x[lane * 8 + vec])\n",
            (
                "            w = x[lane * 8 + vec]\n"
                "            v_4 = cutlass.Float32(w)\n"
                "            w_1 = y[lane * 8 + vec]\n"
            ),
        ),
    ],
)
def test_exact_pair_substitutes_only_definitions_that_still_hold(
    old: str, new: str
) -> None:
    assert _EXACT_ONLINE_PAIR.count(old) == 1
    source = _EXACT_ONLINE_PAIR.replace(old, new)
    groups = {"v_4_1": "v_4", "w_1": "w", "base_1": "base"}
    assert "_cute_grouped_reduce_cluster_online_pair(" not in _fuse_exact(
        source, groups
    )
    # With the second names being other variables the definitions hold.
    assert "_cute_grouped_reduce_cluster_online_pair(" in _fuse_exact(source)


def test_exact_pair_declines_a_sum_started_ahead_of_the_sweeps() -> None:
    """A start the packed fold would rescale, where the statements between
    the sweeps and the sum sweep do not show it."""
    source = _EXACT_ONLINE_PAIR.replace("    acc = cutlass.Float32(0)\n", "").replace(
        "mi = cutlass.Float32(float('-inf'))\n",
        "acc = cutlass.Float32(5.0)\nmi = cutlass.Float32(float('-inf'))\n",
        1,
    )
    assert source.count("acc = cutlass.Float32(") == 1
    code = _fuse_exact(source)
    assert "_cute_grouped_reduce_cluster_online_pair(" not in code
    assert code.count("_cute_grouped_reduce_cluster(") == 2


def _render_cluster(kernel: helion.Kernel, *args: object) -> str:
    return kernel._bind_isolated(args).to_code(
        helion.Config(
            block_sizes=[1, 32768],
            num_threads=[0, 256],
            cute_vector_widths=[1, 8],
            cute_lane_layouts=["blocked", "strided"],
            cute_cluster_n=2,
        )
    )


def test_scale_rebound_between_the_sweeps_keeps_two_exchanges() -> None:
    """A branch between the max sweep and the sum sweep negates the row
    scalar of ``x * c``: the sum's terms are not the values the max reduced,
    so a CTA's own maximum does not bound them."""
    code = _render_cluster(
        softmax_with_scale_rebound_between_sweeps,
        torch.empty(4, 32768, dtype=torch.bfloat16),
        1,
    )
    assert "_cute_grouped_reduce_cluster_online_pair(" not in code
    assert code.count("_cute_grouped_reduce_cluster(") == 2


def test_cached_pair_needs_the_frame_to_bound_the_sum() -> None:
    """Under fast_math ``sum(exp(x - max(-x)))`` keeps two exchanges: a CTA's
    own maximum of ``-x`` does not bound ``x``.  (The plain softmax of the
    same shape keeps the cached pair: the next test.)"""
    x = torch.empty(4, 32768, dtype=torch.bfloat16)
    code = _render_cluster(softmax_shifted_by_max_of_negated, x)
    assert "_cute_grouped_reduce_cluster_online_pair(" not in code
    assert code.count("_cute_grouped_reduce_cluster(") == 2


def test_cached_pair_keeps_a_row_scalar_the_write_sweep_binds() -> None:
    """The write sweep's loop binds ``twice`` under a name of its own; the
    store behind the loop reads the variable.  The cached pair's cleanup of
    the write sweep keeps that binding."""
    code = _render_cluster(
        softmax_with_scalar_from_write_sweep,
        torch.empty(4, 32768, dtype=torch.bfloat16),
    )
    assert code.count("_cute_grouped_reduce_cluster_online_pair(") == 1
    assert "_pair_exp_cache_0" in code
    kernel = code[code.index("@cute.kernel") :]
    bindings = [
        line.strip()
        for line in kernel.splitlines()
        if line.strip().startswith("twice = ")
    ]
    assert len(bindings) == 2 and bindings[0] == "twice = cutlass.Float32(0.0)"
    assert bindings[1].startswith("twice = di * ")


@cache
def _emitted_frame_expressions() -> tuple[dict[str, CodeType], CodeType, str]:
    source = ast.parse(_cluster_source(torch.bfloat16, 32768, 2))
    names = {
        "_pair_negative_inf_0",
        "_helion_frame_0",
        "_helion_frame_1",
        "_pair_rescale_0",
    }
    assignments = {
        node.targets[0].id: node.value
        for node in ast.walk(source)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in names
    }
    assert assignments.keys() == names
    exponentials = [
        node.value
        for node in ast.walk(source)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "cute.math.exp2"
    ]
    # One local exponential and one rescale. The latter now restores
    # the true local maximum inside its exponent, even for an empty CTA.
    assert len(exponentials) == 2
    exponentials.remove(assignments["_pair_rescale_0"])
    (exponential,) = exponentials
    inputs = {
        node.id for node in ast.walk(exponential) if isinstance(node, ast.Name)
    } - {"cute", "cutlass", "_helion_frame_0"}
    assert len(inputs) == 1
    return (
        {
            name: compile(ast.Expression(expr), "<emitted frame>", "eval")
            for name, expr in assignments.items()
        },
        compile(ast.Expression(exponential), "<emitted exponential>", "eval"),
        next(iter(inputs)),
    )


def _cluster_softmax_oracle(values: torch.Tensor, *, repaired: bool) -> torch.Tensor:
    local_max = torch.amax(
        torch.nan_to_num(values, nan=-math.inf, neginf=-math.inf, posinf=math.inf),
        dim=1,
    )
    scale = 1.4426950408889634
    group_max = local_max.max()
    if repaired:
        expressions, exponential, input_name = _emitted_frame_expressions()
        rows = []
        rescales = []
        for index in range(values.shape[0]):
            namespace = {
                "cutlass": SimpleNamespace(Float32=np.float32),
                "cute": SimpleNamespace(
                    math=SimpleNamespace(
                        exp2=lambda value, fastmath=False: np.exp2(value),
                    )
                ),
                "mi": np.float32(local_max[index].item()),
                input_name: values[index].numpy(),
            }
            with np.errstate(invalid="ignore", over="ignore", under="ignore"):
                for name in ("_pair_negative_inf_0", "_helion_frame_0"):
                    namespace[name] = eval(expressions[name], namespace)
                rows.append(torch.from_numpy(eval(exponential, namespace)))
                namespace["mi"] = np.float32(group_max.item())
                namespace["_helion_frame_1"] = eval(
                    expressions["_helion_frame_1"], namespace
                )
                rescale = eval(expressions["_pair_rescale_0"], namespace)
                rescales.append(float(rescale))
        exponentials = torch.stack(rows)
        scale_back = torch.tensor(rescales)
    else:
        exponentials = torch.exp2(values * scale - local_max[:, None] * scale)
        scale_back = torch.exp2(local_max * scale - group_max * scale)
    local_sum = exponentials.sum(dim=1)
    # This is the existing packed helper's rescale, with the true local maxima.
    group_sum = (local_sum * torch.exp2((local_max - group_max) * scale)).sum()
    return exponentials * (scale_back / group_sum)[:, None]


# Each cluster size changes how many empty slices are combined. Exercise
# underflow and both signs of the finite frame at every supported size.
@pytest.mark.parametrize("finite", [-1000.0, -1.0, 0.0, 1.0])
@pytest.mark.parametrize("cluster", [2, 4, 8, 16])
def test_cluster_empty_slice_uses_zero_frame_without_changing_true_maximum(
    finite: float, cluster: int
) -> None:
    values = torch.full((cluster, 8), -math.inf)
    values[-1] = finite
    expected = torch.softmax(values.flatten(), dim=0).view_as(values)
    assert torch.isnan(_cluster_softmax_oracle(values, repaired=False)).all()
    actual = _cluster_softmax_oracle(values, repaired=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


# Each non-finite value reaches the sum differently. Check poisoning
# across all supported cluster sizes using the same cached CPU render.
@pytest.mark.parametrize("special", [-math.inf, math.inf, math.nan])
@pytest.mark.parametrize("cluster", [2, 4, 8, 16])
def test_cluster_frame_keeps_nonfinite_rows_poisoned(
    special: float, cluster: int
) -> None:
    values = torch.full((cluster, 8), -math.inf)
    values[-1] = special
    actual = _cluster_softmax_oracle(values, repaired=True)
    assert torch.isnan(actual).all()


@pytest.mark.parametrize(
    "maximum", [torch.finfo(torch.float32).min, -1e10, torch.finfo(torch.float32).max]
)
def test_cluster_pair_centers_before_scaling(maximum: float) -> None:
    # Execute the generated local exponent and the cached sweep's rescale,
    # including a slice far below a finite maximum in the other CTA.
    values = torch.full((2, 8), maximum)
    for other in (maximum, 0.0):
        values[-1] = other
        expected = torch.softmax(values.flatten(), dim=0).view_as(values)
        actual = _cluster_softmax_oracle(values, repaired=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
