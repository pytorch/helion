"""CPU tests: a CuTe reduction takes an int32 or int16 maximum or minimum
over unsigned keys.  It accumulates one element after another, a chain of
extrema that ptxas (CUDA 13.3) fuses into three-operand instructions, losing
a negation of the operands of an int32 or int16 one; an unsigned chain keeps
every negation, and so does int8's, which stays as it is.  The three emitters
of such a chain (the accumulate of a thread's lanes, the accumulate of a
reduction loop and the accumulate of the ordered tile lowering) take the
form from ``math_templates.nan_extremum_expr``.  The extrema of one
expression are a chain too: the maxima and minima of a register program
(``helion.runtime.cute.register_tensor``) compare int32 through the same
keys.  ``torch.fmax`` / ``torch.fmin`` keep their signed form: the sorting
network of a top-k is made of them.  The elementwise chains that stay wrong
(KNOWN_GAPS.md, ptxas-signed-extrema-chains) are kept out of the sorts and
bounded gathers that a tile's index, a squeeze or inline assembly make
provable (the tests from ``test_sort_of_random_samples_compiles`` on)."""

from __future__ import annotations

import ast
import functools
import itertools
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.dtypes import cute_cast_text
from helion._compiler.cute.handler_ops import kernel_has_signed_integer_extrema
from helion._compiler.cute.lane_loops.markers import _combine_expr
from helion._compiler.cute.lane_loops.markers import _LaneReduceMarker
from helion._compiler.cute.math_templates import nan_extremum_expr
from helion._compiler.cute.resident_sequence import _combine as sequence_combine
from helion._compiler.device_ir import DeviceIR
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.integer_extremum_kernels import LOOPED
from helion._testing.integer_extremum_kernels import NESTED
from helion._testing.integer_extremum_kernels import ONE_WARP
from helion._testing.integer_extremum_kernels import SEQUENCE
from helion._testing.integer_extremum_kernels import SEQUENCE_FOUR_WARPS
from helion._testing.integer_extremum_kernels import bool_extrema
from helion._testing.integer_extremum_kernels import clamp_rows_by_a_number
from helion._testing.integer_extremum_kernels import clamps_by_numbers_and_tensors
from helion._testing.integer_extremum_kernels import clamps_of_computed_values
from helion._testing.integer_extremum_kernels import register_bool_extrema
from helion._testing.integer_extremum_kernels import register_maxima_of_negated
from helion._testing.integer_extremum_kernels import register_minima_of_negated
from helion._testing.integer_extremum_kernels import row_argmin_of_negated
from helion._testing.integer_extremum_kernels import row_argmin_over_tiles
from helion._testing.integer_extremum_kernels import row_maxima_of_negated
from helion._testing.integer_extremum_kernels import row_minima_of_negated
from helion._testing.integer_extremum_kernels import rows_minus_maxima_of_negated
from helion._testing.integer_extremum_kernels import whole_row_argmin_in_nested_tiles
from helion._testing.integer_extremum_kernels import whole_row_maxima_of_negated
from helion._testing.integer_extremum_kernels import whole_row_minima_of_negated
import helion.language as hl

if TYPE_CHECKING:
    from typing import Any

    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cpu_only

# Signed dtype -> (unsigned dtype of its width, sign bit): the dtypes whose
# chains ptxas compiles with one operand's negation lost.
_KEYS = {
    "Int16": ("Uint16", 32768),
    "Int32": ("Uint32", 2147483648),
}
_TENSORS = {
    name: torch.empty(8, 256, dtype=dtype)
    for name, dtype in (
        ("Int8", torch.int8),
        ("Int16", torch.int16),
        ("Int32", torch.int32),
        ("Int64", torch.int64),
        ("Uint8", torch.uint8),
        ("Uint32", torch.uint32),
    )
}
_FLOAT32 = torch.empty(8, 256, dtype=torch.float32)
_FLOAT32_3D = torch.empty(4, 16, 1024, dtype=torch.float32)
# Rows of four groups of eight elements: a register region.
_REGISTER_ROWS = torch.empty(16, 4, 8, dtype=torch.int32)
_LAYOUTS = {
    "one_warp": ONE_WARP,
    "looped": LOOPED,
    "sequence": SEQUENCE,
    "sequence_four_warps": SEQUENCE_FOUR_WARPS,
    "nested": NESTED,
    "elements": {"block_sizes": [4, 64]},
    "default": {},
}


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _numeric_extrema_of_negated(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``torch.fmax`` and ``torch.fmin`` of three negated values per element."""
    m, n = x.size()
    high = torch.empty_like(x)
    low = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            value = x[tile_m, tile_n]
            high[tile_m, tile_n] = torch.fmax(
                torch.fmax(-value, -(value * 2)), -(value + 1)
            )
            low[tile_m, tile_n] = torch.fmin(
                torch.fmin(-value, -(value * 2)), -(value + 1)
            )
    return high, low


def _keyed(signed: str, op: str, acc: str, value: str) -> str:
    """The extremum of ``acc`` and ``value`` over ``signed``'s unsigned keys,
    as generated code spells it."""
    unsigned, sign = _KEYS[signed]
    bit = f"cutlass.{unsigned}({sign})"
    return (
        f"cutlass.{signed}(cute.math.{op}(cutlass.{unsigned}({acc}) ^ {bit}, "
        f"cutlass.{unsigned}({value}) ^ {bit}) ^ {bit})"
    )


def _plain(op: str, acc: str, value: str) -> str:
    return f"cute.math.{op}({acc}, {value}, propagate_nan=True)"


def _unparsed(expression: str) -> str:
    return ast.unparse(ast.parse(expression, mode="eval"))


@functools.cache
def _code(kernel: Kernel[Any], args: tuple[object, ...], layout: str) -> str:
    """The code of ``kernel`` at a layout; each one is rendered once per
    process (``args`` are the module's tensors, hashed by identity)."""
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(kernel, args)
        return bound.to_code(
            bound.config_spec.normalized_config(
                helion.Config.from_dict(dict(_LAYOUTS[layout]))
            )
        )


def _accumulates(code: str, accumulator: str) -> list[str]:
    """The right-hand sides that combine into ``accumulator``: those of its
    assignments that read it."""
    return [
        value
        for value in re.findall(rf"^\s*{accumulator} = (.*)$", code, re.MULTILINE)
        if accumulator in value
    ]


@pytest.mark.parametrize("op", ["max", "min"])
@pytest.mark.parametrize("signed", sorted(_KEYS))
def test_a_signed_chain_extremum_compares_unsigned_keys(signed: str, op: str) -> None:
    """Both operands are flipped at the sign bit and compared as unsigned
    values of the same width; the result is flipped back."""
    expression = nan_extremum_expr(
        op, "acc", "value", float32=False, chain_dtype=f"cutlass.{signed}"
    )
    assert _unparsed(expression) == _keyed(signed, op, "acc", "value")


def _numpy_cutlass() -> SimpleNamespace:
    """``cutlass``'s integer constructors as numpy conversions, which wrap
    like the DSL's."""

    def constructor(dtype: type) -> Any:
        return lambda value: np.asarray(value).astype(dtype)[()]

    return SimpleNamespace(
        **{
            name: constructor(getattr(np, name.lower()))
            for name in ("Int16", "Int32", "Uint16", "Uint32")
        }
    )


@pytest.mark.parametrize("signed", sorted(_KEYS))
def test_keyed_extrema_equal_the_signed_extrema(signed: str) -> None:
    """Over the bounds of the dtype, the values next to them and around
    zero, the keyed expression returns the signed maximum and minimum, in
    the signed dtype."""
    scalar = getattr(np, signed.lower())
    info = np.iinfo(scalar)
    values = [info.min, info.min + 1, -2, -1, 0, 1, 2, info.max - 1, info.max]
    namespace = {
        "cutlass": _numpy_cutlass(),
        "cute": SimpleNamespace(math=SimpleNamespace(max=max, min=min)),
    }
    for op, expected in (("max", max), ("min", min)):
        expression = nan_extremum_expr(
            op, "a", "b", float32=False, chain_dtype=f"cutlass.{signed}"
        )
        for a, b in itertools.product(values, repeat=2):
            result = eval(expression, namespace, {"a": scalar(a), "b": scalar(b)})
            assert result.dtype == scalar, (op, a, b)
            assert result == expected(a, b), (op, a, b)


# Nine cases on one axis, the dtype a caller names: each has a reason of its
# own to keep the plain form, and none may pick up keys by accident (a
# prefix match on the dtype's name, a default for unknown dtypes).  Int8 is
# the signed integer whose chain ptxas compiles right; Uint8, Uint16 and
# Uint32 are the unsigned widths, the last two the key dtypes themselves;
# Int64 is the signed integer whose extremum is a compare and a select;
# Float64 and BFloat16 are the floats whose callers pass ``float32=False``;
# Boolean is the remaining non-float dtype; None is a caller outside a chain.
@pytest.mark.parametrize(
    "dtype",
    [
        "cutlass.Int8",
        "cutlass.Uint8",
        "cutlass.Uint16",
        "cutlass.Uint32",
        "cutlass.Int64",
        "cutlass.Float64",
        "cutlass.BFloat16",
        "cutlass.Boolean",
        None,
    ],
)
def test_other_chains_keep_the_plain_extremum(dtype: str | None) -> None:
    """ptxas keeps every negation of an Int8 chain (each is sign-extended
    before the packed 16-bit instruction) and of an unsigned one, a 64-bit
    extremum is a compare and a select, a Float64 or BFloat16 chain keeps
    the NaN-propagating extremum of its dtype (only fp32 has the
    one-instruction form), a Boolean has no sign to lose, and a caller that
    does not know the dtype gets what it got."""
    assert nan_extremum_expr(
        "max", "acc", "value", float32=False, chain_dtype=dtype
    ) == _plain("max", "acc", "value")


def test_an_fp32_chain_keeps_its_one_instruction() -> None:
    assert (
        nan_extremum_expr(
            "min", "acc", "value", float32=True, chain_dtype="cutlass.Float32"
        )
        == "cute.arch.fmin(acc, value, nan=True)"
    )


def test_an_extremum_outside_a_chain_is_not_keyed() -> None:
    """Without ``chain_dtype`` (the combines of the threads' partials, the
    candidate indices of an argmin) the form does not depend on the dtype."""
    assert nan_extremum_expr("max", "a", "b", float32=False) == _plain("max", "a", "b")


def test_the_sequence_lowering_keys_the_element_accumulate_only() -> None:
    """The ordered lowering of a tile's reductions (``cute_reduction_sequence``)
    passes the reduction's dtype where it accumulates a tile's elements; the
    warps' partials and the steps of its warp reduction pass none, and fp32
    keeps the form this lowering emits."""
    assert _unparsed(
        sequence_combine("min", "acc", "cutlass.Int16(v_0)", "cutlass.Int16")
    ) == _keyed("Int16", "min", "acc", "cutlass.Int16(v_0)")
    assert sequence_combine("max", "a", "b") == _plain("max", "a", "b")
    assert sequence_combine(
        "max", "acc", "cutlass.Float32(v_0)", "cutlass.Float32"
    ) == _plain("max", "acc", "cutlass.Float32(v_0)")
    assert sequence_combine("sum", "acc", "v_0", "cutlass.Int16") == "(acc) + (v_0)"


# Four cases: each keyed dtype has its own key width and sign bit, and the
# maximum and the minimum are separate reductions (a one-warp minimum reduces
# through the generic warp reduction, a maximum through the native one).
@pytest.mark.parametrize(
    ("kernel", "op", "bound"),
    [(row_maxima_of_negated, "max", "min"), (row_minima_of_negated, "min", "max")],
    ids=["max", "min"],
)
@pytest.mark.parametrize("signed", sorted(_KEYS))
def test_the_lane_accumulate_of_a_signed_extremum_is_keyed(
    signed: str, kernel: Kernel[Any], op: str, bound: str
) -> None:
    """Four columns per thread, one element per load: the thread combines
    its columns into ``a{op}_lane_acc`` over unsigned keys."""
    x = _TENSORS[signed]
    start = getattr(torch.iinfo(x.dtype), bound)
    code = _code(kernel, (x, start), "one_warp")
    accumulator = f"a{op}_lane_acc"
    assert _accumulates(code, accumulator) == [
        _keyed(signed, op, accumulator, f"cutlass.{signed}(v_0)")
    ]


@pytest.mark.parametrize(
    ("kernel", "op"),
    [(whole_row_maxima_of_negated, "max"), (whole_row_minima_of_negated, "min")],
    ids=["max", "min"],
)
@pytest.mark.parametrize("signed", sorted(_KEYS))
def test_the_loop_accumulate_of_a_signed_extremum_is_keyed(
    signed: str, kernel: Kernel[Any], op: str
) -> None:
    """A reduction loop accumulates its trips per thread the same way (Int32
    did already; Int16 took the signed form), and the kernel has no other
    extremum in its text: the threads combine in a runtime helper."""
    code = _code(kernel, (_TENSORS[signed],), "looped")
    accumulator = f"a{op}_acc"
    assert _accumulates(code, accumulator) == [
        _keyed(signed, op, accumulator, f"cutlass.{signed}(v_0)")
    ]
    assert "propagate_nan" not in code


@pytest.mark.parametrize(
    ("kernel", "x", "layout"),
    [
        (row_argmin_over_tiles, _FLOAT32, "one_warp"),
        (whole_row_argmin_in_nested_tiles, _FLOAT32_3D, "nested"),
    ],
    ids=["over_tiles", "whole_row"],
)
def test_the_candidate_indices_of_an_argmin_keep_the_plain_minimum(
    kernel: Kernel[Any], x: torch.Tensor, layout: str
) -> None:
    """The lanes of an argmin accumulate its value, then the lowest index
    that holds it: a minimum over Int32 candidates, each an index or the
    highest index and never a negation.  Both emitters of that minimum mark
    it, and its accumulate keeps the plain form, which ptxas turns into
    selects."""
    code = _code(kernel, (x,), layout)
    assert _accumulates(code, "argmin_lane_acc") == [
        _plain("min", "argmin_lane_acc", "cutlass.Int32(lane_reduce_index)")
    ]


@pytest.mark.parametrize("signed", sorted(_KEYS))
def test_the_value_of_an_integer_argmin_is_keyed_and_its_candidates_are_not(
    signed: str,
) -> None:
    """The value an argmin's lanes accumulate is a chain of the kernel's
    values like any other minimum, so an int32 or int16 one compares
    unsigned keys; the candidate indices behind it stay plain."""
    x = _TENSORS[signed]
    code = _code(row_argmin_of_negated, (x, torch.iinfo(x.dtype).max), "one_warp")
    assert _accumulates(code, "lane_reduce_value_lane_acc") == [
        _keyed(signed, "min", "lane_reduce_value_lane_acc", f"cutlass.{signed}(v_0)")
    ]
    assert _accumulates(code, "argmin_lane_acc") == [
        _plain("min", "argmin_lane_acc", "cutlass.Int32(lane_reduce_index)")
    ]


def test_the_lane_accumulate_exempts_marked_candidates_only() -> None:
    assert _combine_expr(
        "min", "acc", "cutlass.Int32(i)", "cutlass.Int32", index_candidates=True
    ) == _plain("min", "(acc)", "(cutlass.Int32(i))")
    assert _unparsed(
        _combine_expr("min", "acc", "cutlass.Int32(i)", "cutlass.Int32")
    ) == _keyed("Int32", "min", "acc", "cutlass.Int32(i)")


def test_a_marker_accumulates_its_input_in_its_accumulators_dtype() -> None:
    """Every lane accumulate is the marker's: its input (or a name that
    holds a share of it) cast to the dtype of its identity, combined as its
    reduction and its kind of minimum say."""

    def marker(reduction_type: str, identity: str, **fields: bool) -> Any:
        return _LaneReduceMarker(
            result_var="r",
            input_name="x",
            reduction_type=reduction_type,
            identity_expr=identity,
            threads_in_group=32,
            wrap_template="",
            **fields,
        )

    values = marker("min", "cutlass.Int32(2147483647)")
    assert _unparsed(values.accumulate_expr("acc")) == _keyed(
        "Int32", "min", "acc", "cutlass.Int32(x)"
    )
    assert _unparsed(values.accumulate_expr("acc", "share")) == _keyed(
        "Int32", "min", "acc", "cutlass.Int32(share)"
    )
    candidates = marker("min", "cutlass.Int32(2147483647)", index_candidates=True)
    assert _unparsed(candidates.accumulate_expr("acc")) == _plain(
        "min", "acc", "cutlass.Int32(x)"
    )
    assert (
        _unparsed(
            marker("max", "cutlass.Float32(float('-inf'))").accumulate_expr("acc")
        )
        == "cute.arch.fmax(acc, cutlass.Float32(x), nan=True)"
    )
    assert marker("sum", "0.0").accumulate_expr("acc") == "(acc) + (x)"


@pytest.mark.parametrize("signed", sorted(_KEYS))
def test_the_sequence_accumulate_of_a_signed_extremum_is_keyed(signed: str) -> None:
    """Eight columns per thread, accumulated by the ordered lowering of the
    tile's reductions: the third emitter of an element chain."""
    code = _code(rows_minus_maxima_of_negated, (_TENSORS[signed],), "sequence")
    assert _accumulates(code, "sequence_acc") == [
        _keyed(signed, "max", "sequence_acc", f"cutlass.{signed}(v_0)")
    ]


@pytest.mark.parametrize(
    ("dtype", "cast"),
    [("Uint8", True), ("Uint32", True), ("Int32", False), ("Int8", False)],
)
def test_the_sequence_lowering_casts_the_unsigned_partials_it_reads_back(
    dtype: str, cast: bool
) -> None:
    """On several warps the ordered lowering combines the warps' partials
    from shared memory.  A tensor of an unsigned dtype reads back signed
    there, which the DSL refuses to combine with the unsigned accumulator
    (``All operands to max must have the same numeric type``), so that read
    is cast; a signed partial is read as it was."""
    code = _code(
        rows_minus_maxima_of_negated, (_TENSORS[dtype],), "sequence_four_warps"
    )
    (combine,) = _accumulates(code, "sequence_group_value")
    read = re.search(r"sequence_smem\[[^\]]*\]", combine)
    assert read is not None, combine
    partial = f"cutlass.{dtype}({read.group()})" if cast else read.group()
    assert combine == _plain("max", "sequence_group_value", partial)


@pytest.mark.parametrize("dtype", ["Int8", "Uint8", "Uint32", "Int64"])
def test_int8_unsigned_and_64_bit_accumulates_keep_their_form(dtype: str) -> None:
    """Int8 keeps its signed extremum in each of the three accumulates (its
    rows were right, and the keys would slow it down); the unsigned dtypes
    and Int64 have nothing to key."""
    x = _TENSORS[dtype]
    code = _code(row_maxima_of_negated, (x, torch.iinfo(x.dtype).min), "one_warp")
    assert _accumulates(code, "amax_lane_acc") == [
        _plain("max", "amax_lane_acc", f"cutlass.{dtype}(v_0)")
    ]
    code = _code(whole_row_maxima_of_negated, (x,), "looped")
    assert _accumulates(code, "amax_acc") == [
        _plain("max", "amax_acc", f"cutlass.{dtype}(v_0)")
    ]
    code = _code(rows_minus_maxima_of_negated, (x,), "sequence")
    assert _accumulates(code, "sequence_acc") == [
        _plain("max", "sequence_acc", f"cutlass.{dtype}(v_0)")
    ]


@pytest.mark.parametrize("dtype", ["Int32", "Int16", "Int8"])
def test_numeric_extrema_keep_the_plain_form(dtype: str) -> None:
    """``torch.fmax`` / ``torch.fmin`` are the operations the sorting network
    of a top-k is built from, over encoded keys, and keys would slow it: an
    integer one keeps ``cute.math.max`` / ``min`` on its own values, in a
    chain of negated values too (whose int32 and int16 results are not
    eager's)."""
    code = _code(_numeric_extrema_of_negated, (_TENSORS[dtype],), "elements")
    value = rf"cutlass\.{dtype}\(\w+\)"
    for op in ("max", "min"):
        statements = re.findall(rf"^\s*f{op}(?:_\d+)? = (.*)$", code, re.MULTILINE)
        assert len(statements) == 2, statements
        form = rf"cute\.math\.{op}\({value}, {value}, propagate_nan=False\)"
        for statement in statements:
            assert re.fullmatch(form, statement), statement
    assert "Uint" not in code


@pytest.mark.parametrize(
    ("kernel", "op"),
    [
        (register_maxima_of_negated, "aten.maximum.default"),
        (register_minima_of_negated, "aten.minimum.default"),
    ],
    ids=["maximum", "minimum"],
)
def test_the_extrema_of_a_register_region_are_its_programs(
    kernel: Kernel[Any], op: str
) -> None:
    """The rows of these kernels lower to a register program, which holds
    both extrema of the chain: the kernel's text has none, and the runtime
    helper of the program takes them."""
    code = _code(kernel, (_REGISTER_ROWS,) * 3, "default")
    assert "_cute_execute_register_plan" in code
    assert code.count(op) == 2
    assert "cute.math.max(" not in code and "cute.math.min(" not in code


@pytest.mark.parametrize("minimum", [False, True], ids=["max", "min"])
def test_a_register_program_takes_an_int32_extremum_over_unsigned_keys(
    minimum: bool,
) -> None:
    """The helper flips the sign bit of both register tensors, takes the
    unsigned extremum and flips the result back.  An Int64 extremum (the
    other integer dtype of a register program) stays the signed one, and so
    does an Int32 ``torch.fmax`` / ``torch.fmin``, which the sorting network
    of a top-k is made of."""
    cutlass = pytest.importorskip("cutlass")
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import func
    import cutlass.cute as cute

    from helion.runtime.cute.register_tensor import _minimum_maximum

    def emitted(dtype: Any, propagate_nan: bool = True) -> str:
        with ir.Context(), ir.Location.unknown():
            module = ir.Module.create()
            lanes = ir.VectorType.get([8], dtype.mlir_type)
            with ir.InsertionPoint(module.body):
                function = func.FuncOp("entry", ([lanes, lanes], [lanes]))
                block = function.add_entry_block()
                with ir.InsertionPoint(block):
                    left = cute.TensorSSA(block.arguments[0], (8,), dtype)
                    right = cute.TensorSSA(block.arguments[1], (8,), dtype)
                    result = _minimum_maximum(
                        left, right, minimum=minimum, propagate_nan=propagate_nan
                    )
                    func.ReturnOp([result.ir_value()])
            assert module.operation.verify()
            return str(module)

    op = "min" if minimum else "max"
    initialized = torch.cuda.is_initialized()
    keyed = emitted(cutlass.Int32)
    assert keyed.count(f"arith.{op}ui") == 1 and f"arith.{op}si" not in keyed
    assert keyed.count("arith.xori") == 3
    assert "arith.constant -2147483648 : i32" in keyed
    for plain in (emitted(cutlass.Int64), emitted(cutlass.Int32, False)):
        assert plain.count(f"arith.{op}si") == 1 and "arith.xori" not in plain
    assert torch.cuda.is_initialized() == initialized


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", cute_rng_stream="word0"
)
def _random_order(seeds: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    # A random permutation per column: the sorted dim leads and the tile is
    # the last dim, as in the kernel Inductor fuses for a batch shuffle.
    count, columns = order.shape
    for column in hl.tile(columns):
        sample = hl.rand([count, column], seed=seeds[0])
        _, index = torch.sort(sample.permute(1, 0), dim=-1)
        order[:, column] = index.permute(1, 0).to(order.dtype)
    return order


def test_sort_of_random_samples_compiles() -> None:
    """``hl.rand`` samples sort: their Philox products are pure inline
    assembly over the tile's index, and the select ``hl.rand`` takes of its
    words is no extremum to the gate that the tests below hold."""
    with cpu_render_target():
        bound = cpu_bind(
            _random_order,
            (torch.empty(1, dtype=torch.int64), torch.empty((4, 6), dtype=torch.int16)),
        )
        source = bound.to_code(bound.config_spec.default_config())
    assert "fragment_topk_previous_rank" in source
    assert "mul.hi.u32" in source
    assert "sort_rank" not in source


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _extremum_beside_computed_keys(
    x: torch.Tensor,
    values: torch.Tensor,
    indices: torch.Tensor,
    other: torch.Tensor,
    steps: int,
    form: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sorts int32 keys that read the tile's index, pass a squeeze or come
    out of inline assembly, in a kernel that takes a signed-integer extremum:
    ``form`` says where."""
    for row in hl.tile(values.size(0)):
        lane = hl.arange(values.size(1))[None, :]
        v = x[row, :]
        if form == "of_the_index":
            t = (row.index[:, None] * 7 + lane * 5).to(torch.int32)
            keys = torch.maximum(torch.maximum(-t, -(t * 2)), -(t + 1))
        elif form == "before_the_index":
            a, b, c = -v, -(v * 2), -(v + 1)
            first = torch.where(a > b, a, b)
            chain = torch.where(first > c, first, c)
            keys = chain + row.index[:, None].to(torch.int32)
        elif form == "before_a_squeeze":
            chain = torch.maximum(torch.maximum(-v, -(v * 2)), -(v + 1))
            keys = chain[:, :, None].squeeze(-1)
        elif form == "select_of_copies":
            t = (row.index[:, None] * 7 + lane * 5).to(torch.int32)
            a, b = -t, -(t * 2)
            keys = torch.where(a > b, a.clone(), b)
        elif form == "select_like_the_one_of_rand":
            wide = (row.index[:, None] * 7 + lane * 5).to(torch.int64)
            scaled = torch.sub(-wide, 1, alpha=2)
            keys = torch.where(wide < 0, scaled, wide).to(torch.int32)
        elif form == "fold_of_a_sign":
            wide = (row.index[:, None] * 7 + lane * 5).to(torch.int64)
            keys = torch.where(wide < 0, -wide - 1, wide).to(torch.int32)
        elif form == "fold_of_a_sign_by_a_float":
            wide = (row.index[:, None] * 7 + lane * 5).to(torch.int64)
            keys = torch.where(wide < 0.0, -wide - 1, wide).to(torch.int32)
        elif form == "of_inline_assembly":
            keys = hl.inline_asm_elementwise(
                "add.s32 $0, $1, $2;",
                "=r,r,r",
                [torch.maximum(-v, -(v * 2)), v],
                dtype=torch.int32,
                is_pure=True,
                pack=1,
            )
        elif form == "fmax_in_a_store":
            keys = (row.index[:, None] * 7 + lane * 5).to(torch.int32)
            other[row, :] = torch.fmax(-v, -(v * 2))
        else:
            keys = (row.index[:, None] * 7 + lane * 5).to(torch.int32)
            best = v
            for _step in range(steps):
                best = torch.maximum(best, -best)
            other[row, :] = best
        value, index = torch.sort(keys, dim=-1)
        values[row, :] = value
        indices[row, :] = index
    return values, indices


_GATE = "helion._compiler.cute.fragment_context.kernel_has_signed_integer_extrema"


@pytest.mark.parametrize(
    "form",
    [
        "of_the_index",
        "before_the_index",
        "before_a_squeeze",
        "select_of_copies",
        "select_like_the_one_of_rand",
        "of_inline_assembly",
        "fmax_in_a_store",
        "in_a_loop",
    ],
)
def test_computed_keys_add_no_sort_to_a_kernel_with_an_integer_extremum(
    form: str,
) -> None:
    """Keys that read a tile's index, pass a squeeze or come out of inline
    assembly have a provable length only in a kernel that takes no
    signed-integer extremum.  Chains of such extrema that the backend does
    not key return wrong elements (KNOWN_GAPS.md,
    ptxas-signed-extrema-chains), and these keys add no sort to a kernel that
    can hold one, wherever the extremum is: taken of the index, taken before
    the index or the squeeze joins the keys, written as a select of copies,
    as the select ``hl.rand`` takes but for the ``alpha`` of its subtraction
    (the kernels of that one sort:
    ``test_sort_of_random_samples_compiles``), as an operand of the
    assembly, as a ``torch.fmax`` in another statement, or in a loop's body.
    Each form is a rank sort once the gate is off: the refusal is the gate's."""
    x = torch.zeros((5, 8), dtype=torch.int32)
    arguments = (
        x,
        torch.zeros_like(x),
        torch.zeros((5, 8), dtype=torch.int64),
        torch.zeros_like(x),
        2,
        form,
    )
    with cpu_render_target():
        bound = cpu_bind(_extremum_beside_computed_keys, arguments)
        with pytest.raises(exc.BackendUnsupported, match="torch.sort input"):
            bound.to_code(bound.config_spec.default_config())
        with patch(_GATE, return_value=False):
            ungated = cpu_bind(_extremum_beside_computed_keys, arguments)
            source = ungated.to_code(ungated.config_spec.default_config())
    assert "fragment_topk_previous_rank" in source


@pytest.mark.parametrize("form", ["fold_of_a_sign", "fold_of_a_sign_by_a_float"])
def test_the_select_that_folds_a_sign_is_no_extremum(form: str) -> None:
    x = torch.zeros((7, 8), dtype=torch.int32)
    arguments = (x, x.clone(), x.clone(), x.clone(), 2, form)
    with cpu_render_target():
        bound = cpu_bind(_extremum_beside_computed_keys, arguments)
        source = bound.to_code(bound.config_spec.default_config())
    assert "fragment_topk_previous_rank" in source


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _extremum_beside_computed_gather(
    x: torch.Tensor, steps: int, form: hl.constexpr
) -> torch.Tensor:
    """Gathers within int32 rows, in a kernel that takes a signed-integer
    extremum.  ``form`` says which operand reads the tile's index."""
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        lane = hl.arange(x.size(1))[None, :]
        v = x[row, :]
        index = v.to(torch.int64) % x.size(1)
        if form == "loaded":
            out[row, :] = torch.gather(torch.maximum(-v, -(v * 2)), -1, index)
        elif form == "source_of_the_index":
            t = (row.index[:, None] * 7 + lane * 5).to(x.dtype)
            out[row, :] = torch.gather(torch.maximum(-t, -(t * 2)), -1, index)
        elif form == "index_of_the_index":
            t = (row.index[:, None] * 7 + lane * 5).to(x.dtype)
            computed = (t % x.size(1)).to(torch.int64)
            out[row, :] = torch.gather(torch.maximum(-v, -(v * 2)), -1, computed)
        else:
            t = (row.index[:, None] * 7 + lane * 5).to(x.dtype)
            left = v
            for _step in range(steps):
                left = torch.maximum(-t, -(t * 2)) + left
                left = torch.gather(left, -1, left.to(torch.int64) % x.size(1))
            out[row, :] = left
    return out


@pytest.mark.parametrize(
    "form", ["loaded", "source_of_the_index", "index_of_the_index", "in_a_loop"]
)
def test_computed_operands_add_no_gather_to_a_kernel_with_an_integer_extremum(
    form: str,
) -> None:
    """An operand that reads the tile's index has provable extents only in a
    kernel that takes no signed-integer extremum.  A gather of loaded rows
    that take one stays a bounded-gather root; one with the tile's index in
    its source, in its index beside an extremum in its source, or in a loop's
    body with the extremum, is a root only once the gate is off."""
    x = torch.zeros((7, 8), dtype=torch.int32)
    with cpu_render_target():
        bound = cpu_bind(_extremum_beside_computed_gather, (x, 2, form))
        roots = bound.config_spec.cute_fragment_bounded_gather_root_ids
        assert bool(roots) == (form == "loaded")
        with patch(_GATE, return_value=False):
            ungated = cpu_bind(_extremum_beside_computed_gather, (x, 2, form))
            assert ungated.config_spec.cute_fragment_bounded_gather_root_ids


def test_a_kernel_that_is_being_lowered_counts_as_one_with_an_extremum() -> None:
    """While ``lower_to_device_ir`` runs, the kernel's graphs may still grow
    an extremum, and its host function has no device IR to read: computed
    rows get no length then."""
    node = torch.fx.Graph().placeholder("x")
    with DeviceIR():
        assert kernel_has_signed_integer_extrema(node)


def test_the_extrema_of_two_bools_are_their_disjunction_and_conjunction() -> None:
    """A ``cutlass.Boolean`` is one bit, which the DSL's extremum compares
    as a signed number: True is below False, and ``cute.math.max`` of two
    bools returned their conjunction.  ``torch.maximum``, ``torch.fmax`` and
    a clamp from below are an or instead, the three minima an and."""
    x = torch.empty(72, dtype=torch.bool)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(bool_extrema, (x, x))
        code = bound.to_code(bound.config_spec.default_config())
    assert "cute.math.max(" not in code and "cute.math.min(" not in code
    operand = r"cutlass\.Boolean\(\w+\)"
    assert len(re.findall(rf"= {operand} \| {operand}$", code, re.MULTILINE)) == 3
    assert len(re.findall(rf"= {operand} & {operand}$", code, re.MULTILINE)) == 3


def test_a_register_region_reads_its_bool_inputs_as_booleans() -> None:
    """A bool tensor is bytes behind a ``Uint8`` pointer.  The register
    region copied the raw byte into its ``cutlass.Boolean`` register tensor,
    which the DSL refuses (``Type mismatch, store Int8 (-> Int8) to Tensor
    with element type Boolean``); each of the three loads compares the byte
    against zero, and the region's extrema are an and and an or."""
    rows = torch.empty(16, 4, 8, dtype=torch.bool)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(register_bool_extrema, (rows, rows, rows))
        code = bound.to_code(bound.config_spec.default_config())
    # Three inputs and the result.
    assert code.count("cute.make_rmem_tensor(8, cutlass.Boolean)") == 4
    loads = re.findall(
        r"^\s*register_input\w*\[\w+\] = (\w+)\[.*\] != cutlass\.Uint8\(0\)$",
        code,
        re.MULTILINE,
    )
    assert sorted(loads) == ["a", "b", "c"]
    assert "cute.math.max(" not in code and "cute.math.min(" not in code
    operand = r"cutlass\.Boolean\(\w+\)"
    assert len(re.findall(rf"= {operand} & {operand}$", code, re.MULTILINE)) == 8
    assert len(re.findall(rf"= {operand} \| {operand}$", code, re.MULTILINE)) == 8


# A conversion to uint64 (through Int64: ``dtypes.cute_cast_text``), and
# the two extrema of a clamp of uint64 elements by a number: the unsigned
# one, and the one taken in Int64 and converted back.
_UINT64 = r"cutlass\.Uint64\(cutlass\.Int64\((\w+)\)\)"
_UNSIGNED_EXTREMUM = (
    rf"cute\.math\.(max|min)\({_UINT64}, {_UINT64}, propagate_nan=True\)"
)
_SIGNED_EXTREMUM = (
    r"cutlass\.Uint64\(cutlass\.Int64\(cute\.math\.(max|min)\("
    r"cutlass\.Int64\((\w+)\), cutlass\.Int64\((\w+)\), propagate_nan=True\)\)\)"
)
# A run-time number selects between them by its sign.
_SELECTED_EXTREMUM = (
    rf"{_SIGNED_EXTREMUM} if cutlass\.Int64\((\w+)\) < 0 else {_UNSIGNED_EXTREMUM}"
)


def _clamps_code(dtype: torch.dtype) -> str:
    """The code of the clamps of ``dtype`` elements by numbers and by a
    tensor (``clamps_by_numbers_and_tensors``)."""
    with cpu_render_target():
        elements = torch.empty(64, dtype=dtype)
        bounds = torch.empty(4, dtype=torch.int64)
        arguments = (elements, bounds, -5, 1000)
        bound = cpu_bind(clamps_by_numbers_and_tensors, arguments)
        return bound.to_code(bound.config_spec.default_config())


def _selected_extrema(code: str) -> list[str]:
    """The kinds of the extrema of ``code`` that a run-time number selects
    by its sign, after checking each one: both extrema are of the same kind
    and operands, and the number tested is the one compared."""
    kinds = []
    for assigned in re.findall(r"^\s+v_\d+ = (.*)$", code, re.MULTILINE):
        selected = re.fullmatch(_SELECTED_EXTREMUM, assigned)
        if selected is None:
            continue
        signed, elements, number, tested, unsigned, same, again = selected.groups()
        assert signed == unsigned
        assert elements == same
        assert number == tested == again
        kinds.append(signed)
    return kinds


def test_a_clamp_of_uint64_elements_by_a_number_compares_by_its_sign() -> None:
    """Eager compares the number of a clamp as the number it is.  One that
    is not below zero is a uint64 value, and the unsigned extremum with it
    is right for every element.  One below zero keeps the Int64 comparison
    that the clamp had while a uint64 element was a signed register, which
    leaves the elements below 2**63, as eager does (an unsigned comparison
    with the converted number, 2**64 - 5 for -5, would replace every one of
    them; ``KNOWN_GAPS.md``, ``clamp-bound-not-a-python-integer``, has the
    elements it gets wrong).  A literal picks its extremum where the kernel
    is generated; a run-time number selects in the kernel.  A bound that is
    a tensor is another node: eager converts it, and it is compared
    unsigned."""
    code = _clamps_code(torch.uint64)
    assigned = re.findall(r"^\s+v_\d+ = (.*)$", code, re.MULTILINE)
    # clamp_min, clamp_max and clamp by the run-time numbers.
    assert _selected_extrema(code) == ["max", "min", "max", "min"]
    assert code.count(" = cutlass.Uint64(cutlass.Int64(low))\n") == 2
    assert code.count(" = cutlass.Uint64(cutlass.Int64(high))\n") == 2
    # clamp_min and clamp by the literal -5.
    signed = [re.fullmatch(_SIGNED_EXTREMUM, text) for text in assigned]
    assert [match.group(1) for match in signed if match] == ["max", "max"]
    # clamp by the literal 1000; then the tensor bound of clamp_min, maximum
    # and clamp_max.
    unsigned = [re.fullmatch(_UNSIGNED_EXTREMUM, text) for text in assigned]
    kinds = [match.group(1) for match in unsigned if match]
    assert kinds == ["min", "max", "max", "min"]
    assert code.count(" = -5\n") == 2 and code.count(" = 1000\n") == 1
    assert code.count(" = cutlass.Uint64(cutlass.Int64(bound))\n") == 3
    # The rows of a [2, 4, 4] tensor under hl.grid are a computed fragment,
    # which has a lowering of its own: the same extremum.
    with cpu_render_target():
        rows = torch.empty(2, 4, 4, dtype=torch.uint64)
        bound = cpu_bind(clamp_rows_by_a_number, (rows, -5))
        fragment = bound.to_code(bound.config_spec.default_config())
    assert _selected_extrema(fragment) == ["max"]


def test_a_signed_value_of_the_loop_is_converted_to_uint64_through_int64() -> None:
    """``tile.begin - 5`` is an Int32 in the kernel, -5 in the first tile.
    The DSL widens by the signedness of the type it converts to, so
    ``cutlass.Uint64`` of it is 4294967291; through ``cutlass.Int64`` it is
    the 64 bits of -5, as torch converts a signed number and as the
    conversion was while a uint64 value was an ``Int64``: where a clamp
    takes it for its bound, which then is a number below zero in the tiles
    where it is one, and where a select takes it for a value.  The clamps
    by the numbers that are not below zero, zero among them, and of the
    values of other extrema are unsigned."""
    with cpu_render_target():
        elements = torch.empty(32, dtype=torch.uint64)
        bound = cpu_bind(clamps_of_computed_values, (elements, elements.clone(), 9))
        code = bound.to_code(bound.config_spec.default_config())
    numbers = re.findall(r"^\s+(\w+) = -5 \+ tile_begin_0$", code, re.MULTILINE)
    converted = re.findall(rf"^\s+(\w+) = {_UINT64}$", code, re.MULTILINE)
    of_the_loop = [target for target, source in converted if source in numbers]
    assert len(of_the_loop) == 3
    assert [target.startswith("scalar_tensor") for target in of_the_loop] == [
        False,
        False,
        True,
    ]
    # The clamps by the argument and, twice, by the number of the loop.
    assert _selected_extrema(code) == ["min", "max", "max"]
    for target in of_the_loop[:2]:
        assert f"if cutlass.Int64({target}) < 0 else" in code
    assigned = re.findall(r"^\s+v_\d+ = (.*)$", code, re.MULTILINE)
    # No number of the trace is below zero.
    assert not [text for text in assigned if re.fullmatch(_SIGNED_EXTREMUM, text)]
    # The maximum and its clamp by 5, the minimum and its clamp by 3, the
    # clamps by 7 and by 0.
    unsigned = [re.fullmatch(_UNSIGNED_EXTREMUM, text) for text in assigned]
    kinds = [match.group(1) for match in unsigned if match]
    assert kinds == ["max", "min", "min", "max", "min", "max"]
    assert cute_cast_text("value", "cutlass.Uint64") == (
        "cutlass.Uint64(cutlass.Int64(value))"
    )
    assert cute_cast_text("value", "cutlass.Uint32") == "cutlass.Uint32(value)"


@pytest.mark.parametrize("cutlass_name", ["Uint32", "Uint8", "Int64"])
def test_a_clamp_of_other_elements_by_a_number_is_lowered_as_before(
    cutlass_name: str,
) -> None:
    """Only uint64 elements changed their register type.  A clamp of uint32
    or uint8 elements by a number converts the number and compares
    unsigned, and one of int64 elements compares as it did: no extremum is
    taken in another type than the elements'."""
    dtype = getattr(torch, cutlass_name.lower())
    code = _clamps_code(dtype)
    assert not re.findall(_SIGNED_EXTREMUM, code, re.MULTILINE)
    extremum = (
        rf" = cute\.math\.(?:max|min)\(cutlass\.{cutlass_name}\(\w+\), "
        rf"cutlass\.{cutlass_name}\(\w+\), propagate_nan=True\)$"
    )
    assert len(re.findall(extremum, code, re.MULTILINE)) == 10
    if dtype is torch.uint8:
        # -5 and 1000 in eight bits.
        assert code.count(" = cutlass.Uint8(251)\n") == 2
        assert code.count(" = cutlass.Uint8(232)\n") == 1
    else:
        assert code.count(" = -5\n") == 2 and code.count(" = 1000\n") == 1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _clamp_by_an_integer_taken_at_a_hint(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    block_size = hl.register_block_size(x.size(0))
    high = min(block_size - 3, 3) * 128 - 128
    for tile in hl.tile(x.size(0), block_size=block_size):
        out[tile] = torch.clamp_max(x[tile], high)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _clamp_by_an_element_of_a_comprehension(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=32):
        high = [tile.begin * 3 for j in (0,)][0]  # noqa: RUF015
        out[tile] = torch.clamp_max(x[tile], high)
    return out


def _uint8_clamp_bound(kernel: Kernel[Any]) -> str:
    """What the kernel's clamp of uint8 elements takes for its bound: the
    text assigned to the second operand of its one extremum."""
    with cpu_render_target():
        bound = cpu_bind(kernel, (torch.empty(32, dtype=torch.uint8),))
        code = bound.to_code(bound.config_spec.default_config())
    (name,) = re.findall(
        r" = cute\.math\.min\(cutlass\.Uint8\(load\), cutlass\.Uint8\((\w+)\), ", code
    )
    (assigned,) = re.findall(rf"^\s+{name} = (.*)$", code, re.MULTILINE)
    return assigned


def test_a_uint8_clamp_by_an_integer_taken_at_a_hint_keeps_its_constant() -> None:
    """Tracing evaluates the host statement's ``min(block_size - 3, 3)`` at
    the hint of the block size, 32, and hands the clamp the Python integer
    256 (``KNOWN_GAPS.md``, ``python-number-taken-at-a-hint``).  Converted,
    that is 0 in eight bits, the bound that the kernel has at a block size
    of 4: the constant stays as it was."""
    bound = _uint8_clamp_bound(_clamp_by_an_integer_taken_at_a_hint)
    assert bound == "cutlass.Uint8(0)"


def test_a_uint8_clamp_by_an_element_of_a_comprehension_takes_the_runs_number() -> None:
    """An element of a comprehension over a loop value is the run's number,
    not the hint's: the clamp converts it as it converts ``tile.begin * 3``
    written in the loop, with no constant."""
    bound = _uint8_clamp_bound(_clamp_by_an_element_of_a_comprehension)
    assert re.fullmatch(r"cutlass\.Uint8\([a-z_]\w*\)", bound)
