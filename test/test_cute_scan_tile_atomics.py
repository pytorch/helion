"""Scan-then-atomic tile kernels on the CuTe backend (``examples/segment_reduction.py``).

GPU-free codegen checks for three lowerings and their seed, plus GPU numerics:

* the exact zero-add elision ``atomic_add(t, i, where(c, x, 0))`` ->
  ``if c: atomic_add(t, i, x)`` (``cute/atomic_ops.py``),
* the vector atomic flush ``red.global.add.v{V}.f32`` along a vectorized tile
  axis (same module),
* the loads-first lane unroll ``cute_lane_unroll`` without vector-loop sinking
  (``cute/unroll_lane_loads.py``),
* the ``cute_scan_tile`` seed and the knob's normalization.
"""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.unroll_lane_loads import _LevelPlan
from helion._testing import DEVICE
from helion._testing import code_and_output
from helion._testing import import_example
from helion._testing import patch_cute_mma_support
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import kernel_body
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

# The CPU lane runs the codegen checks; the GPU lane runs the numerics,
# marked ``cuda``.
pytestmark = pytest.mark.cpu_only

CPU = torch.device("cpu")

VECTOR_ATOMIC = "_cute_red_add_f32_vec("
SCALAR_ATOMIC = "cute.arch.atomic_add("
LOAD_LIST = "_lane_unroll_loads_"


# The example's kernel function, which the tests bind for the CuTe backend.
_segmented_reduction = import_example("segment_reduction").segmented_reduction_helion.fn


def _scatter_where(
    indices: torch.Tensor, x: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """Row-masked scatter-add into a fresh zeros output."""
    out = torch.zeros((num_nodes, x.size(1)), dtype=x.dtype, device=x.device)
    for tile_e, tile_f in hl.tile(x.shape):
        idxs = indices[tile_e]
        keep = (idxs % 2 == 0).unsqueeze(1)
        hl.atomic_add(out, [idxs, tile_f], torch.where(keep, x[tile_e, tile_f], 0.0))
    return out


def _scatter_where_flipped(
    indices: torch.Tensor, x: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """The zero on the ``where``'s true branch: the predicate is negated."""
    out = torch.zeros((num_nodes, x.size(1)), dtype=x.dtype, device=x.device)
    for tile_e, tile_f in hl.tile(x.shape):
        idxs = indices[tile_e]
        drop = (idxs % 2 == 1).unsqueeze(1)
        hl.atomic_add(out, [idxs, tile_f], torch.where(drop, 0.0, x[tile_e, tile_f]))
    return out


def _scatter_where_into_argument(
    indices: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The destination is a kernel input: it may hold -0.0, no elision."""
    for tile_e, tile_f in hl.tile(x.shape):
        idxs = indices[tile_e]
        keep = (idxs % 2 == 0).unsqueeze(1)
        hl.atomic_add(out, [idxs, tile_f], torch.where(keep, x[tile_e, tile_f], 0.0))
    return out


def _scatter_where_negative_zero(
    indices: torch.Tensor, x: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """A ``-0.0`` literal: not the ``+0`` the proof asks for, no elision."""
    out = torch.zeros((num_nodes, x.size(1)), dtype=x.dtype, device=x.device)
    for tile_e, tile_f in hl.tile(x.shape):
        idxs = indices[tile_e]
        keep = (idxs % 2 == 0).unsqueeze(1)
        hl.atomic_add(out, [idxs, tile_f], torch.where(keep, x[tile_e, tile_f], -0.0))
    return out


def _scatter_where_computed_zero(
    indices: torch.Tensor, x: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """The dropped operand is computed, not a literal: no elision."""
    out = torch.zeros((num_nodes, x.size(1)), dtype=x.dtype, device=x.device)
    for tile_e, tile_f in hl.tile(x.shape):
        idxs = indices[tile_e]
        keep = (idxs % 2 == 0).unsqueeze(1)
        vals = x[tile_e, tile_f]
        hl.atomic_add(out, [idxs, tile_f], torch.where(keep, vals, vals * 0.0))
    return out


def _where_add_used_result(x: torch.Tensor) -> torch.Tensor:
    """The atomic's old value is consumed: no elision."""
    out = torch.zeros_like(x)
    seen = torch.empty_like(x)
    for tile_e, tile_f in hl.tile(x.shape):
        vals = x[tile_e, tile_f]
        seen[tile_e, tile_f] = hl.atomic_add(
            out, [tile_e, tile_f], torch.where(vals > 0, vals, 0.0)
        )
    return seen


def _where_add_unused_result(x: torch.Tensor) -> torch.Tensor:
    """``_where_add_used_result`` without the consumer: elided."""
    out = torch.zeros_like(x)
    for tile_e, tile_f in hl.tile(x.shape):
        vals = x[tile_e, tile_f]
        hl.atomic_add(out, [tile_e, tile_f], torch.where(vals > 0, vals, 0.0))
    return out


def _scatter_where_empty(
    indices: torch.Tensor, x: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """A fresh allocation that is not zero-filled: no elision."""
    out = torch.empty((num_nodes, x.size(1)), dtype=x.dtype, device=x.device)
    for tile_e, tile_f in hl.tile(x.shape):
        idxs = indices[tile_e]
        keep = (idxs % 2 == 0).unsqueeze(1)
        hl.atomic_add(out, [idxs, tile_f], torch.where(keep, x[tile_e, tile_f], 0.0))
    return out


def _scatter_where_new_zeros(
    indices: torch.Tensor, x: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """The zeros come from the ``Tensor.new_zeros`` method: elided."""
    out = x.new_zeros((num_nodes, x.size(1)))
    for tile_e, tile_f in hl.tile(x.shape):
        idxs = indices[tile_e]
        keep = (idxs % 2 == 0).unsqueeze(1)
        hl.atomic_add(out, [idxs, tile_f], torch.where(keep, x[tile_e, tile_f], 0.0))
    return out


def _scatter_where_release(
    indices: torch.Tensor, x: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """A release RMW is a fence-carrying write: never skipped."""
    out = torch.zeros((num_nodes, x.size(1)), dtype=x.dtype, device=x.device)
    for tile_e, tile_f in hl.tile(x.shape):
        idxs = indices[tile_e]
        keep = (idxs % 2 == 0).unsqueeze(1)
        hl.atomic_add(
            out,
            [idxs, tile_f],
            torch.where(keep, x[tile_e, tile_f], 0.0),
            sem="release",
        )
    return out


def _scatter_where_ones(
    indices: torch.Tensor, x: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """A fresh allocation filled with ones: no elision."""
    out = torch.ones((num_nodes, x.size(1)), dtype=x.dtype, device=x.device)
    for tile_e, tile_f in hl.tile(x.shape):
        idxs = indices[tile_e]
        keep = (idxs % 2 == 0).unsqueeze(1)
        hl.atomic_add(out, [idxs, tile_f], torch.where(keep, x[tile_e, tile_f], 0.0))
    return out


def _scatter_where_and_store(
    indices: torch.Tensor, x: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """A plain store also writes the zeros output: no elision."""
    out = torch.zeros((num_nodes, x.size(1)), dtype=x.dtype, device=x.device)
    for tile_e, tile_f in hl.tile(x.shape):
        idxs = indices[tile_e]
        keep = (idxs % 2 == 0).unsqueeze(1)
        out[tile_e, tile_f] = x[tile_e, tile_f] * 0.0
        hl.atomic_add(out, [idxs, tile_f], torch.where(keep, x[tile_e, tile_f], 0.0))
    return out


def _scatter_where_int(
    indices: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Integers have no signed zero: elided even into a kernel input."""
    for tile_e, tile_f in hl.tile(x.shape):
        idxs = indices[tile_e]
        keep = (idxs % 2 == 0).unsqueeze(1)
        hl.atomic_add(out, [idxs, tile_f], torch.where(keep, x[tile_e, tile_f], 0))
    return out


def _scatter_where_per_element(
    indices: torch.Tensor, x: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """The predicate varies per column: elided per lane, never vectorized."""
    out = torch.zeros((num_nodes, x.size(1)), dtype=x.dtype, device=x.device)
    for tile_e, tile_f in hl.tile(x.shape):
        idxs = indices[tile_e]
        vals = x[tile_e, tile_f]
        hl.atomic_add(out, [idxs, tile_f], torch.where(vals > 0, vals, 0.0))
    return out


def _scatter_release(
    indices: torch.Tensor, x: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """Not a relaxed atomic: keeps the scalar form."""
    out = torch.zeros((num_nodes, x.size(1)), dtype=x.dtype, device=x.device)
    for tile_e, tile_f in hl.tile(x.shape):
        idxs = indices[tile_e]
        hl.atomic_add(out, [idxs, tile_f], x[tile_e, tile_f], sem="release")
    return out


def _column_count_beside_copy(
    x: torch.Tensor, counts: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A column count that is uniform along the row lane loop: the placement
    pass pins it to the first row lane."""
    for tile_e, tile_f in hl.tile(x.shape):
        hl.atomic_add(counts, [tile_f], 1.0)
        out[tile_e, tile_f] = x[tile_e, tile_f]
    return out


def _load_after_atomic(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The only load follows the atomic: nothing may move ahead of it."""
    for tile_e, tile_f in hl.tile(x.shape):
        hl.atomic_add(out, [tile_e, tile_f], 1.0)
        x[tile_e, tile_f] = out[tile_e, tile_f]
    return x


def _add(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.add(left, right)


def _row_scan(x: torch.Tensor) -> torch.Tensor:
    """A scan along the outer grid block of a row-major tile: seeded."""
    output = torch.empty_like(x)
    for tile_e, tile_f in hl.tile(x.shape):
        output[tile_e, tile_f] = hl.associative_scan(_add, x[tile_e, tile_f], dim=0)
    return output


def _column_scan(input_t: torch.Tensor) -> torch.Tensor:
    """A scan along the inner grid block of a tensor contiguous along the
    outer one (``x.t()``): the strip is not the innermost block."""
    output = torch.empty_like(input_t)
    for tile_f, tile_e in hl.tile(input_t.shape):
        output[tile_f, tile_e] = hl.associative_scan(
            _add, input_t[tile_f, tile_e], dim=1
        )
    return output


def _registered_scan(
    x: torch.Tensor, reverse: hl.constexpr, dim: hl.constexpr
) -> torch.Tensor:
    if reverse:
        columns = hl.register_block_size(x.size(1))
        rows = hl.register_block_size(x.size(0))
    else:
        rows = hl.register_block_size(x.size(0))
        columns = hl.register_block_size(x.size(1))
    output = torch.empty_like(x)
    for row, col in hl.tile(x.shape, block_size=[rows, columns]):
        output[row, col] = hl.associative_scan(_add, x[row, col], dim=dim)
    return output


def _pointwise_2d(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_e, tile_f in hl.tile(x.shape):
        out[tile_e, tile_f] = x[tile_e, tile_f] * 2
    return out


@pytest.fixture(autouse=True)
def _cpu_only(request: pytest.FixtureRequest) -> Iterator[None]:
    """Every test but the ``cuda``-marked GPU numerics runs with CUDA
    forbidden."""
    if request.node.get_closest_marker("cuda") is not None:
        yield
        return
    with (
        patch_cute_mma_support(),
        patch("torch.cuda.is_available", return_value=False),
        patch("torch.cuda._lazy_init", side_effect=AssertionError("CUDA forbidden")),
        patch("helion.runtime.kernel.target_device_capability", return_value=(10, 0)),
        patch(
            "helion._compiler.compile_environment.target_device_capability",
            return_value=(10, 0),
        ),
    ):
        yield


def _bind(
    fn: Callable[..., torch.Tensor], args: tuple[object, ...], **settings: Any
) -> Any:
    kernel = helion.kernel(fn, backend="cute", static_shapes=True, **settings)
    return kernel.bind(args)


def _codegen(
    fn: Callable[..., torch.Tensor],
    args: tuple[object, ...],
    *,
    fast_math: bool = False,
    **overrides: Any,
) -> str:
    bound = _bind(fn, args, fast_math=fast_math)
    config = bound.config_spec.default_config()
    if overrides:
        config = helion.Config(**{**config.config, **overrides})
    return kernel_body(bound.to_code(config))


def _segment_args(
    num_elements: int = 4096, num_features: int = 128, num_nodes: int = 64
) -> tuple[torch.Tensor, torch.Tensor, int]:
    return (
        torch.zeros(num_elements, dtype=torch.int64, device=CPU),
        torch.zeros(num_elements, num_features, device=CPU),
        num_nodes,
    )


def _scatter_args(
    num_elements: int = 256, num_features: int = 128, num_nodes: int = 16
) -> tuple[torch.Tensor, torch.Tensor, int]:
    return (
        torch.zeros(num_elements, dtype=torch.int64, device=CPU),
        torch.zeros(num_elements, num_features, device=CPU),
        num_nodes,
    )


# One thread per 4-wide column strip owning the whole scan axis.
STRIP = {
    "block_sizes": [16, 128],
    "num_threads": [1, 32],
    "cute_vector_widths": [1, 4],
}
# Two strided threads on the scan axis (the study's shape1 winner's layout).
STRIDED = {
    "block_sizes": [32, 32],
    "num_threads": [2, 0],
    "cute_lane_layouts": ["strided", "blocked"],
}


# --------------------------------------------------------------------------
# zero-add elision
# --------------------------------------------------------------------------


def test_segment_reduction_elides_the_zero_adds_under_fast_math() -> None:
    code = _codegen(_segmented_reduction, _segment_args(), fast_math=True, **STRIDED)
    guarded = re.search(r"if v_\d+:\n\s+" + re.escape(SCALAR_ATOMIC), code)
    assert guarded is not None, code
    # The addend is the scan output itself; the dead ``where`` select is gone.
    assert "val=cutlass.Float32(scan_out" in code
    assert "segment_vals" not in code


def test_float_elision_stays_off_without_fast_math() -> None:
    """Flush-to-zero atomics leave no bit-exact proof for floats: the default
    build adds every lane's ``where`` value, scalar or vector."""
    code = _codegen(_segmented_reduction, _segment_args(), **STRIDED)
    assert re.search(r"if .*:\n\s+" + re.escape(SCALAR_ATOMIC), code) is None, code
    assert "val=cutlass.Float32(segment_vals)" in code
    code = _codegen(_segmented_reduction, _segment_args(), **STRIP)
    assert "_tile_atomic_vals_1_0.append(cutlass.Float32(segment_vals" in code
    assert re.search(r"if v_\d+:\n\s+" + re.escape(VECTOR_ATOMIC), code) is None, code
    assert VECTOR_ATOMIC in code


def test_elision_negates_a_zero_on_the_true_branch() -> None:
    code = _codegen(_scatter_where_flipped, _scatter_args(), fast_math=True)
    assert re.search(r"if not v_\d+:\n\s+" + re.escape(SCALAR_ATOMIC), code), code


_UNGUARDED_WHERE_ADD = r"cute.arch.atomic_add\(.*val=cutlass.Float32\(where\)"


def _refusal_cases() -> list[
    tuple[str, Callable[..., torch.Tensor], tuple[object, ...]]
]:
    """One failing proof condition each (``_cute_where_zero_elision``)."""
    indices, x, num_nodes = _scatter_args()
    out = torch.zeros(num_nodes, x.size(1), device=CPU)
    return [
        (
            "caller-provided destination",
            _scatter_where_into_argument,
            (indices, x, out),
        ),
        ("torch.empty destination", _scatter_where_empty, (indices, x, num_nodes)),
        ("torch.ones destination", _scatter_where_ones, (indices, x, num_nodes)),
        ("destination also stored", _scatter_where_and_store, (indices, x, num_nodes)),
        ("-0.0 literal", _scatter_where_negative_zero, (indices, x, num_nodes)),
        ("computed zero", _scatter_where_computed_zero, (indices, x, num_nodes)),
        ("used result", _where_add_used_result, (x,)),
        ("release semantics", _scatter_where_release, (indices, x, num_nodes)),
    ]


@pytest.mark.parametrize(
    ("fn", "args"),
    [pytest.param(fn, args, id=name) for name, fn, args in _refusal_cases()],
)
def test_elision_fails_closed_when_one_proof_condition_is_missing(
    fn: Callable[..., torch.Tensor], args: tuple[object, ...]
) -> None:
    code = _codegen(fn, args, fast_math=True)
    assert not re.search(r"if .*:\n\s+" + re.escape(SCALAR_ATOMIC), code), code
    assert re.search(_UNGUARDED_WHERE_ADD, code), code


def test_elision_admits_a_new_zeros_destination() -> None:
    """``x.new_zeros(...)`` is the same fresh ``+0`` allocation as
    ``torch.zeros``; the default build still adds every lane."""
    code = _codegen(_scatter_where_new_zeros, _scatter_args(), fast_math=True)
    assert re.search(r"if v_\d+:\n\s+" + re.escape(SCALAR_ATOMIC), code), code
    assert not re.search(_UNGUARDED_WHERE_ADD, code), code
    code = _codegen(_scatter_where_new_zeros, _scatter_args())
    assert not re.search(r"if .*:\n\s+" + re.escape(SCALAR_ATOMIC), code), code
    assert re.search(_UNGUARDED_WHERE_ADD, code), code


def test_elision_admits_the_unused_result_form_of_the_used_result_case() -> None:
    _, x, _ = _scatter_args()
    code = _codegen(_where_add_unused_result, (x,), fast_math=True)
    assert re.search(r"if v_\d+:\n\s+" + re.escape(SCALAR_ATOMIC), code), code
    assert not re.search(_UNGUARDED_WHERE_ADD, code), code


def test_integer_adds_elide_without_a_destination_proof_or_fast_math() -> None:
    indices, _, _ = _scatter_args()
    ints = torch.zeros(256, 128, dtype=torch.int32, device=CPU)
    int_out = torch.zeros(16, 128, dtype=torch.int32, device=CPU)
    code = _codegen(_scatter_where_int, (indices, ints, int_out))
    assert re.search(r"if v_\d+:\n\s+" + re.escape(SCALAR_ATOMIC), code), code


# --------------------------------------------------------------------------
# vector atomics
# --------------------------------------------------------------------------


def test_strip_layout_flushes_one_vector_atomic_per_row() -> None:
    code = _codegen(_segmented_reduction, _segment_args(), fast_math=True, **STRIP)
    assert SCALAR_ATOMIC not in code
    assert "_tile_atomic_vals_1_0 = []" in code
    assert "_tile_atomic_vals_1_0.append(cutlass.Float32(scan_out" in code
    flush = re.search(
        r"if v_\d+:\n\s+_cute_red_add_f32_vec\(\(output\.iterator \+ "
        r"cute\.crd2idx\(\(cutlass\.Int32\(idxs\), lane_base_1\), output\.layout\)\)"
        r"\.llvm_ptr, _tile_atomic_vals_1_0\)",
        code,
    )
    assert flush is not None, code
    # The flush sits after the constexpr vector loop, at the lane loop level.
    vloop = code.index("for vec_lane_1 in cutlass.range_constexpr(4):")
    assert flush.start() > vloop
    flush_indent = len(code[: flush.start()].rsplit("\n", 1)[-1])
    vloop_indent = len(code[:vloop].rsplit("\n", 1)[-1])
    assert flush_indent == vloop_indent


def test_two_wide_vectors_flush_a_v2_atomic() -> None:
    code = _codegen(
        _segmented_reduction,
        _segment_args(),
        block_sizes=[16, 64],
        num_threads=[1, 32],
        cute_vector_widths=[1, 2],
    )
    assert VECTOR_ATOMIC in code
    assert "for vec_lane_1 in cutlass.range_constexpr(2):" in code
    assert SCALAR_ATOMIC not in code


def test_vector_atomic_declines_unaligned_release_and_per_lane_sites() -> None:
    # A column extent that is not a multiple of the vector width: the chunk
    # mask is not uniform, so the scalar (elided) atomics stay.
    code = _codegen(
        _segmented_reduction,
        _segment_args(num_features=98),
        block_sizes=[16, 128],
        num_threads=[1, 32],
        cute_vector_widths=[1, 4],
    )
    assert VECTOR_ATOMIC not in code
    assert SCALAR_ATOMIC in code
    # A non-relaxed atomic keeps the scalar form.
    code = _codegen(
        _scatter_release,
        _scatter_args(),
        block_sizes=[16, 128],
        num_threads=[1, 32],
        cute_vector_widths=[1, 4],
    )
    assert VECTOR_ATOMIC not in code
    assert "sem='release'" in code
    # A predicate that varies per column: elided per lane, but a lane-varying
    # guard cannot predicate one vector reduction.
    code = _codegen(
        _scatter_where_per_element,
        _scatter_args(),
        fast_math=True,
        block_sizes=[16, 128],
        num_threads=[1, 32],
        cute_vector_widths=[1, 4],
    )
    assert VECTOR_ATOMIC not in code
    assert re.search(r"if v_\d+:\n\s+" + re.escape(SCALAR_ATOMIC), code), code


def test_vector_atomic_uniform_along_a_lane_loop_runs_in_its_first_lane() -> None:
    # ``counts[tile_f]`` does not vary with the row lane loop: the lane-loop
    # placement pins its adds to the loop's first lane, where the packet
    # (``atomic_packets.py``) stays.
    x = torch.randn(64, 128, dtype=torch.float32)
    counts = torch.zeros(128, dtype=torch.float32)
    code = _codegen(
        _column_count_beside_copy,
        (x, counts, torch.empty_like(x)),
        block_sizes=[16, 128],
        num_threads=[1, 32],
        cute_vector_widths=[1, 4],
    )
    assert SCALAR_ATOMIC not in code, code
    assert re.search(r"if lane_0 == 0:\n\s+" + re.escape(VECTOR_ATOMIC), code), code


def _add_to_a_row_that_changes(
    x: torch.Tensor, out: torch.Tensor, rows: torch.Tensor, ahead: hl.constexpr
) -> None:
    for tile_e, tile_f in hl.tile(x.shape):
        row = tile_e.index + 0
        value = x[tile_e, tile_f]
        if not ahead:
            hl.atomic_add(out, [row, tile_f], value)
        for _step in range(3):
            row = row + 1
            value = value + 1  # one per lane, and ``row`` is not
        if ahead:
            hl.atomic_add(out, [row, tile_f], value)
        rows[tile_e, tile_f] = row[:, None].to(rows.dtype)


@pytest.mark.parametrize("ahead", [True, False])
def test_a_vector_atomic_adds_to_the_row_of_its_own_place(ahead: bool) -> None:
    # The flush follows the lanes, where the row is the one of the last step.
    out = torch.zeros(67, 128)
    code = _codegen(
        _add_to_a_row_that_changes,
        (torch.randn(64, 128), out, torch.zeros(64, 128), ahead),
        block_sizes=[16, 128],
        num_threads=[1, 32],
        cute_vector_widths=[1, 4],
    )
    assert SCALAR_ATOMIC not in code, code
    (flush,) = [line for line in code.splitlines() if f"{VECTOR_ATOMIC}(" in line]
    assert ("_first" in flush) == (not ahead), code


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("ahead", [True, False])
def test_adds_to_a_row_that_changes_match_eager(ahead: bool) -> None:
    x = torch.arange(64 * 128, dtype=torch.float32, device=DEVICE).view(64, 128)
    args, expected = (
        (x, x.new_zeros(67, 128), x.new_zeros(64, 128), ahead) for _ in range(2)
    )
    eager = helion.RefMode.EAGER
    helion.kernel(_add_to_a_row_that_changes, ref_mode=eager)(*expected)
    config = helion.Config(
        block_sizes=[16, 128], num_threads=[1, 32], cute_vector_widths=[1, 4]
    )
    bound = _bind(_add_to_a_row_that_changes, args)
    bound.compile_config(config)(*args)
    assert torch.equal(args[1], expected[1])
    assert torch.equal(args[2], expected[2])


def _scatter_where_a_later_predicate_says(
    indices: torch.Tensor, x: torch.Tensor, num_nodes: int, loop: hl.constexpr
) -> torch.Tensor:
    """``keep`` is one value for a row at first, and one per element behind the
    loop or the branch."""
    out = torch.zeros((num_nodes, x.size(1)), dtype=x.dtype, device=x.device)
    for tile_e, tile_f in hl.tile(x.shape):
        idxs = indices[tile_e]
        vals = x[tile_e, tile_f]
        keep = (idxs[:, None] >= 0).expand_as(vals)
        if loop:
            for _step in range(3):
                keep = vals > 0
        elif num_nodes > 1:
            keep = vals > 0
        hl.atomic_add(out, [idxs, tile_f], torch.where(keep, vals, 0.0))
    return out


@pytest.mark.parametrize("loop", [True, False])
def test_vector_atomic_declines_a_predicate_that_varies_later(loop: bool) -> None:
    # ``if v_1:`` around the flush of a packet would test the last lane's
    # ``keep`` for all of its lanes.
    code = _codegen(
        _scatter_where_a_later_predicate_says,
        (*_segment_args(64, 128, 5), loop),
        fast_math=True,
        **STRIP,
    )
    assert VECTOR_ATOMIC not in code, code
    assert re.search(r"if v_\d+:\n\s+" + re.escape(SCALAR_ATOMIC), code), code


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("loop", [True, False])
def test_adds_under_a_predicate_that_varies_later_match_eager(loop: bool) -> None:
    x = (torch.arange(64 * 128, device=DEVICE).view(64, 128) % 7 - 3).float()
    args = (torch.arange(64, device=DEVICE) % 5, x, 5, loop)
    eager = helion.RefMode.EAGER
    expected = helion.kernel(_scatter_where_a_later_predicate_says, ref_mode=eager)(
        *args
    )
    bound = _bind(_scatter_where_a_later_predicate_says, args, fast_math=True)
    out = bound.compile_config(helion.Config(**STRIP))(*args)
    assert torch.equal(out, expected)


def _scatter_ahead_of_a_later_predicate(
    indices: torch.Tensor, x: torch.Tensor, num_nodes: int, positive: torch.Tensor
) -> torch.Tensor:
    """``keep`` is one value for a row at the atomic, and one per element behind
    it."""
    out = torch.zeros((num_nodes, x.size(1)), dtype=x.dtype, device=x.device)
    for tile_e, tile_f in hl.tile(x.shape):
        idxs = indices[tile_e]
        vals = x[tile_e, tile_f]
        keep = (idxs[:, None] >= 2).expand_as(vals)
        hl.atomic_add(out, [idxs, tile_f], torch.where(keep, vals, 0.0))
        for _step in range(3):
            keep = vals > 0
        positive[tile_e, tile_f] = keep
    return out


def test_a_vector_atomic_keeps_the_predicate_of_its_own_place() -> None:
    # The flush follows the lanes, where ``v_1`` is the last lane's ``vals > 0``.
    args = (*_segment_args(64, 128, 5), torch.zeros(64, 128, dtype=torch.bool))
    code = _codegen(_scatter_ahead_of_a_later_predicate, args, fast_math=True, **STRIP)
    assert re.search(r"if v_\d+_first:\n\s+" + re.escape(VECTOR_ATOMIC), code), code


@pytest.mark.cuda
@skipIfNotCUDA()
def test_adds_ahead_of_a_predicate_that_varies_later_match_eager() -> None:
    x = (torch.arange(64 * 128, device=DEVICE).view(64, 128) % 7 - 3).float()
    indices = torch.arange(64, device=DEVICE) % 5
    seen, expected_seen = (torch.zeros_like(x, dtype=torch.bool) for _ in range(2))
    eager = helion.RefMode.EAGER
    expected = helion.kernel(_scatter_ahead_of_a_later_predicate, ref_mode=eager)(
        indices, x, 5, expected_seen
    )
    args = (indices, x, 5, seen)
    bound = _bind(_scatter_ahead_of_a_later_predicate, args, fast_math=True)
    assert torch.equal(bound.compile_config(helion.Config(**STRIP))(*args), expected)
    assert torch.equal(seen, expected_seen)


def test_vector_atomic_needs_an_sm90_target() -> None:
    """``red.global.add.v4.f32`` is sm_90+: below that (or unknown) the site
    keeps the scalar atomic."""
    for capability in ((8, 0), None):
        with patch(
            "helion._compiler.compile_environment.target_device_capability",
            return_value=capability,
        ):
            code = _codegen(_segmented_reduction, _segment_args(), **STRIP)
        assert VECTOR_ATOMIC not in code, capability
        assert SCALAR_ATOMIC in code, capability


# --------------------------------------------------------------------------
# loads-first lane unroll
# --------------------------------------------------------------------------


def test_lane_unroll_issues_every_load_before_the_first_atomic() -> None:
    code = _codegen(_segmented_reduction, _segment_args(), **STRIP, cute_lane_unroll=16)
    assert code.count("for lane_0 in cutlass.range_constexpr(16):") == 2
    assert "for lane_0 in range(16):" not in code
    load_phase = code.index("for lane_0 in cutlass.range_constexpr(16):")
    compute_phase = code.index(
        "for lane_0 in cutlass.range_constexpr(16):", load_phase + 1
    )
    # Three loads per row move: the row index, the next row index (masked)
    # and the 16-byte value packet, in that order of appearance.
    lists = re.findall(r"(_lane_unroll_loads_\d+) = \[\]", code)
    assert len(lists) == 3
    for name in lists:
        assert code.index(f"{name}.append(") < compute_phase
        assert code.index(f"{name}[", compute_phase) > compute_phase
    assert (
        f"_tile_unroll_vec_1_0 = {lists[2]}[(lane_0) * 1 + lane_1]" in code
        or f"_tile_unroll_vec_1_0 = {lists[2]}[lane_0 * 1 + lane_1]" in code
    )
    # No load is left in the compute phase and no memory effect precedes it.
    compute = code[compute_phase:]
    assert ".load()" not in compute
    assert "cute.arch.load(" not in compute
    assert VECTOR_ATOMIC not in code[:compute_phase]
    assert VECTOR_ATOMIC in compute


def test_partial_lane_unroll_rolls_the_remaining_trips() -> None:
    code = _codegen(
        _segmented_reduction,
        _segment_args(),
        block_sizes=[32, 128],
        num_threads=[1, 32],
        cute_vector_widths=[1, 4],
        cute_lane_unroll=8,
    )
    assert "for lane_0_blk in range(4):" in code
    assert code.count("for lane_0_u in cutlass.range_constexpr(8):") == 2
    assert code.count("lane_0 = lane_0_blk * 8 + lane_0_u") == 2
    # The lists are rebuilt per rolled trip and indexed by the constexpr lane.
    outer = code.index("for lane_0_blk in range(4):")
    assert code.index("_lane_unroll_loads_0 = []") > outer
    assert re.search(r"= _lane_unroll_loads_\d+\[lane_0_u\]", code)


@pytest.mark.parametrize(
    ("columns", "unroll", "unrolled"),
    [
        # Four column packets per row: 8 rows would hold 32 packets live,
        # twice ``_MAX_LIVE_PACKETS``, so the knob unrolls 4 rows.
        (512, 8, 4),
        # Sixteen per row: two rows already hold 32, so the knob declines
        # and the knob-off kernel is regenerated.
        (2048, 4, 1),
    ],
)
def test_lane_unroll_counts_every_packet_of_a_nested_lane_loop(
    columns: int, unroll: int, unrolled: int
) -> None:
    # The load phase appends a packet on every trip of the nested column lane
    # loop; the budget counted one trip of it, so these unrolled 8 and 4 rows
    # holding 32 and 64 packets.
    x = torch.zeros(64, columns, dtype=torch.bfloat16, device=CPU)
    config = {
        "block_sizes": [8, columns],
        "num_threads": [1, 32],
        "cute_vector_widths": [1, 4],
    }
    code = _codegen(_pointwise_2d, (x,), **config, cute_lane_unroll=unroll)
    if unrolled == 1:
        assert code == _codegen(_pointwise_2d, (x,), **config)
        assert LOAD_LIST not in code
    else:
        assert "for lane_0_blk in range(2):" in code
        assert code.count(f"for lane_0_u in cutlass.range_constexpr({unrolled}):") == 2


def test_lane_unroll_copy_budget_adds_sibling_nested_levels() -> None:
    # Nested levels that run one after another in a lane body add their
    # trace-time copies, as packet_count adds their packets; a level nested in
    # another multiplies.  (The planner stops hoisting at a lane body's first
    # nested loop, so no kernel builds sibling levels yet.)
    def level(extent: int, *nested: _LevelPlan) -> _LevelPlan:
        loop = ast.parse("for lane in range(1):\n    pass").body[0]
        assert isinstance(loop, ast.For)
        return _LevelPlan(loop, extent, list(nested))

    assert level(8).nested_product() == 1
    assert level(8, level(4)).nested_product() == 4
    assert level(8, level(4), level(4)).nested_product() == 8
    assert level(8, level(4, level(2)), level(4)).nested_product() == 12


def test_lane_unroll_without_a_lane_loop_or_a_movable_load_changes_nothing() -> None:
    # No lane loop: every row of the tile has its own thread.
    args = _segment_args()
    plain = _codegen(_segmented_reduction, args, num_threads=[0, 32])
    unrolled = _codegen(
        _segmented_reduction, args, num_threads=[0, 32], cute_lane_unroll=8
    )
    assert plain == unrolled
    # A lane loop whose only load follows the atomic: the pass declines and
    # the knob-off kernel is regenerated.
    x = torch.zeros(256, 128, device=CPU)
    out = torch.zeros(256, 128, device=CPU)
    plain = _codegen(
        _load_after_atomic, (x, out), block_sizes=[16, 128], num_threads=[1, 32]
    )
    unrolled = _codegen(
        _load_after_atomic,
        (x, out),
        block_sizes=[16, 128],
        num_threads=[1, 32],
        cute_lane_unroll=16,
    )
    assert plain == unrolled
    assert LOAD_LIST not in unrolled
    assert "for lane_0 in range(16):" in unrolled


# The next-row index read with a streaming hint (an 8-byte scalar, which
# ``lower_scalar_policy_loads`` spells as exact-policy PTX).
_STREAMING_NEXT_INDEX = ["", "", "streaming"]


def test_lane_unroll_moves_lowered_scalar_cache_policy_loads() -> None:
    # The hinted 8-byte scalar load lowers to the exact-policy PTX helper, so
    # the unroll takes its body: the load moves to the load phase with its
    # hint.
    args = _segment_args()
    plain = _codegen(
        _segmented_reduction,
        args,
        **STRIP,
        load_eviction_policies=_STREAMING_NEXT_INDEX,
    )
    unrolled = _codegen(
        _segmented_reduction,
        args,
        **STRIP,
        load_eviction_policies=_STREAMING_NEXT_INDEX,
        cute_lane_unroll=16,
    )
    assert "_cute_scalar_policy_load(" in plain
    assert LOAD_LIST not in plain
    assert LOAD_LIST in unrolled
    assert "cutlass.Int64, 'streaming'" in unrolled


def test_lane_unroll_normalizes_to_one_without_a_grid_lane_loop() -> None:
    bound = _bind(_segmented_reduction, _segment_args())
    spec = bound.config_spec

    def normalized(**overrides: Any) -> int:
        config = helion.Config(**{**spec.default_config().config, **overrides})
        return spec.normalized_config(config).config.get("cute_lane_unroll", 1)

    assert normalized(num_threads=[0, 32], cute_lane_unroll=8) == 1
    assert (
        normalized(block_sizes=[16, 128], num_threads=[1, 32], cute_lane_unroll=8) == 8
    )
    assert (
        normalized(block_sizes=[16, 128], num_threads=[16, 128], cute_lane_unroll=8)
        == 1
    )


# --------------------------------------------------------------------------
# seed
# --------------------------------------------------------------------------


def test_scan_tile_seed_targets_the_column_strip_layout() -> None:
    bound = _bind(_segmented_reduction, _segment_args())
    seeds = [
        config.config
        for config in bound.config_spec.compiler_seed_configs
        if config.config.get("cute_lane_unroll", 1) > 1
    ]
    assert seeds[0] == {
        "block_sizes": [16, 128],
        "num_threads": [1, 32],
        "cute_vector_widths": [1, 4],
        "cute_lane_unroll": 16,
    }
    assert {
        "block_sizes": [32, 128],
        "num_threads": [1, 32],
        "cute_vector_widths": [1, 4],
        "cute_lane_unroll": 16,
    } in seeds
    # Seeding opens the unroll depth to the search.
    seen: list[Any] = []

    def record(fragment: Any) -> Any:
        seen.append(fragment)
        return fragment.default()

    bound.config_spec.flat_config(record)
    choices = [
        tuple(fragment.search_choices or ())
        for fragment in seen
        if getattr(fragment, "choices", None) == (1, 2, 4, 8, 16)
    ]
    assert (1, 2, 4, 8, 16) in choices


def _unroll_seeds(bound: Any) -> list[dict[str, Any]]:
    return [
        config.config
        for config in bound.config_spec.compiler_seed_configs
        if config.config.get("cute_lane_unroll", 1) > 1
        # (The seed of ``CuteAtomicAddSlotsHeuristic`` is not for the scan.)
        and "cute_atomic_add_slots" not in config.config
    ]


def test_scan_tile_seed_skips_kernels_without_a_scan() -> None:
    bound = _bind(_pointwise_2d, (torch.zeros(4096, 128, device=CPU),))
    assert not _unroll_seeds(bound)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("transposed", [False, True])
def test_scan_tile_seed_follows_grid_order(reverse: bool, transposed: bool) -> None:
    x = torch.zeros(4096, 128, device=CPU)
    if transposed:
        x = x.t()
    bound = _bind(_registered_scan, (x, reverse, int(transposed)))
    seeds = _unroll_seeds(bound)
    if transposed:
        assert not seeds
        return
    assert seeds
    row, col = (1, 0) if reverse else (0, 1)
    spec = bound.config_spec
    for seed in seeds:
        assert spec.block_sizes.config_get(seed["block_sizes"], col) == 128
        assert spec.num_threads.config_get(seed["num_threads"], row) == 1
        assert spec.num_threads.config_get(seed["num_threads"], col) == 32
        assert spec.cute_vector_widths.config_get(seed["cute_vector_widths"], col) == 4
        assert LOAD_LIST in bound.to_code(helion.Config(**seed))


def test_scan_tile_seed_skips_layouts_the_vector_protocol_cannot_realise() -> None:
    # 98 columns: no 16-byte packet covers the strip.
    assert not _unroll_seeds(
        _bind(_segmented_reduction, _segment_args(num_features=98))
    )
    # A transposed input: the contiguous strip is the outer grid block.
    transposed = torch.zeros(4096, 128, device=CPU).t()
    assert not _unroll_seeds(_bind(_column_scan, (transposed,)))
    # The same scan with the contiguous strip on the inner block keeps its seed.
    assert _unroll_seeds(_bind(_row_scan, (torch.zeros(4096, 128, device=CPU),)))


# --------------------------------------------------------------------------
# GPU numerics
# --------------------------------------------------------------------------


def _reference(indices: torch.Tensor, x: torch.Tensor, num_nodes: int) -> torch.Tensor:
    out = torch.zeros(num_nodes, x.size(1), dtype=x.dtype, device=x.device)
    return out.index_add_(0, indices, x)


def _index_patterns(num_elements: int, num_nodes: int) -> dict[str, torch.Tensor]:
    """Sorted segment ids, one of them a single segment on node 0: the
    kernel masks the next-row id of the last row with 0, so that row also
    ends its segment explicitly, which a partial last tile on node 0 needs.
    """
    generator = torch.Generator().manual_seed(1)
    sorted_random = torch.randint(
        0, num_nodes, (num_elements,), generator=generator
    ).sort()[0]
    # Segments of 33 rows straddle every 16- and 32-row tile boundary; the
    # last node ids stay empty.
    spans = torch.arange(num_elements) // 33
    return {
        "sorted_random": sorted_random,
        "single_segment": torch.zeros(num_elements, dtype=torch.int64),
        "one_row_segments": torch.arange(num_elements) % num_nodes,
        "tile_spanning": spans.clamp(max=num_nodes - 1),
    }


_GPU_CONFIGS: dict[str, dict[str, Any]] = {
    "strip_16_unrolled": {**STRIP, "cute_lane_unroll": 16},
    "strip_32_partial": {
        "block_sizes": [32, 128],
        "num_threads": [1, 32],
        "cute_vector_widths": [1, 4],
        "cute_lane_unroll": 8,
    },
    "strip_4": {
        "block_sizes": [4, 128],
        "num_threads": [1, 32],
        "cute_vector_widths": [1, 4],
        "cute_lane_unroll": 4,
    },
    "strip_v2": {
        "block_sizes": [16, 64],
        "num_threads": [1, 32],
        "cute_vector_widths": [1, 2],
        "cute_lane_unroll": 16,
    },
    "strided_vector": {
        "block_sizes": [32, 128],
        "num_threads": [2, 32],
        "cute_vector_widths": [1, 4],
        "cute_lane_layouts": ["strided", "blocked"],
        "cute_lane_unroll": 16,
    },
    "strided_scalar": STRIDED,
}


@pytest.mark.cuda
@skipIfNotCUDA()
# 36 cases, the full product: the six configs are distinct lowerings (lane
# unrolls of 16, 8 and 4, 2-wide vectors, strided vector and scalar lanes);
# the shapes end their row tiles evenly (4096) or not (2000 in 32-row tiles,
# 1000 in 16- and 32-row tiles), the last with a partial vector of columns
# (98); fast_math switches every lowering's zero-add elision, which must
# keep each flush, a partial last tile's last row included.
@pytest.mark.parametrize("fast_math", [False, True])
@pytest.mark.parametrize("name", sorted(_GPU_CONFIGS))
@pytest.mark.parametrize(
    ("num_elements", "num_features", "num_nodes"),
    [(2000, 128, 100), (4096, 128, 64), (1000, 98, 30)],
)
def test_segmented_reduction_matches_index_add(
    name: str, num_elements: int, num_features: int, num_nodes: int, fast_math: bool
) -> None:
    kernel = helion.kernel(
        _segmented_reduction, backend="cute", static_shapes=True, fast_math=fast_math
    )
    x = torch.randn(num_elements, num_features, device=DEVICE)
    for pattern, indices in _index_patterns(num_elements, num_nodes).items():
        indices = indices.to(DEVICE)
        code, out = code_and_output(
            kernel, (indices, x, num_nodes), **_GPU_CONFIGS[name]
        )
        expected = _reference(indices, x, num_nodes)
        torch.testing.assert_close(
            out,
            expected,
            rtol=1e-4,
            atol=1e-3,
            msg=lambda m, pattern=pattern: f"{pattern}: {m}",
        )
        if name.startswith("strip") and num_features % 4 == 0:
            assert VECTOR_ATOMIC in code
        # A partial column tile keeps every load inside the per-element
        # V-loop, which the unroll leaves alone (knob-off code).
        if _GPU_CONFIGS[name].get("cute_lane_unroll", 1) > 1 and num_features % 4 == 0:
            assert LOAD_LIST in code
        # The elision must not depend on the data: a second input through
        # the same config.
        y = torch.randn_like(x)
        _, out = code_and_output(kernel, (indices, y, num_nodes), **_GPU_CONFIGS[name])
        torch.testing.assert_close(
            out,
            _reference(indices, y, num_nodes),
            rtol=1e-4,
            atol=1e-3,
            msg=lambda m, pattern=pattern: f"{pattern}: {m}",
        )


@pytest.mark.cuda
@skipIfNotCUDA()
def test_lane_unroll_over_a_streaming_scalar_load_matches_index_add() -> None:
    """The unrolled body holding the hinted next-row index load compiles and
    computes the segment sums (the CuTe DSL aborts on this form when the
    hint reaches NVVM as an extended load, which
    ``lower_scalar_policy_loads`` rules out)."""
    kernel = helion.kernel(_segmented_reduction, backend="cute", static_shapes=True)
    x = torch.randn(4096, 128, device=DEVICE)
    indices = _index_patterns(4096, 64)["sorted_random"].to(DEVICE)
    code, out = code_and_output(
        kernel,
        (indices, x, 64),
        **STRIP,
        load_eviction_policies=_STREAMING_NEXT_INDEX,
        cute_lane_unroll=16,
    )
    # The unrolled form, with the hinted load lowered to exact-policy PTX.
    assert LOAD_LIST in code
    assert "cutlass.Int64, 'streaming'" in code
    torch.testing.assert_close(out, _reference(indices, x, 64), rtol=1e-4, atol=1e-3)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_elided_scatter_matches_the_unelided_sum() -> None:
    """``fast_math`` elision vs every add issued, on +0.0, -0.0, NaN, inf and
    a subnormal.  Zeros compare sign-insensitively: a flushed negative
    underflow can leave ``-0.0`` in a cell the unelided kernel would reset
    to ``+0.0`` with its zero add, which is the deviation ``fast_math``
    accepts (``_cute_where_zero_elision``)."""
    indices = torch.randint(0, 16, (256,), device=DEVICE).sort()[0]
    x = torch.randn(256, 128, device=DEVICE)
    # Special values in separate column classes, so the NaNs do not swallow
    # every other class of the node rows they land on.
    x[::3, 0::4] = 0.0
    x[1::7, 1::4] = -0.0
    x[2::11, 2::4] = float("nan")
    x[3::13, 3::4] = 1e-40  # an fp32 subnormal; the atomic flushes it to +0.0
    x[4::17, 0::4] = float("inf")
    elided = helion.kernel(
        _scatter_where, backend="cute", static_shapes=True, fast_math=True
    )
    code, out = code_and_output(elided, (indices, x, 16), **STRIP)
    assert VECTOR_ATOMIC in code
    assert re.search(r"if v_\d+:\n\s+" + re.escape(VECTOR_ATOMIC), code)
    # The shipping default issues every lane's add, zeros included, and the
    # same sum through a destination the proof rejects (ones, not zeros).
    plain = helion.kernel(_scatter_where, backend="cute", static_shapes=True)
    code, default = code_and_output(plain, (indices, x, 16), **STRIP)
    assert re.search(r"if v_\d+:\n", code) is None
    ones = helion.kernel(_scatter_where_ones, backend="cute", static_shapes=True)
    code, from_ones = code_and_output(ones, (indices, x, 16), **STRIP)
    assert re.search(r"if v_\d+:\n", code) is None
    torch.testing.assert_close(out, default, rtol=1e-3, atol=1e-4, equal_nan=True)
    torch.testing.assert_close(
        out, from_ones - 1.0, rtol=1e-3, atol=1e-4, equal_nan=True
    )
    keep = (indices % 2 == 0).unsqueeze(1)
    expected = _reference(indices, torch.where(keep, x, 0.0), 16)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-4, equal_nan=True)
    assert torch.equal(torch.isnan(out), torch.isnan(expected))
    assert torch.isnan(out).any() and torch.isinf(out).any()


@pytest.mark.parametrize(
    "dtype,helper",
    [
        (torch.float16, "_cute_red_add_f16_vec("),
        (torch.bfloat16, "_cute_red_add_bf16_vec("),
    ],
)
def test_half_output_vector_lanes_flush_packed_reductions(
    dtype: torch.dtype, helper: str
) -> None:
    """A half output kept in its dtype (no fp32 promotion) takes the same
    V-loop flush as fp32: four lanes become one ``red.global.add.noftz.v2.f16x2``
    / ``bf16x2`` instead of four scalar atomics (compare-and-swap loops on
    sm_100)."""
    indices, values, num_nodes = _segment_args()
    args = (indices, values.to(dtype), num_nodes)
    code = _codegen(_segmented_reduction, args, **STRIP)
    assert helper in code, code
    assert "_tile_atomic_vals_1_0.append(cutlass." in code
    assert VECTOR_ATOMIC not in code
