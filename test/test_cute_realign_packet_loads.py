"""``cute_realign_packet_loads`` on a kernel: a lane loop that loads rows
which start off a packet boundary takes the two aligned packets that cover
each fragment instead of the alignment guard and the scalar loop behind it,
a loop whose loads' masks exclude each other is unswitched on their bound,
the knob is offered by the loaded tensors' layout and normalized by the
lanes the config forms, and absent or off it leaves the code as it was.
``test_cute_realign_packet_loads_cuda.py`` checks the loaded values on a GPU.
"""

from __future__ import annotations

import ast
import itertools
from types import ModuleType
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler import runtime_tensor_guards
from helion._compiler.cute import affine_vector_io
from helion._compiler.cute import companion_config
from helion._compiler.cute import lane_memory_order
from helion._compiler.cute.affine_vector_io import static_tensor_extent
from helion._compiler.cute.autotune import search_surface
from helion._compiler.cute.lane_memory_order import MemoryFacts
from helion._compiler.cute.state import UnevenTile
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion._testing.cute_affine_vector_model import SOURCE
from helion._testing.cute_affine_vector_model import Float32
from helion._testing.cute_affine_vector_model import Pointer
from helion._testing.cute_affine_vector_model import Tensor
from helion._testing.cute_affine_vector_model import Uint32
from helion._testing.cute_affine_vector_model import execute
from helion._testing.cute_affine_vector_model import realigned_vector_load
from helion._testing.cute_affine_vector_model import rewrite
from helion._testing.cute_codegen import codes_not_held_to_the_storage_facts
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import stage_sources
from helion._testing.cute_scattered_rows import JAMMED_ROWS
from helion._testing.cute_scattered_rows import scale_placed_rows
from helion._testing.cute_scattered_rows import scale_rows
from helion._testing.realigned_load_kernels import concat3
from helion._testing.realigned_load_kernels import padded_planes
from helion._testing.realigned_load_kernels import relu_concat
from helion._testing.stored_row_kernels import doubled_rows
from helion._testing.stored_row_kernels import doubled_rows_into
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only

KEY = "cute_realign_packet_loads"
HELPER = "_cute_realigned_packet_load("


def _rows(columns: int, dtype: torch.dtype = torch.bfloat16, rows: int = 64):
    """``doubled_rows_into``: input rows ``columns`` apart, output rows
    padded to 1024 (aligned)."""
    x = torch.zeros(rows, columns, dtype=dtype)
    out = torch.zeros(rows, 1024, dtype=dtype)[:, :columns]
    return cpu_bind(doubled_rows_into, (x, out))


def _row_config(width: int, **knobs: object) -> dict[str, object]:
    return {
        "block_sizes": [4, 32 * width],
        "num_threads": [0, 32],
        "cute_vector_widths": [1, width],
        **knobs,
    }


def _plane_config(width: int, **knobs: object) -> dict[str, object]:
    return {
        "block_sizes": [1, 4, 16 * width],
        "num_threads": [1, 0, 16],
        "cute_vector_widths": [1, 1, width],
        **knobs,
    }


def _code(bound, config: dict[str, object]) -> str:
    return bound.to_code(bound.config_spec.normalized_config(helion.Config(**config)))


# A pointwise row loop is vectorized twice: by the packet stager, and where
# its guard fails by the affine vectorizer.  Each arm loads its own packets.
ARMS = 2


def test_rows_off_the_boundary_load_two_aligned_packets() -> None:
    """1021 bf16 columns: with the knob the packet path has no alignment
    check of the input's rows; without it the check stays and the code is
    what it was.  The wrapper of ``doubled_rows_into`` only reads its
    tensors, so they launch as traced and no arm tests a launched pointer."""
    with mock_cuda_unavailable(), cpu_render_target():
        bound = _rows(1021)
        on = _code(bound, _row_config(8, **{KEY: True}))
        off = _code(bound, _row_config(8, **{KEY: False}))
        assert off == _code(bound, _row_config(8))
    guard = "x.layout.stride[0]) % 8 == 0"
    assert guard in off and HELPER not in off
    assert guard not in on and on.count(HELPER) == ARMS
    assert ".iterator.toint() %" not in on
    assert "import realigned_packet_load as _cute_realigned_packet_load" in on
    # The shift is the low bits of the first lane's distance from the base;
    # 64 rows of 1021 elements end on a boundary, so no fragment is guarded.
    assert on.count(" & 7, 8, cutlass.Uint16)") == ARMS
    assert "<= 65328" not in on


def test_the_facts_of_a_realigned_kernel_are_read_off_its_statements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rule names a site's tensor by the tensor argument's name that
    its address spells, which holds of a kernel whose statements bind no
    such name again (``MemoryFacts.of``;
    test_a_kernel_that_binds_a_tensor_arguments_name_has_no_known_stores).
    So the vectorizer's facts are built from the kernel's statements, as
    the other passes' are."""
    seen: list[list[ast.stmt]] = []
    real = affine_vector_io.device_memory_facts

    def facts(fn: object, disjoint: object, statements: list[ast.stmt]) -> MemoryFacts:
        seen.append(list(statements))
        return real(fn, disjoint, statements)  # type: ignore[arg-type]

    monkeypatch.setattr(affine_vector_io, "device_memory_facts", facts)
    with mock_cuda_unavailable(), cpu_render_target():
        assert HELPER in _code(_rows(1021), _row_config(8, **{KEY: True}))
    assert seen
    assert all(
        any(isinstance(statement, ast.For) for statement in statements)
        for statements in seen
    )


@pytest.mark.parametrize("own_rows", [False, True])
def test_an_unversioned_aot_bundle_gets_no_realigned_load(own_rows: bool) -> None:
    """A standalone export of an AOT bundle without versions does not take
    the helper's import, and the bundle launches a binding's code for inputs
    at any base residue.  In a binding whose code such a bundle may hold the
    knob moves nothing: the rows keep their alignment check.  That is the
    knob's own rule, also for a kernel that stores into its own rows, whose
    pairs are proven at any call."""
    with mock_cuda_unavailable(), cpu_render_target():
        if own_rows:
            x = torch.zeros(64, 1021, dtype=torch.bfloat16)
            bound = cpu_bind(doubled_rows, (x,))
        else:
            bound = _rows(1021)
        on = _code(bound, _row_config(8, **{KEY: True}))
        assert HELPER in on
        bound.config_spec.unversioned_aot_owner = True
        assert bound.config_spec.unversioned_aot_code
        held = _code(bound, _row_config(8, **{KEY: True}))
        assert "realigned_packet_load" not in held
        assert held == _code(bound, _row_config(8))


def test_sixteen_lanes_load_two_realigned_packets() -> None:
    with mock_cuda_unavailable(), cpu_render_target():
        on = _code(_rows(1021), _row_config(16, **{KEY: True}))
    assert on.count(HELPER) == 2 * ARMS
    assert on.count(" & 7, 8, cutlass.Uint16)") == 2 * ARMS


@pytest.mark.parametrize(
    ("dtype", "width", "packet"),
    [
        (torch.float32, 4, " & 3, 4, cutlass.Uint32)"),
        (torch.float32, 2, " & 1, 2, cutlass.Uint32)"),
    ],
)
def test_fp32_lanes_realign_sixteen_and_eight_byte_packets(
    dtype: torch.dtype, width: int, packet: str
) -> None:
    with mock_cuda_unavailable(), cpu_render_target():
        on = _code(_rows(1021, dtype), _row_config(width, **{KEY: True}))
    # The packet stager leaves lanes of two elements to the affine vectorizer.
    assert on.count(HELPER) == on.count(packet) == (ARMS if width > 2 else 1)


def test_a_tensor_that_ends_off_the_boundary_guards_its_last_fragment() -> None:
    """19 rows of 37 elements end five elements past a boundary: the second
    packet of a fragment near the end could reach past the tensor, so the
    packet path takes only fragments whose packets end inside it."""
    x = torch.zeros(19, 37, dtype=torch.bfloat16)
    assert static_tensor_extent(x) == 703
    assert static_tensor_extent(x[:, ::2]) == 18 * 37 + 36 + 1
    assert static_tensor_extent(x.flip(1)) == 703
    with mock_cuda_unavailable(), cpu_render_target():
        on = _code(_rows(37, rows=19), _row_config(8, **{KEY: True}))
    # (703 less the two packets a fragment reaches: no sum that could wrap)
    assert on.count(HELPER) == on.count(" <= 687") == ARMS
    assert " + 16 <= " not in on


@pytest.mark.parametrize("kernel", [scale_rows, scale_placed_rows])
def test_a_copied_row_is_realigned_behind_the_guards_of_its_copy(
    kernel: Callable[..., torch.Tensor],
) -> None:
    """The lane loops of a full slice that a kernel only copies take packets
    too (``copied_rows``), so the knob realigns their loads: a row of 500
    fp32 elements starts on the boundary of its sixteen lanes once in four
    rows.  The load's own alignment term goes, and the arm keeps what the
    copy's packets rest on: the bounds of its whole chunks and the store's
    alignment.  ``scale_placed_rows`` places its output by a number of the
    call, so its wrapper may have moved any of its tensors
    (``_moved_tensors``): its loop is the one without the knob, which
    tests the launched pointers."""
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(kernel, (torch.zeros(60, 500), torch.zeros(60)))
        defaults = bound.config_spec.default_config().config
        off = _code(bound, {**defaults, **JAMMED_ROWS})
        on = _code(bound, {**defaults, **JAMMED_ROWS, KEY: True})
    rows = "cutlass.Int32(indices_0) * cutlass.Int32({}.layout.stride[0]) % 16 == 0"
    moved = [f"{name}.iterator.toint() % 16 == 0" for name in ("x", "out")]
    assert HELPER not in off
    if kernel is scale_placed_rows:
        assert on == off and all(off.count(test) == 1 for test in moved)
        return
    assert on.count(HELPER) == 4 and not any(test in on for test in moved)
    assert rows.format("x") in off and rows.format("x") not in on
    assert on.count(rows.format("out")) == off.count(rows.format("out")) == 1
    parts = [
        [
            line
            for line in code.splitlines()
            if line.lstrip().startswith("_helion_packet_guard_")
        ]
        for code in (on, off)
    ]
    assert parts[0] == parts[1] and len(parts[0]) >= 5


@helion.kernel(
    backend="cute",
    static_shapes=True,
    ignore_warnings=[exc.TensorOperationInWrapper],
)
def _doubled_rows_of_a_placed_view(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out = 2 * v`` row by row, for a ``v`` that the wrapper places in a
    copy of ``x`` by the storage offset of ``x``, its base and the distance
    of its rows: a number of the call, which a trace with static shapes
    reads as 0 from its stand-in."""
    m, n = out.shape
    offset = x.storage_offset()
    v = x.clone().as_strided((m, n), (n + offset, 1), offset)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = v[tile_m, tile_n] * 2.0
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    ignore_warnings=[exc.TensorOperationInWrapper],
)
def _doubled_rows_into_a_placed_view(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``v = 2 * x`` row by row, into rows of a copy of ``y`` that the
    wrapper places ``1024 + y.storage_offset()`` elements apart: 1024 in
    the trace."""
    m, n = x.shape
    v = y.clone().as_strided((m, n), (1024 + y.storage_offset(), 1), 0)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            v[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
    return v


@pytest.mark.parametrize("stores", [False, True])
def test_a_loop_with_a_tensor_the_wrapper_places_keeps_its_code(stores: bool) -> None:
    """The packets that the knob opens rest on the tensor as the trace saw
    it: the base its two packets are aligned by, the strides that put a
    row's packets on a boundary, the extent the second packet ends inside.
    A view that the wrapper places by a number of the call launches with
    another: ``v`` starts one bf16 element into its storage in the first
    call, where the trace saw offset 0, and in both its rows are one
    element further apart than the trace's.  Without the knob its rows run
    the element loop, which is right for any tensor (origin/main proves no
    base for such a view), and so they do with it: a wrapper that does
    more than read tensors may have moved any of them
    (``_moved_tensors``), and the loop is the one the config generates
    without the knob, where ``doubled_rows_into``, whose wrapper only
    reads, takes realigned packets for the same rows
    (test_rows_off_the_boundary_load_two_aligned_packets).  The base
    proof alone would keep these packets away too;
    test_rows_that_a_call_may_count_otherwise_keep_their_code holds the
    knob's own rule."""
    if stores:
        kernel = _doubled_rows_into_a_placed_view
        x = torch.zeros(64, 1021, dtype=torch.bfloat16)
        args = (x, torch.zeros(64 * 1025 + 1, dtype=torch.bfloat16)[1:])
    else:
        kernel = _doubled_rows_of_a_placed_view
        out = torch.zeros(64, 1024, dtype=torch.bfloat16)[:, :1021]
        args = (torch.zeros(64 * 1022 + 1, dtype=torch.bfloat16)[1:], out)
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(kernel, args)
        on = _code(bound, _row_config(8, **{KEY: True}))
        off = _code(bound, _row_config(8))
    assert on == off and HELPER not in on
    # (origin/main gives the rows of such a kernel no packets.)
    assert "ir.VectorType.get(" not in off and "_cute_store_u16_vec(" not in off


_limits = ModuleType("limits")
_limits.padding = 0


@helion.kernel(backend="cute", static_shapes=True)
def _doubled_rows_of_a_sized_allocation(x: torch.Tensor) -> torch.Tensor:
    """``rows = 2 * x`` row by row, into an allocation whose rows the
    wrapper sizes by a value that it reads at each call: 1024 elements
    apart in the trace."""
    m, n = x.shape
    rows = x.new_empty((m, 1024 + _limits.padding))
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            rows[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
    return rows


@helion.kernel(backend="cute", static_shapes=True)
def _doubled_rows_of_an_allocation(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    rows = x.new_empty((m, 1024))
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            rows[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
    return rows


@helion.kernel(backend="cute", static_shapes=True)
def _doubled_rows_of_counted_rows(out: torch.Tensor) -> torch.Tensor:
    """``out = 2 * source`` row by row, from an allocation whose number of
    rows the wrapper reads at each call."""
    m, n = out.shape
    source = out.new_empty((m + _limits.padding, n))
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = source[tile_m, tile_n] * 2.0
    return out


def test_rows_that_a_call_may_count_otherwise_keep_their_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A realigned load reads up to the end of its tensor as the trace had
    it.  With two rows more in the trace than in a call, the last row's
    last whole fragment would read its second packet past the allocation:
    64 rows of 1021 elements end on a boundary, and 62 end two elements
    short of that packet's end.  The wrapper reads that number at each
    call, so the key of the binding does not hold it and not every launch
    has the tensor as it was traced
    (``promote_output_axis.traced_tensor_test``)."""
    monkeypatch.setattr(_limits, "padding", 2)
    out = torch.zeros(62, 1024, dtype=torch.bfloat16)[:, :1021]
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(_doubled_rows_of_counted_rows, (out,))
        on = _code(bound, _row_config(8, **{KEY: True}))
        off = _code(bound, _row_config(8))
    assert on == off and HELPER not in on
    assert "source.layout.stride[0]) % 8 == 0" in off


def test_rows_that_a_call_may_size_otherwise_keep_their_code() -> None:
    """With the knob the guard of the loaded rows is gone, and the packets
    of the loop's other tensors rest on the traced strides.  An allocation
    whose row length the wrapper reads at each call
    (``promote_output_axis.traced_tensor_test``) may launch with rows
    off the boundary: the loop is the one without the knob, which moves
    single elements there (origin/main proves no base for such an
    allocation, which alone would keep the packets away;
    test_rows_that_a_call_may_count_otherwise_keep_their_code holds the
    knob's own rule).  The same rows of a length that the trace holds are
    realigned."""
    x = torch.zeros(64, 1021, dtype=torch.bfloat16)
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(_doubled_rows_of_a_sized_allocation, (x,))
        on = _code(bound, _row_config(8, **{KEY: True}))
        off = _code(bound, _row_config(8))
        held = cpu_bind(_doubled_rows_of_an_allocation, (x,))
        realigned = _code(held, _row_config(8, **{KEY: True}))
    assert on == off and HELPER not in on
    assert "ir.VectorType.get(" not in off and "_cute_store_u16_vec(" not in off
    assert HELPER in realigned
    assert "x.layout.stride[0]) % 8 == 0" not in realigned


@helion.kernel(backend="cute", static_shapes=True)
def _doubled_rows_noted(
    x: torch.Tensor, first: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``out = 2 * x`` row by row, and each row's first value stored through
    ``first`` behind the row's columns: a tensor the lane loop does not
    name."""
    m, n = x.shape
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
        first[tile_m] = x[tile_m, 0]
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _doubled_rows_counted(
    x: torch.Tensor, count: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``out = 2 * x`` row by row, and each row's index stored through the
    int64 ``count`` behind the row's columns."""
    m, n = x.shape
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
        count[tile_m] = tile_m.index
    return out


def test_a_tensor_the_lane_loop_does_not_name_is_held_against_the_stores() -> None:
    """The realigned packets run a fragment's loads ahead of its stores, so
    a loop takes them only where every tensor the kernel stores through is
    proven apart from every other tensor of the kernel, whatever the lane
    loop names.  The rows' first values are stored through another
    argument behind the column loop: where that is a column behind the
    output's in the output's buffer, or a column of the buffer the input
    is a view of (the output apart), the code is the code without the
    knob."""
    dtype = torch.bfloat16
    x = torch.zeros(64, 1021, dtype=dtype)
    out = torch.zeros(64, 1024, dtype=dtype)[:, :1021]
    buffer = torch.zeros(64, 1032, dtype=dtype)
    wide = torch.zeros(64, 1024, dtype=dtype)
    with mock_cuda_unavailable(), cpu_render_target():
        apart = cpu_bind(_doubled_rows_noted, (x, torch.zeros(64, dtype=dtype), out))
        on = _code(apart, _row_config(8, **{KEY: True}))
        assert on.count(HELPER) == ARMS
        assert on != _code(apart, _row_config(8))
        for first, rows, stored in (
            (buffer[:, 1027], x, buffer[:, :1021]),
            (wide[:, 1022], wide[:, :1021], out),
        ):
            shared = cpu_bind(_doubled_rows_noted, (rows, first, stored))
            on = _code(shared, _row_config(8, **{KEY: True}))
            assert HELPER not in on
            assert on == _code(shared, _row_config(8))


def test_a_stored_tensor_that_takes_no_packets_is_a_tensor_of_the_kernel() -> None:
    """An int64 tensor takes no packets and is one of the kernel's tensors
    all the same: stored through behind the column loop with storage of
    its own it leaves the rows their realigned packets, and where it lies
    behind the output's rows in the output's storage the code is the code
    without the knob."""
    x = torch.zeros(64, 1021, dtype=torch.bfloat16)
    out = torch.zeros(64, 1024, dtype=torch.bfloat16)[:, :1021]
    raw = torch.zeros(64 * 258, dtype=torch.int64)
    shared_out = raw.view(torch.bfloat16).view(64, 1032)[:, :1021]
    with mock_cuda_unavailable(), cpu_render_target():
        count = torch.zeros(64, dtype=torch.int64)
        apart = cpu_bind(_doubled_rows_counted, (x, count, out))
        on = _code(apart, _row_config(8, **{KEY: True}))
        assert on.count(HELPER) == ARMS
        count = raw.view(64, 258)[:, 257]
        shared = cpu_bind(_doubled_rows_counted, (x, count, shared_out))
        on = _code(shared, _row_config(8, **{KEY: True}))
        assert HELPER not in on
        assert on == _code(shared, _row_config(8))


@helion.kernel(backend="cute", static_shapes=True)
def _doubled_rows_stacked(
    x: torch.Tensor, ptrs: torch.Tensor, template: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``out = 2 * x`` row by row, and each row's first value stored
    through a stack tensor behind the row's columns."""
    m, n = x.shape
    for tile_m in hl.tile(m):
        peer = hl.stacktensor_like(template, hl.load(ptrs, [tile_m]).to(torch.uint64))
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
        hl.store(peer, [0], x[tile_m, 0])
    return out


def test_a_store_through_a_stack_tensor_leaves_the_rows_without_the_knob() -> None:
    """The lane loop stores through a tensor argument, and another
    statement of the kernel stores through a stack tensor: at an address
    the kernel reads on the device, which is no tensor argument's and may
    lie in the input's rows.  The tensors the kernel stores through are
    not known, and the code is the code without the knob
    (``_doubled_rows_noted`` is the twin that stores through an argument)."""
    dtype = torch.bfloat16
    x = torch.zeros(64, 1021, dtype=dtype)
    out = torch.zeros(64, 1024, dtype=dtype)[:, :1021]
    args = (x, torch.zeros(64, dtype=torch.int64), torch.empty(8, dtype=dtype), out)
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(_doubled_rows_stacked, args)
        on = _code(bound, _row_config(8, **{KEY: True}))
        assert "cute.make_ptr(" in on and "_cute_store_u16_vec(" in on
        assert HELPER not in on
        assert on == _code(bound, _row_config(8))


def _arms(code: str) -> tuple[str, str]:
    """The source of the two arms of the first unswitched lane loop: a
    branch on a mask's name with a lane loop in either arm."""

    def loops(body: list[ast.stmt]) -> bool:
        return any(
            isinstance(item, ast.For) for stmt in body for item in ast.walk(stmt)
        )

    for node in ast.walk(ast.parse(code)):
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and loops(node.body)
            and loops(node.orelse)
        ):
            return (
                "\n".join(ast.unparse(item) for item in node.body),
                "\n".join(ast.unparse(item) for item in node.orelse),
            )
    raise AssertionError("no unswitched lane loop")


def test_loads_under_complementary_masks_are_unswitched() -> None:
    """A concatenation's two loads are masked to ``c < 5`` and ``c >= 5``:
    one guard for both never holds.  With the knob each arm of the bound
    loads its own input, in realigned packets, and neither reads the other.
    """
    x0 = torch.zeros(3, 5, 3025, dtype=torch.bfloat16)
    x1 = torch.zeros(3, 7, 3025, dtype=torch.bfloat16)
    _storage, out = padded_planes(3, 12, 3025, torch.bfloat16, "cpu")
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(relu_concat, (x0, x1, out))
        on = _code(bound, _plane_config(8, **{KEY: True}))
        off = _code(bound, _plane_config(8))
    assert HELPER not in off
    with pytest.raises(AssertionError, match="no unswitched"):
        _arms(off)
    below, above = _arms(on)
    assert below.count(HELPER + "x0.iterator") == 1 and "x1.iterator" not in below
    assert above.count(HELPER + "x1.iterator") == 1 and "x0.iterator" not in above
    # The scalar loop of each arm reads one input too.
    assert below.count("x0.iterator") == 2 and above.count("x1.iterator") == 2


@helion.kernel(backend="cute", static_shapes=True)
def _noted_concat(
    x0: torch.Tensor,
    x1: torch.Tensor,
    aux: torch.Tensor,
    note: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``relu_concat``'s loads under complementary masks, and a value of
    each ``(batch, channel)`` stored through ``note``."""
    batch, channels0, plane = x0.shape
    channels = channels0 + x1.size(1)
    for tile_n, tile_c, tile_s in hl.tile([batch, channels, plane]):
        c = tile_c.index
        from_x0 = (c < channels0)[None, :, None]
        from_x1 = (c >= channels0)[None, :, None]
        note[tile_n, tile_c] = aux[tile_n, tile_c] * 2.0
        y0 = hl.load(x0, [tile_n, tile_c, tile_s], extra_mask=from_x0)
        y1 = hl.load(x1, [tile_n, c - channels0, tile_s], extra_mask=from_x1)
        out[tile_n, tile_c, tile_s] = torch.where(from_x0, y0 * 2.0, y1 + 1.0)
    return out


def test_a_loop_is_unswitched_only_where_the_stored_tensors_are_proven_apart() -> None:
    """Unswitching tests a mask's bound once for the loop and gives each
    arm its realigned packets: by the same rule.  Where the tensor that
    another statement of the kernel stores through lies behind the
    output's planes in the output's storage, the knob leaves the loop as it
    is."""
    dtype = torch.bfloat16
    x0 = torch.zeros(3, 5, 3025, dtype=dtype)
    x1 = torch.zeros(3, 7, 3025, dtype=dtype)
    aux = torch.zeros(3, 12, dtype=dtype)
    storage, out = padded_planes(3, 12, 3025, dtype, "cpu")
    with mock_cuda_unavailable(), cpu_render_target():
        note = torch.zeros(3, 12, dtype=dtype)
        apart = cpu_bind(_noted_concat, (x0, x1, aux, note, out))
        below, above = _arms(_code(apart, _plane_config(8, **{KEY: True})))
        assert HELPER + "x0.iterator" in below and HELPER + "x1.iterator" in above
        shared = cpu_bind(_noted_concat, (x0, x1, aux, storage[:, :, 3030], out))
        on = _code(shared, _plane_config(8, **{KEY: True}))
        assert on == _code(shared, _plane_config(8))
        assert HELPER not in on
        with pytest.raises(AssertionError, match="no unswitched"):
            _arms(on)


def test_rows_are_realigned_only_in_code_whose_calls_are_held_to_the_proof() -> None:
    """The concatenation's output is the caller's, apart from both inputs
    at the bind: the bound kernel's own launches, which dispatch holds to
    the storage spans of its key, unswitch the loop and realign each arm's
    rows.  A module exported without its storage facts and an Inductor
    graph launch the binding's code for calls that nothing holds to those
    spans: there the knob moves nothing, also where the graph copies
    every tensor for the call."""
    x0 = torch.zeros(3, 5, 3025, dtype=torch.bfloat16)
    x1 = torch.zeros(3, 7, 3025, dtype=torch.bfloat16)
    _storage, out = padded_planes(3, 12, 3025, torch.bfloat16, "cpu")
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(relu_concat, (x0, x1, out))
        on = _code(bound, _plane_config(8, **{KEY: True}))
        assert on.count(HELPER) == 2 and _arms(on)
        unasked = codes_not_held_to_the_storage_facts(bound)
        assert len(unasked) == 3
        for name, context in unasked.items():
            with context():
                held = _code(bound, _plane_config(8, **{KEY: True}))
                assert held == _code(bound, _plane_config(8)), name
            assert HELPER not in held, name
            with pytest.raises(AssertionError, match="no unswitched"):
                _arms(held)
        assert _code(bound, _plane_config(8, **{KEY: True})) == on


@helion.kernel(backend="cute", static_shapes=True)
def _marked_select(
    x0: torch.Tensor,
    x1: torch.Tensor,
    sel: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """A plane of ``x0`` where ``sel[c] < 1`` and of ``x1`` where ``sel[c]
    >= 1``, under a gate; ``sel[c]`` is raised by one between the masks and
    the loads: a store through the tensor the masks' bound was loaded
    from."""
    batch, channels, plane = x0.shape
    for tile_n, tile_c, tile_s in hl.tile([batch, channels, plane]):
        s = sel[tile_c]
        g = gate[tile_c]
        from_x0 = ((s < 1) & (g > 0))[None, :, None]
        from_x1 = ((s >= 1) & (g > 0))[None, :, None]
        sel[tile_c] = s + 1
        y0 = hl.load(x0, [tile_n, tile_c, tile_s], extra_mask=from_x0)
        y1 = hl.load(x1, [tile_n, tile_c, tile_s], extra_mask=from_x1)
        out[tile_n, tile_c, tile_s] = torch.where(from_x0, y0, y1)
    return out


def test_a_loop_is_not_unswitched_on_a_bound_the_kernel_loads() -> None:
    """The masks of the two loads compare a value loaded from ``sel``, and
    the kernel stores through ``sel`` between the masks and the loads.  The
    test of an unswitched loop is evaluated again at the loop's head, where
    a load would read the stored value, and the masks are compared by the
    source of their definitions, which two loads of different values
    share: a loaded bound is none to unswitch on.  The loads take their
    realigned packets under the masks' names, and no test of the device
    function reads memory.  ``relu_concat`` is the twin whose bound is an
    index (test_loads_under_complementary_masks_are_unswitched)."""
    dtype = torch.bfloat16
    x0 = torch.zeros(1, 12, 101, dtype=dtype)
    x1 = torch.zeros(1, 12, 101, dtype=dtype)
    _storage, out = padded_planes(1, 12, 101, dtype, "cpu")
    sel = torch.zeros(12, dtype=torch.int32)
    gate = torch.ones(12, dtype=torch.int32)
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(_marked_select, (x0, x1, sel, gate, out))
        on = _code(bound, _plane_config(8, **{KEY: True}))
    function = next(
        node
        for node in ast.walk(ast.parse(on))
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    assert HELPER in ast.unparse(function)
    tests = [
        ast.unparse(node.test)
        for node in ast.walk(function)
        if isinstance(node, (ast.If, ast.IfExp))
    ]
    assert not [test for test in tests if ".load()" in test or "sel." in test]
    with pytest.raises(AssertionError, match="no unswitched"):
        _arms(on)


# ``out[i] = (src[i + 1] if lo else 0) + (src[i + 33] if hi else 0)`` by
# fragments of four lanes off the packet boundary, ``lo`` and ``hi`` masks
# of complementary ranges defined ahead of the loop.
_SELECT = """
def kernel(src, out, row, length, idx):
    {head}
    for tile_offset_1 in range(0, cutlass.Int32(length), 16):
        for lane_1 in range(4):
            lane_base_1 = cutlass.Int32(tile_offset_1) + cutlass.Int32(lane_1) * 4
            for vec_lane_1 in cutlass.range_constexpr(4):
                indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)
                a = (src.iterator + cutlass.Int32(indices_1 + 1) * cutlass.Int32(src.layout.stride[0])).load() if lo else cutlass.Float32(0)
                b = (src.iterator + cutlass.Int32(indices_1 + 33) * cutlass.Int32(src.layout.stride[0])).load() if hi else cutlass.Float32(0)
                (out.iterator + cutlass.Int32(indices_1) * cutlass.Int32(out.layout.stride[0])).store(cutlass.Float32(a + b))
"""  # noqa: B950
_LOADED = "cutlass.Int32((idx.iterator + cutlass.Int32(row)).load())"
_MARK = "(idx.iterator + cutlass.Int32(row)).store(cutlass.Int32(n) + 64)"
# The statements ahead of the loop: the masks' value loaded once and
# compared alone or in a conjunction, with and without a store through the
# loaded tensor behind the masks; and two loads of one address, a store
# between them, that the two masks compare.
_LOADED_BOUNDS = {
    "comparison": f"n = {_LOADED}; lo = n < 64; hi = n >= 64",
    "conjunction": (
        f"n = {_LOADED}; lo = (n < 64) & (cutlass.Int32(row) < 1000)"
        "; hi = (n >= 64) & (cutlass.Int32(row) < 1000)"
    ),
    "comparison, stored": f"n = {_LOADED}; lo = n < 64; hi = n >= 64; {_MARK}",
    "conjunction, stored": (
        f"n = {_LOADED}; lo = (n < 64) & (cutlass.Int32(row) < 1000)"
        f"; hi = (n >= 64) & (cutlass.Int32(row) < 1000); {_MARK}"
    ),
    "two loads": f"n = {_LOADED}; lo = n < 64; {_MARK}; m = {_LOADED}; hi = m >= 64",
}
_INDEX_BOUND = "lo = cutlass.Int32(row) < 64; hi = cutlass.Int32(row) >= 64"


def _int32(value: float) -> int:
    """``cutlass.Int32(value)`` as the DSL makes one: narrowed to 32 bits."""
    return (int(value) + 2**31) % 2**32 - 2**31


class _Uint64(int):
    """``cutlass.Uint64`` as the DSL compares one with an Int32: both as
    Uint64, so a negative Int32 is a value above every Int32."""

    def __lt__(self, other: int) -> bool:
        return int(self) < int(other) % 2**64

    def __ge__(self, other: int) -> bool:
        return int(self) >= int(other) % 2**64


# The model's ``cutlass`` with that Uint64 beside its own types.
_UNSIGNED = {
    "cutlass": SimpleNamespace(
        Int32=_int32,
        Int64=int,
        Float32=Float32,
        Uint32=Uint32,
        Uint64=_Uint64,
        Boolean=bool,
        range_constexpr=range,
    ),
    "_cute_realigned_packet_load": realigned_vector_load,
}


def _select(
    head: str, word: int, row: int = 3, unsigned: bool = False
) -> tuple[list[float], list[float], str]:
    """What the kernel with ``head`` stores, as written and as the
    vectorizer rewrites it with every tensor proven apart from every other
    (it stores through ``out`` and ``idx``), and the rewritten source.
    ``unsigned``: with a ``cutlass.Uint64`` that compares as the DSL's."""
    text = _SELECT.format(head=head)
    tensors = frozenset({"src", "out", "idx"})
    pairs = {frozenset(pair) for pair in itertools.combinations(sorted(tensors), 2)}
    tree, _changed = rewrite(
        text,
        integer_tensors=frozenset({"idx"}),
        integer_parameters=frozenset({"row", "length"}),
        extents={"src": 80},
        memory=MemoryFacts(tensors, pairs, written=frozenset({"out", "idx"})),
    )
    stored = []
    for kernel in (ast.parse(text), tree):
        idx = Tensor(
            iterator=Pointer(
                [float(word)] * 8, {"scalar_loads": 0, "scalar_stores": 0}
            ),
            layout=SimpleNamespace(stride=(1,)),
        )
        output, _stats = execute(
            kernel,
            row,
            16,
            int32=_int32,
            extra_args=(idx,),
            extra_globals=_UNSIGNED
            if unsigned
            else {"_cute_realigned_packet_load": realigned_vector_load},
        )
        stored.append(output[:16])
    return stored[0], stored[1], ast.unparse(tree)


def _branches_on(code: str) -> list[str]:
    """The tests of the branches with a lane loop in either arm."""

    def loops(body: list[ast.stmt]) -> bool:
        return any(
            isinstance(item, ast.For) for stmt in body for item in ast.walk(stmt)
        )

    return [
        ast.unparse(node.test)
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.If) and loops(node.body) and loops(node.orelse)
    ]


# Ten cases.  ``head``: the five forms of a loaded bound above, each of
# which a replay of the definitions gets wrong in its own way.  ``word``: the
# loaded value on either side of the bound, so that each of the two loads is
# the one that runs once (a replay that drops a load is seen on its side).
@pytest.mark.parametrize("head", _LOADED_BOUNDS.values(), ids=_LOADED_BOUNDS.keys())
@pytest.mark.parametrize("word", [0, 100])
def test_masks_of_a_loaded_bound_are_not_replayed(head: str, word: int) -> None:
    """The unswitch replays the masks' definitions: it evaluates a test
    again ahead of the loop and takes two masks that spell one value for
    masks of one value.  A value that a load defines is spelled as its load
    there, which a store behind the definition changes (the test would
    read the stored value) and which two loads share (masks of two values
    would pass for complementary).  Such a loop is not unswitched, takes
    its realigned packets under the masks' names, and stores what the
    kernel stores."""
    expected, actual, code = _select(head, word)
    assert actual == expected
    assert HELPER in code
    # (the one branch is the vector path's guard, on the masks' names)
    assert _branches_on(code) == ["lo and hi"]


@pytest.mark.parametrize("row", [3, 100])
def test_masks_of_an_index_bound_are_unswitched(row: int) -> None:
    """The twin whose masks bound an integer the kernel is handed: the loop
    is unswitched on the mask, each arm loads its own packets, and the
    stored values are the kernel's."""
    expected, actual, code = _select(_INDEX_BOUND, 0, row)
    assert actual == expected
    assert _branches_on(code)[0] == "lo"
    assert code.count(HELPER) == 2


_ROW = "cutlass.Int32(row)"


@pytest.mark.parametrize("row", [3, 63, 100])
def test_masks_that_meet_at_their_bound_are_not_complementary(row: int) -> None:
    """``value <= c`` bounds the value below ``c + 1``.  ``row <= 63`` and
    ``row >= 63`` both hold at 63: they bound no value from two sides, and
    an arm for "below" would drop the second load where it runs."""
    expected, actual, code = _select(f"lo = {_ROW} <= 63; hi = {_ROW} >= 63", 0, row)
    assert actual == expected
    assert _branches_on(code) == ["lo and hi"]


@pytest.mark.parametrize("row", [3, 63, 64, 100])
def test_masks_of_le_and_gt_are_unswitched(row: int) -> None:
    """The twin: ``<= 63`` and ``> 63`` are the two sides of one bound."""
    expected, actual, code = _select(f"lo = {_ROW} <= 63; hi = {_ROW} > 63", 0, row)
    assert actual == expected
    assert _branches_on(code)[0] == "lo"
    assert code.count(HELPER) == 2


@pytest.mark.parametrize("row", [3, 100])
def test_a_negated_mask_and_its_own_side_are_not_complementary(row: int) -> None:
    """A negated comparison is the other side of its bound: ``not (row <
    64)`` and ``row >= 64`` are one side."""
    head = f"lo = not ({_ROW} < 64); hi = {_ROW} >= 64"
    expected, actual, code = _select(head, 0, row)
    assert actual == expected
    assert _branches_on(code) == ["lo and hi"]


@pytest.mark.parametrize("row", [3, 100])
def test_an_arm_keeps_a_mask_with_a_term_the_bound_does_not_decide(row: int) -> None:
    """An arm folds a conjunction only where the bound decides every term
    of it.  ``lo`` holds below the bound and where ``length > 1000``, which
    the bound does not decide: the arm for "below" keeps its load under
    ``lo`` (unmasked it would store the loaded values where the kernel
    stores zeros)."""
    head = f"lo = ({_ROW} < 64) & (cutlass.Int32(length) > 1000); hi = {_ROW} >= 64"
    expected, actual, code = _select(head, 0, row)
    assert actual == expected
    # (unswitched on the comparison of the conjunction: an arm is exercised)
    assert _branches_on(code)[0] == f"{_ROW} < 64"


@pytest.mark.parametrize("row", [3, 100])
def test_a_bound_that_an_int32_cast_narrows_decides_nothing(row: int) -> None:
    """``cutlass.Int32(4294967296)`` is 0 on the device: the second term of
    ``lo`` is ``row < 0`` there, and ``lo`` is false at row 3.  A bound is
    read through its casts only where every part of it is a value an Int32
    holds, so this term is no fact about ``row``: the arm for "below" keeps
    its load under ``lo`` (unmasked it would store the loaded values where
    the kernel stores zeros).  The twin's bound is one an Int32 holds, and
    its arm folds ``lo``."""
    wide = (
        f"lo = ({_ROW} < 64) & ({_ROW} < cutlass.Int32(4294967296)); hi = {_ROW} >= 64"
    )
    expected, actual, code = _select(wide, 0, row)
    assert actual == expected
    assert _branches_on(code) == [f"{_ROW} < 64", "lo"]
    twin = f"lo = ({_ROW} < 64) & ({_ROW} < cutlass.Int32(1000)); hi = {_ROW} >= 64"
    expected, actual, code = _select(twin, 0, row)
    assert actual == expected
    assert _branches_on(code) == [f"{_ROW} < 64"]


@pytest.mark.parametrize("row", [3, 100])
def test_a_negative_bound_decides_nothing(row: int) -> None:
    """The DSL compares an unsigned value of 32 bits or more with an Int32
    as unsigned: ``cutlass.Uint64(row) >= cutlass.Int32(-1)`` compares with
    the largest Uint64 and holds at no row, so ``hi`` is false everywhere.
    A bound is read
    only where it is no negative value, whatever type the compared value
    has: the term is no fact about ``u``, and the arm for "above" keeps
    its load under ``hi`` (unmasked it would store the loaded values where
    the kernel stores zeros).  The twin's bound is 0, and its arm folds
    ``hi``."""
    head = (
        "u = cutlass.Uint64(row); lo = u < cutlass.Int32(64)"
        "; hi = (u >= cutlass.Int32(64)) & (u >= cutlass.Int32({bound}))"
    )
    expected, actual, code = _select(head.format(bound=-1), 0, row, unsigned=True)
    assert actual == expected
    assert _branches_on(code) == ["lo", "hi"]
    expected, actual, code = _select(head.format(bound=0), 0, row, unsigned=True)
    assert actual == expected
    assert _branches_on(code) == ["lo"]


# A mask defined by itself, once and in a conjunction of conjunctions.
_OWN_TERMS = {
    "once": f"lo = lo & ({_ROW} < 64)",
    "nested": f"lo = (lo & lo) & ((lo & lo) & ({_ROW} < 64))",
}


@pytest.mark.parametrize("own", _OWN_TERMS.values(), ids=_OWN_TERMS.keys())
@pytest.mark.parametrize("row", [3, 100])
def test_a_mask_defined_by_itself_is_decided_by_its_other_terms(
    own: str, row: int
) -> None:
    """``lo = lo & (row < 64)`` defines ``lo`` by the ``lo`` before it,
    which no definition holds any more: the name is read through its
    definition once and comes back among its own terms, as a term.  The
    mask is false where the comparison is, and decided by nothing where the
    comparison holds, so the arm for "below" keeps its load under ``lo``.
    (The terms were once decided each through the mask's definition
    again, without end; a term that is a conjunction of the name was.)"""
    head = f"lo = cutlass.Int32(length) > 0; {own}; hi = {_ROW} >= 64"
    expected, actual, code = _select(head, 0, row)
    assert actual == expected
    assert _branches_on(code) == [f"{_ROW} < 64", "lo"]


def test_a_marked_tile_with_too_long_a_guard_keeps_its_code_under_the_knob() -> None:
    """A tile that its lanes do not divide (``CuteLaneState.uneven_tiles``)
    is lowered again without its mark where the guard of its packets has
    more than a hundred terms.  The arms of an unswitched loop are emitted
    while the loop itself is: an arm that gives the mark up leaves the
    loop's own attempt its tile (which found no mark to give up, a
    ``KeyError``), and a loop whose arms are dropped is the loop without
    the knob."""
    store = "(out.iterator + cutlass.Int32(indices_1) * cutlass.Int32(out.layout.stride[0])).store(cutlass.Float32(a + b))"  # noqa: B950
    bounds = " and ".join(f"indices_1 < {1001 + 2 * k}" for k in range(26))
    text = _SELECT.format(head=_INDEX_BOUND)
    assert store in text
    text = text.replace(
        store,
        "s = cute.math.sin(a + b)\n"
        f"                if {bounds}:\n"
        f"                    {store.replace('a + b', 's')}",
    )
    tensors = frozenset({"src", "out", "idx"})
    pairs = {frozenset(pair) for pair in itertools.combinations(sorted(tensors), 2)}
    codes = []
    for extents in (None, {"src": 80}):
        tree, changed = rewrite(
            text,
            integer_tensors=frozenset({"idx"}),
            integer_parameters=frozenset({"row", "length"}),
            extents=extents,
            memory=MemoryFacts(tensors, pairs, written=frozenset({"out", "idx"})),
            uneven_tiles={"vec_lane_1": UnevenTile()},
        )
        assert changed == 0
        codes.append(ast.unparse(tree))
    assert codes[0] == codes[1]


# ``_SELECT`` with its lanes stored as one packet: the values are appended
# to a list in the lane loop and stored behind it.
_SELECT_PACKET_STORE = (
    _SELECT.rsplit("\n", 2)[0].replace(
        "            for vec_lane_1 in",
        "            _tile_store_vals_1_0 = []\n            for vec_lane_1 in",
    )
    + """
                _tile_store_vals_1_0.append(cutlass.Float32(a + b).bitcast(cutlass.Uint32))
            _cute_store_u32_vec(out.iterator + cutlass.Int32(lane_base_1) * cutlass.Int32(out.layout.stride[0]), _tile_store_vals_1_0)
"""  # noqa: B950
)


def test_a_loop_that_fills_a_packet_stores_list_is_not_unswitched() -> None:
    """The arms of an unswitched loop stand under a test of the run: the
    device function is traced through both, and each would append its
    lanes to the one list that the store behind the loop takes, twice the
    packet.  Such a loop is the loop it is without the knob.  (``_SELECT``,
    which stores element by element, is unswitched:
    test_masks_of_an_index_bound_are_unswitched.)"""
    kernel = _SELECT_PACKET_STORE.format(head=_INDEX_BOUND)
    assert kernel.count("_tile_store_vals_1_0.append(") == 1
    tensors = frozenset({"src", "out", "idx"})
    pairs = {frozenset(pair) for pair in itertools.combinations(sorted(tensors), 2)}
    keys = {
        "integer_tensors": frozenset({"idx"}),
        "integer_parameters": frozenset({"row", "length"}),
        "memory": MemoryFacts(tensors, pairs, written=frozenset({"out", "idx"})),
    }
    plain, _changed = rewrite(kernel, **keys)
    tree, _changed = rewrite(kernel, extents={"src": 80}, **keys)
    assert ast.unparse(tree) == ast.unparse(plain)
    assert not _branches_on(ast.unparse(tree))


@pytest.mark.parametrize("row", [3, 100])
def test_a_disjunction_is_no_conjunction_of_its_terms(row: int) -> None:
    """The terms of a disjunction do not each hold where it holds: it is
    no bound to unswitch on."""
    head = f"lo = ({_ROW} < 64) | (cutlass.Int32(length) < 1000); hi = {_ROW} >= 64"
    expected, actual, code = _select(head, 0, row)
    assert actual == expected
    assert _branches_on(code) == ["lo and hi"]


def test_masks_of_a_per_lane_value_are_not_unswitched() -> None:
    """Masks of a value that differs per lane bound nothing for the loop:
    their test would be evaluated ahead of the loop that binds the lane."""
    text = _SELECT.replace("if lo else", "if indices_1 < 8 else")
    text = text.replace("if hi else", "if indices_1 >= 8 else").format(head="pass")
    assert "indices_1 < 8" in text and "indices_1 >= 8" in text
    tensors = frozenset({"src", "out", "idx"})
    pairs = {frozenset(pair) for pair in itertools.combinations(sorted(tensors), 2)}
    tree, _changed = rewrite(
        text,
        integer_tensors=frozenset({"idx"}),
        integer_parameters=frozenset({"row", "length"}),
        extents={"src": 80},
        memory=MemoryFacts(tensors, pairs, written=frozenset({"out"})),
    )
    stored = []
    for kernel in (ast.parse(text), tree):
        idx = Tensor(
            iterator=Pointer([0.0] * 8, {"scalar_loads": 0, "scalar_stores": 0}),
            layout=SimpleNamespace(stride=(1,)),
        )
        output, _stats = execute(
            kernel,
            3,
            16,
            extra_args=(idx,),
            extra_globals={"_cute_realigned_packet_load": realigned_vector_load},
        )
        stored.append(output[:16])
    assert stored[0] == stored[1]
    # (the one branch is the vector path's guard: every access active in
    # every lane, which never holds here)
    (guard,) = _branches_on(ast.unparse(tree))
    assert guard.count(" and ") == 4 and "vec_lane_1" not in guard


# The two loads of ``_SELECT`` stored under their own masks: ``a`` through
# ``{first}`` where ``lo``, ``b`` through ``out`` where ``hi``.
_SELECT_AND_STORE = (
    _SELECT.rsplit("\n", 2)[0]
    + """
                if lo:
                    ({first}).store(cutlass.Float32(a))
                if hi:
                    (out.iterator + cutlass.Int32(indices_1) * cutlass.Int32(out.layout.stride[0])).store(cutlass.Float32(b))
"""  # noqa: B950
)
_DEVICE_ADDRESS = (
    "cute.make_ptr(cutlass.Float32, cutlass.Int64(idx), cute.AddressSpace.gmem)"
    " + cutlass.Int32(indices_1) * cutlass.Int32(1)"
)
_OUT_BEHIND = (
    "out.iterator + cutlass.Int32(indices_1 + 40) * cutlass.Int32(out.layout.stride[0])"
)


def test_a_loop_is_unswitched_only_where_every_store_of_it_is_proven_apart() -> None:
    """The arms of an unswitched loop take packets where the loop as it
    is, with a guard that never holds, ran the element loop.  The rule is
    asked of the whole loop's stores before an arm is formed: where one
    arm stores through a device pointer, which names no tensor, the knob
    leaves the loop as it is, though the other arm alone stores through a
    tensor that is proven apart and would take realigned packets.  With
    both stores through that tensor the loop is unswitched."""
    tensors = frozenset({"src", "out"})
    keys = {
        "device_pointers": True,
        "integer_parameters": frozenset({"row", "length", "idx"}),
        "memory": MemoryFacts(tensors, [tensors], written=frozenset({"out"})),
    }
    kernel = _SELECT_AND_STORE.format(head=_INDEX_BOUND, first=_DEVICE_ADDRESS)
    plain, _changed = rewrite(kernel, **keys)
    tree, _changed = rewrite(kernel, extents={"src": 80}, **keys)
    assert ast.unparse(tree) == ast.unparse(plain)
    assert HELPER not in ast.unparse(tree)
    twin = _SELECT_AND_STORE.format(head=_INDEX_BOUND, first=_OUT_BEHIND)
    tree, _changed = rewrite(twin, extents={"src": 80}, **keys)
    assert _branches_on(ast.unparse(tree))[0] == "lo"
    assert ast.unparse(tree).count(HELPER) == 2


@pytest.mark.parametrize(
    "other",
    [
        "k = cutlass.Int32((n := 64))",
        "from bounds import first as n",
        "n += 1",
    ],
    ids=["walrus", "import", "augmented"],
)
def test_a_kernel_that_holds_another_kind_is_vectorized_without_the_knob(
    other: str,
) -> None:
    """The realigned packets and the unswitched loops are decided on the
    names the kernel's statements bind: what a loop writes, the definitions
    ahead of it.  A kernel that holds a node kind the emitters do not write
    (``lane_statements``) may bind a name another way, so it is vectorized
    as it is without the knob, whatever the statement names."""
    tensors = frozenset({"src", "out"})
    keys = {
        "device_pointers": True,
        "integer_parameters": frozenset({"row", "length", "idx"}),
        "memory": MemoryFacts(tensors, [tensors], written=frozenset({"out"})),
    }
    kernel = _SELECT_AND_STORE.format(head=_INDEX_BOUND, first=_OUT_BEHIND)
    tree, _changed = rewrite(kernel, extents={"src": 80}, **keys)
    assert ast.unparse(tree).count(HELPER) == 2
    held = _SELECT_AND_STORE.format(head=f"{_INDEX_BOUND}; {other}", first=_OUT_BEHIND)
    plain, _changed = rewrite(held, **keys)
    tree, _changed = rewrite(held, extents={"src": 80}, **keys)
    assert ast.unparse(tree) == ast.unparse(plain)
    assert HELPER not in ast.unparse(tree)


def test_complementary_masks_with_nothing_to_realign_keep_their_loop() -> None:
    """The loop is unswitched only where an arm takes realigned packets:
    with lanes narrower than the packets the helper shifts, or planes that
    start on a packet boundary, the knob leaves the code as it is."""
    with mock_cuda_unavailable(), cpu_render_target():
        for columns, width in ((3025, 2), (1024, 8)):
            x0 = torch.zeros(3, 5, columns, dtype=torch.bfloat16)
            x1 = torch.zeros(3, 7, columns, dtype=torch.bfloat16)
            _storage, out = padded_planes(3, 12, columns, torch.bfloat16, "cpu")
            bound = cpu_bind(relu_concat, (x0, x1, out))
            on = _code(bound, _plane_config(width, **{KEY: True}))
            assert on == _code(bound, _plane_config(width)), (columns, width)
            assert HELPER not in on


def test_a_conjunction_of_two_bounds_is_unswitched_on_both() -> None:
    xs = [torch.zeros(2, c, 101, dtype=torch.bfloat16) for c in (3, 2, 4)]
    _storage, out = padded_planes(2, 9, 101, torch.bfloat16, "cpu")
    with mock_cuda_unavailable(), cpu_render_target():
        on = _code(cpu_bind(concat3, (*xs, out)), _plane_config(8, **{KEY: True}))
    for name in ("x0", "x1", "x2"):
        assert on.count(f"{HELPER}{name}.iterator") == 1
    below, above = _arms(on)
    assert "x1.iterator" not in below and "x2.iterator" not in below
    assert "x0.iterator" not in above


def test_the_knob_follows_the_layout_and_the_lane_width() -> None:
    with mock_cuda_unavailable(), cpu_render_target():
        spec = _rows(1021).config_spec
        assert KEY in spec._flat_fields()
        default = spec.default_config().config
        assert default.get(KEY, False) is False

        def normalized(**changes: object) -> dict[str, object]:
            return spec.normalized_config(
                helion.Config.from_dict(default | _row_config(8) | changes)
            ).config

        assert normalized(**{KEY: True})[KEY] is True
        assert search_surface._realigns_a_packet_load(spec, normalized())
        # Two bf16 lanes are four bytes, narrower than the packets the
        # helper shifts, and scalar lanes load none: the knob changes
        # nothing, and the search drops the duplicate source.
        bound = _rows(1021)
        for width in (2, 1):
            config = _row_config(width)
            assert not search_surface._realigns_a_packet_load(spec, config)
            assert _code(bound, config | {KEY: True}) == _code(bound, config)
        # Rows a multiple of the packet apart: the knob is offered by the
        # kernel's structure at every shape, and changes nothing at this one.
        bound = _rows(1024)
        spec = bound.config_spec
        assert KEY in spec._flat_fields()
        assert not search_surface._realigns_a_packet_load(spec, _row_config(8))
        assert _code(bound, _row_config(8, **{KEY: True})) == _code(
            bound, _row_config(8)
        )
        # Rows 1016 elements apart start on a packet boundary and not on
        # a boundary of sixteen lanes, whose fragments (two packets) the
        # loop guards as a whole: the knob realigns those and not eight.
        bound = _rows(1016)
        spec = bound.config_spec
        assert not search_surface._realigns_a_packet_load(spec, _row_config(8))
        assert _code(bound, _row_config(8, **{KEY: True})) == _code(
            bound, _row_config(8)
        )
        assert search_surface._realigns_a_packet_load(spec, _row_config(16))
        assert HELPER in _code(bound, _row_config(16, **{KEY: True}))
        assert HELPER not in _code(bound, _row_config(16))
        # Rows one element apart (a sliding window): the lane loop of such
        # a view takes no packets, so the knob has nothing to realign.
        x = torch.zeros(64 + 1024, dtype=torch.bfloat16).unfold(0, 1024, 1)[:64]
        assert x.stride() == (1, 1)
        out = torch.zeros(64, 1024, dtype=torch.bfloat16)
        bound = cpu_bind(doubled_rows_into, (x, out))
        spec = bound.config_spec
        assert not search_surface._realigns_a_packet_load(spec, _row_config(8))
        assert _code(bound, _row_config(8, **{KEY: True})) == _code(
            bound, _row_config(8)
        )
        # A kernel that loads no row of a packet dtype: rejected, and an
        # explicit False (a config tuned where the knob was offered) dropped.
        x = torch.zeros(64, 1021, dtype=torch.int64)
        out = torch.zeros(64, 1024, dtype=torch.int64)[:, :1021]
        spec = cpu_bind(doubled_rows_into, (x, out)).config_spec
        assert KEY not in spec._flat_fields()
        default = spec.default_config().config
        with pytest.raises(exc.InvalidConfig, match=f"{KEY} requires"):
            spec.normalized_config(helion.Config.from_dict(default | {KEY: True}))
        off = spec.normalized_config(helion.Config.from_dict(default | {KEY: False}))
        assert KEY not in off.config


def test_witnesses_ride_on_seeds_whose_lanes_the_knob_realigns() -> None:
    with mock_cuda_unavailable(), cpu_render_target():
        bound = _rows(1021)
        spec = bound.config_spec
        (group,) = (
            group for group in spec.compiler_coverage_groups if group.key == KEY
        )
        assert group.domain == (False, True)
        assert group.witnesses
        for witness in group.witnesses:
            assert witness.value is True
            carrier = witness.carrier.config
            assert carrier.get(KEY, False) is False
            on = bound.to_code(
                spec.normalized_config(helion.Config.from_dict(carrier | {KEY: True}))
            )
            assert HELPER in on
            assert HELPER not in bound.to_code(spec.normalized_config(witness.carrier))


def _moved_rows_project(
    dense: torch.Tensor,
    source: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """A mover of rows into ``dense`` and the grouped worklist that reads
    them: with ``cross_loop_pipeline="companion"`` the mover is a producer
    root, a kernel of its own joined into the worklist's launch."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        hl.store(dense, [row, d], torch.relu(hl.load(source, [row, d])))
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _producer_task(bound: object, **knobs: object) -> str:
    """The task module of ``_moved_rows_project``'s mover in the joined
    kernel, one warp a row in 16-byte packets, with ``knobs`` in the
    mover's config."""
    config = {
        "cross_loop_pipeline": "companion",
        companion_config.WARPS_KEY: 4,
        companion_config.CHUNK_KEY: 4,
        companion_config.ROWS_KEY: 1,
        companion_config.CONFIGS_KEY: [
            {
                "block_sizes": [256],
                "num_threads": [32],
                "cute_vector_widths": [1, 8],
                **knobs,
            },
            {
                "block_sizes": [256, 128, 64],
                "pid_type": "persistent_interleaved",
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": 1,
                "tcgen05_ab_stages": 2,
                "tcgen05_acc_stages": 2,
                "tcgen05_c_stages": 2,
                "tcgen05_num_epi_warps": 4,
                "tcgen05_grouped_mode": "worklist_nm",
                "tcgen05_grouped_worklist_orientation": "mn",
                "tcgen05_grouped_worklist_mma_n": 256,
                "tcgen05_grouped_worklist_source_m_tile": 128,
                "tcgen05_grouped_full_allocation_a": True,
                "tcgen05_grouped_d_shift": True,
            },
        ],
    }
    code = bound.to_code(helion.Config.from_dict(config))  # type: ignore[attr-defined]
    (joined,) = stage_sources(code)
    (task,) = [
        node.args[0].value
        for node in ast.walk(ast.parse(joined))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func).endswith("code_cache.load")
        and isinstance(node.args[0], ast.Constant)
    ]
    return task


def test_a_companion_root_is_realigned_only_where_its_kernels_calls_are_held(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A root of the companion pipeline is bound as a kernel of its own
    and rendered in its own environment inside the kernel's render.  The
    calls its code serves are the kernel's: what is said of them is said
    on the kernel's environment and config spec, and the key that holds
    them is the kernel's.  The mover stores through ``dense``, a tensor of
    the caller: its rows are realigned in the bound kernel's own code,
    and in an Inductor graph's (with and without copies), in a binding of
    the kernel's that an unversioned bundle may hold, and under a kernel's
    key that does not hold the storage facts, the knob moves nothing.  (A
    module exported without its storage facts refuses the pipeline.)"""
    dtype = torch.bfloat16
    args = (
        torch.empty((640, 256), dtype=dtype),
        # rows 259 elements apart: each starts off the packet boundary
        torch.empty((640, 259), dtype=dtype),
        torch.zeros(5, dtype=torch.int64),
        torch.empty((4, 512, 256), dtype=dtype),
    )
    kernel = helion.kernel(
        _moved_rows_project,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=torch.int32,
    )
    with (
        mock_cuda_unavailable(),
        cpu_render_target(
            mma_support=default_cute_mma_support(),
            fake_device_sm_count=152,
            matmul_num_sm=152,
            smem_budget_bytes=232448,
            reduction_smem_budget_bytes=232448,
        ),
    ):
        bound = kernel._bind_isolated(args)
        off = _producer_task(bound)
        on = _producer_task(bound, **{KEY: True})
        assert on.count(HELPER) == 1 and HELPER not in off
        exported, *graphs = codes_not_held_to_the_storage_facts(bound).values()
        with exported(), pytest.raises(exc.BackendUnsupported, match="share memory"):
            _producer_task(bound, **{KEY: True})
        for context in graphs:
            with context():
                assert _producer_task(bound, **{KEY: True}) == off
        specializations = bound.env.runtime_input_specializations
        with monkeypatch.context() as patch:
            patch.delitem(
                specializations,
                runtime_tensor_guards._TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY,
            )
            assert _producer_task(bound, **{KEY: True}) == off
        assert _producer_task(bound, **{KEY: True}) == on
        bound.config_spec.unversioned_aot_owner = True
        assert _producer_task(bound, **{KEY: True}) == off
        # (the knob's own rule in a held binding, whatever is proven there)
        monkeypatch.setattr(
            lane_memory_order,
            "pairs_proven_for_the_calls",
            lambda env, tensors, disjoint: disjoint,
        )
        assert _producer_task(bound, **{KEY: True}) == off


def test_an_update_in_place_takes_no_realigned_load() -> None:
    """``p[i] = p[i] - step`` loads and stores its own fragment in packets
    (``_Vectorizer._updates_in_place``).  The knob gives such a loop no
    packet beyond that fragment, where another lane stores: its code is the
    one without the knob."""
    update = SOURCE.replace("src.", "out.")
    plain, changed = rewrite(update)
    assert changed == 1
    tree, _changed = rewrite(update, extents={"src": 80, "out": 80})
    assert ast.unparse(tree) == ast.unparse(plain)
    # The copy, which loads another tensor than it stores, is realigned.
    tree, _changed = rewrite(SOURCE, extents={"src": 80, "out": 80})
    assert "_cute_realigned_packet_load(" in ast.unparse(tree)
