"""Kernels that move several slices of a row: they share the threads of the row, and the seeds say so."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute import CutePointwiseVecHeuristic
from helion._testing import DEVICE
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import BoundKernel

ROWS, SLOTS = 200, 300


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _write(
    a: torch.Tensor, b: torch.Tensor, slots: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Each row goes to the slot that an index gives it."""
    first = a.size(1)
    for rows in hl.tile(a.size(0)):
        slot = slots[rows]
        hl.store(out, [slot, slice(0, first)], a[rows, :])
        hl.store(out, [slot, slice(first, first + b.size(1))], b[rows, :])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _join(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    first, second = a.size(1), a.size(1) + b.size(1)
    out = torch.empty([a.size(0), second + c.size(1)], dtype=a.dtype, device=a.device)
    for rows in hl.tile(a.size(0)):
        out[rows, :first] = a[rows, :] * 2
        out[rows, first:second] = b[rows, :] + 1
        out[rows, second:] = c[rows, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _join_over(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``b`` covers the last eight elements of ``a``."""
    start = a.size(1) - 8
    out = torch.empty([a.size(0), start + b.size(1)], dtype=a.dtype, device=a.device)
    for rows in hl.tile(a.size(0)):
        out[rows, : a.size(1)] = a[rows, :] * 2
        out[rows, start:] = b[rows, :] + 1
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_planes(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, plane: int
) -> torch.Tensor:
    """A row of ``a`` and the later half of one of ``b``, two planes apart: -1 and 1 are
    one plane of the two."""
    behind = plane + 2
    for rows in hl.tile(a.size(0)):
        out[rows, plane, :] = a[rows, :]
        out[rows, behind, b.size(1) :] = b[rows, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_rows_from_the_last(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A row of ``a`` and the later half of one of ``b`` in one row of the two."""
    for row in hl.tile(-2, 0, block_size=1):
        out[row.begin, :] = a[row.begin + 2, :]
        out[row.begin + 2, b.size(1) :] = b[row.begin + 2, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _split(
    x: torch.Tensor, scale: torch.Tensor, like: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    first = like.size(1)
    left = torch.empty([x.size(0), first], dtype=x.dtype, device=x.device)
    right = torch.empty([x.size(0), x.size(1) - first], dtype=x.dtype, device=x.device)
    for rows in hl.tile(x.size(0)):
        factor = scale[rows][:, None]
        left[rows, :] = x[rows, :first] * factor
        right[rows, :] = x[rows, first:] * factor
    return left, right


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _split_flat(
    flat: torch.Tensor, scale: torch.Tensor, like: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_split`` of rows that the wrapper views in its input."""
    x = flat.view(like.size(0), -1)
    first = like.size(1)
    left = torch.empty_like(like)
    right = torch.empty_like(x[:, first:])
    for rows in hl.tile(x.size(0)):
        left[rows, :] = x[rows, :first] * scale[rows][:, None]
        right[rows, :] = x[rows, first:] * scale[rows][:, None]
    return left, right


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _split_moved(
    x: torch.Tensor, scale: torch.Tensor, like: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_split`` of an input that the wrapper moves by a number of the call."""
    x.as_strided_(x.shape, x.stride(), x.storage_offset() // 8)
    first = like.size(1)
    left = torch.empty_like(like)
    right = torch.empty([x.size(0), x.size(1) - first], dtype=x.dtype, device=x.device)
    for rows in hl.tile(x.size(0)):
        left[rows, :] = x[rows, :first] * scale[rows][:, None]
        right[rows, :] = x[rows, first:] * scale[rows][:, None]
    return left, right


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shift_far(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for columns in hl.tile(x.size(1), block_size=16):
        out[8:104, columns] = x[:, columns] * 2
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shift(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A slice of as many rows as the tile has columns."""
    for columns in hl.tile(x.size(1), block_size=16):
        out[1:9, columns] = x[:, columns] * 2
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _outer(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Every pair of an element of ``a`` and one of ``b``."""
    out = torch.empty([a.size(0), a.size(1), b.size(1)], dtype=a.dtype, device=a.device)
    for rows in hl.tile(a.size(0)):
        out[rows, :, :] = a[rows, :][:, :, None] * b[rows, :][:, None, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _outer_apart(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The elements of ``out`` lie two apart."""
    for rows in hl.tile(a.size(0)):
        out[rows, :, :] = a[rows, :][:, :, None] * b[rows, :][:, None, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _planes(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """A join of planes: the heads of a row are a slice beside its two parts."""
    a, b = a[:, None, :].expand(-1, 16, -1), b[:, None, :].expand(-1, 16, -1)
    first = a.size(2)
    shape = [a.size(0), a.size(1), first + b.size(2)]
    out = torch.empty(shape, dtype=a.dtype, device=a.device)
    for rows in hl.tile(a.size(0)):
        out[rows, :, :first] = a[rows, :, :]
        out[rows, :, first:] = b[rows, :, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _spread(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The upper half of ``x``'s row goes to every plane, and ``y``'s row has a plane's
    elements: a store meets the two rows, and no value has both as dims."""
    half = x.size(1) // 2
    planes = x.new_zeros([y.size(1), x.size(0), half])
    twice = torch.empty_like(y)
    for rows in hl.tile(x.size(0)):
        halves = x[rows, :].reshape([rows, 2, half])  # pyrefly: ignore[no-matching-overload]
        _, last = hl.split(halves.permute(0, 2, 1))
        hl.store(planes, [slice(None), rows, slice(None)], last)
        twice[rows, :] = y[rows, :] * 2
    return planes, twice


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _placed(
    a: torch.Tensor, b: torch.Tensor, rows_at: torch.Tensor, columns_at: torch.Tensor
) -> torch.Tensor:
    """Every pair of an element of ``a`` and one of ``b``, stored where indices say."""
    out = a.new_zeros([512, 512])
    for rows in hl.tile(a.size(0)):
        product = a[rows, :][:, :, None] * b[rows, :][:, None, :]
        row, column = rows_at[rows, :][:, :, None], columns_at[rows, :][:, None, :]
        hl.store(out, [row, column], product)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _moved(x: torch.Tensor, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Indices place the planes: each access has one slice, and an index of another."""
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        planes = hl.load(x, [rows, source[:], slice(None)])
        hl.store(out, [rows, target[:], slice(None)], planes)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _window(x: torch.Tensor, start: int) -> torch.Tensor:
    stop = start + 64
    out = torch.empty([x.size(0), 64], dtype=x.dtype, device=x.device)
    for rows in hl.tile(x.size(0)):
        out[rows, :] = hl.load(x, [rows, slice(start, stop)]) * 2
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_window(x: torch.Tensor, start: int, scale: torch.Tensor) -> torch.Tensor:
    stop = start + 64
    out = torch.empty([x.size(0), 64], dtype=x.dtype, device=x.device)
    for rows in hl.tile(x.size(0)):
        out[rows, :] = hl.load(x, [rows, slice(start, stop)]) * scale[rows][:, None]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_loops(
    x: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    whole, left, right = torch.empty_like(x), torch.empty_like(a), torch.empty_like(b)
    for rows in hl.tile(x.size(0)):
        whole[rows, :] = x[rows, :]
    for rows in hl.tile(a.size(0)):
        left[rows, :] = a[rows, :]
        right[rows, :] = b[rows, :]
    return whole, left, right


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _largest(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each of the eight elements that a row stores is read from all of it."""
    values = torch.empty([x.size(0), 8], dtype=x.dtype, device=x.device)
    places = torch.empty([x.size(0), 8], dtype=torch.int64, device=x.device)
    for rows in hl.tile(x.size(0)):
        value, place = torch.topk(x[rows, :], 8, dim=-1)
        values[rows, :] = value
        places[rows, :] = place
    return values, places


def _args(kernel: helion.Kernel, widths: tuple[int, int], device: str = "cpu") -> tuple:
    like = {"dtype": torch.bfloat16, "device": device}
    a, b = (torch.randn(ROWS, width, **like) for width in widths)
    if kernel is _write:
        slots = torch.randperm(SLOTS, device=device)[:ROWS]
        return a, b, slots, torch.zeros(SLOTS, sum(widths), **like)
    if kernel is _join:
        return a, b, torch.randn(ROWS, 128, **like)
    if kernel is _split:
        return torch.cat([a, b], -1), torch.randn(ROWS, **like), a
    if kernel is _largest:
        return (a,)
    if kernel is _outer_apart:
        return a, b, torch.zeros(ROWS, widths[0], 2 * widths[1], **like)[..., ::2]
    if kernel is _moved:
        order = torch.arange(widths[1])
        return torch.zeros(ROWS, *widths[::-1], **like), order, order.flip(0)
    if kernel is _placed:
        return a, b, *(torch.randint(512, (ROWS, width)) for width in widths)
    if kernel is _two_loops:
        return torch.randn(ROWS, 32, **like), a, b
    return a, b


def _launch(bound: BoundKernel, config: helion.Config) -> tuple[int, ...]:
    found = re.search(r"block=\(([\d, ]+)\)", bound.to_code(config))
    assert found is not None
    return tuple(int(extent) for extent in found.group(1).split(","))


def _seeds(bound: BoundKernel) -> list[helion.Config]:
    device_ir = bound.host_function.device_ir
    with bound.env, bound.host_function:
        return CutePointwiseVecHeuristic.get_seed_configs(bound.env, device_ir)


@pytest.mark.parametrize(
    ("widths", "rolled"), [((512, 64), True), ((64, 512), False), ((512, 768), True)]
)
def test_slices_with_one_thread_count_share_an_axis(
    widths: tuple[int, int], rolled: bool
) -> None:
    """The first slice is walked in chunks if it is wide, and the second one whole."""
    bound = cpu_bind(_write, _args(_write, widths))
    shared = helion.Config(block_sizes=[8], num_threads=[8, 16, 16])
    assert _launch(bound, shared) == (16, 8, 1)
    assert ("_REDUCTION_BLOCK_1" in bound.to_code(shared)) is rolled
    apart = helion.Config(block_sizes=[8], num_threads=[8, 16, 8])
    assert _launch(bound, apart) == (16, 8, 8)


def _packets(bound: BoundKernel, threads: int, width: int) -> helion.Config:
    """Every slice whole, on ``threads`` threads in packets of ``width`` elements, and
    four rows to a CTA."""
    slices = len(bound.config_spec.num_threads) - 1
    return helion.Config(
        block_sizes=[4],
        num_threads=[4] + [threads] * slices,
        cute_vector_widths=[width] * slices + [1],
        reduction_loops=[None],
    )


@pytest.mark.parametrize(
    ("kernel", "widths", "threads"),
    [
        (_join, (96, 1000), 32),
        (_join, (512, 768), 64),
        (_join, (512, 8), 32),
        (_write, (1000, 24), 64),
    ],
)
def test_slices_of_any_length_move_in_packets(
    kernel: helion.Kernel, widths: tuple[int, int], threads: int
) -> None:
    """Neither the threads nor the packets of a round have to fill a slice, and a slice
    may have fewer elements than the row has threads."""
    bound = cpu_bind(kernel, _args(kernel, widths))
    config = _packets(bound, threads, 8)
    assert _launch(bound, config) == (threads, 4, 1)
    code = bound.to_code(config)
    # No access of an element, but for the slot of a row.
    assert code.count(").load()") == (kernel is _write)
    assert ").store(" not in code
    # The packets of two slices never meet, whichever threads hold them.
    assert "sync_threads" not in code


def test_packets_that_meet_are_stored_in_order() -> None:
    bound = cpu_bind(_join_over, _args(_join_over, (512, 64)))
    code = bound.to_code(_packets(bound, 32, 8))
    first, second = code.split("cute.arch.sync_threads()")
    assert "_cute_store_u16_vec" in first
    assert "_cute_store_u16_vec" in second


_PLANES_CONFIG = helion.Config(
    block_sizes=[1],
    num_threads=[1, 64, 64],
    cute_vector_widths=[8, 4, 1],
    reduction_loops=[None],
)
_ROWS_CONFIG = helion.Config(
    block_sizes=[],
    num_threads=[64, 64],
    cute_vector_widths=[8, 4],
    reduction_loops=[None],
)


@pytest.mark.parametrize("kernel", [_store_planes, _store_rows_from_the_last])
def test_packets_at_an_index_from_the_end_are_stored_in_order(
    kernel: Callable[..., torch.Tensor],
) -> None:
    """The two rows are one where the plane is -1, and others otherwise.  So are those
    of a loop that starts at -2."""
    a, b = _args(_store_planes, (512, 256))
    if kernel is _store_planes:
        args = (a, b, torch.zeros(ROWS, 2, 512, dtype=a.dtype), -1)
        config = _PLANES_CONFIG
    else:
        args = (a[:2], b[:2], torch.zeros(2, 512, dtype=a.dtype))
        config = _ROWS_CONFIG
    code = cpu_bind(kernel, args).to_code(config)
    first, second = code.split("cute.arch.sync_threads()")
    assert "_cute_store_u16_vec" in first
    assert "_cute_store_u16_vec" in second


def _element_loads(code: str) -> int:
    """The loads of ``x`` that take one element, and no packet."""
    return len(re.findall(r"= \(x\.iterator .*\)\.load\(\)", code))


def test_packets_need_a_base_that_the_binding_proves() -> None:
    """A tensor that the wrapper views or moves can lie elsewhere in a call than in the
    trace, and an unversioned AOT bundle launches its code at any address."""

    def element_loads(bound: BoundKernel) -> int:
        assert _launch(bound, _packets(bound, 32, 8)) == (32, 4, 1)
        return _element_loads(bound.to_code(_packets(bound, 32, 8)))

    x, scale, like = _args(_split, (512, 64))
    bound = cpu_bind(_split, (x, scale, like))
    assert element_loads(bound) == 0
    bound.config_spec.unversioned_aot_owner = True
    assert element_loads(bound) == 2
    # A stage of that kernel is a binding of its own, rendered while the
    # kernel's environment waits: its config spec does not carry the flag,
    # the kernel's does, and its code is part of the kernel's.
    stage = cpu_bind(_split, (x, scale, like))
    assert not stage.config_spec.unversioned_aot_code
    with bound.env, bound.env.suspend():
        assert element_loads(stage) == 2
    assert element_loads(stage) == 0
    assert element_loads(cpu_bind(_split_flat, (x.flatten(), scale, like))) == 2
    assert element_loads(cpu_bind(_split_moved, (x, scale, like))) == 2


def test_slices_without_that_proof_do_not_share_the_threads_of_the_wider_one() -> None:
    """On the 64 threads of the 512 elements, a slice of 16 would leave each thread eight
    elements, which it loads in one packet."""
    x, scale, like = _args(_split, (16, 512))
    config = helion.Config(
        block_sizes=[8],
        num_threads=[8, 64, 64],
        cute_vector_widths=[1, 8, 1],
        reduction_loops=[None],
    )
    bound = cpu_bind(_split, (x, scale, like))
    assert _launch(bound, config) == (64, 8, 1)
    assert _element_loads(bound.to_code(config)) == 1
    bound.config_spec.unversioned_aot_owner = True
    for other in (
        bound,
        cpu_bind(_split_flat, (x.flatten(), scale, like)),
        cpu_bind(_split_moved, (x, scale, like)),
    ):
        assert _launch(other, config) == (16, 8, 8)
        assert _element_loads(other.to_code(config)) == 2


@pytest.mark.parametrize(
    ("rows", "width", "chunk"),
    [
        # Eight rows leave it 128 threads, fewer than its 512 elements.
        (8, 8, None),
        (8, 1, 128),
        # 64 rows leave it 16 threads, fewer than it asks for.
        (64, 8, 16),
    ],
)
def test_a_slice_in_packets_is_not_rolled(
    rows: int, width: int, chunk: int | None
) -> None:
    spec = cpu_bind(_write, _args(_write, (512, 64))).config_spec
    config = helion.Config(
        block_sizes=[rows],
        num_threads=[rows, 32, 32],
        cute_vector_widths=[width, width, 1],
        reduction_loops=[None],
    )
    spec.normalize(config)
    assert config.reduction_loops == [chunk]


def test_a_slice_across_the_memory_is_not_unrolled() -> None:
    """No packet holds elements that lie apart: its lanes stay in a loop."""
    x, out = torch.randn(96, 24), torch.randn(120, 24)
    config = helion.Config(
        block_sizes=[],
        num_threads=[8],
        cute_vector_widths=[8, 1],
        reduction_loops=[None],
    )
    across, along = (
        cpu_bind(_shift_far, args).to_code(config)
        for args in ((x, out), (x.T.contiguous().T, out.T.contiguous().T))
    )
    assert "in cutlass.range_constexpr(16)" in along
    assert "cutlass.range_constexpr" not in across


def test_slices_that_meet_in_a_value_keep_their_axes() -> None:
    bound = cpu_bind(_outer, _args(_outer, (64, 32)))
    config = helion.Config(block_sizes=[2], num_threads=[2, 16, 16])
    assert _launch(bound, config) == (16, 16, 2)


def test_a_view_of_a_row_keeps_it_apart_from_a_rolled_slice() -> None:
    """On one axis the threads would store a diagonal of the planes."""
    bound = cpu_bind(_spread, _args(_spread, (256, 64)))
    config = helion.Config(
        block_sizes=[1], num_threads=[1, 8, 8, 1], reduction_loops=[16]
    )
    assert _launch(bound, config) == (8, 8, 1)


def test_a_loop_keeps_its_slices_off_an_axis_that_another_loop_widens() -> None:
    """The launch has the 32 threads of the first loop's rows.  Half of them would load
    and store past the rows of 16 elements."""
    bound = cpu_bind(_two_loops, _args(_two_loops, (48, 16)))
    config = helion.Config(
        block_sizes=[1, 1], num_threads=[1, 1, 32, 16, 16], reduction_loops=[None, 32]
    )
    assert _launch(bound, config) == (32, 16, 1)


def test_a_bound_that_the_kernel_computes_keeps_the_seeds() -> None:
    x, scale = torch.randn(ROWS, 256), torch.randn(ROWS)
    assert _seeds(cpu_bind(_window, (x, 8)))
    assert _seeds(cpu_bind(_scaled_window, (x, 8, scale)))


@pytest.mark.parametrize(
    "kernel",
    [_largest, _outer, _outer_apart, _placed, _planes],
    ids=lambda k: k.name,
)
def test_other_kernels_get_no_seeds_of_slices(kernel: helion.Kernel) -> None:
    """Their seeds leave the threads of every slice to the compiler."""
    seeds = _seeds(cpu_bind(kernel, _args(kernel, (256, 64))))
    assert seeds
    assert all(set(seed.config["num_threads"][1:]) == {0} for seed in seeds)


def test_planes_that_an_index_places_move_in_packets() -> None:
    """The loads of the indices are contiguous too, along the other slice: they choose
    no axis for the packets."""
    seeds = _seeds(cpu_bind(_moved, _args(_moved, (256, 64))))
    assert seeds
    for seed in seeds:
        assert seed.config["num_threads"][2] == 32
        assert seed.config["cute_vector_widths"] == [1, 8, 1]


@pytest.mark.parametrize(
    ("kernel", "widths", "launches", "packets"),
    [
        (_split, (48, 16), [(2, 32), (4, 16)], [16, 16]),
        (_write, (512, 64), [(16, 4), (32, 2)], [16, 16]),
        # The third slice of a join has 128 elements.
        (_join, (512, 768), [(32, 2), (64, 1)], [16, 16, 16]),
        (_join, (96, 1000), [(32, 2), (64, 1)], [8, 8, 8]),
        # Packets of 4 elements for the loads on their boundary, none for the stores.
        (_join, (512, 65), [(16, 4), (32, 2)], [4, 1, 4]),
        # Packets of 16 bytes for the stores on theirs.
        (_split, (512, 65), [(16, 4), (32, 2)], [8, 1]),
        (_split, (8192, 64), [(256, 1)], [16, 16]),
    ],
)
def test_the_seeds_have_the_fewest_threads_that_hold_every_slice(
    kernel: helion.Kernel,
    widths: tuple[int, int],
    launches: list[tuple[int, int]],
    packets: list[int],
) -> None:
    """32 elements of the widest slice each, or half of them: threads by rows of a CTA.
    The packets are as wide as the accesses of a slice are aligned to."""
    bound = cpu_bind(kernel, _args(kernel, widths), capability=(10, 0))
    seeds = _seeds(bound)
    policies = [seed.config.get("cute_store_policy") for seed in seeds]
    assert policies == [None, "l2_evict_last"] * len(launches)
    for seed, launch in zip(seeds[::2], launches, strict=True):
        assert _launch(bound, seed) == (*launch, 1)
        assert seed.config["cute_vector_widths"] == [*packets, 1]
        assert seed.reduction_loops == [None]


@pytest.mark.parametrize("unversioned", [False, True])
@pytest.mark.parametrize(
    ("widths", "threads"), [((64, 512), [32, 16, 64]), ((512, 24), [8, 4])]
)
def test_other_slices_are_seeded_with_one_packet_to_a_thread(
    widths: tuple[int, int], threads: list[int], unversioned: bool
) -> None:
    """Slices of a view, and those of an unversioned bundle."""
    x, scale, like = _args(_split, widths)
    if unversioned:
        bound = cpu_bind(_split, (x, scale, like))
        bound.config_spec.unversioned_aot_owner = True
    else:
        bound = cpu_bind(_split_flat, (x.flatten(), scale, like))
    seeds = _seeds(bound)
    launches = [_launch(bound, seed) for seed in seeds]
    assert [launch[0] for launch in launches] == threads
    for seed, (row, rows, rest) in zip(seeds, launches, strict=True):
        assert (rows, rest) == (seed.block_sizes[0], 1)
        assert 128 <= row * rows <= 256
        packets = seed.config["cute_vector_widths"]
        for width, packet in zip(widths, packets, strict=False):
            assert packet == min(8, width // row & -(width // row))


def test_a_slice_of_more_elements_than_the_threads_hold_is_rolled() -> None:
    """256 threads walk it in chunks of 32 elements each, and the other one whole."""
    bound = cpu_bind(_split, _args(_split, (16384, 64)))
    (seed, _) = _seeds(bound)
    assert _launch(bound, seed) == (256, 1, 1)
    assert seed.reduction_loops == [8192]
    assert "_REDUCTION_BLOCK_1 = 8192" in bound.to_code(seed)


def _expected(
    kernel: helion.Kernel, args: tuple, widths: tuple[int, int]
) -> list[torch.Tensor]:
    if kernel is _write:
        out = args[3].clone()
        out[args[2]] = torch.cat(args[:2], -1)
        return [out]
    if kernel is _join:
        return [torch.cat([args[0] * 2, args[1] + 1, args[2]], -1)]
    if kernel is _join_over:
        return [torch.cat([args[0][:, :-8] * 2, args[1] + 1], -1)]
    return [*(args[0] * args[1][:, None]).split(widths, -1)]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("kernel", "widths"),
    [
        (_write, (512, 64)),
        (_write, (512, 768)),
        (_join, (64, 512)),
        (_join, (512, 768)),
        (_split, (512, 64)),
        (_split, (64, 512)),
    ],
)
def test_shared_threads_move_every_element(
    kernel: helion.Kernel, widths: tuple[int, int]
) -> None:
    args = _args(kernel, widths, str(DEVICE))
    bound = kernel.bind(args)
    want = _expected(kernel, args, widths)
    # Each layout, one with the default stores and one with the others.
    for config in _seeds(bound)[::3]:
        if kernel is _write:
            args[3].zero_()
        got = bound.compile_config(config)(*args)
        got = got if isinstance(got, tuple) else (got,)
        for tensor, expected in zip(got, want, strict=True):
            torch.testing.assert_close(tensor, expected, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_the_later_of_two_stores_of_a_plane_wins() -> None:
    a, b = _args(_store_planes, (512, 256), str(DEVICE))
    out = torch.zeros(ROWS, 2, 512, dtype=a.dtype, device=DEVICE)
    expected = out.clone()
    expected[:, 1] = torch.cat([a[:, :256], b], -1)
    args = (a, b, out, -1)
    _store_planes.bind(args).compile_config(_PLANES_CONFIG)(*args)
    assert torch.equal(out, expected)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("kernel", "widths", "threads"),
    [
        (_join, (96, 1000), 32),
        (_join, (512, 8), 64),
        (_join_over, (512, 64), 32),
        (_split, (24, 512), 64),
        (_write, (1000, 24), 32),
    ],
)
def test_packets_move_every_element_once(
    kernel: helion.Kernel, widths: tuple[int, int], threads: int
) -> None:
    args = _args(kernel, widths, str(DEVICE))
    bound = kernel.bind(args)
    want = _expected(kernel, args, widths)
    got = bound.compile_config(_packets(bound, threads, 8))(*args)
    got = got if isinstance(got, tuple) else (got,)
    for tensor, expected in zip(got, want, strict=True):
        torch.testing.assert_close(tensor, expected, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packets_end_with_the_slice() -> None:
    """Eight threads walk 32 lanes of a slice of eight rows, which lie side by side."""
    x = torch.arange(64.0, device=DEVICE).view(8, 8).T
    out = torch.full((8, 33), -7.0, device=DEVICE).T
    want = out.clone()
    want[1:9] = x * 2
    bound = _shift.bind((x, out))
    config = helion.Config(
        block_sizes=[],
        num_threads=[8],
        cute_vector_widths=[4, 1],
        reduction_loops=[None],
    )
    assert _launch(bound, config) == (8, 16, 1)
    # A packet's load takes the address.
    assert re.search(r"load\w*\(x\.iterator", bound.to_code(config))
    assert torch.equal(bound.compile_config(config)(x, out), want)
