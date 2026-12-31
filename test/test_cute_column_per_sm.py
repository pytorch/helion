"""Seeds of ``CuteColumnPerSmHeuristic``: a narrow fp32 column sum at about
one CTA per SM, appended behind the kernel's other seeds with the first as
the compiler's pick, and no seed for the other strided reductions."""

from __future__ import annotations

import functools
import re
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.autotuner_heuristics import compiler_seed_specialization_facts
from helion._compiler.cute.autotune.heuristics.cute import CuteStridedReductionHeuristic
from helion._compiler.cute.autotune.heuristics.cute_column_per_sm import (
    CuteColumnPerSmHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_strided_launch_bound import (
    CuteStridedLaunchBoundHeuristic,
)
from helion._testing import cpu_render_target
from helion._testing import patch_target_facts
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("seeds_by_structure")]

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

cutlass = pytest.importorskip("cutlass")

NAME = CuteColumnPerSmHeuristic.name


@pytest.fixture(autouse=True)
def cpu_only() -> Iterator[None]:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        yield


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(x[:, tile_c].to(torch.float32), dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_column_sum(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """A column sum beside a load and stores of the tile's columns alone,
    the stores at fixed rows of the output."""
    out = torch.empty([2, x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        column = torch.sum(x[:, tile_c], dim=0)
        out[0, tile_c] = column
        out[1, tile_c] = column * scale[tile_c]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gathered_column_sum(
    x: torch.Tensor, table: torch.Tensor, index: torch.Tensor
) -> torch.Tensor:
    """A column sum beside a gather: a load no tile index addresses."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(x[:, tile_c], dim=0) + table[index[tile_c]]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _masked_column_sum(x: torch.Tensor) -> torch.Tensor:
    """The sums of the even columns: an ``extra_mask`` on the slab load."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        even = (tile_c.index % 2 == 0)[None, :]
        slab = hl.load(x, [slice(None), tile_c], extra_mask=even)
        out[tile_c] = torch.sum(slab, dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _masked_scale_column_sum(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """A column sum beside a load of the tile's columns under an
    ``extra_mask``."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        weight = hl.load(scale, [tile_c], extra_mask=tile_c.index % 2 == 0)
        out[tile_c] = torch.sum(x[:, tile_c], dim=0) * weight
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _masked_store_column_sum(x: torch.Tensor) -> torch.Tensor:
    """A column sum stored under an ``extra_mask``."""
    out = torch.zeros([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        column = torch.sum(x[:, tile_c], dim=0)
        hl.store(out, [tile_c], column, extra_mask=tile_c.index % 2 == 0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _indexed_column_sum(x: torch.Tensor) -> torch.Tensor:
    """A column sum at a fixed index of the dim behind the tile's."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(x[:, tile_c, 1], dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _plane_column_sum(x: torch.Tensor) -> torch.Tensor:
    """A column sum at a fixed index of the dim ahead of the tile's."""
    out = torch.empty([x.size(2)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(2)):
        out[tile_c] = torch.sum(x[:, 0, tile_c], dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _one_column_sum(x: torch.Tensor) -> torch.Tensor:
    """The sum of the one column of a ``[rows, 1]`` input, for each of 768
    outputs: the tile indexes a dim of one element."""
    out = torch.empty([768], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(768):
        out[tile_c] = torch.sum(x[:, tile_c], dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _counted_column_sum(like: torch.Tensor, count: int) -> torch.Tensor:
    """The column sums, for each of 768 outputs, of a slab the kernel
    allocates one column narrower than ``count``: static strides, and a
    width that is an expression in a symbol the shape environment does not
    back, also where it is one."""
    slab = torch.empty_strided(
        (64, count - 1), (768, 1), dtype=torch.float32, device=like.device
    )
    out = torch.empty([768], dtype=torch.float32, device=like.device)
    for tile_c in hl.tile(768):
        out[tile_c] = torch.sum(slab[:, tile_c], dim=0)
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _viewed_column_sum(x: torch.Tensor) -> torch.Tensor:
    """A column sum of a view that the wrapper takes of ``x`` at a storage
    offset of its own choosing."""
    view = x.as_strided((2048, 764), (768, 1), 5)
    out = torch.empty([764], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(764):
        out[tile_c] = torch.sum(view[:, tile_c], dim=0)
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _column_sum_into_a_view(x: torch.Tensor, buffer: torch.Tensor) -> torch.Tensor:
    """A column sum stored to a view that the wrapper takes of ``buffer`` at
    a storage offset of its own choosing."""
    out = buffer.as_strided((768,), (1,), 5)
    for tile_c in hl.tile(768):
        out[tile_c] = torch.sum(x[:, tile_c], dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _allocated_column_sum(x: torch.Tensor) -> torch.Tensor:
    """A column sum of a tensor the kernel allocates: no kernel argument."""
    slab = torch.zeros_like(x)
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(slab[:, tile_c], dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum_and_scale(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A column sum and a second grid loop on its registered block size."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    scaled = torch.empty([y.size(0)], dtype=torch.float32, device=x.device)
    block = hl.register_block_size(1, 128)
    for tile_c in hl.tile(x.size(1), block_size=block):
        out[tile_c] = torch.sum(x[:, tile_c], dim=0)
    for tile_y in hl.tile(y.size(0), block_size=block):
        scaled[tile_y] = y[tile_y] * 2.0
    return out, scaled


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_argmax(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1)], dtype=torch.int64, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.argmax(x[:, tile_c], dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sum_and_copy(x: torch.Tensor, copy: torch.Tensor) -> torch.Tensor:
    """A column sum whose body also stores the slab it reduces."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        slab = x[:, tile_c]
        copy[:, tile_c] = slab
        out[tile_c] = torch.sum(slab, dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_dot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A column reduction of two slab operands."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(x[:, tile_c] * y[:, tile_c], dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(x.size(0)):
        out[tile_r] = torch.sum(x[tile_r, :], dim=1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batched_column_sum(x: torch.Tensor) -> torch.Tensor:
    """A column sum with a second grid axis."""
    batch, _, columns = x.shape
    out = torch.empty([batch, columns], dtype=torch.float32, device=x.device)
    for tile_n, tile_c in hl.tile([batch, columns]):
        out[tile_n, tile_c] = torch.sum(x[tile_n, :, tile_c], dim=1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fixed_batch_column_sum(x: torch.Tensor) -> torch.Tensor:
    """``_batched_column_sum`` with one batch element per CTA, fixed."""
    batch, _, columns = x.shape
    out = torch.empty([batch, columns], dtype=torch.float32, device=x.device)
    for tile_n, tile_c in hl.tile([batch, columns], block_size=[1, None]):
        out[tile_n, tile_c] = torch.sum(x[tile_n, :, tile_c], dim=1)
    return out


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _dynamic_column_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        out[tile_c] = torch.sum(x[:, tile_c], dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _leading_column_sum(x: torch.Tensor, count: int) -> torch.Tensor:
    """The sums of the first ``count`` columns: static shapes, and a tile
    whose extent is known only at the call."""
    out = torch.zeros([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(count):
        out[tile_c] = torch.sum(x[:, tile_c], dim=0)
    return out


@functools.cache
def _bound(
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    dtype: torch.dtype = torch.float32,
    operands: int = 1,
    num_sm: int = 148,
    row_elements: int | None = None,
    first_column: int = 0,
) -> BoundKernel:
    """``kernel`` bound on CPU, once per module, to ``operands`` inputs of
    ``shape`` and then what the kernel takes besides (a value per column, a
    table and an index per column, a column count).  With ``row_elements``
    the inputs are the columns from ``first_column`` on of rows that long: a
    view with that row stride whose base pointer is ``first_column``
    elements past the 64-byte alignment of the allocation."""
    columns = shape[-1]
    wide = (*shape[:-1], row_elements or columns)
    args: list[object] = [
        torch.empty(wide, dtype=dtype)[..., first_column : first_column + columns]
        for _ in range(operands)
    ]
    if kernel in (_scaled_column_sum, _masked_scale_column_sum):
        args.append(torch.empty(columns, dtype=dtype))
    elif kernel is _gathered_column_sum:
        args += [torch.empty(16, dtype=dtype), torch.zeros(columns, dtype=torch.int64)]
    elif kernel is _leading_column_sum:
        args.append(columns // 2)
    return cpu_bind(kernel, tuple(args), num_sm=num_sm)


def _shapes(
    bound: BoundKernel, num_sm: int = 148
) -> list[tuple[int, int, int, int, int, int, bool]]:
    """Each seed of the heuristic for ``bound`` (bound for ``num_sm`` SMs) as
    ``(columns per CTA, tile threads, reduction threads, packet, rows per
    chunk, lane unroll, sink)``: the tail of the kernel's seed list."""
    spec = bound.config_spec
    with bound.env, patch_target_facts(num_sm=num_sm):
        seeds = CuteColumnPerSmHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    kept = len(spec.compiler_seed_configs) - len(seeds)
    assert spec.compiler_seed_configs[kept:] == seeds
    (tile,) = spec.block_sizes.valid_block_ids()
    (reduction,) = spec.reduction_loops.valid_block_ids()
    return [
        (
            seed.config["block_sizes"][0],
            spec.num_threads.config_get(seed.config["num_threads"], tile),
            spec.num_threads.config_get(seed.config["num_threads"], reduction),
            spec.cute_vector_widths.config_get(seed.config["cute_vector_widths"], tile),
            seed.config["reduction_loops"][0],
            seed.config["cute_lane_unroll"],
            seed.config["cute_vloop_sink"],
        )
        for seed in seeds
    ]


def _check_seeds(
    bound: BoundKernel, expected: list[tuple[int, int, int, int, int, int, bool]]
) -> None:
    """``bound`` has the heuristic's seeds of the shapes ``expected`` at the
    end of its seed list, the first of them its one lead seed."""
    spec = bound.config_spec
    assert _shapes(bound) == expected
    assert (NAME in spec.autotuner_heuristics) is bool(expected)
    # The first seed is the compiler's pick, by the config the search finds
    # in the seed list.
    lead = spec.compiler_seed_configs[-len(expected)] if expected else None
    assert spec.autotuner_lead_seeds == ([lead] if expected else [])


def _check_no_seed(bound: BoundKernel) -> None:
    """No seed of the heuristic, and no lead seed but the bounded twins of
    ``CuteStridedLaunchBoundHeuristic`` (a column sum with a second grid
    axis has them)."""
    spec = bound.config_spec
    with bound.env:
        assert not CuteColumnPerSmHeuristic.is_eligible(
            bound.env, bound.host_function.device_ir
        )
        bounded = CuteStridedLaunchBoundHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    assert NAME not in spec.autotuner_heuristics
    assert spec.autotuner_lead_seeds == bounded


@pytest.mark.parametrize(
    ("rows", "columns", "expected"),
    [
        # 768 columns over 148 SMs: 8 columns per CTA.  A reduction thread per
        # 16 rows walks them in one pass of the 2048-row chunk; the 8-byte
        # packet leads the 16-byte one.
        (
            2048,
            768,
            [(8, 4, 128, 2, 2048, 16, True), (8, 2, 128, 4, 2048, 16, True)],
        ),
        # The CTA's 1024 threads cap the reduction threads, and the chunk of
        # 16 rows a thread is rolled.
        (
            10960,
            768,
            [(8, 4, 256, 2, 4096, 16, True), (8, 2, 512, 4, 8192, 16, True)],
        ),
        # Up to 128 rows a thread per column leads the packets.
        (
            128,
            768,
            [
                (8, 8, 8, 1, 128, 16, False),
                (8, 4, 8, 2, 128, 16, True),
                (8, 2, 8, 4, 128, 16, True),
            ],
        ),
        # Rows that are only 8-byte aligned take no 16-byte packet.
        (2048, 1026, [(8, 4, 128, 2, 2048, 16, True)]),
        # Rows of an odd number of elements align no packet: a thread per
        # column while the reduction is short, no seed at all beyond.
        (64, 1025, [(8, 8, 4, 1, 64, 16, False)]),
        (2048, 1025, []),
        # A tile of one L2 line at one CTA per SM (3072 columns: 32 of them,
        # 128 bytes) is not narrow.
        (64, 3072, []),
    ],
)
def test_narrow_column_sums_get_a_tile_per_sm(
    rows: int, columns: int, expected: list[tuple[int, int, int, int, int, int, bool]]
) -> None:
    _check_seeds(_bound(_column_sum, (rows, columns)), expected)


@pytest.mark.parametrize(
    ("first_column", "expected"),
    [
        # A base pointer 8 bytes into a 16-byte packet takes the 8-byte
        # packet alone,
        (2, [(8, 4, 128, 2, 2048, 16, True)]),
        # and one 4 bytes in no packet.
        (1, []),
    ],
)
def test_packets_need_an_aligned_base(
    first_column: int, expected: list[tuple[int, int, int, int, int, int, bool]]
) -> None:
    """768 columns from ``first_column`` on of 1024-wide rows: the rows are
    16-byte aligned, the view's base pointer is not, and a packet load at it
    would not be either."""
    _check_seeds(
        _bound(_column_sum, (2048, 768), row_elements=1024, first_column=first_column),
        expected,
    )


def test_packets_need_every_other_stride_aligned() -> None:
    """``x[:, tile_c, 1]``, the tile on the middle dim.  Over windows of two
    elements of 772-element rows (``unfold``) the last dim steps by one
    element as the tile's does, so its index puts every load 4 bytes off a
    packet: a thread per column, and no packet.  Over a permuted view whose
    last dim steps by a whole row, the index moves the loads by a multiple
    of 16 bytes and the packets stay."""
    windows = torch.empty(64, 772).unfold(1, 2, 1)[:, :768]
    assert windows.stride() == (772, 1, 1)
    assert _shapes(cpu_bind(_indexed_column_sum, (windows,))) == [
        (8, 8, 4, 1, 64, 16, False)
    ]
    planes = torch.empty(64, 2, 772).permute(0, 2, 1)[:, :768]
    assert planes.stride() == (1544, 1, 772)
    bound = cpu_bind(_indexed_column_sum, (planes,))
    assert _shapes(bound) == [
        (8, 8, 4, 1, 64, 16, False),
        (8, 4, 4, 2, 64, 16, True),
        (8, 2, 4, 4, 64, 16, True),
    ]
    spec = bound.config_spec
    code = bound.to_code(spec.normalized_config(spec.compiler_seed_configs[-1]))
    assert "block=(2, 4, 1)" in code
    assert _thread_axis_of(code, "_vsink_ptr") == 1, code


def test_packets_need_the_tile_on_the_first_unit_stride_dim() -> None:
    """``x[:, 0, tile_c]`` of one plane of 768-element rows.  Codegen sinks
    a packet along a tensor's first dim of unit stride: the tile's where the
    plane's dim steps by a row, and the plane's own where it steps by one
    element (a transposed ``(64, 768, 1)``), which takes no packet."""
    rows = torch.empty(64, 1, 768)
    assert rows.stride() == (768, 768, 1)
    assert _shapes(cpu_bind(_plane_column_sum, (rows,))) == [
        (8, 8, 4, 1, 64, 16, False),
        (8, 4, 4, 2, 64, 16, True),
        (8, 2, 4, 4, 64, 16, True),
    ]
    transposed = torch.empty(64, 768, 1).transpose(1, 2)
    assert transposed.stride() == (768, 1, 1)
    assert _shapes(cpu_bind(_plane_column_sum, (transposed,))) == [
        (8, 8, 4, 1, 64, 16, False)
    ]


def test_packets_need_a_tile_dim_of_more_than_one_element() -> None:
    """``x[:, tile_c]`` of a ``[64, 1]`` input whose rows are 16 bytes apart,
    under a tile of 768 columns.  The tile's dim is the input's first of
    unit stride, but codegen renders the tile's index into its one element
    as 0, which is no packet's: a thread per column, and no packet.  A
    symbolic width is one where the hints of its symbols make it one, as in
    the guard codegen compares it with 1 under: ``count - 1`` of an ``int``
    argument, whose ``size_hint`` is the default of 8192."""
    thread_per_column = [(8, 8, 4, 1, 64, 16, False)]
    column = torch.empty_strided((64, 1), (4, 1))
    assert _shapes(cpu_bind(_one_column_sum, (column,))) == thread_per_column
    like = torch.empty(1)
    assert _shapes(cpu_bind(_counted_column_sum, (like, 2))) == thread_per_column
    assert _shapes(cpu_bind(_counted_column_sum, (like, 769))) == [
        *thread_per_column,
        (8, 4, 4, 2, 64, 16, True),
        (8, 2, 4, 4, 64, 16, True),
    ]


def test_a_view_the_wrapper_takes_of_an_argument_gets_no_packet() -> None:
    """The base proof places a view that the wrapper takes of an argument
    by the argument's stand-in in the trace, at the start of its storage.
    With the argument 4 bytes into its storage and the view at an absolute
    20, the proof reads 24 bytes, a multiple of the 8-byte packet, where
    the view is 4 bytes off one (``KNOWN_GAPS.md``,
    cute-packet-base-proof-places-views-on-the-stand-in).  The 8-byte
    packet seed would be the kernel's lead seed, and its loads of such a
    slab, or its stores to such an output, misaligned: no packet is seeded
    at such a view."""
    x = torch.empty(2048 * 768 + 8)[1:]
    assert x.as_strided((2048, 764), (768, 1), 5).data_ptr() % 8 == 4
    _check_no_seed(cpu_bind(_viewed_column_sum, (x,)))
    # A slab 8 bytes into a 16-byte packet: the 8-byte packet alone.
    slab = torch.empty(2048, 772)[:, 2:770]
    buffer = torch.empty(776)[1:]
    assert buffer.as_strided((768,), (1,), 5).data_ptr() % 8 == 4
    _check_no_seed(cpu_bind(_column_sum_into_a_view, (slab, buffer)))


# What the second operand's load of the tile's columns has to be for a
# packet: 8 bytes into a 16-byte packet, off every packet, of a dtype with
# no packet load, and with the tile on a dim of another stride.
@pytest.mark.parametrize(
    ("scale", "packets"),
    [
        (lambda: torch.empty(770)[2:], [(8, 4, 4, 2, 64, 16, True)]),
        (lambda: torch.empty(769)[1:], []),
        (lambda: torch.empty(768, dtype=torch.float64), []),
        (lambda: torch.empty(1536)[::2], []),
    ],
    ids=["base_8_bytes_in", "base_4_bytes_in", "fp64", "stride_2"],
)
def test_packets_need_every_load_of_the_tile_sunk(
    scale: Callable[[], torch.Tensor],
    packets: list[tuple[int, int, int, int, int, int, bool]],
) -> None:
    """A column sum scaled by a second operand, ``scale[tile_c]``: a packet
    seed is one at which that load is a packet too.  One that stays scalar
    keeps the tile's vector loop around the body, slab load included, and
    the seed would render the strided layout."""
    bound = cpu_bind(_scaled_column_sum, (torch.empty(64, 768), scale()))
    assert _shapes(bound) == [(8, 8, 4, 1, 64, 16, False), *packets]
    if packets:
        spec = bound.config_spec
        code = bound.to_code(spec.normalized_config(spec.compiler_seed_configs[-1]))
        assert "block=(4, 4, 1)" in code
        assert _thread_axis_of(code, "_vsink_ptr") == 1, code


def test_a_slab_the_kernel_allocates_gets_the_seeds() -> None:
    """The base pointer of a tensor that is no kernel argument is proven
    through the host function, which the seed hooks do not have current:
    the kernel binds, with the seeds of the plain sum."""
    bound = cpu_bind(_allocated_column_sum, (torch.empty(2048, 768),))
    assert _shapes(bound) == _shapes(_bound(_column_sum, (2048, 768)))


def test_seeds_follow_every_other_seed_and_keep_the_default() -> None:
    """The kernel's other seeds, in their order, and the config it runs with
    untuned (the register tile's, promoted) are what they are without the
    heuristic."""
    with patch.object(CuteColumnPerSmHeuristic, "get_seed_configs", return_value=[]):
        control = cpu_bind(_column_sum, (torch.empty(128, 768),)).config_spec
    spec = _bound(_column_sum, (128, 768)).config_spec
    assert NAME not in control.autotuner_heuristics
    assert "cute_register_tile" in spec.autotuner_heuristics
    assert control.compiler_seed_configs
    assert spec.compiler_seed_configs[:-3] == control.compiler_seed_configs
    assert spec.compiler_default_config == control.compiler_default_config
    assert spec.default_config() == control.default_config()
    assert spec.default_config().config["block_sizes"] == [32]
    assert spec._flat_fields().keys() == control._flat_fields().keys()


def test_fewer_columns_than_sms_get_a_column_per_cta() -> None:
    """32 columns: one per CTA, which a single thread per row chunk holds,
    whatever the reduction's length; a load and stores of the tile's
    columns beside the slab load keep the seed."""
    bound = _bound(_scaled_column_sum, (1192, 32))
    assert _shapes(bound) == [(1, 1, 128, 1, 2048, 16, False)]


def test_the_tile_follows_the_sm_count() -> None:
    """80 SMs take 16 of the 768 columns per CTA, and a kernel the seeds
    fire on keys its binding on the SM count, also where the register tile
    owns the reduction and no other seed reads it."""
    bound = _bound(_column_sum, (2048, 768), num_sm=80)
    assert _shapes(bound, num_sm=80)[0] == (16, 8, 128, 2, 2048, 16, True)
    heuristics = _bound(_column_sum, (128, 768)).config_spec.autotuner_heuristics
    assert "cute_strided_reduction" not in heuristics
    assert "device_num_sm" in compiler_seed_specialization_facts("cute", heuristics)


@pytest.mark.parametrize(
    ("kernel", "shape", "dtype", "operands"),
    [
        # Whether a 16-bit input's packets follow the fp32 ones by bytes or
        # by elements was not measured.
        (_column_sum, (2048, 768), torch.bfloat16, 1),
        # The existing seeds sink the tile under a store of the slab.
        (_column_sum_and_copy, (2048, 768), torch.float32, 2),
        (_column_dot, (2048, 768), torch.float32, 2),
        (_row_sum, (768, 2048), torch.float32, 1),
        (_batched_column_sum, (4, 2048, 768), torch.float32, 1),
        (_fixed_batch_column_sum, (4, 2048, 768), torch.float32, 1),
        # An argmax combines within a warp: its chunk is 32 rows at most,
        # and codegen refuses it the packets' thread layout.
        (_column_argmax, (2048, 768), torch.float32, 1),
        # No vector loop sinks around a gather.
        (_gathered_column_sum, (2048, 768), torch.float32, 1),
    ],
    ids=[
        "bf16",
        "slab_store",
        "two_slabs",
        "row_sum",
        "two_tiles",
        "fixed_second_tile",
        "argmax",
        "gather",
    ],
)
def test_other_reductions_get_no_seed(
    kernel: helion.Kernel, shape: tuple[int, ...], dtype: torch.dtype, operands: int
) -> None:
    _check_no_seed(_bound(kernel, shape, dtype, operands))


@pytest.mark.parametrize(
    "kernel",
    [_masked_column_sum, _masked_scale_column_sum],
    ids=["slab", "tile_columns"],
)
def test_a_load_under_an_extra_mask_gets_no_seed(kernel: helion.Kernel) -> None:
    """The sink pass keeps a load under a per-lane condition scalar and the
    tile's vector loop around the body: the packet seeds would render the
    strided layout."""
    _check_no_seed(_bound(kernel, (2048, 768)))


@pytest.mark.parametrize("elements", [768, 512], ids=["same_extent", "other_extent"])
def test_a_second_grid_loop_on_the_block_size_gets_no_seed(elements: int) -> None:
    """Two grid loops on one registered block size are one tile-loop path
    and one block size.  Of one extent they are two tiled roots, which was
    not measured; of two the block size has no extent at all, and the
    kernel binds as it does without the heuristic."""
    bound = cpu_bind(
        _column_sum_and_scale, (torch.empty(2048, 768), torch.empty(elements))
    )
    spec = bound.config_spec
    device_ir = bound.host_function.device_ir
    assert len(device_ir.root_ids) == 2
    assert len(spec.block_sizes) == 1
    assert len(spec.cute_tile_loop_paths) == 1
    with bound.env:
        assert CuteStridedReductionHeuristic.strided_reduction(bound.env, device_ir)
        seeds = CuteStridedReductionHeuristic.get_seed_configs(bound.env, device_ir)
    assert bool(seeds) == (elements == 768)
    _check_no_seed(bound)


def test_extents_unknown_at_the_bind_get_no_seed() -> None:
    """A kernel of dynamic shapes is no strided reduction to begin with (its
    strides are symbols).  One of static shapes that tiles a count it is
    called with is, and has no extent to size the tile from."""
    _check_no_seed(_bound(_dynamic_column_sum, (2048, 768)))
    bound = _bound(_leading_column_sum, (2048, 768))
    with bound.env:
        assert CuteStridedReductionHeuristic.strided_reduction(
            bound.env, bound.host_function.device_ir
        )
    _check_no_seed(bound)


def _thread_axis_of(code: str, name: str) -> int | None:
    match = re.search(rf"{name} = .*?thread_idx\(\)\[(\d)\]", code)
    return None if match is None else int(match.group(1))


def test_the_lead_seeds_render_their_layouts() -> None:
    """The packet seed lays its four packets a row on ``thread_idx[0]`` and
    issues the sixteen rows' packet loads of a thread before the first add;
    the thread-per-column seed keeps the reduction threads on that axis."""
    bound = _bound(_column_sum, (2048, 768))
    spec = bound.config_spec
    (lead,) = spec.autotuner_lead_seeds
    code = bound.to_code(spec.normalized_config(lead))
    assert "block=(4, 128, 1)" in code
    assert _thread_axis_of(code, "offsets_base_0") == 0, code
    assert _thread_axis_of(code, "_vsink_ptr") == 1, code
    loads = re.findall(
        r"_vsink_vec_u\d+ = cute\.arch\.load\(.*VectorType\.get\(\[2\]", code
    )
    assert len(loads) == 16, code

    bound = _bound(_column_sum, (128, 768))
    spec = bound.config_spec
    (lead,) = spec.autotuner_lead_seeds
    code = bound.to_code(spec.normalized_config(lead))
    assert "block=(8, 8, 1)" in code
    assert "_vsink_ptr" not in code
    assert _thread_axis_of(code, r"rindex_\d") == 0, code
    assert "_lane_unroll_loads_0.append(load)" in code


@pytest.mark.parametrize(
    "kernel",
    [_scaled_column_sum, _masked_store_column_sum],
    ids=["fixed_rows", "masked_store"],
)
def test_accesses_of_the_tile_alone_keep_the_packets_sunk(
    kernel: helion.Kernel,
) -> None:
    """A load and stores of the tile's columns beside the slab load, the
    stores at fixed rows, and a store under an ``extra_mask``: the seeds of
    the plain sum, and its packets."""
    bound = _bound(kernel, (2048, 768))
    spec = bound.config_spec
    assert _shapes(bound) == _shapes(_bound(_column_sum, (2048, 768)))
    (lead,) = spec.autotuner_lead_seeds
    code = bound.to_code(spec.normalized_config(lead))
    assert "block=(4, 128, 1)" in code
    assert _thread_axis_of(code, "_vsink_ptr") == 1, code


@pytest.mark.parametrize(
    "order", [(114, 132), (132, 114)], ids=["fewer-sms-first", "more-sms-first"]
)
def test_a_device_of_more_sms_binds_again_and_gets_the_seeds(
    order: tuple[int, int],
) -> None:
    """2049 fp32 columns are 32 a CTA on 114 SMs, a whole line, and 16 on
    132.  No seed of another family keys this kernel on the count (an odd
    number of columns takes no packet); its structure does, with or without
    the seeds (``register_facts``, and that of
    ``CuteStridedReductionHeuristic``), so in either order the second device
    binds for itself."""
    kernel = helion.kernel(
        _column_sum.fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    args = (torch.empty(64, 2049),)
    bounds = {}
    for num_sm in order:
        # The CPU arguments stand for a device's: ``Kernel.bind`` keys them
        # on that device's SM count (a CPU tensor's key has none).
        with cpu_render_target(fake_device_sm_count=num_sm, num_sm=num_sm):
            bounds[num_sm] = kernel.bind(args)
    assert NAME not in bounds[114].config_spec.autotuner_heuristics
    assert NAME in bounds[132].config_spec.autotuner_heuristics
    assert bounds[132].config_spec.autotuner_lead_seeds
    for bound in bounds.values():
        assert "device_num_sm" in bound.env.compiler_fact_specialization_facts


def test_a_column_sum_keys_on_the_count_by_its_structure() -> None:
    """The key goes with the structure (``_match``), whatever the count
    seeds: a tile of a line or more at this count is keyed, a row sum and a
    column sum that stores its slab are not, and with the heuristics
    disabled nothing seeds and nothing is keyed."""
    unseeded = helion.kernel(
        _column_sum.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        disable_autotuner_heuristics=True,
    )
    wide = (torch.empty(64, 8192),)
    for bound, keyed in (
        (cpu_bind(_column_sum, wide), True),
        (cpu_bind(unseeded, wide), False),
        (cpu_bind(_row_sum, (torch.empty(2048, 768),)), False),
        (
            cpu_bind(
                _column_sum_and_copy, (torch.empty(64, 2049), torch.empty(64, 2049))
            ),
            False,
        ),
    ):
        assert NAME not in bound.config_spec.autotuner_heuristics
        with bound.env:
            facts = CuteColumnPerSmHeuristic.register_facts(
                bound.env, bound.host_function.device_ir
            )
        assert facts == (frozenset({"device_num_sm"}) if keyed else frozenset())
