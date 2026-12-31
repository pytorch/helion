"""Two rows of one loop, each reduced: a half row beside the whole row, the rows of a
second tensor of another width.  The second runs on the threads of the first
(``CutePersistentReductionEmitter._reduction_axis_partner``)."""

from __future__ import annotations

import ast
import functools
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.lane_loops.owner_guards import _guard_loop_stores
from helion._compiler.cute.persistent_branch_vec import (
    _scalar_pointers_are_apart_at_other_lanes,
)
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_row_seed_kernels import half_then_row_norms
from helion._testing.cute_row_seed_kernels import row_and_half_norms
from helion._testing.cute_row_seed_kernels import row_norm_beside_an_argmax
from helion._testing.cute_row_seed_kernels import rows_over_two_sums
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


def _sum_beside_largest(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """No row is stored: each reduction is all that reads its row."""
    total = torch.empty(x.size(0), dtype=torch.float32, device=x.device)
    largest = torch.empty(y.size(0), dtype=y.dtype, device=y.device)
    for tile in hl.tile(x.size(0)):
        total[tile] = x[tile, :].to(torch.float32).sum(-1)
        largest[tile] = y[tile, :].amax(-1)
    return total, largest


def _second_sum_of_some_rows(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The second row is reduced in a branch."""
    first = torch.empty(x.size(0), dtype=torch.float32, device=x.device)
    second = torch.zeros(y.size(0), dtype=torch.float32, device=y.device)
    for tile in hl.tile(x.size(0)):
        first[tile] = x[tile, :].to(torch.float32).sum(-1)
        if tile.index % 2 == 0:
            second[tile] = y[tile, :].to(torch.float32).sum(-1)
    return first, second


def _third_sum_of_some_rows(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two rows are reduced outside of a branch, and a third in it."""
    first = torch.empty(x.size(0), dtype=torch.float32, device=x.device)
    second = torch.zeros(z.size(0), dtype=torch.float32, device=z.device)
    for tile in hl.tile(x.size(0)):
        first[tile] = x[tile, :].float().sum(-1) + y[tile, :].float().sum(-1)
        if tile.index % 2 == 0:
            second[tile] = z[tile, :].float().sum(-1)
    return first, second


def _rstd(row: torch.Tensor) -> torch.Tensor:
    return torch.rsqrt((row * row).mean(-1, keepdim=True) + 1e-6)


def _row_and_half(x: torch.Tensor) -> torch.Tensor:
    row, half = x.float(), x.size(1) // 2
    lo = row[:, :half]
    return torch.cat((lo * _rstd(row) * _rstd(lo), row[:, half:] * _rstd(row)), 1)


_REFERENCES: dict[Callable[..., object], Callable[..., object]] = {
    row_and_half_norms: _row_and_half,
    half_then_row_norms: lambda x: (
        x.float() * _rstd(x.float()) * _rstd(x.float()[:, : x.size(1) // 2])
    ),
    rows_over_two_sums: lambda x, y: (
        x.float() / (x.float().sum(-1, True) + y.float().sum(-1, True))
    ),
    row_norm_beside_an_argmax: lambda x, y: (
        x.float() / x.float().sum(-1, True),
        y.float().argmax(-1),
    ),
    _sum_beside_largest: lambda x, y: (x.float().sum(-1), y.amax(-1)),
}


@functools.cache
def _bound(kernel: Callable[..., object], *shapes: tuple[int, int]) -> BoundKernel:
    """``kernel`` bound on the CPU to bf16 tensors of ``shapes``."""
    compiled = helion.kernel(
        kernel,
        backend="cute",
        static_shapes=True,
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    return cpu_bind(
        compiled, tuple(torch.empty(s, dtype=torch.bfloat16) for s in shapes)
    )


def _config(
    bound: BoundKernel,
    threads: tuple[int, int],
    *,
    chunk: int | None = None,
    packets: tuple[int, int] = (1, 1),
    rows: int = 1,
) -> helion.Config:
    """``rows`` rows to a block, and ``threads`` and ``packets`` for the row of the
    reduction loop, in chunks of ``chunk``, and for the row beside it."""
    spec = bound.config_spec
    (row,) = spec.reduction_loops.valid_block_ids()
    (beside,) = spec.reduction_block_ids - {row}
    (tile,) = spec.block_sizes.valid_block_ids()
    counts = {tile: rows, row: threads[0], beside: threads[1]}
    widths = {row: packets[0], beside: packets[1]}
    return spec.normalized_config(
        helion.Config.from_dict(
            {
                "block_sizes": [rows],
                "num_threads": [counts[b] for b in spec.num_threads.valid_block_ids()],
                "reduction_loops": [chunk],
                "cute_vector_widths": [
                    widths.get(b, 1) for b in spec.cute_vector_widths.valid_block_ids()
                ],
            }
        )
    )


def test_the_second_row_takes_the_threads_of_the_first() -> None:
    bound = _bound(rows_over_two_sums, (64, 2048), (64, 1024))
    # No count of its own, or the same: one axis for both rows.
    for beside in (0, 128):
        code = bound.to_code(_config(bound, (128, beside), chunk=1024, rows=2))
        assert "block=(128, 2, 1)" in code
    # Another count: an axis of its own.
    code = bound.to_code(_config(bound, (64, 8), chunk=1024, rows=2))
    assert "block=(64, 8, 2)" in code
    # Fewer threads than it would take alone.
    code = bound.to_code(_config(bound, (4, 0), chunk=1024, rows=2))
    assert "block=(4, 32, 2)" in code


def test_a_row_reduced_in_a_branch_takes_no_threads_of_another() -> None:
    """The threads of the first row may take different branches: they cannot meet in a
    combine there, and the lanes that one thread walks are refused."""
    bound = _bound(_second_sum_of_some_rows, (8, 512), (8, 16))
    with pytest.raises(helion.exc.BackendUnsupported, match="thread uniformity"):
        bound.to_code(_config(bound, (512, 0), rows=2))


def test_rows_share_no_threads_beside_a_row_reduced_in_a_branch() -> None:
    """The threads that the second row leaves would go to the one in the branch, whose
    lanes one thread walks."""
    bound = _bound(_third_sum_of_some_rows, (64, 32), (64, 16), (64, 8))
    spec = bound.config_spec
    config = helion.Config.from_dict(
        {
            "block_sizes": [2],
            "num_threads": [2, 32, 0, 0],
            "reduction_loops": [None] * len(spec.reduction_loops),
        }
    )
    with pytest.raises(helion.exc.BackendUnsupported, match="thread uniformity"):
        bound.to_code(spec.normalized_config(config))


def test_a_short_row_beside_a_long_one_normalizes_to_itself() -> None:
    """The retry of a refused config (``Backend.refuses_a_row_inside_lanes``) rolls the
    rows that have a chunk in the search space, which one below 8 elements has not."""
    for length in (3, 4, 7, 8, 100):
        bound = _bound(rows_over_two_sums, (64, length), (64, 1024))
        spec = bound.config_spec
        config = helion.Config.from_dict(dict(_config(bound, (2, 8)).config))
        spec.normalize(config, _rows_inside_lanes=False)
        rolled = dict(config.config)
        assert any(rolled["reduction_loops"]) or length < 8
        spec.normalize(config)
        assert config.config == rolled


def test_an_argmax_keeps_to_a_warp() -> None:
    bound = _bound(row_norm_beside_an_argmax, (64, 2048), (64, 1024))
    assert "block=(128, 8, 1)" in bound.to_code(_config(bound, (128, 0), chunk=1024))
    assert "block=(32, 1, 1)" in bound.to_code(_config(bound, (32, 0), chunk=1024))


def test_a_stored_row_guards_the_stores_of_its_loops() -> None:
    """The sweep of the first row reads the sum of the second, whose lanes are walked
    apart: every store of it stands in the loops over its chunks and its packets.  No
    config of this kernel had a place for them."""
    bound = _bound(rows_over_two_sums, (64, 2048), (64, 4096))
    for packets, store in (((1, 1), ".store("), ((8, 8), "_cute_store_u16_vec(")):
        shared = bound.to_code(_config(bound, (128, 0), chunk=1024, packets=packets))
        apart = bound.to_code(_config(bound, (128, 4), chunk=1024, packets=packets))
        for code, guarded in ((shared, False), (apart, True)):
            lines = code.splitlines()
            (index,) = (i for i, line in enumerate(lines) if store in line)
            # Each thread of a shared axis stores its own elements.  Of the four threads
            # that hold a sum on an axis of its own, the first does.
            above = (line.strip() for line in reversed(lines[:index]))
            before = next(line for line in above if line and line[0] != "#")
            assert before.startswith("if ") == guarded, before


def test_a_packet_of_values_from_an_earlier_trip_is_not_judged() -> None:
    """``previous`` has the thread axes of the trip before, which the list takes on."""
    source = """
for chunk in range(2):
    values = []
    for lane in cutlass.range_constexpr(2):
        values.append({value})
        previous = cutlass.Int32(cute.arch.thread_idx()[0])
    _cute_store_u32_vec(out.iterator + chunk, values)
"""
    for value, judged in (("previous", False), ("load", True)):
        (loop,) = ast.parse(source.format(value=value)).body
        assert (_guard_loop_stores(loop, [], [], {}, {}) is not None) == judged


@pytest.mark.parametrize("rows", [32, 2048])
def test_a_cluster_takes_two_rows_where_one_is_stored(rows: int) -> None:
    """One CTA of a cluster writes the result of a row that is not stored, and no config
    has one for the results of two."""
    shapes = (rows, 65536), (rows, 32768)
    for kernel, stored in ((_sum_beside_largest, False), (rows_over_two_sums, True)):
        bound = _bound(kernel, *shapes)
        seeds = bound.config_spec.compiler_seed_configs
        split = [s for s in seeds if (s.config.get("cute_cluster_n") or 1) > 1]
        assert seeds and bool(split) == stored, kernel
        if stored:
            assert bound.to_code(bound.config_spec.normalized_config(split[0]))


def test_the_default_config_compiles_at_every_length() -> None:
    """The lanes of the second row enclose the combine of the first where that is not
    rolled (1024 elements, a thread each): the render then rolls it."""
    for lengths in (
        (1024, 4096),
        (4096, 1024),
        (4096, 4000),
        (1000, 4096),
        (256, 8192),
    ):
        for kernel in (rows_over_two_sums, _sum_beside_largest):
            bound = _bound(kernel, *((256, length) for length in lengths))
            assert "cute" in bound.to_code(bound.config_spec.default_config())


def test_both_halves_of_a_row_are_stored_in_packets() -> None:
    bound = _bound(row_and_half_norms, (64, 4096))
    code = bound.to_code(_config(bound, (128, 0), chunk=2048, packets=(8, 8)))
    assert ".store(" not in code
    assert code.count("_cute_store_u16_vec(") == 4


_PACKETS = "base + (lane // 8 * 1024 + lane % 8)"


@pytest.mark.parametrize(
    ("first", "second", "apart"),
    [
        # The other half of the row, and a part that starts where the first one ends.
        (f"row + {_PACKETS}", f"row + 2048 + {_PACKETS}", True),
        (f"row + {_PACKETS}", f"2048 + (row + ({_PACKETS}))", True),
        # The first packet of one store is the second of the other.
        (f"row + {_PACKETS}", f"row + 1024 + {_PACKETS}", False),
        (f"row + {_PACKETS}", f"row + 1 + {_PACKETS}", False),
        # The same elements in the same lanes.
        (f"row + {_PACKETS}", f"row + {_PACKETS}", True),
        # Rows and starts of their own can make up any difference, those of rows of 4096
        # elements none of 2048.
        (f"row + {_PACKETS}", f"other + 2048 + {_PACKETS}", False),
        (f"row * 4096 + {_PACKETS}", f"other * 4096 + 2048 + {_PACKETS}", True),
        (f"row * 4096 + {_PACKETS}", f"other * 4096 + 1024 + {_PACKETS}", False),
        # A stride of unknown length.
        (f"row + {_PACKETS}", f"row + ({_PACKETS}) * out.layout.stride[1]", False),
    ],
)
def test_stores_of_two_packets_a_thread_are_apart(
    first: str, second: str, apart: bool
) -> None:
    pointers = [
        ast.parse(f"out.iterator + {offset}", mode="eval").body
        for offset in (first, second)
    ]
    assert (
        _scalar_pointers_are_apart_at_other_lanes(
            *pointers,
            lane_var="lane",
            lane_extent=16,
            proven_tensor_stride_values={},
            unstable_names=set(),
        )
        == apart
    )


# Threads for the row of the reduction loop and for the row beside it, the chunk of the
# loop and the packets of each: shared threads (0) or some of its own, elements or packets.
_LAYOUTS: list[tuple[tuple[int, int], int | None, tuple[int, int]]] = [
    ((64, 0), 256, (1, 1)),
    ((64, 0), 512, (8, 8)),
    ((32, 0), None, (8, 4)),
    ((64, 4), 256, (8, 8)),
    ((16, 0), 128, (2, 2)),
]


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("kernel", "lengths"),
    [
        (row_and_half_norms, (1024,)),
        (half_then_row_norms, (2048,)),
        (rows_over_two_sums, (512, 1024)),
        (rows_over_two_sums, (1024, 100)),
        (row_norm_beside_an_argmax, (512, 300)),
        # (Fewer elements than threads; -inf is the identity of the others.)
        (_sum_beside_largest, (1024, 3)),
    ],
)
def test_two_rows_are_right(
    kernel: Callable[..., object], lengths: tuple[int, ...]
) -> None:
    generator = torch.Generator().manual_seed(7)
    args = tuple(
        (torch.rand(37, n, generator=generator) - 1.5).to(DEVICE, torch.bfloat16)
        for n in lengths
    )
    want = _REFERENCES[kernel](*args)
    compiled = helion.kernel(
        kernel,
        backend="cute",
        static_shapes=True,
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    bound = compiled.bind(args)
    configs = [bound.config_spec.default_config()]
    configs += [
        _config(bound, threads, chunk=chunk, packets=packets, rows=2)
        for threads, chunk, packets in _LAYOUTS
    ]
    for config in configs:
        got = bound.compile_config(config)(*args)
        for a, b in zip(
            got if isinstance(got, tuple) else (got,),
            want if isinstance(want, tuple) else (want,),
            strict=True,
        ):
            # Quotients by a sum of the row are small: relative to them alone.  Indices
            # are what they are.
            exact = not a.is_floating_point()
            a, b = a.double(), b.double()
            torch.testing.assert_close(a, b, rtol=0 if exact else 8e-3, atol=0)
