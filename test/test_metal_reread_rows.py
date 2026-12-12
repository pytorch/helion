"""CPU tests for the one-row-per-threadgroup seeds of re-read row passes
and of long single row passes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.metal.row_reduction_heuristic import MetalRereadRowHeuristic
from helion._compiler.metal.row_reduction_heuristic import MetalRowReductionHeuristic
from helion._compiler.metal.strided_reduction_heuristic import (
    MetalStridedReductionHeuristic,
)
from helion._testing import skipUnlessBackends
from helion._testing.metal import heuristic_seeds
from helion._testing.metal import render_msl
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=True)
def logsumexp(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty(m, dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        top = hl.full([rows], float("-inf"), dtype=torch.float32)
        for cols in hl.tile(n):
            top = torch.maximum(top, torch.amax(x[rows, cols].float(), -1))
        total = hl.zeros([rows], dtype=torch.float32)
        for cols in hl.tile(n):
            total = total + torch.sum(
                torch.exp(x[rows, cols].float() - top[:, None]), -1
            )
        out[rows] = top + torch.log(total)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def row_sum(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty(m, dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        acc = hl.zeros([rows], dtype=torch.float32)
        for cols in hl.tile(n):
            acc = acc + x[rows, cols].float().sum(-1)
        out[rows] = acc
    return out


def _rows(m: int = 256, n: int = 30522) -> torch.Tensor:
    # Uninitialized CPU allocations: binding reads only tensor metadata.
    return torch.empty(m, n, dtype=torch.bfloat16)


def _reread(bound: BoundKernel) -> list[helion.Config]:
    """The seeds that only the re-read rule adds, in their order."""
    seeds = heuristic_seeds(MetalRowReductionHeuristic, bound)
    assert bound.host_function is not None
    with bound.env:
        packed = MetalRowReductionHeuristic.row_seed_configs(
            bound.env, bound.host_function.device_ir, reread=False
        )
    return [s for s in seeds if s not in packed]


def test_reread_passes_seed_one_row_per_threadgroup() -> None:
    bound = logsumexp.bind((_rows(),))
    spec = bound.config_spec
    seeds = heuristic_seeds(MetalRowReductionHeuristic, bound)
    # 30522 columns: 512 threads take 64 lanes and 1024 take 32, each one
    # 32768-wide tile per pass; ahead of the packed seeds.
    assert [(s.block_sizes, s.num_threads, s.num_warps) for s in _reread(bound)] == [
        ([1, 32768, 32768], [0, 512, 512], 16),
        ([1, 32768, 32768], [0, 1024, 1024], 32),
    ]
    assert len(seeds) == 4
    assert _reread(bound) == seeds[:2]
    # The widest group is the default.
    assert spec.compiler_default_config == seeds[1]
    msl = render_msl(logsumexp, (_rows(),), seeds[0])
    assert "required_threads_per_threadgroup(512, 1, 1)" in msl


@pytest.mark.parametrize(
    "kernel, rows",
    [
        (row_sum, 256),  # one pass reads each row once
        (logsumexp, 32),  # too few rows to occupy the GPU one per group
    ],
)
def test_other_rows_get_no_reread_seed(kernel: helion.Kernel, rows: int) -> None:
    bound = kernel.bind((_rows(rows),))
    assert heuristic_seeds(MetalRowReductionHeuristic, bound)
    assert not _reread(bound)


def _shapes(bound: BoundKernel) -> list[tuple[list[int], list[int]]]:
    return [
        (s.block_sizes, s.num_threads)
        for s in heuristic_seeds(MetalRowReductionHeuristic, bound)
    ]


def test_long_pass_over_many_rows_leads_with_one_full_row() -> None:
    # One pass of 30522 bf16 columns, at least 16 times the widest V-lane
    # tile (128 threads of 8 lanes), over 256 rows: first one row per
    # threadgroup of 1024 threads, two 16-byte loads each a step.
    bound = row_sum.bind((_rows(256, 30522),))
    assert _shapes(bound) == [
        ([1, 16384], [0, 1024]),
        ([4, 256], [0, 32]),
        ([1, 1024], [0, 128]),
    ]
    assert not _reread(bound)
    # fp32: 128 threads of 4 lanes, so 8192 columns and 8 lanes a thread.
    x = torch.empty(64, 8192)
    assert _shapes(row_sum.bind((x,)))[0] == ([1, 8192], [0, 1024])
    # A shorter pass, or fewer rows, keep the V-lane seeds alone.
    for shape in ((64, 8191), (63, 8192)):
        assert _shapes(row_sum.bind((torch.empty(*shape),))) == [
            ([4, 128], [0, 32]),
            ([1, 512], [0, 128]),
        ]


@helion.kernel(backend="metal", static_shapes=True)
def row_copy(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty_like(x)
    for rows in hl.tile(m):
        for cols in hl.tile(n):
            out[rows, cols] = x[rows, cols] * 2
    return out


def test_long_pass_seed_needs_a_reduction_and_a_full_threadgroup() -> None:
    packed = [([4, 128], [0, 32]), ([1, 512], [0, 128])]
    # A pass that only copies combines nothing across its threadgroup.
    assert _shapes(row_copy.bind((_rows(),))) == packed
    # The threads of an inner reduction leave the pass less than a
    # threadgroup.
    x = torch.empty(1, 1, 1).expand(256, 30522, 8)
    assert _shapes(inner_dim_row_sum.bind((x,))) == packed


@helion.kernel(backend="metal", static_shapes=True)
def inner_dim_row_sum(x: torch.Tensor) -> torch.Tensor:
    m, n, _ = x.shape
    out = torch.empty(m, dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        acc = hl.zeros([rows], dtype=torch.float32)
        for cols in hl.tile(n):
            acc = acc + x[rows, cols, :].float().sum(-1).sum(-1)
        out[rows] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def capped_row_sum(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty(m, dtype=torch.float32, device=x.device)
    block = hl.register_block_size(1, 2048)
    for rows in hl.tile(m):
        acc = hl.zeros([rows], dtype=torch.float32)
        for cols in hl.tile(n, block_size=block):
            acc = acc + x[rows, cols].float().sum(-1)
        out[rows] = acc
    return out


def test_long_pass_seed_needs_a_tile_wider_than_the_packed_ones() -> None:
    # int8 lanes: the packed 128-thread tile is 2048 wide, the pass block's
    # cap, which clamps the long pass's 32768-wide tile to the same width.
    # (The registered pass block comes first in block_sizes.)
    x = torch.empty(1, 1, dtype=torch.int8).expand(64, 32768)
    assert _shapes(capped_row_sum.bind((x,))) == [
        ([512, 4], [32, 0]),
        ([2048, 1], [128, 0]),
    ]


def test_long_pass_tile_never_steps_a_pass_counter_past_int_max() -> None:
    # 8192-wide fp32 tiles would start the last step at 2**31 - 8192 and
    # step past INT_MAX; the packed 128- and 512-wide tiles divide it.
    x = torch.empty(1, 1).expand(64, 2**31 - 512)
    assert _shapes(row_sum.bind((x,))) == [([4, 128], [0, 32]), ([1, 512], [0, 128])]


@helion.kernel(backend="metal", static_shapes=True)
def flat_logsumexp(x: torch.Tensor, out: torch.Tensor) -> None:
    # ``logsumexp`` of a 2048 x 4096 matrix stored column-major in a flat
    # buffer, addressed as Inductor flattens a view: (r, c) at r + 2048 * c.
    for rows in hl.tile(2048):
        top = hl.full([rows], float("-inf"), dtype=torch.float32)
        for cols in hl.tile(4096):
            v = hl.load(x, [rows.index.reshape([rows, 1]) + 2048 * cols.index])
            top = torch.maximum(top, torch.amax(v.float(), -1))
        total = hl.zeros([rows], dtype=torch.float32)
        for cols in hl.tile(4096):
            v = hl.load(x, [rows.index.reshape([rows, 1]) + 2048 * cols.index])
            total = total + torch.sum(torch.exp(v.float() - top[:, None]), -1)
        out[rows] = top + torch.log(total)


@helion.kernel(backend="metal", static_shapes=True)
def flat_logsumexp_wrapped_bias(
    x: torch.Tensor, bias: torch.Tensor, out: torch.Tensor
) -> None:
    # ``flat_logsumexp`` plus a bias read through a modulo, an address that
    # does not read as strides beside the flattened ones that do.
    for rows in hl.tile(2048):
        top = hl.full([rows], float("-inf"), dtype=torch.float32)
        for cols in hl.tile(4096):
            v = hl.load(x, [rows.index.reshape([rows, 1]) + 2048 * cols.index])
            top = torch.maximum(top, torch.amax(v.float(), -1))
        total = hl.zeros([rows], dtype=torch.float32)
        for cols in hl.tile(4096):
            v = hl.load(x, [rows.index.reshape([rows, 1]) + 2048 * cols.index])
            total = total + torch.sum(torch.exp(v.float() - top[:, None]), -1)
        out[rows] = top + torch.log(total) + hl.load(bias, [rows.index % 1024])


_FLAT = torch.empty(2048 * 4096, dtype=torch.bfloat16)


@pytest.mark.parametrize(
    "kernel, args, column",
    [
        (logsumexp, (torch.empty(4096, 2048, dtype=torch.bfloat16).T,), True),
        (flat_logsumexp, (_FLAT, torch.empty(2048)), True),
        # The modulo turns the column seed off, not this check.
        (
            flat_logsumexp_wrapped_bias,
            (_FLAT, torch.empty(1024), torch.empty(2048)),
            False,
        ),
    ],
)
def test_strided_rows_get_no_reread_default(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...], column: bool
) -> None:
    # A row's elements lie 2048 apart, neighbouring rows side by side (x.T,
    # or the flattened address).  One row per threadgroup would put the
    # threads along the stride-2048 axis, so the column seed (threads
    # across the rows) stays the default where it applies.
    bound = kernel.bind(args)
    assert _reread(bound)  # still searched
    assert not heuristic_seeds(MetalRereadRowHeuristic, bound)
    seeds = heuristic_seeds(MetalStridedReductionHeuristic, bound)
    assert bool(seeds) == column
    if column:
        assert bound.config_spec.compiler_default_config == seeds[0]


@helion.kernel(backend="metal", static_shapes=True)
def shared_pass_softmax(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty_like(x)
    block = hl.register_block_size(n)
    for rows in hl.tile(m):
        top = hl.full([rows], float("-inf"), dtype=torch.float32)
        for cols in hl.tile(n, block_size=block):
            top = torch.maximum(top, torch.amax(x[rows, cols].float(), -1))
        total = hl.zeros([rows], dtype=torch.float32)
        for cols in hl.tile(n, block_size=block):
            total = total + torch.sum(
                torch.exp(x[rows, cols].float() - top[:, None]), -1
            )
        for cols in hl.tile(n, block_size=block):
            out[rows, cols] = (
                torch.exp(x[rows, cols].float() - top[:, None]) / total[:, None]
            ).to(x.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def registered_center(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty_like(x)
    b1 = hl.register_block_size(512, 1024)
    b2 = hl.register_block_size(512, 1024)
    for tm in hl.tile(m):
        acc = hl.zeros([tm], dtype=torch.float32)
        for tn in hl.tile(n, block_size=b1):
            acc = acc + x[tm, tn].to(torch.float32).sum(-1)
        mean = acc / n
        for tn in hl.tile(n, block_size=b2):
            out[tm, tn] = (x[tm, tn].to(torch.float32) - mean[:, None]).to(x.dtype)
    return out


def test_passes_sharing_one_block_size_are_reread() -> None:
    # Three loops over one registered block: one pass block id.
    bound = shared_pass_softmax.bind((_rows(),))
    seeds = heuristic_seeds(MetalRowReductionHeuristic, bound)
    # Block order: the registered pass block, then the rows.
    assert [(s.block_sizes, s.num_threads) for s in _reread(bound)] == [
        ([32768, 1], [512, 0]),
        ([32768, 1], [1024, 0]),
    ]
    assert _reread(bound) == seeds[:2]


def test_reread_tiles_never_step_a_pass_counter_past_int_max() -> None:
    # 32768- and 65536-wide last tiles would start at 2**31 - 32768 and
    # step past INT_MAX; the packed 256- and 1024-wide tiles divide it.
    x = torch.empty(1, 1, dtype=torch.bfloat16).expand(64, 2**31 - 1024)
    bound = logsumexp.bind((x,))
    assert heuristic_seeds(MetalRowReductionHeuristic, bound)
    assert not _reread(bound)
    # A pass that starts near INT_MAX: 31744 columns from 2**31 - 32768,
    # whose first 32768-wide step already passes it.
    assert not _reread(offset_logsumexp.bind((x,)))
    # An int argument's binding serves every start: bound at 1024, it would
    # also serve 2**31 - 32768.
    assert not _reread(start_logsumexp.bind((x, 1024)))


def test_streaming_default_keeps_the_packed_seed() -> None:
    # The passes' fragments cap their tiles at 1024, below the streaming
    # default's 4096: its default is the packed seed's, and a 512-thread
    # re-read seed clamped to the same width must not become it.
    x = torch.empty(256, 131072, dtype=torch.bfloat16)
    spec = registered_center.bind((x,)).config_spec
    # Block order: the two registered pass blocks, then the rows.
    assert [s.num_threads for s in spec.compiler_seed_configs] == [
        [512, 512, 0],
        [128, 128, 0],
    ]
    default = spec.default_config()
    assert default.block_sizes == [1024, 1024, 1]
    assert default.num_threads == [128, 128, 0]
    assert default.num_warps == 4


@helion.kernel(backend="metal", static_shapes=True)
def offset_logsumexp(x: torch.Tensor) -> torch.Tensor:
    m, _n = x.shape
    out = torch.empty(m, dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        top = hl.full([rows], float("-inf"), dtype=torch.float32)
        for cols in hl.tile(2**31 - 32768, 2**31 - 1024):
            top = torch.maximum(top, torch.amax(x[rows, cols].float(), -1))
        total = hl.zeros([rows], dtype=torch.float32)
        for cols in hl.tile(2**31 - 32768, 2**31 - 1024):
            total = total + torch.sum(
                torch.exp(x[rows, cols].float() - top[:, None]), -1
            )
        out[rows] = top + torch.log(total)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def start_logsumexp(x: torch.Tensor, start: int) -> torch.Tensor:
    m, _n = x.shape
    out = torch.empty(m, dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        top = hl.full([rows], float("-inf"), dtype=torch.float32)
        for cols in hl.tile(start, start + 31744):
            top = torch.maximum(top, torch.amax(x[rows, cols].float(), -1))
        total = hl.zeros([rows], dtype=torch.float32)
        for cols in hl.tile(start, start + 31744):
            total = total + torch.sum(
                torch.exp(x[rows, cols].float() - top[:, None]), -1
            )
        out[rows] = top + torch.log(total)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def registered_center_after_loop(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    block = hl.register_block_size(n)
    out = torch.empty_like(x)
    for tm in hl.tile(m):
        acc = hl.zeros([tm, block], dtype=torch.float32)
        for tn in hl.tile(n, block_size=block):
            acc += x[tm, tn]
        mean = acc.sum(-1) / n
        for tn in hl.tile(n, block_size=block):
            out[tm, tn] = x[tm, tn] - mean[:, None]
    return out


def test_reread_seeds_leave_a_pass_reduced_after_its_loop_alone() -> None:
    # The pass reduced after its loop seeds one shape, 1 row x 1024 threads x
    # 1 lane; the streaming default skips such a pass, and the re-read
    # heuristic seeds nothing for it either.
    x = torch.empty(256, 131072, dtype=torch.bfloat16)
    bound = registered_center_after_loop.bind((x,))
    spec = bound.config_spec
    assert not _reread(bound)
    assert ([1024, 1], [1024, 0]) in [
        (seed.block_sizes, seed.num_threads) for seed in spec.compiler_seed_configs
    ]
    assert "metal_reread_row" not in spec.autotuner_heuristics
    assert "metal_streaming_reduction" not in spec.autotuner_heuristics
