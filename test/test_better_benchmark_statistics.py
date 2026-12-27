"""Statistics of the better-benchmark ports that take them in fp64, and of
the ports that state an fp32 form.

Twelve of the fp64 ports are split BatchNorm training ports. Inductor's
kernels for these repros run Welford recurrences in fp32. The ports take
each block's sum and its second moment about a pivot in fp64
instead, pass them on in fp64, and round only what they return or store in
fp32 (``benchmarks/cute/better_benchmark/PORTING.md``, "Counts and
statistics"). The tests run each port's statistics kernels and compare every
kernel's outputs with a float64 evaluation of that kernel's inputs, and the
statistics a port returns with the float64 statistics of the activation
(the graph's math, its scalars the fp32 constants they are in the graph's
fp32 ops): on bf16 activations that are not centered (ReLU outputs, a coarse
grid, sparse channels, a large offset, small values whose variance is 0.38
of the eps 1e-5 of seven ports and 0.004 of the other five's 1e-3), where fp32
means carry the bias of a rounded reciprocal, fp32 sums of squared
deviations round one way and fp32 partials lose what few-row blocks need;
with an infinity, and with finite values whose squares overflow fp32; and on
partials and fp32 activations whose common offset is a million times their
spread, where moments that are not taken about a pivot cancel. One port
(``var_mean_841c9dfd6146``) takes the statistics of an fp32 sum of two
activations: its kernels read the same values in fp32.

Four ports take fp64 statistics in other forms and have structures and tests
of their own, on the same inputs: a BatchNorm whose one kernel loops over
each channel's elements (``LOOPED_BATCHNORMS``); a LayerNorm whose one
kernel takes the statistics of each row of an fp32 sum (``LAYERNORMS``); and
two InstanceNorms that split like the BatchNorms and whose
fp64 statistics end at the fp32 mean and m2 that their combine stores
(``SPLITS``).

One port's split kernels sum in fp64 without taking statistics
(``LONG_SPLIT_SUM``): they add the fp32 terms of blocks of 55797 elements to
fp64 accumulators, because fp32 accumulators fail the anchored gate at
configs the search can pick, and
``test_the_long_split_blocks_sum_to_their_float64_sums_rounded_once`` holds
every cell of its workspaces to the float64 sum of its block's terms,
rounded once, at three configs: the default one, one whose CuTe threads fold
several lanes and are summed across threads, and one that adds a block's
terms in order. (The ports that fold an online softmax hold its running sum
in fp64 by the same rule of PORTING.md, "Long split sums"; their tests run
on the CPU, in ``test_better_benchmark.py``:
``test_an_online_softmax_port_rounds_its_running_sum_once`` and
``test_a_port_holds_the_sums_it_rescales_in_fp64``.)

The split kernels of the BatchNorm backward ports in ``PADDED_SPLIT_SUMS``
multiply a gradient by an input shifted by a saved mean, in blocks whose last
one is partial. ``test_a_lane_past_the_data_adds_nothing_to_a_split_sum``
holds the lanes past the end of a channel's data to adding nothing, also
where the saved mean is infinite.

All of that is the ports' default mode. Five of the split BatchNorm ports
state a second form for Helion's ``fast_math`` setting (``FIRST_LEVEL``): with
it on, their first statistics level is Inductor's recurrence in fp32
(PORTING.md, "The fast-math mode"), which is faster on a GB300 and less
accurate. Two tests run that mode of the five (``common.load_port`` with the
backend's fast-math name) beside the default one in the same process: the
first level stores fp32 Welford partials, a channel of one value has that
value as its mean and no variance however large the value (1e25, whose
square overflows fp32), and the statistics ``forward`` returns stay within
the errors measured for the mode at the ports' shape points, which the
default mode's half an ulp is not held to there. A third test folds blocks
of 7 rows in the three ports whose block is a dim, where the Triton backend
pads a lane. The other ports have the one form.

Two ports take their statistics in fp32 by default, as the baselines they
are timed against do (PORTING.md, "Counts and statistics": the user's
decision of 2026-12-26), and are held to what those forms give.
``var_mean_0b4143d6fc46``, a LayerNorm in one kernel where Inductor launches
four (PORTING.md, "Same kernels, same traffic"), takes the two reductions of
each row it holds: ``test_the_fused_layernorm_normalizes_the_sum_it_stored``
holds what it returns to the graph's LayerNorm of the bf16 sum it stores.
``var_mean_bc6c8d6fc71e`` (``FP32_LAYERNORM``), a LayerNorm behind a
dropout, takes the two reductions of the graph's ``var_mean`` in fp32 on each
row its kernel holds, as Inductor's persistent kernels and the repro's oracle
do, with the mean of the deviations from the first mean added to it: a row
of one fp32 value is centered exactly.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import is_xpu
from helion._testing import onlyOn
from helion._testing import output_only
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.cute_better_benchmark import common as _common
from helion.runtime.settings import _get_backend

if TYPE_CHECKING:
    from collections.abc import Callable
    import types

pytestmark = skipUnlessBackends(["triton", "cute"])

# Enough channels that a quotient by fp32 `/`, biased by a tenth of an ulp and
# more for the counts below, leaves some of them off the correctly rounded
# value.
CHANNELS = 1024
# Channels with special values; the others cycle through five families.
INFINITY = 5  # one +inf that is not a block's first row
HUGE = 13  # every element 1e25: finite, its square overflows fp32
HUGE_ONE = 17  # one element 1e25
CONSTANT = 21  # every element 1000
FLT_MAX = torch.finfo(torch.float32).max

# The graphs' momentum weights of the batch and of the running statistics.
MOMENTUM = 0.1
KEEP = 0.9

# A level's partials: each block's sum, mean, m2 and count.
_Partials = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
_Bounds = list[tuple[int, int]]
# What a looped LayerNorm port returns: the fp32 sum it normalizes, each
# row's rstd, and each row's mean or, in its place, the normalized sum (the
# fp32 LayerNorm port: its mean and its LayerNorm output).
_RowStatistics = tuple[
    torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None
]


@functools.cache
def _port(repro: str) -> types.ModuleType:
    """The port of ``repro`` on the backend under test, loaded once per test
    process: its kernels keep what they compiled from one test to the next."""
    return _common().load_port(repro, _get_backend())


@functools.cache
def _fast_math_port(repro: str) -> types.ModuleType:
    """The fast-math mode of the port of ``repro`` on the backend under test
    (every kernel built with Helion's ``fast_math`` setting), a module of its
    own beside ``_port(repro)``."""
    common = _common()
    return common.load_port(repro, _get_backend() + common.FAST_MATH_SUFFIX)


def _f32(value: float) -> float:
    """A scalar of the graph as the fp32 constant it is in the graph's fp32
    ops (in eager on CUDA and in Inductor's kernels), as a Python float."""
    return torch.tensor(value, dtype=torch.float32).item()


def _bounds(count: int, block: int) -> _Bounds:
    return [(lo, min(lo + block, count)) for lo in range(0, count, block)]


@dataclasses.dataclass(frozen=True)
class _Port:
    """How to run the statistics kernels of one port on a test activation.

    ``levels`` holds, per split level, the ``[lo, hi)`` ranges of its inputs
    (activation rows for the first level, the first level's partials for a
    second one) that each of its blocks covers. ``last_level`` names the
    port's last statistics kernel; ``eps`` and ``unbias`` are the graph's
    literals for it. ``image`` is an ``(N, H, W)`` that the port's
    ``forward`` splits into blocks, and ``forward_statistics`` runs
    ``forward`` on such an activation (NCHW shape, channels-last memory) and
    running statistics, which it updates in place, and returns the batch
    mean and rstd.
    """

    rows: int
    levels: list[_Bounds]
    first_level: Callable[[types.ModuleType, torch.Tensor], _Partials]
    last_level: str
    eps: float
    unbias: float
    image: tuple[int, int, int]
    forward_statistics: Callable[
        [types.ModuleType, torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
    ]
    second_level: Callable[[types.ModuleType, _Partials], _Partials] | None = None


def _affine(channels: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A BatchNorm weight and bias (the statistics do not read them)."""
    weight = torch.ones([channels], dtype=torch.float32, device=DEVICE)
    return weight, torch.zeros([channels], dtype=torch.float32, device=DEVICE)


def _forward_one(
    mean: int,
    rstd: int,
    *,
    contiguous: bool = False,
    max_pool: bool = False,
    shortcut: bool = False,
) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """``forward`` of a port with one BatchNorm, whose outputs ``mean`` and
    ``rstd`` are the batch statistics; ``max_pool`` for a port whose inputs
    end with the kernel size and the stride of the max pooling behind it,
    ``shortcut`` for one whose last input is the block's shortcut, which it
    adds to the normalized activation."""

    def run(
        port: types.ModuleType,
        x: torch.Tensor,
        running_mean: torch.Tensor,
        running_var: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if contiguous:
            x = x.contiguous()
        inputs = [x, running_mean, running_var, *_affine(x.size(1))]
        if max_pool:
            # The repros' shape parameters: a 3x3 window, stride 2.
            inputs += [[3, 3], [2, 2]]
        if shortcut:
            inputs.append(torch.zeros_like(x))
        outputs = port.forward(inputs)
        return outputs[mean].reshape(-1), outputs[rstd].reshape(-1)

    return run


def _forward_residual(
    add: int, rstd: int, centered: int
) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """``forward`` of a port whose BatchNorm reads the fp32 sum of an fp32 and
    a bf16 activation: here the two halves of the test activation, which
    both dtypes hold exactly, so that the sum is that activation. The port
    returns the sum (output ``add``) and ``add - mean`` (``centered``) in
    fp32 and no mean, which is read back from an element where that
    subtraction is exact: where the sum is zero, or within a quarter of the
    mean (Sterbenz)."""

    def run(
        port: types.ModuleType,
        x: torch.Tensor,
        running_mean: torch.Tensor,
        running_var: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = x.size(1)
        half = (x * 0.5).contiguous(memory_format=torch.channels_last)
        inputs = [half.to(torch.float32), half, running_mean, running_var]
        outputs = port.forward([*inputs, *_affine(c)])
        total, shifted = (
            outputs[i].permute(0, 2, 3, 1).reshape(-1, c).to(torch.float64)
            for i in (add, centered)
        )
        mean = total - shifted
        # A channel with an infinity has a NaN mean in every element.
        exact = (total == 0) | (shifted.abs() <= 0.25 * mean.abs()) | mean.isnan()
        assert exact.any(dim=0).all()
        first = exact.to(torch.int8).argmax(dim=0, keepdim=True)
        return mean.gather(0, first)[0].to(torch.float32), outputs[rstd].reshape(-1)

    return run


def _forward_two(
    mean: int, rstd: int, *, contiguous: bool, pooled: bool
) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """``forward`` of a port that adds two BatchNorms: the first one's
    statistics; the second one reads the same activation and its own running
    statistics."""

    def run(
        port: types.ModuleType,
        x: torch.Tensor,
        running_mean: torch.Tensor,
        running_var: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n, c = x.shape[:2]
        if contiguous:
            x = x.contiguous()
        affine = _affine(c)
        other = [torch.zeros_like(running_mean), torch.ones_like(running_var)]
        inputs = [x, running_mean, running_var, *affine, x.clone(), *other, *affine]
        if pooled:
            # The pooled output's as_strided size and strides, and its view.
            inputs += [[n, c, 1, 1], [c, 1, 1, 1], [n, c]]
        outputs = port.forward(inputs)
        return outputs[mean].reshape(-1), outputs[rstd].reshape(-1)

    return run


def _forward_layernorm(
    add: int,
    rstd: int,
    *,
    mean: int | None = None,
    normalized: int | None = None,
    rstd_divisor: float = 1.0,
    dropout: bool = False,
) -> Callable[..., _RowStatistics]:
    """``forward`` of a port whose one kernel adds a bf16 ``[rows, hidden]``
    activation to an fp32 one and normalizes each row of the sum: the fp32
    sum it stores (output ``add``), each row's rstd (output ``rstd``, which
    the graph divides by ``rstd_divisor``, a power of two) and its mean
    (output ``mean``) or, where the graph returns ``(sum - mean) * rstd`` in
    the mean's place, that product (output ``normalized``; a port that
    returns the mean as well names both, and ``normalized`` is then whatever
    output it names: the fp32 port's bf16 LayerNorm output). ``dropout`` for a
    port that drops elements of the bf16 activation first: the random
    tensor's shape is one more shape parameter, and the mask's seeds are
    drawn from PyTorch's global generator, which is seeded here."""

    def run(
        port: types.ModuleType, x: torch.Tensor, residual: torch.Tensor
    ) -> _RowStatistics:
        rows, hidden = x.shape
        stream = [8, rows // 8, hidden]
        # The shape parameters: of the bf16 activation's view, of the random
        # tensor, and of the normalized output's view.
        shapes = [stream, stream] if dropout else [stream]
        if dropout:
            torch.manual_seed(hidden)
        outputs = port.forward(
            [x, residual.view(stream), *_affine(hidden), *shapes, [rows, hidden]]
        )
        return (
            outputs[add].reshape(rows, hidden),
            outputs[rstd].reshape(rows) * rstd_divisor,
            None if mean is None else outputs[mean].reshape(rows),
            None if normalized is None else outputs[normalized].reshape(rows, hidden),
        )

    return run


# The fp32 reciprocals of the row counts below are off by 0.7 to 1.0 times
# 2**-24, so a mean or a variance divided with fp32 `/` is biased. Where a
# block is a dim of a view, `reduction_loops=[8]` adds its rows in eight
# chains per channel; the looped kernels add chunks of 16 rows and of 2
# partials. Each eps and unbiased-variance factor is the literal of the
# port's graph.
#
# Twelve ports, one case each: ports share no code. Each module holds its own
# copy of the statistics kernels, its own scalars and its own `forward`, so
# only a port's own case holds it to fp64 moments about a pivot. The first
# five have every variant of the kernels between them: a first level over a
# dim of a view (42fad1ece813, 0efb69a14422, 5a1b8c788e4b), over looped rows
# (e790938418f4, its last block partial) and over looped elements that
# straddle images (5cc92f5d49c1); a second level over a dim of a view
# (5a1b8c788e4b) and a looped one (e790938418f4, its last block partial); and
# both last kernels. The other seven repeat those kernels, comments aside,
# under other graph literals and in other `forward`s, and their cases run
# them on level structures that the five do not have:
# - 0e86f1318633 and 302622e401f9 put a first level over a dim of a view
#   under a looped second level, whose last block is partial in one and the
#   only block, with fewer partials than it takes, in the other; `forward`
#   reads a max pooling's sizes;
# - 2e254a2827d8, 88858c55c3b4 and ceb5c315290a loop both levels: over a
#   last block of a single row and a second level without a partial block;
#   over blocks of 500 rows and of 3 partials, a chunk and a half; over
#   blocks of 12 rows, less than a chunk, and the port's own 119 partials;
# - 4b4d0668d167 loops over elements in 13 blocks, the port's own count, and
#   its `forward` has one BatchNorm on a contiguous NCHW activation;
# - 841c9dfd6146 reads fp32 rows, the sum of two activations that a kernel
#   of `forward` adds first, and returns no mean.
PORTS: dict[str, _Port] = {
    # 64 blocks of 120 rows.
    "var_mean_42fad1ece813": _Port(
        rows=64 * 120,
        levels=[_bounds(64 * 120, 120)],
        first_level=lambda port, x: output_only(
            port.bn_welford_partials,
            (x.view(64, 120, x.size(1)),),
            block_sizes=[4, 16],
            reduction_loops=[8],
        ),
        last_level="bn_welford_combine_update",
        eps=1e-3,
        unbias=1.0001220852154804,
        image=(16, 8, 8),  # forward: 64 blocks of 16 rows
        forward_statistics=_forward_one(mean=2, rstd=0),
    ),
    # 49 blocks of 83 rows.
    "var_mean_var_mean_mean_0efb69a14422": _Port(
        rows=49 * 83,
        levels=[_bounds(49 * 83, 83)],
        first_level=lambda port, x: output_only(
            port.bn_welford_partials,
            (x.view(49, 83, x.size(1)),),
            block_sizes=[4, 16],
            reduction_loops=[8],
        ),
        last_level="bn_welford_combine_update",
        eps=1e-5,
        unbias=1.0001594642002871,
        image=(8, 7, 7),  # forward: 49 blocks of 8 rows
        forward_statistics=_forward_two(mean=0, rstd=1, contiguous=False, pooled=True),
    ),
    # 64 blocks of 120 rows, then 8 blocks of 8 partials.
    "var_mean_mean_5a1b8c788e4b": _Port(
        rows=64 * 120,
        levels=[_bounds(64 * 120, 120), _bounds(64, 8)],
        first_level=lambda port, x: output_only(
            port.bn_welford_row_partials,
            (x.view(64, 120, x.size(1)),),
            block_sizes=[4, 16],
            reduction_loops=[8],
        ),
        second_level=lambda port, partials: port.bn_welford_combine_partials(
            *(p.view(8, 8, p.size(1)) for p in partials)
        ),
        last_level="bn_stats_running_update",
        eps=1e-5,
        unbias=1.0000024912370735,
        image=(8, 16, 32),  # forward: 1024 blocks of 4 rows, 8 of 128 partials
        forward_statistics=_forward_one(mean=0, rstd=1),
    ),
    # 96 blocks of 40 rows and one of 13, then 3 blocks of 32 partials and
    # one of a single partial.
    "var_mean_mean_e790938418f4": _Port(
        rows=96 * 40 + 13,
        levels=[_bounds(96 * 40 + 13, 40), _bounds(97, 32)],
        first_level=lambda port, x: output_only(
            port.bn_welford_row_partials, (x, 40), block_sizes=[16, 16, 16]
        ),
        second_level=lambda port, partials: output_only(
            port.bn_welford_combine_partials, (*partials, 32), block_sizes=[4, 16, 2]
        ),
        last_level="bn_stats_running_update",
        eps=1e-3,
        unbias=1.0001594642002871,
        image=(24, 16, 16),  # forward: 9 blocks of 680 rows and one of 24
        forward_statistics=_forward_one(mean=0, rstd=1),
    ),
    # 5 images of 193 elements per channel in 4 blocks: three of 242
    # elements and one of 239, which straddle the images.
    "var_mean_var_mean_5cc92f5d49c1": _Port(
        rows=5 * 193,
        levels=[_bounds(5 * 193, 242)],
        first_level=lambda port, x: output_only(
            port.bn_welford_partials,
            (x.view(5, 193, x.size(1)), 4),
            block_sizes=[4, 16, 16],
        ),
        last_level="bn_welford_combine_update",
        eps=1e-5,
        unbias=1.0000398612827361,
        image=(4, 32, 32),  # forward: 4 blocks of 1024 elements
        forward_statistics=_forward_two(mean=4, rstd=0, contiguous=True, pooled=False),
    ),
    # 63 blocks of 61 rows, then 2 blocks of 25 partials and one of 13.
    "var_mean_0e86f1318633": _Port(
        rows=63 * 61,
        levels=[_bounds(63 * 61, 61), _bounds(63, 25)],
        first_level=lambda port, x: output_only(
            port.bn_welford_row_partials,
            (x.view(63, 61, x.size(1)),),
            block_sizes=[4, 16],
            reduction_loops=[8],
        ),
        second_level=lambda port, partials: output_only(
            port.bn_welford_combine_partials, (*partials, 25), block_sizes=[4, 16, 2]
        ),
        last_level="bn_stats_running_update",
        eps=1e-3,
        unbias=1.0000003615393043,
        # forward: 2 blocks of 2016 rows, one of 2 partials. The pooled 2 x 5
        # images take a default max-pool tile of 4096 elements, as the other
        # ports' do: (7, 24, 24) took 32768, past the scratch space of an Intel
        # GPU thread (ocloc: 283008 of 262144 bytes).
        image=(56, 6, 12),
        forward_statistics=_forward_one(mean=0, rstd=1, max_pool=True),
    ),
    # 95 blocks of 42 rows and one of a single row, its pivot alone; then 4
    # blocks of 24 partials.
    "var_mean_2e254a2827d8": _Port(
        rows=95 * 42 + 1,
        levels=[_bounds(95 * 42 + 1, 42), _bounds(96, 24)],
        first_level=lambda port, x: output_only(
            port.bn_welford_row_partials, (x, 42), block_sizes=[16, 16, 16]
        ),
        second_level=lambda port, partials: output_only(
            port.bn_welford_combine_partials, (*partials, 24), block_sizes=[4, 16, 2]
        ),
        last_level="bn_stats_running_update",
        eps=1e-5,
        unbias=1.0001594642002871,
        image=(10, 14, 14),  # forward: 2 blocks of 680 rows and one of 600
        forward_statistics=_forward_one(mean=0, rstd=1),
    ),
    # 61 blocks of 64 rows, then one block of the 61 partials, which takes 64.
    "var_mean_302622e401f9": _Port(
        rows=61 * 64,
        levels=[_bounds(61 * 64, 64), _bounds(61, 64)],
        first_level=lambda port, x: output_only(
            port.bn_welford_row_partials,
            (x.view(61, 64, x.size(1)),),
            block_sizes=[4, 16],
            reduction_loops=[8],
        ),
        second_level=lambda port, partials: output_only(
            port.bn_welford_combine_partials, (*partials, 64), block_sizes=[4, 16, 2]
        ),
        last_level="bn_stats_running_update",
        eps=1e-3,
        unbias=1.00000154979411,
        # forward: 568 blocks of 5 rows, then 4 of 114 partials and one of 112
        image=(71, 5, 8),
        forward_statistics=_forward_one(mean=0, rstd=1, max_pool=True),
    ),
    # 9 images of 441 elements per channel in 13 blocks: twelve of 306
    # elements and one of 297, which straddle the images.
    "var_mean_4b4d0668d167": _Port(
        rows=9 * 441,
        levels=[_bounds(9 * 441, 306)],
        first_level=lambda port, x: output_only(
            port.bn_welford_partials,
            (x.view(9, 441, x.size(1)), 13),
            block_sizes=[4, 16, 16],
        ),
        last_level="bn_welford_combine_update",
        eps=1e-5,
        unbias=1.0000049824865598,
        image=(4, 22, 22),  # forward: 12 blocks of 149 elements and one of 148
        forward_statistics=_forward_one(mean=0, rstd=1, contiguous=True, max_pool=True),
    ),
    # 60 blocks of 67 fp32 rows, then 4 blocks of 15 partials.
    "var_mean_841c9dfd6146": _Port(
        rows=60 * 67,
        levels=[_bounds(60 * 67, 67), _bounds(60, 15)],
        first_level=lambda port, x: output_only(
            port.bn_welford_row_partials,
            (x.to(torch.float32).view(60, 67, x.size(1)),),
            block_sizes=[4, 16],
            reduction_loops=[8],
        ),
        second_level=lambda port, partials: port.bn_welford_combine_partials(
            *(p.view(4, 15, p.size(1)) for p in partials)
        ),
        last_level="bn_stats_running_update",
        eps=1e-5,
        unbias=1.0001594642002871,
        image=(14, 16, 16),  # forward: 512 blocks of 7 rows, 4 of 128 partials
        forward_statistics=_forward_residual(add=0, rstd=1, centered=3),
    ),
    # 7 blocks of 500 rows and one of 315, then 2 blocks of 3 partials and
    # one of 2.
    "var_mean_88858c55c3b4": _Port(
        rows=7 * 500 + 315,
        levels=[_bounds(7 * 500 + 315, 500), _bounds(8, 3)],
        first_level=lambda port, x: output_only(
            port.bn_welford_row_partials, (x, 500), block_sizes=[16, 16, 16]
        ),
        second_level=lambda port, partials: output_only(
            port.bn_welford_combine_partials, (*partials, 3), block_sizes=[4, 16, 2]
        ),
        last_level="bn_stats_running_update",
        eps=1e-5,
        unbias=1.0001220852154804,
        image=(5, 20, 20),  # forward: 2 blocks of 888 rows and one of 224
        forward_statistics=_forward_one(mean=0, rstd=1),
    ),
    # 323 blocks of 12 rows and one of 8, then 2 blocks of 119 partials and
    # one of 86.
    "var_mean_ceb5c315290a": _Port(
        rows=323 * 12 + 8,
        levels=[_bounds(323 * 12 + 8, 12), _bounds(324, 119)],
        first_level=lambda port, x: output_only(
            port.bn_welford_row_partials, (x, 12), block_sizes=[16, 16, 16]
        ),
        second_level=lambda port, partials: output_only(
            port.bn_welford_combine_partials, (*partials, 119), block_sizes=[4, 16, 2]
        ),
        last_level="bn_stats_running_update",
        eps=1e-3,
        unbias=1.00000996502277,
        image=(10, 18, 18),  # forward: 2 blocks of 1360 rows and one of 520
        forward_statistics=_forward_one(mean=0, rstd=1),
    ),
}


@dataclasses.dataclass(frozen=True)
class _LoopedBatchNorm:
    """A BatchNorm port whose one kernel loops over each channel's elements,
    takes their statistics and normalizes with them. ``eps``, ``unbias``,
    ``image`` and ``forward_statistics`` are `_Port`'s."""

    eps: float
    unbias: float
    image: tuple[int, int, int]
    forward_statistics: Callable[
        [types.ModuleType, torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
    ]


# One more case of the forward test, for a port without split levels; two
# tests of their own run its kernel at block sizes of their choice.
LOOPED_BATCHNORMS: dict[str, _LoopedBatchNorm] = {
    "var_mean_0c1c9fc832f4": _LoopedBatchNorm(
        eps=1e-5,
        unbias=1.0001627869119323,
        image=(7, 17, 17),  # forward: 2023 elements per channel
        forward_statistics=_forward_one(mean=2, rstd=0, contiguous=True, shortcut=True),
    ),
}


@dataclasses.dataclass(frozen=True)
class _LayerNorm:
    """A LayerNorm port whose one kernel adds a bf16 and an fp32 activation,
    takes the statistics of each row of the fp32 sum and normalizes it.
    ``hidden`` is a row's length, whose fp32 reciprocal is off like those of
    the row counts above, and ``eps`` the graph's literal;
    ``forward_statistics`` runs ``forward`` on the two ``[rows, hidden]``
    activations."""

    hidden: int
    eps: float
    forward_statistics: Callable[
        [types.ModuleType, torch.Tensor, torch.Tensor], _RowStatistics
    ]


LAYERNORMS: dict[str, _LayerNorm] = {
    # The graph returns the fp32 sum, (sum - mean) * rstd and rstd / 2048.
    "var_mean_749a69fc18a5": _LayerNorm(
        hidden=1920,
        eps=1e-5,
        forward_statistics=_forward_layernorm(
            add=0, rstd=3, normalized=1, rstd_divisor=2048.0
        ),
    ),
}

# The LayerNorm port that takes its rows' statistics in fp32 (the graph's two
# reductions, of the row its kernel holds). The graph returns the dropout's
# seeds and mask, the fp32 sum, the mean and rstd.
FP32_LAYERNORM = "var_mean_bc6c8d6fc71e"
FP32_LAYERNORM_SPEC = _LayerNorm(
    hidden=1872,
    eps=1e-5,
    forward_statistics=_forward_layernorm(
        add=2, rstd=4, mean=3, normalized=5, dropout=True
    ),
)

# The config of the LayerNorm ports' kernels on Triton: a row per program on
# eight warps, their default on H100 and B200, where the reduction seed is
# promoted. On other GPUs (the A10G) Helion's default is its base config, 32
# rows on four warps, and there var_mean_bc6c8d6fc71e's kernel
# (``FP32_LAYERNORM``), which draws a Philox number for each of the 2048 lanes
# of a row (some 960 int64 statements), holds 512 draws per thread: an 11.8 MB
# PTX, which ptxas takes minutes over.
_LAYERNORM_CONFIG = helion.Config(block_sizes=[1], num_warps=8)


@functools.cache
def _layernorm_port(repro: str) -> types.ModuleType:
    """The LayerNorm port of ``repro`` on the backend under test, its kernel
    at ``_LAYERNORM_CONFIG`` on Triton, loaded once per test process."""
    common = _common()
    port = common.load_port(repro, _get_backend())
    if _get_backend() == "triton":
        for name, kernel in common.port_kernels(port).items():
            pinned = helion.kernel(
                kernel.fn, config=_LAYERNORM_CONFIG, settings=kernel.settings
            )
            setattr(port, name, pinned)
    return port


@dataclasses.dataclass(frozen=True)
class _Split:
    """How to run the statistics kernels of a split InstanceNorm port. Its
    combine stores each group's mean and m2 (the sum of squared deviations)
    in fp32, and the fp64 statistics end there: the kernel that normalizes
    divides m2 by the count, adds eps and takes rsqrt in fp32, the
    statements of Inductor's kernel on the same fp32 inputs.

    ``rows`` and ``levels`` are `_Port`'s, with one level. ``first_level``
    runs the partials kernel on a ``[rows, groups]`` activation, whose
    columns are the InstanceNorm's channels, and returns its partials as
    ``[blocks, groups]``; ``combine`` runs the combine on such partials and
    returns each group's mean and m2.
    """

    rows: int
    levels: list[_Bounds]
    first_level: Callable[[types.ModuleType, torch.Tensor], _Partials]
    combine: Callable[[types.ModuleType, _Partials], tuple[torch.Tensor, torch.Tensor]]


def _instance_partials(
    splits: int,
) -> Callable[[types.ModuleType, torch.Tensor], _Partials]:
    """The partials kernel of an InstanceNorm port, whose blocks are the rows
    of the ``[channels * splits, elements]`` view of a contiguous
    activation."""

    def run(port: types.ModuleType, x: torch.Tensor) -> _Partials:
        rows, channels = x.shape
        blocks = x.t().contiguous().view(channels * splits, rows // splits)
        partials = output_only(
            port.in_welford_partials, (blocks,), block_sizes=[16], reduction_loops=[8]
        )
        sums, means, m2, weight = (p.view(channels, splits).t() for p in partials)
        return sums, means, m2, weight

    return run


def _instance_combine(
    port: types.ModuleType, partials: _Partials
) -> tuple[torch.Tensor, torch.Tensor]:
    """The combine of an InstanceNorm port, which reads the partials as
    ``[channels, splits]``."""
    return port.in_welford_combine(*(p.t().contiguous() for p in partials))


# Two ports, one case each, for the reason of the twelve above: a port's
# kernels are its own copy. The InstanceNorms' blocks are rows of
# ``[channels * blocks, elements]`` and their combines read
# ``[channels, blocks]``, here with the ports' 8 blocks and with 16. The
# configs and the row counts are chosen as those above.
SPLITS: dict[str, _Split] = {
    # 8 blocks of 482 elements.
    "var_mean_02476d05a5a4": _Split(
        rows=8 * 482,
        levels=[_bounds(8 * 482, 482)],
        first_level=_instance_partials(8),
        combine=_instance_combine,
    ),
    # 16 blocks of 255 elements.
    "var_mean_129ad79a9b02": _Split(
        rows=16 * 255,
        levels=[_bounds(16 * 255, 255)],
        first_level=_instance_partials(16),
        combine=_instance_combine,
    ),
}


def _activation(rows: int) -> torch.Tensor:
    """A bf16 ``[rows, CHANNELS]`` activation whose channels are not centered."""
    generator = torch.Generator(device=DEVICE).manual_seed(rows)
    z = torch.randn([rows, CHANNELS], generator=generator, device=DEVICE)
    family = torch.arange(CHANNELS, device=DEVICE) % 5
    x = torch.where(
        family == 0,
        torch.relu(z),  # a ReLU output
        torch.where(
            family == 1,
            3.0 + 0.1 * z,  # a coarse grid: 6 bf16 steps per standard deviation
            # a sparse ReLU output, and an offset of 30 standard deviations
            torch.where(family == 2, torch.relu(z - 2.0), z + 30.0),
        ),
    )
    # Small values, whose variance is about 2**-18 (3.8e-6): 0.004 of the eps
    # 1e-3 of five ports, where rstd follows eps, and 0.38 of the other
    # seven's 1e-5 (and of ``FP32_LAYERNORM``'s), where eps is the larger
    # term of `var + eps`.
    x = torch.where(family == 4, 2.0**-9 * (z + 1.0), x)
    x[rows // 2 + 1, INFINITY] = float("inf")
    x[:, HUGE] = 1e25
    x[rows // 3, HUGE_ONE] = 1e25
    x[:, CONSTANT] = 1000.0
    return x.to(torch.bfloat16)


def _ordinary_channels() -> torch.Tensor:
    """The channels of ``_activation`` whose fp32 statistics are finite: all
    but the one with an infinity and the two with 1e25."""
    ordinary = torch.ones([CHANNELS], dtype=torch.bool, device=DEVICE)
    ordinary[[INFINITY, HUGE, HUGE_ONE]] = False
    return ordinary


def _block_moments(values: torch.Tensor, bounds: _Bounds) -> _Partials:
    """float64 ``(sum, mean, m2, count)`` of each block of the rows of
    ``values``."""
    sums, means, m2s, counts = [], [], [], []
    for lo, hi in bounds:
        # About the block's first row: exact differences.
        shifted = values[lo:hi] - values[lo]
        offset = shifted.mean(dim=0)
        sums.append(values[lo:hi].sum(dim=0))
        means.append(values[lo] + offset)
        m2s.append(((shifted - offset) ** 2).sum(dim=0))
        counts.append(torch.full_like(offset, hi - lo))
    return torch.stack(sums), torch.stack(means), torch.stack(m2s), torch.stack(counts)


def _combined_moments(partials: _Partials, bounds: _Bounds) -> _Partials:
    """float64 n-way (Chan) combine of each block of the ``partials``
    ``(sum, mean, m2, count)``; a partial without elements counts for
    nothing."""
    sum_p, mean_p, m2_p, weight_p = (p.to(torch.float64) for p in partials)
    sums, means, m2s, weights = [], [], [], []
    for lo, hi in bounds:
        weight = weight_p[lo:hi]
        total = weight.sum(dim=0)
        total_sum = sum_p[lo:hi].sum(dim=0)
        delta = mean_p[lo:hi] - total_sum / total
        sums.append(total_sum)
        means.append(total_sum / total)
        m2s.append((m2_p[lo:hi] + weight * delta**2).sum(dim=0))
        weights.append(total)
    return torch.stack(sums), torch.stack(means), torch.stack(m2s), torch.stack(weights)


def _ulp_errors(actual: torch.Tensor, exact: torch.Tensor) -> torch.Tensor:
    """``actual - exact`` in fp32 ulps of the float64 ``exact``."""
    ulp = torch.exp2(torch.floor(torch.log2(exact.abs())) - 23)
    return (actual.to(torch.float64) - exact) / ulp


def _assert_correctly_rounded(
    what: str, actual: torch.Tensor, exact: torch.Tensor
) -> None:
    """``actual`` is the float64 ``exact`` rounded to the nearest fp32."""
    assert actual.dtype == torch.float32, what
    zero = exact == 0
    overflow = exact > FLT_MAX
    assert (actual[zero] == 0).all(), what
    assert (actual[overflow] == float("inf")).all(), what
    errors = _ulp_errors(actual, exact)[~(zero | overflow)]
    # Half an ulp, and the float64 arithmetic of both sides.
    assert errors.abs().max().item() <= 0.5 + 1e-3, what


def _assert_partials(
    what: str, actual: _Partials, exact: _Partials, columns: torch.Tensor
) -> None:
    """The fp64 sums, means and second moments and the fp32 counts a kernel
    stores: the sums of these inputs are exact; the mean and m2 lose a few
    of fp64's last bits to a quotient and a subtraction."""
    sums, means, m2, weight = (t[:, columns] for t in actual)
    exact_sums, exact_means, exact_m2, exact_weight = (t[:, columns] for t in exact)
    assert sums.dtype == means.dtype == m2.dtype == torch.float64, what
    assert weight.dtype == torch.float32, what
    assert (sums == exact_sums).all(), f"{what} sum"
    spread = (exact_m2 / exact_weight.clamp_min(1.0)).sqrt()
    slack = 1e-13 * exact_means.abs() + 1e-12 * spread
    assert ((means - exact_means).abs() <= slack).all(), f"{what} mean"
    assert ((m2 - exact_m2).abs() <= 1e-9 * exact_m2).all(), f"{what} m2"
    assert (weight == exact_weight).all(), f"{what} weight"


def _running_statistics(channels: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A running mean and a running variance, positive like the test
    activations' means (a momentum update that cancels would magnify the
    batch statistic's own rounding) and zero in every fourth channel, where
    the update is the batch statistic times its weight alone."""
    generator = torch.Generator(device=DEVICE).manual_seed(channels)
    running_mean = torch.rand([channels], generator=generator, device=DEVICE) + 0.5
    running_var = torch.rand([channels], generator=generator, device=DEVICE) + 0.5
    running_mean[::4] = 0.0
    running_var[::4] = 0.0
    return running_mean, running_var


def _last_level(
    what: str,
    spec: _Port,
    port: types.ModuleType,
    partials: _Partials,
    columns: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the port's last statistics kernel as its ``forward`` does and
    check the mean, rstd and the momentum updates it stores; returns the
    mean and rstd."""
    running_mean, running_var = _running_statistics(partials[0].size(1))
    old_mean = running_mean.to(torch.float64)[columns]
    old_var = running_var.to(torch.float64)[columns]
    mean, rstd = getattr(port, spec.last_level)(
        *partials,
        running_mean,
        running_var,
        port.EPS,
        port.MOMENTUM,
        port.KEEP,
        port.UNBIAS,
    )
    exact = _combined_moments(partials, [(0, partials[0].size(0))])
    _, exact_mean, exact_m2, total = (t[0, columns] for t in exact)
    exact_var = exact_m2 / total
    # The graph's math in float64 with its scalars as fp32 constants, each
    # result rounded once; the running mean is updated from the mean as the
    # kernel stores it. fp32 rsqrt, the GPU's approximation, is off by more
    # than half an ulp; an fp32 momentum update rounds two or three times;
    # and in float64 the literals themselves are other numbers than the
    # graph's constants (a quarter of an ulp and more, in one direction).
    eps, unbias = _f32(spec.eps), _f32(spec.unbias)
    momentum, keep = _f32(MOMENTUM), _f32(KEEP)
    _assert_correctly_rounded(f"{what} mean", mean[columns], exact_mean)
    _assert_correctly_rounded(f"{what} rstd", rstd[columns], (exact_var + eps).rsqrt())
    _assert_correctly_rounded(
        f"{what} running_mean",
        running_mean[columns],
        mean[columns].to(torch.float64) * momentum + old_mean * keep,
    )
    _assert_correctly_rounded(
        f"{what} running_var",
        running_var[columns],
        exact_var * unbias * momentum + old_var * keep,
    )
    return mean, rstd


def _statistics_of(
    x64: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """float64 mean, variance and rstd of each channel of the rows ``x64``,
    with the graph's literal ``eps`` as the fp32 constant it is there."""
    exact_mean = x64.mean(dim=0)
    exact_var = x64.var(dim=0, correction=0)
    return exact_mean, exact_var, torch.rsqrt(exact_var + _f32(eps))


@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("repro", list(PORTS))
def test_every_kernel_stores_the_statistics_of_what_it_read(repro: str) -> None:
    if is_xpu() and repro == "var_mean_88858c55c3b4":
        pytest.skip(
            "Temporarily skipped on XPU due to ocloc SIGSEGV "
            "(https://github.com/intel/intel-xpu-backend-for-triton/issues/9291)"
        )
    spec = PORTS[repro]
    port = _port(repro)
    x = _activation(spec.rows)
    x64 = x.to(torch.float64)
    columns = torch.ones([CHANNELS], dtype=torch.bool, device=DEVICE)
    columns[INFINITY] = False

    # Every kernel against a float64 evaluation of what it read.
    first = spec.first_level(port, x)
    _assert_partials("level 0", first, _block_moments(x64, spec.levels[0]), columns)
    partials = first
    if spec.second_level is not None:
        partials = spec.second_level(port, first)
        exact = _combined_moments(first, spec.levels[1])
        _assert_partials("level 1", partials, exact, columns)
    mean, rstd = _last_level("last level", spec, port, partials, columns)

    # End to end: the mean and rstd are the activation's float64 statistics
    # rounded once (partials that were rounded to fp32 on the way would add
    # their own roundings, a few ulps where blocks have few rows).
    exact_mean, _, exact_rstd = _statistics_of(x64[:, columns], spec.eps)
    _assert_correctly_rounded("mean", mean[columns], exact_mean)
    _assert_correctly_rounded("rstd", rstd[columns], exact_rstd)

    # A block that holds an infinity stores NaN statistics, as Inductor's
    # recurrence does (inf - inf); the other blocks do not.
    row = spec.rows // 2 + 1
    block = next(i for i, (lo, hi) in enumerate(spec.levels[0]) if lo < row < hi)
    others = [i for i in range(first[0].size(0)) if i != block]
    assert torch.isnan(first[0][block, INFINITY])
    assert not torch.isfinite(first[1][block, INFINITY])
    assert torch.isnan(first[2][block, INFINITY])
    for stored in first[:3]:
        assert torch.isfinite(stored[others, INFINITY]).all()
    assert torch.isnan(mean[INFINITY]) and torch.isnan(rstd[INFINITY])
    # Finite values never do: a constant channel has its value as the mean
    # and no variance, however large the value, and one huge element leaves
    # a finite mean and a variance that fp64 holds where fp32 overflows.
    huge = x[0, HUGE].to(torch.float32)
    assert mean[HUGE] == huge and mean[CONSTANT] == 1000.0
    assert rstd[HUGE] == rstd[CONSTANT] and torch.isfinite(rstd[CONSTANT])
    assert torch.isfinite(mean[HUGE_ONE]) and rstd[HUGE_ONE] > 0

    # The combines take their second moments about a pivot too: partial
    # means whose common offset is a million times their spread, where the
    # weighted sum of squares minus the square of the weighted sum cancels
    # to nothing.
    generator = torch.Generator(device=DEVICE).manual_seed(1)
    noise = torch.randn(first[0].shape, generator=generator, device=DEVICE)
    means = (2.0**20 + noise).to(torch.float32).to(torch.float64)
    m2 = torch.rand(first[0].shape, generator=generator, device=DEVICE) + 0.5
    partials = (means * first[3], means, m2.to(torch.float64), first[3])
    everything = torch.ones([CHANNELS], dtype=torch.bool, device=DEVICE)
    if spec.second_level is not None:
        offset = spec.second_level(port, partials)
        exact = _combined_moments(partials, spec.levels[1])
        _assert_partials("offset level 1", offset, exact, everything)
        partials = offset
    _last_level("offset last level", spec, port, partials, everything)


@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("repro", [*PORTS, *SPLITS])
def test_the_block_moments_are_taken_about_a_pivot(repro: str) -> None:
    # An fp32 activation whose offset is a million times its spread: sums of
    # the values and of their squares would lose the variance, where sums of
    # the deviations from one of the block's rows keep it. And an infinity
    # in a block's first row, the pivot, reaches the statistics as NaN like
    # any other.
    spec = PORTS.get(repro) or SPLITS[repro]
    port = _port(repro)
    channels = 64
    generator = torch.Generator(device=DEVICE).manual_seed(spec.rows)
    z = torch.randn([spec.rows, channels], generator=generator, device=DEVICE)
    x = (2.0**20 + z).to(torch.float32)
    x[spec.levels[0][2][0], INFINITY] = float("-inf")
    partials = spec.first_level(port, x)
    columns = torch.ones([channels], dtype=torch.bool, device=DEVICE)
    columns[INFINITY] = False
    exact = _block_moments(x.to(torch.float64), spec.levels[0])
    _assert_partials("level 0", partials, exact, columns)
    assert torch.isnan(partials[0][2, INFINITY])
    assert torch.isnan(partials[2][2, INFINITY])
    assert torch.isfinite(partials[0][:2, INFINITY]).all()


# A port's forward compiles up to four kernels cold.  On CI's Intel GPU job,
# which gives a test 60 s, the slowest port lost its worker three times when
# two jobs shared one machine (pytest-timeout exits the worker, which xdist
# reports as a crash with no traceback): the limit the A10G, MI350X and CuTe
# jobs give every test.
@pytest.mark.timeout(180)
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("repro", [*PORTS, *LOOPED_BATCHNORMS])
def test_forward_returns_the_graphs_statistics_rounded_once(repro: str) -> None:
    if is_xpu() and repro == "var_mean_mean_e790938418f4":
        pytest.skip(
            "Temporarily skipped on XPU due to ocloc SIGSEGV "
            "(https://github.com/intel/intel-xpu-backend-for-triton/issues/9291)"
        )
    # forward() end to end, on images that give its blocks few rows: every
    # statistic it returns or stores is the graph's math on the activation in
    # float64, with the graph's scalars as fp32 constants, rounded once. The
    # running mean is the update of the mean that forward returns. Partials
    # in fp32, an fp32 momentum update, fp32 rsqrt, or a scalar handed on as
    # the literal's fp64 value each leave elements that are not the rounded
    # value.
    spec = PORTS.get(repro) or LOOPED_BATCHNORMS[repro]
    port = _port(repro)
    n, h, w = spec.image
    rows = _activation(n * h * w)
    x = rows.view(n, h, w, CHANNELS).permute(0, 3, 1, 2)
    running_mean, running_var = _running_statistics(CHANNELS)
    old_mean = running_mean.to(torch.float64)
    old_var = running_var.to(torch.float64)
    mean, rstd = spec.forward_statistics(port, x, running_mean, running_var)
    finite = torch.ones([CHANNELS], dtype=torch.bool, device=DEVICE)
    finite[INFINITY] = False
    exact_mean, exact_var, exact_rstd = _statistics_of(
        rows.to(torch.float64)[:, finite], spec.eps
    )
    unbias, momentum, keep = _f32(spec.unbias), _f32(MOMENTUM), _f32(KEEP)
    _assert_correctly_rounded("mean", mean[finite], exact_mean)
    _assert_correctly_rounded("rstd", rstd[finite], exact_rstd)
    _assert_correctly_rounded(
        "running_var",
        running_var[finite],
        exact_var * unbias * momentum + old_var[finite] * keep,
    )
    _assert_correctly_rounded(
        "running_mean",
        running_mean[finite],
        mean[finite].to(torch.float64) * momentum + old_mean[finite] * keep,
    )
    for statistic in (mean, rstd, running_mean, running_var):
        assert torch.isnan(statistic[INFINITY])


@onlyOn(["cuda", "xpu"])
# The counts for which var_mean_var_mean_5cc92f5d49c1's four blocks of
# ceil(count / 4) elements leave a block (three of them for one element)
# past the end; and two for var_mean_4b4d0668d167's own copy of that kernel,
# whose 13 blocks leave eight past 5 elements and six past 14.
@pytest.mark.parametrize(
    ("repro", "splits", "count"),
    [
        *(("var_mean_var_mean_5cc92f5d49c1", 4, n) for n in (1, 2, 3, 5, 6, 9)),
        ("var_mean_4b4d0668d167", 13, 5),
        ("var_mean_4b4d0668d167", 13, 14),
    ],
)
def test_a_block_past_the_end_has_no_weight(
    repro: str, splits: int, count: int
) -> None:
    # Five elements in four blocks are two, two, one and none. A block past
    # the end stores zeros of zero weight, which the combine does not see.
    port = _port(repro)
    channels = 64
    generator = torch.Generator(device=DEVICE).manual_seed(count)
    z = torch.randn([count, channels], generator=generator, device=DEVICE)
    x = (z + 3.0).to(torch.bfloat16)
    partials = port.bn_welford_partials(x.view(1, count, channels), splits)
    block = (count + splits - 1) // splits
    bounds = _bounds(count, block)
    exact = _block_moments(x.to(torch.float64), bounds)
    everything = torch.ones([channels], dtype=torch.bool, device=DEVICE)
    _assert_partials(
        "blocks", tuple(t[: len(bounds)] for t in partials), exact, everything
    )
    for name, stored in zip(("sum", "mean", "m2", "weight"), partials, strict=True):
        assert (stored[len(bounds) :] == 0).all(), name
    mean, rstd = _last_level("last level", PORTS[repro], port, partials, everything)
    exact_mean, _, exact_rstd = _statistics_of(x.to(torch.float64), PORTS[repro].eps)
    _assert_correctly_rounded("mean", mean, exact_mean)
    _assert_correctly_rounded("rstd", rstd, exact_rstd)


@onlyOn(["cuda", "xpu"])
@skipUnlessBackends(["cute"])
def test_the_looped_kernels_sum_in_fp64_at_a_folding_config() -> None:
    # At these CuTe configs the sums inside the looped kernels' tile loops are
    # folded into per-lane accumulators and no tile needs a mask (each block
    # size divides its extent), so the kernels' fp64 sums run through the
    # fold. An fp32 accumulator would lose 1e-7 of the squares' and the second
    # level's moments' m2, and the low bits of the second level's sums.
    fold = {
        "num_threads": [1, 32, 32],
        "cute_vector_widths": [2, 8, 4],
        "cute_defer_tile_reduce": True,
    }
    channels = 64
    everything = torch.ones([channels], dtype=torch.bool, device=DEVICE)
    generator = torch.Generator(device=DEVICE).manual_seed(7)

    def activation(rows: int) -> torch.Tensor:
        z = torch.randn([rows, channels], generator=generator, device=DEVICE)
        return (z + 3.0).to(torch.bfloat16)

    # var_mean_var_mean_5cc92f5d49c1: four blocks of 1024 elements.
    port = _port("var_mean_var_mean_5cc92f5d49c1")
    x = activation(4096)
    partials = output_only(
        port.bn_welford_partials,
        (x.view(8, 512, channels), 4),
        block_sizes=[4, 32, 256],
        **fold,
    )
    exact = _block_moments(x.to(torch.float64), _bounds(4096, 1024))
    _assert_partials("5cc9 level 0", partials, exact, everything)

    # var_mean_mean_e790938418f4: three blocks of 512 rows and one of 208,
    # then 397 partials in blocks of 128.
    port = _port("var_mean_mean_e790938418f4")
    x = activation(3 * 512 + 208)
    partials = output_only(
        port.bn_welford_row_partials, (x, 512), block_sizes=[4, 32, 256], **fold
    )
    exact = _block_moments(x.to(torch.float64), _bounds(3 * 512 + 208, 512))
    _assert_partials("e790 level 0", partials, exact, everything)
    noise = torch.randn([397, channels], generator=generator, device=DEVICE)
    weights = torch.full([397, channels], 680.0, device=DEVICE)
    # Multiples of 2**-20 of about 31 bits: fp64 adds them exactly in any
    # order, fp32 does not hold one of them.
    sums = torch.round((2040.0 + 1000.0 * noise.to(torch.float64)) * 2.0**20)
    sums = sums / 2.0**20
    m2 = torch.rand([397, channels], generator=generator, device=DEVICE) + 0.5
    partials = (sums, sums / 680.0, m2.to(torch.float64), weights)
    combined = output_only(
        port.bn_welford_combine_partials,
        (*partials, 128),
        block_sizes=[4, 32, 128],
        **fold,
    )
    exact = _combined_moments(partials, _bounds(397, 128))
    _assert_partials("e790 level 1", combined, exact, everything)


# The five ports that have a fast-math mode of their own (the other ports of
# ``PORTS`` have the one form): the first statistics kernel of each and its
# arguments for an activation of ``PORTS[repro].rows`` rows (the blocks of
# ``levels[0]``).
FIRST_LEVEL: dict[str, tuple[str, Callable[[torch.Tensor], tuple[object, ...]]]] = {
    "var_mean_42fad1ece813": (
        "bn_welford_partials",
        lambda x: (x.view(64, 120, x.size(1)),),
    ),
    "var_mean_var_mean_mean_0efb69a14422": (
        "bn_welford_partials",
        lambda x: (x.view(49, 83, x.size(1)),),
    ),
    "var_mean_mean_5a1b8c788e4b": (
        "bn_welford_row_partials",
        lambda x: (x.view(64, 120, x.size(1)),),
    ),
    "var_mean_mean_e790938418f4": ("bn_welford_row_partials", lambda x: (x, 40)),
    "var_mean_var_mean_5cc92f5d49c1": (
        "bn_welford_partials",
        lambda x: (x.view(5, 193, x.size(1)), 4),
    ),
}


# The reference of ``hl.reduce`` with a combine function folds one element
# at a time in Python (about 0.1 ms an element: a quarter of an hour for a
# port's 7.9 million), and the mode's accuracy is the compiled kernels'.
_COMPILED_FOLD = "the Welford form's hl.reduce is folded by compiled kernels"
# Triton folds a block of 120 or 83 rows as a tree over 128 padded lanes: 3.6
# MB of PTX for each of these ports' kernels at the default config, and 1.5 MB
# for the default mode's.  ptxas takes 8 s for the two on a GB300 host; CI's
# A10G job did not finish them in its 180 s, nor the Intel job in its 60 s.
# CuTe, the ports' backend, folds them here.  Triton folds the looped ports'
# chunks, and every port's mode at its image's blocks
# (``test_fast_math_forward_stays_within_the_measured_errors``).
_PADDED_FOLDS = frozenset(
    {
        "var_mean_42fad1ece813",
        "var_mean_var_mean_mean_0efb69a14422",
        "var_mean_mean_5a1b8c788e4b",
    }
)


def _assert_one_value_channels(
    mean: torch.Tensor, m2: torch.Tensor, x: torch.Tensor, *, exact_mean: bool
) -> None:
    """The fp32 partials of the two channels that hold one value (1e25 and
    1000) in every block: no m2, and the value as the mean, or within the
    bound of the other channels' means where ``exact_mean`` is off."""
    for channel in (HUGE, CONSTANT):
        value = x[0, channel].to(torch.float32)
        error = mean[:, channel] - value
        bound = 0.0 if exact_mean else 1e-5 * value.abs()
        if (m2[:, channel] == 0).all() and (error.abs() <= bound).all():
            continue
        raise AssertionError(
            f"channel {channel}: mean - value {error.tolist()}, "
            f"m2 {m2[:, channel].tolist()}"
        )


@onlyOn(["cuda", "xpu"])
@skipIfRefEager(_COMPILED_FOLD)
@pytest.mark.parametrize("repro", list(FIRST_LEVEL))
def test_fast_math_folds_a_block_with_the_fp32_recurrence(repro: str) -> None:
    # The first level of the fast-math mode, at its default config: Inductor's
    # three fp32 workspaces (the default mode stores four, three in fp64),
    # holding each block's mean, m2 and count as an fp32 Welford fold leaves
    # them.
    if repro in _PADDED_FOLDS and _get_backend() != "cute":
        pytest.skip("the padded fold's Triton kernel is 3.6 MB of PTX")
    spec = PORTS[repro]
    port = _fast_math_port(repro)
    assert port.FAST_MATH and not _port(repro).FAST_MATH
    name, arguments = FIRST_LEVEL[repro]
    assert getattr(port, name).settings.fast_math
    x = _activation(spec.rows)
    partials = getattr(port, name)(*arguments(x))
    assert len(partials) == 3
    mean, m2, weight = partials
    assert mean.dtype == m2.dtype == weight.dtype == torch.float32
    _, exact_mean, exact_m2, exact_weight = _block_moments(
        x.to(torch.float64), spec.levels[0]
    )
    assert (weight == exact_weight).all()
    # (the 1e25 channels are beyond what fp32 squares hold: below)
    ordinary = _ordinary_channels()
    # fp32 statistics of the block, however a config folds it: far from the
    # 1e-13 the default mode's fp64 partials are held to, and within what
    # an fp32 chain of this length loses.
    spread = (exact_m2 / exact_weight).sqrt()[:, ordinary]
    error = (mean.to(torch.float64) - exact_mean)[:, ordinary].abs()
    assert (error <= 1e-5 * (exact_mean[:, ordinary].abs() + spread)).all()
    error = (m2.to(torch.float64) - exact_m2)[:, ordinary].abs()
    assert (error <= 1e-4 * exact_m2[:, ordinary]).all()
    # A block of one value has that value as its mean and no m2, however
    # large the value: a partial without elements (mean 0, weight 0) adds
    # nothing, because the ports' welford_combine multiplies by the weights
    # before it squares the difference of the means (squared first, 1e25
    # gives inf * 0). Such a partial is the start of a looped block's fold
    # and each of its masked rows, on both backends (a padded lane of the
    # Triton backend is the next test's). The mean is the value where a
    # weight divided by itself is 1 (PORTING.md, "The fast-math mode"),
    # which CI's XPU device does not return for the blocks of one port.
    exact = not (is_xpu() and repro == "var_mean_mean_e790938418f4")
    _assert_one_value_channels(mean, m2, x, exact_mean=exact)
    # The squared deviation of one 1e25 among ordinary values overflows fp32:
    # the block's m2 is no finite number, where the default mode's fp64
    # moment is.
    block = next(
        i for i, (lo, hi) in enumerate(spec.levels[0]) if lo <= spec.rows // 3 < hi
    )
    assert not torch.isfinite(m2[block, HUGE_ONE])
    exact = _port(repro)
    default_m2 = getattr(exact, name)(*arguments(x))[2]
    assert default_m2.dtype == torch.float64
    assert torch.isfinite(default_m2[block, HUGE_ONE])
    # A block with an infinity has no finite mean, as in the default mode.
    block = next(
        i for i, (lo, hi) in enumerate(spec.levels[0]) if lo < spec.rows // 2 + 1 < hi
    )
    assert not torch.isfinite(mean[block, INFINITY])


@onlyOn(["cuda", "xpu"])
@skipIfRefEager(_COMPILED_FOLD)
@pytest.mark.parametrize("repro", sorted(_PADDED_FOLDS))
def test_fast_math_folds_a_padded_block_without_a_nan(repro: str) -> None:
    # Blocks of 7 rows, which the Triton backend folds as a tree over 8
    # lanes, one of them padded: a partial of mean 0 and weight 0 beside
    # the 1e25 of a channel, as at the ports' blocks of 120 and 83 rows,
    # whose Triton kernels the test above leaves to CuTe. Squared before
    # it is weighted, that difference is inf * 0 and the block's m2 NaN.
    port = _fast_math_port(repro)
    name, _ = FIRST_LEVEL[repro]
    x = _activation(8 * 7)
    mean, m2, weight = getattr(port, name)(x.view(8, 7, CHANNELS))
    assert (weight == 7).all()
    # (the equality of the mean was not measured on an XPU device)
    _assert_one_value_channels(mean, m2, x, exact_mean=not is_xpu())


# What ``forward`` of the fast-math mode may lose on the test images: the mean
# |error| in fp32 ulps, over the ordinary channels, of the batch mean, of rstd
# and of the running variance. The bounds are the errors measured for the mode
# at the ports' shape points whose blocks are as long as the test's
# (PORTING.md, "The fast-math mode": the default configs, the looser backend),
# where the default mode is held to half an ulp in every channel:
# - the three ports whose block is a dim fold 4 to 16 rows here: rstd 0.24 to
#   0.27 at blocks of up to 2,450 rows, the batch mean 0.24 and 0.50 and the
#   running variance 0.25 to 0.26 at the selected points;
# - var_mean_mean_e790938418f4 folds nine blocks of 680 rows and one of 24, on
#   Triton a tree over each chunk and the chunks in sequence: rstd 0.36 and the
#   batch mean 0.71 to 1.77 at its shape points of ten blocks (on a GB300; the
#   test's rstd is 0.336 there and was 0.363 on CI's H100, so its bound is 0.4);
# - var_mean_var_mean_5cc92f5d49c1 folds four blocks of 1024 elements the same
#   way: rstd 0.53 to 1.63 and the batch mean 1.15 to 5.27 at blocks of 784 to
#   6,272 elements.
# The looped ports' running variance follows rstd's variance (``var + eps`` is
# ``rstd ** -2``): twice rstd's bound.
FAST_MATH_BOUNDS: dict[str, tuple[float, float, float]] = {
    "var_mean_42fad1ece813": (0.5, 0.3, 0.3),
    "var_mean_var_mean_mean_0efb69a14422": (0.5, 0.3, 0.3),
    "var_mean_mean_5a1b8c788e4b": (0.5, 0.3, 0.3),
    "var_mean_mean_e790938418f4": (1.8, 0.4, 0.8),
    "var_mean_var_mean_5cc92f5d49c1": (5.3, 1.65, 3.3),
}
# CuTe folds the looped ports' loop over a block's rows as one reduction (a
# tree over each thread's elements, whatever the tile's size: the carried fold
# of docs/backends.md), which is tighter than a sequence of chunks: rstd 0.25
# to 0.27 and the batch mean 0.27 to 0.92 at var_mean_mean_e790938418f4's
# shape points, rstd 0.28 to 0.29 and the batch mean 0.48 to 1.35 at
# var_mean_var_mean_5cc92f5d49c1's blocks of 784 to 1,568 elements.
CUTE_FAST_MATH_BOUNDS: dict[str, tuple[float, float, float]] = {
    "var_mean_mean_e790938418f4": (0.95, 0.3, 0.6),
    "var_mean_var_mean_5cc92f5d49c1": (1.4, 0.36, 0.72),
}


@onlyOn(["cuda", "xpu"])
@skipIfRefEager(_COMPILED_FOLD)
@pytest.mark.parametrize("repro", list(FIRST_LEVEL))
def test_fast_math_forward_stays_within_the_measured_errors(repro: str) -> None:
    if is_xpu() and repro == "var_mean_mean_e790938418f4":
        pytest.skip(
            "ocloc dies with SIGSEGV on the default mode's row partials at this "
            "image (https://github.com/intel/intel-xpu-backend-for-triton/issues/9291)"
        )
    spec = PORTS[repro]
    port = _fast_math_port(repro)
    n, h, w = spec.image
    rows = _activation(n * h * w)
    x = rows.view(n, h, w, CHANNELS).permute(0, 3, 1, 2)
    running_mean, running_var = _running_statistics(CHANNELS)
    old_mean = running_mean.to(torch.float64)
    old_var = running_var.to(torch.float64)
    mean, rstd = spec.forward_statistics(port, x, running_mean, running_var)
    # A channel of one value has that value as its mean and no variance,
    # however large the value.
    assert mean[HUGE] == rows[0, HUGE].to(torch.float32)
    assert mean[CONSTANT] == 1000.0
    assert rstd[HUGE] == rstd[CONSTANT] and torch.isfinite(rstd[CONSTANT])
    # The bounds are for the other channels. One 1e25 among ordinary values
    # has a squared deviation that overflows fp32, and the mode leaves its
    # channel without a usable rstd.
    ordinary = _ordinary_channels()
    exact_mean, exact_var, exact_rstd = _statistics_of(
        rows.to(torch.float64)[:, ordinary], spec.eps
    )
    unbias, momentum, keep = _f32(spec.unbias), _f32(MOMENTUM), _f32(KEEP)
    exact_running_var = exact_var * unbias * momentum + old_var[ordinary] * keep
    bounds = FAST_MATH_BOUNDS[repro]
    if _get_backend() == "cute":
        bounds = CUTE_FAST_MATH_BOUNDS.get(repro, bounds)
    mean_bound, rstd_bound, var_bound = bounds
    nonzero = exact_mean != 0
    errors = _ulp_errors(mean[ordinary][nonzero], exact_mean[nonzero])
    assert errors.abs().mean().item() <= mean_bound
    assert _ulp_errors(rstd[ordinary], exact_rstd).abs().mean().item() <= rstd_bound
    errors = _ulp_errors(running_var[ordinary], exact_running_var)
    assert errors.abs().mean().item() <= var_bound
    # The levels above the first are the default mode's fp64: the running
    # mean is the update of the mean forward returns, rounded once.
    _assert_correctly_rounded(
        "running_mean",
        running_mean[ordinary],
        mean[ordinary].to(torch.float64) * momentum + old_mean[ordinary] * keep,
    )
    # A channel with an infinity has NaN statistics, as in the default mode
    # and in Inductor's recurrence.
    for statistic in (mean, rstd, running_mean, running_var):
        assert torch.isnan(statistic[INFINITY])
    # The default mode of the same process is the port it was: its rstd is
    # the correctly rounded one where this mode's is not held to it.
    exact_port_mean, exact_port_rstd = spec.forward_statistics(
        _port(repro), x, *_running_statistics(CHANNELS)
    )
    _assert_correctly_rounded("default mean", exact_port_mean[ordinary], exact_mean)
    _assert_correctly_rounded("default rstd", exact_port_rstd[ordinary], exact_rstd)


# The ports whose split kernel multiplies a gradient by an input shifted by
# a saved mean, over blocks of rows or elements whose last one is partial.
PADDED_SPLIT_SUMS = (
    "sum_sum_643db2887a01",
    "sum_sum_sum_ca662cf33758",
    "sum_sum_sum_fb3a1658dadb",
)


def _padded_dot_partials(repro: str) -> tuple[int, int, list[torch.Tensor]]:
    """What ``repro``'s split kernel stores for ``sum(grad * (x - mean))``
    on two channels of ones that end five elements into their second block,
    with a saved mean of +inf for the first channel and 0 for the second:
    the block length, an element's gradient, and each workspace as
    ``[channel, block]``."""
    port = _port(repro)
    fill = torch.zeros([], dtype=torch.bfloat16, device=DEVICE)
    mean = torch.tensor([float("inf"), 0.0], device=DEVICE)
    if repro == "sum_sum_sum_ca662cf33758":
        # [C, elems] activations and [C, splits] workspaces.
        block = port.ELEMS_PER_SPLIT
        ones = torch.ones([2, block + 5], dtype=torch.bfloat16, device=DEVICE)
        dot, _ = output_only(
            port.relu_bn_bwd_partial_sums, (ones, fill, ones, ones, mean, block)
        )
        return block, 1, [dot]
    block = port.ROWS_PER_SPLIT
    ones = torch.ones([block + 5, 2], dtype=torch.bfloat16, device=DEVICE)
    if repro == "sum_sum_sum_fb3a1658dadb":
        # Two BatchNorms on the sum of two gradients.
        dot_1, _, dot_2, _ = output_only(
            port.relu_two_bn_bwd_partial_sums,
            (ones, fill, ones, ones, ones, mean, ones, mean, block),
        )
        return block, 2, [dot_1.t(), dot_2.t()]
    dot, _ = output_only(
        port.relu_bn_bwd_partial_sums, (ones, fill, ones, ones, mean, block)
    )
    return block, 1, [dot.t()]


# CUDA only, as the tests below that carry skipIfNotCUDA: written and run
# on CUDA, not tried on XPU; onlyOn needs an XPU run first.
@skipIfNotCUDA()
@pytest.mark.parametrize("repro", PADDED_SPLIT_SUMS)
def test_a_lane_past_the_data_adds_nothing_to_a_split_sum(repro: str) -> None:
    # A channel's last block is shorter than the others, and its lanes past
    # the data load zeros. They add no term, also where the block's terms
    # are infinite: with a saved mean of +inf and no zero gradient, every
    # block of sum(grad * (x - mean)) is -inf as in the graph, where a lane
    # that added 0 * inf would make the short block's sum NaN.
    block, grad, workspaces = _padded_dot_partials(repro)
    expected = [[float("-inf")] * 2, [float(grad * block), float(grad * 5)]]
    for dot in workspaces:
        assert dot.tolist() == expected


@skipIfNotCUDA()
@pytest.mark.parametrize("repro", list(SPLITS))
def test_a_split_norm_stores_the_mean_and_m2_rounded_once(repro: str) -> None:
    spec = SPLITS[repro]
    port = _port(repro)
    x = _activation(spec.rows)
    x64 = x.to(torch.float64)
    columns = torch.ones([CHANNELS], dtype=torch.bool, device=DEVICE)
    columns[INFINITY] = False

    # Each kernel against a float64 evaluation of what it read: the combine
    # stores the mean and m2 of its partials, each rounded once.
    first = spec.first_level(port, x)
    _assert_partials("level 0", first, _block_moments(x64, spec.levels[0]), columns)
    mean, m2 = spec.combine(port, first)
    exact = _combined_moments(first, [(0, first[0].size(0))])
    _assert_correctly_rounded("combine mean", mean[columns], exact[1][0, columns])
    _assert_correctly_rounded("combine m2", m2[columns], exact[2][0, columns])

    # End to end: the float64 mean and sum of squared deviations of the
    # activation, rounded once. A constant channel has its value as the mean
    # and no m2, however large the value; one huge element leaves a finite
    # mean and an m2 past fp32's range, which rounds to infinity.
    exact_mean = x64[:, columns].mean(dim=0)
    exact_m2 = ((x64[:, columns] - exact_mean) ** 2).sum(dim=0)
    _assert_correctly_rounded("mean", mean[columns], exact_mean)
    _assert_correctly_rounded("m2", m2[columns], exact_m2)
    huge = x[0, HUGE].to(torch.float32)
    assert mean[HUGE] == huge and mean[CONSTANT] == 1000.0
    assert m2[HUGE] == 0.0 and m2[CONSTANT] == 0.0
    assert torch.isfinite(mean[HUGE_ONE]) and m2[HUGE_ONE] == float("inf")

    # A block that holds an infinity stores NaN statistics, as Inductor's
    # recurrence does (inf - inf), and so does the combine; the other blocks
    # do not.
    row = spec.rows // 2 + 1
    block = next(i for i, (lo, hi) in enumerate(spec.levels[0]) if lo < row < hi)
    others = [i for i in range(first[0].size(0)) if i != block]
    assert torch.isnan(first[0][block, INFINITY])
    assert not torch.isfinite(first[1][block, INFINITY])
    assert torch.isnan(first[2][block, INFINITY])
    for stored in first[:3]:
        assert torch.isfinite(stored[others, INFINITY]).all()
    assert torch.isnan(mean[INFINITY]) and torch.isnan(m2[INFINITY])

    # The combine takes its second moment about a pivot too: partial means
    # whose common offset is a million times their spread.
    generator = torch.Generator(device=DEVICE).manual_seed(1)
    noise = torch.randn(first[0].shape, generator=generator, device=DEVICE)
    means = (2.0**20 + noise).to(torch.float32).to(torch.float64)
    spread = torch.rand(first[0].shape, generator=generator, device=DEVICE) + 0.5
    partials = (means * first[3], means, spread.to(torch.float64), first[3])
    mean, m2 = spec.combine(port, partials)
    exact = _combined_moments(partials, [(0, first[0].size(0))])
    _assert_correctly_rounded("offset mean", mean, exact[1][0])
    _assert_correctly_rounded("offset m2", m2, exact[2][0])


@skipIfNotCUDA()
def test_the_fused_layernorm_normalizes_the_sum_it_stored() -> None:
    # var_mean_0b4143d6fc46 is one kernel where Inductor launches four
    # (PORTING.md, "Same kernels, same traffic"). It stores the bf16 sum of
    # the stream and the position embeddings in the stream's layout and
    # returns the LayerNorm of that stored sum, each row's statistics taken
    # in fp32.
    port = _port("var_mean_0b4143d6fc46")
    tokens, hidden = 48, 384  # the repro's hidden size
    constant, rounded, infinite, huge, huge_one = 5, 6, 7, 8, 9
    generator = torch.Generator(device=DEVICE).manual_seed(hidden)
    z = torch.randn([tokens, hidden], generator=generator, device=DEVICE)
    # Rows that are centered, ReLU outputs, a coarse grid and an offset of
    # 30 standard deviations.
    family = torch.arange(tokens, device=DEVICE)[:, None] % 4
    stream = torch.where(
        family == 0,
        z,
        torch.where(
            family == 1,
            torch.relu(z),
            torch.where(family == 2, 3.0 + 0.1 * z, z + 30.0),
        ),
    )
    positions = 0.25 * torch.randn([tokens, hidden], generator=generator, device=DEVICE)
    stream[constant], positions[constant] = 1000.0, 0.0
    # fp32 sums of 1 to 1 + 3 * 2**-10, which the bf16 store rounds to 1.
    stream[rounded] = 1.0
    positions[rounded] = (torch.arange(hidden, device=DEVICE) % 4) * 2.0**-10
    stream[infinite, 13] = float("inf")
    # 384 values of 2**120 overflow an fp32 sum.
    stream[huge], positions[huge] = 2.0**120, 0.0
    stream[huge_one, 21] = 1e25
    stream, positions = stream.to(torch.bfloat16), positions.to(torch.bfloat16)
    weight = 1.0 + 0.25 * torch.randn([hidden], generator=generator, device=DEVICE)
    bias = 0.5 * torch.randn([hidden], generator=generator, device=DEVICE)
    weight, bias = weight.to(torch.bfloat16), bias.to(torch.bfloat16)

    # The stream as the repro hands it over: a [1, T, C] view of [1, C, T].
    stream_ct = stream.t().contiguous().view(1, hidden, tokens)
    shape = [tokens, hidden]
    summed, *normalized = port.forward(
        [positions, stream_ct.permute(0, 2, 1), weight, bias, [1, *shape], *[shape] * 3]
    )
    expected_sum = (stream.float() + positions.float()).to(torch.bfloat16)
    assert summed.shape == (1, tokens, hidden)
    assert summed.stride() == (tokens * hidden, 1, tokens)
    assert torch.equal(summed[0], expected_sum)
    assert torch.equal(expected_sum[rounded], torch.ones_like(expected_sum[rounded]))
    # Three views of one contiguous [T, C] buffer.
    assert len(normalized) == 3
    out = normalized[0]
    for view in normalized:
        assert view.dtype == torch.bfloat16 and view.shape == (tokens, hidden)
        assert view.stride() == (hidden, 1) and view.data_ptr() == out.data_ptr()

    # A row of one stored value is its own mean and has no variance: the
    # bias. So are the row whose fp32 sums differ before the store, which a
    # LayerNorm of the unrounded sum would scale by 2**-10 * rstd, and the
    # row of 2**120, whose mean eager's var_mean keeps finite. One 1e25
    # among ordinary values overflows the fp32 sum of squares, as in eager:
    # rstd is 0. An infinity leaves a row of NaN.
    for row in (constant, rounded, huge, huge_one):
        assert torch.equal(out[row], bias), row
    assert torch.isnan(out[infinite]).all()

    # The other rows: the graph's LayerNorm of the stored sum in float64,
    # eps the fp32 constant it is in the graph. Every element is within the
    # anchored gate's allowance of it, a bf16 unit in the last place or 1e-5
    # of the largest output (the fp32 mean of a row at an offset of 30 is
    # up to 1e-6 from the float64 one, more than a bf16 unit of an output
    # near zero), and nearly all are its rounding: the kernel's fp32
    # statistics, rsqrt and affine move an element that lies within their
    # error of a rounding boundary, 5 of the 16512 on either backend at the
    # default configs on a GB300.
    ordinary = torch.ones([tokens], dtype=torch.bool, device=DEVICE)
    ordinary[[constant, rounded, infinite, huge, huge_one]] = False
    x = expected_sum[ordinary].to(torch.float64)
    centered = x - x.mean(dim=-1, keepdim=True)
    var = (centered * centered).mean(dim=-1, keepdim=True)
    exact = centered * torch.rsqrt(var + _f32(1e-5)) * weight.double() + bias.double()
    error = (out[ordinary].double() - exact).abs()
    floor = 1e-5 * max(exact.abs().max().item(), 1.0)
    unit = _common().ulp_of(torch.bfloat16, exact.abs())
    assert bool(((error <= unit) | (error <= floor)).all())
    moved = out[ordinary] != exact.to(torch.bfloat16)
    assert int(moved.sum()) <= 64, int(moved.sum())

    # Rows whose mean is below 2**-117, where a quotient scaled down by the
    # kernel's 2**-9 would be subnormal and lose its last bits: 384 values
    # of 2**-126 with one a bf16 step higher, under a weight of 2**126. The
    # 383 other channels are 2**-133 / 384 below the mean, -0.0064 in the
    # output (0 if the mean were 2**-126), and the one is 2.46.
    step = torch.arange(tokens, device=DEVICE)
    tiny = torch.full([tokens, hidden], 2.0**-126, device=DEVICE)
    tiny[step, step] += 2.0**-133
    tiny = tiny.to(torch.bfloat16)
    nothing = torch.zeros_like(tiny)
    weight = torch.full_like(weight, 2.0**126)
    stream_ct = tiny.t().contiguous().view(1, hidden, tokens)
    summed, out, *_ = port.forward(
        [
            nothing,
            stream_ct.permute(0, 2, 1),
            weight,
            nothing[0],
            [1, *shape],
            *[shape] * 3,
        ]
    )
    assert torch.equal(summed[0], tiny)
    x = tiny.to(torch.float64)
    centered = x - x.mean(dim=-1, keepdim=True)
    var = (centered * centered).mean(dim=-1, keepdim=True)
    exact = centered * torch.rsqrt(var + _f32(1e-5)) * weight.double()
    assert exact[0, 1].item() == pytest.approx(-0.006434, rel=1e-3)
    assert exact[0, 0].item() == pytest.approx(2.4642, rel=1e-3)
    error = (out.double() - exact).abs()
    assert bool((error <= _common().ulp_of(torch.bfloat16, exact.abs())).all())


def _row_statistics(
    spec: _LayerNorm,
    port: types.ModuleType,
    x: torch.Tensor,
    residual: torch.Tensor,
    finite: torch.Tensor,
) -> _RowStatistics:
    """Run a LayerNorm port's ``forward`` and check what it returns of each
    row in ``finite`` against the float64 statistics of the fp32 sum that it
    stored, the graph's math with eps as its fp32 constant, rounded once."""
    summed, rstd, mean, normalized = spec.forward_statistics(port, x, residual)
    sums = summed[finite]
    exact_mean, _, exact_rstd = _statistics_of(sums.to(torch.float64).t(), spec.eps)
    _assert_correctly_rounded("rstd", rstd[finite], exact_rstd)
    if mean is not None:
        _assert_correctly_rounded("mean", mean[finite], exact_mean)
    else:
        # `(sum - mean) * rstd` are fp32 statements of the kernel, as of
        # Inductor's: the correctly rounded mean and the rstd above give
        # every element.
        assert normalized is not None
        centered = sums - exact_mean.to(torch.float32)[:, None]
        expected = centered * rstd[finite][:, None]
        assert torch.equal(normalized[finite], expected), "mean"
    return summed, rstd, mean, normalized


@skipIfNotCUDA()
@pytest.mark.parametrize("repro", list(LAYERNORMS))
def test_a_looped_layernorm_returns_its_rows_statistics_rounded_once(
    repro: str,
) -> None:
    # forward() end to end. A row of the LayerNorm is a channel of the test
    # activation, handed over as two halves, which bf16 and fp32 hold
    # exactly: the sum is the activation. A row that holds an infinity gets
    # NaN statistics.
    spec = LAYERNORMS[repro]
    port = _layernorm_port(repro)
    half = (_activation(spec.hidden) * 0.5).t().contiguous()
    finite = torch.ones([CHANNELS], dtype=torch.bool, device=DEVICE)
    finite[INFINITY] = False
    _, rstd, mean, normalized = _row_statistics(
        spec, port, half, half.to(torch.float32), finite
    )
    lost = normalized if mean is None else mean
    assert lost is not None
    assert torch.isnan(rstd[INFINITY]) and torch.isnan(lost[INFINITY]).all()


@skipIfNotCUDA()
@pytest.mark.parametrize("repro", list(LAYERNORMS))
def test_a_looped_layernorm_takes_its_moments_about_a_pivot(repro: str) -> None:
    # Rows whose offset is a million times their spread: sums of the values
    # and of their squares would lose the variance. They are the fp32 input,
    # beside a bf16 input of zeros, so that the sum is the fp32 input. And an
    # infinity in a row's first element, the pivot, reaches the statistics as
    # NaN like any other.
    spec = LAYERNORMS[repro]
    port = _layernorm_port(repro)
    generator = torch.Generator(device=DEVICE).manual_seed(spec.hidden)
    z = torch.randn([CHANNELS, spec.hidden], generator=generator, device=DEVICE)
    residual = (2.0**20 + z).to(torch.float32)
    residual[INFINITY, 0] = float("-inf")
    x = torch.zeros_like(residual, dtype=torch.bfloat16)
    finite = torch.ones([CHANNELS], dtype=torch.bool, device=DEVICE)
    finite[INFINITY] = False
    summed, rstd, _, _ = _row_statistics(spec, port, x, residual, finite)
    assert torch.equal(summed, residual)
    assert torch.isnan(rstd[INFINITY])


# What ``forward`` of the fp32 LayerNorm port may lose on the test rows: the
# mean |error| in fp32 ulps, over the ordinary rows, of the mean and of rstd
# against the float64 statistics of the fp32 sum the port stored. They are an
# fp32 sum of 1872 elements, a correctly rounded division, the fp32 sums of
# the deviations and of their squares and the GPU's fp32 rsqrt, and the
# order of the adds is the config's. On a GB300 the mean reads 0.28 and rstd
# 0.47 on Triton (a row a program, a tree over its lanes), and 0.79 and 0.90
# at CuTe's default config: the sparse ReLU rows read 2.7 and 1.7 there, the
# other families 0.25 to 0.43 and 0.33 to 1.2.
FP32_LAYERNORM_BOUNDS = (0.5, 0.75)
CUTE_FP32_LAYERNORM_BOUNDS = (1.2, 1.5)


@skipIfNotCUDA()
def test_the_dropout_layernorm_takes_its_rows_statistics_in_fp32() -> None:
    # forward() end to end, on the rows of the looped LayerNorm's test: behind
    # the dropout the sum is the activation times 0.5 where it drops and
    # times 1.0556 where it keeps. The statistics are the graph's two
    # reductions in fp32, as Inductor's persistent kernels take them: within
    # fp32's rounding of the float64 statistics of the sum.
    spec = FP32_LAYERNORM_SPEC
    port = _layernorm_port(FP32_LAYERNORM)
    half = (_activation(spec.hidden) * 0.5).t().contiguous()
    summed, rstd, mean, normalized = spec.forward_statistics(
        port, half, half.to(torch.float32)
    )
    assert mean is not None and normalized is not None
    assert mean.dtype == rstd.dtype == torch.float32
    ordinary = _ordinary_channels()
    exact_mean, _, exact_rstd = _statistics_of(
        summed[ordinary].to(torch.float64).t(), spec.eps
    )
    mean_bound, rstd_bound = (
        CUTE_FP32_LAYERNORM_BOUNDS
        if _get_backend() == "cute"
        else FP32_LAYERNORM_BOUNDS
    )
    nonzero = exact_mean != 0
    errors = _ulp_errors(mean[ordinary][nonzero], exact_mean[nonzero])
    assert errors.abs().mean().item() <= mean_bound
    assert _ulp_errors(rstd[ordinary], exact_rstd).abs().mean().item() <= rstd_bound
    # A row that holds an infinity gets NaN statistics, kept or dropped (the
    # fp32 half of the sum holds it too): the deviations from an infinite
    # first mean are not numbers. A squared deviation of 1e25 overflows fp32:
    # such a row has a finite mean, an infinite variance and a zero rstd.
    assert torch.isnan(mean[INFINITY]) and torch.isnan(rstd[INFINITY])
    assert torch.isnan(normalized[INFINITY]).all()
    assert torch.isfinite(mean[HUGE_ONE]) and rstd[HUGE_ONE] == 0


@skipIfNotCUDA()
def test_the_dropout_layernorm_centers_rows_of_one_and_of_two_values() -> None:
    # Rows of one fp32 value each, of 24 significant bits and of magnitudes
    # from 2**-10 to 2**20, as the fp32 input beside a bf16 input of zeros
    # (the sum is the fp32 input, with or without the dropout). The fp32 sum
    # of 1872 such values is no fp32 number, so their first mean is an ulp or
    # two off the value; the mean of the deviations brings it back. The row's
    # mean is its value, its variance 0 and the LayerNorm output the bias
    # (here 0), as eager's and Inductor's recurrences return them: a mean an
    # ulp off would leave the output at 316 times that ulp (0.02 at 1024).
    spec = FP32_LAYERNORM_SPEC
    port = _layernorm_port(FP32_LAYERNORM)
    generator = torch.Generator(device=DEVICE).manual_seed(spec.hidden)
    mantissa = 1.0 + torch.rand([CHANNELS], generator=generator, device=DEVICE)
    exponent = torch.arange(CHANNELS, device=DEVICE) % 31 - 10
    value = torch.ldexp(mantissa, exponent).to(torch.float32)
    value[::2] = -value[::2]
    value[0] = 1024.0 - 2.0**-14
    residual = value[:, None].expand(CHANNELS, spec.hidden).contiguous()
    x = torch.zeros_like(residual, dtype=torch.bfloat16)
    stream = [8, CHANNELS // 8, spec.hidden]
    torch.manual_seed(spec.hidden)
    _, _, summed, mean, rstd, normalized = port.forward(
        [
            x,
            residual.view(stream),
            *_affine(spec.hidden),
            stream,
            stream,
            [CHANNELS, spec.hidden],
        ]
    )
    eps = _f32(spec.eps)
    # Rows of two adjacent fp32 values in turn: their mean lies halfway, the
    # deviations are half an ulp, and a variance about the mean rounded to
    # either value would be twice the row's (rstd 87 for 119 at 2**17).
    step = torch.nextafter(value, 2.0 * value) - value
    turn = (torch.arange(spec.hidden, device=DEVICE) % 2).to(torch.float32)
    adjacent = value[:, None] + step[:, None] * turn[None, :]

    def centered(rows: torch.Tensor, outputs: tuple[torch.Tensor, ...]) -> None:
        summed, mean, rstd, normalized = (
            t.reshape(CHANNELS, -1).squeeze(1) for t in outputs
        )
        assert torch.equal(summed, rows)
        # The mean is the row's float64 mean rounded once, and rstd that of
        # its float64 variance, within the GPU's fp32 rsqrt.
        exact_mean, exact_var, _ = _statistics_of(rows.to(torch.float64).t(), eps)
        _assert_correctly_rounded("mean", mean, exact_mean)
        exact_rstd = torch.rsqrt(exact_var + eps)
        assert (_ulp_errors(rstd, exact_rstd).abs() <= 2).all()
        # The LayerNorm output (weight 1, bias 0): the fp32 statements on
        # the mean and rstd the kernel returned.
        expected = (rows - mean[:, None]) * rstd[:, None]
        assert torch.equal(normalized, expected.to(normalized.dtype))

    assert torch.equal(mean.reshape(CHANNELS), value)
    assert (normalized == 0).all()
    centered(residual, (summed, mean, rstd, normalized))
    outputs = port.forward(
        [
            x,
            adjacent.view(stream),
            *_affine(spec.hidden),
            stream,
            stream,
            [CHANNELS, spec.hidden],
        ]
    )
    centered(adjacent, outputs[2:])
    if _get_backend() == "cute":
        # One thread a row: it adds the row's 1872 values in a few chains, and
        # the first mean is tens of ulps off, where the default config's is
        # one or two. The deviations from it are still exact.
        seeds = torch.zeros([2], dtype=torch.int64, device=DEVICE)
        for rows in (residual, adjacent):
            outputs = output_only(
                port.dropout_residual_add_layernorm,
                (x, seeds, rows, *_affine(spec.hidden), 0),
                block_sizes=[256],
                num_threads=[256, 1],
            )
            centered(rows, outputs[1:])


def _looped_batchnorm(
    x: torch.Tensor, columns: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the kernel of var_mean_0c1c9fc832f4 on a ``[count, channels]``
    activation as 5 images, with block sizes of 64 for its two loops over a
    channel's elements, and check the statistics it returns and stores for
    ``columns`` against the float64 statistics of the activation, rounded
    once; returns the mean and rstd."""
    repro = "var_mean_0c1c9fc832f4"
    spec, port = LOOPED_BATCHNORMS[repro], _port(repro)
    count, channels = x.shape
    images = x.view(5, count // 5, channels).permute(0, 2, 1).contiguous()
    running_mean, running_var = _running_statistics(channels)
    old_mean = running_mean.to(torch.float64)[columns]
    old_var = running_var.to(torch.float64)[columns]
    scalars = (port.EPS, port.MOMENTUM, port.KEEP, port.UNBIAS)
    mean, rstd, _ = output_only(
        port.bn_shortcut_add_relu,
        (
            images,
            torch.zeros_like(images),
            running_mean,
            running_var,
            *_affine(channels),
            *scalars,
        ),
        block_sizes=[16, 64, 64],
    )
    exact_mean, exact_var, exact_rstd = _statistics_of(
        x.to(torch.float64)[:, columns], spec.eps
    )
    unbias, momentum, keep = _f32(spec.unbias), _f32(MOMENTUM), _f32(KEEP)
    _assert_correctly_rounded("mean", mean[columns], exact_mean)
    _assert_correctly_rounded("rstd", rstd[columns], exact_rstd)
    _assert_correctly_rounded(
        "running_var",
        running_var[columns],
        exact_var * unbias * momentum + old_var * keep,
    )
    _assert_correctly_rounded(
        "running_mean",
        running_mean[columns],
        mean[columns].to(torch.float64) * momentum + old_mean * keep,
    )
    return mean, rstd


@skipIfNotCUDA()
def test_the_looped_batchnorm_stores_the_statistics_of_what_it_read() -> None:
    # 5 images of 767 elements per channel: 3835 elements, 59 blocks of 64
    # and 59 more. A channel that holds an infinity gets NaN statistics;
    # finite values never do, as in the split ports.
    x = _activation(5 * 767)
    columns = torch.ones([CHANNELS], dtype=torch.bool, device=DEVICE)
    columns[INFINITY] = False
    mean, rstd = _looped_batchnorm(x, columns)
    assert torch.isnan(mean[INFINITY]) and torch.isnan(rstd[INFINITY])
    huge = x[0, HUGE].to(torch.float32)
    assert mean[HUGE] == huge and mean[CONSTANT] == 1000.0
    assert rstd[HUGE] == rstd[CONSTANT] and torch.isfinite(rstd[CONSTANT])
    assert torch.isfinite(mean[HUGE_ONE]) and rstd[HUGE_ONE] > 0


@skipIfNotCUDA()
def test_the_looped_batchnorm_takes_its_moments_about_a_pivot() -> None:
    # An fp32 activation whose offset is a million times its spread, and an
    # infinity in a channel's first element, the pivot.
    channels = 64
    generator = torch.Generator(device=DEVICE).manual_seed(5 * 767)
    z = torch.randn([5 * 767, channels], generator=generator, device=DEVICE)
    x = (2.0**20 + z).to(torch.float32)
    x[0, INFINITY] = float("-inf")
    columns = torch.ones([channels], dtype=torch.bool, device=DEVICE)
    columns[INFINITY] = False
    mean, rstd = _looped_batchnorm(x, columns)
    assert torch.isnan(mean[INFINITY]) and torch.isnan(rstd[INFINITY])


def _block_sums(values: torch.Tensor, block: int) -> torch.Tensor:
    """float64 sums of each ``block`` consecutive elements of every row of
    the float64 ``[channels, elems]`` ``values``, the last block partial:
    ``[channels, splits]``."""
    bounds = _bounds(values.size(1), block)
    return torch.stack([values[:, lo:hi].sum(dim=1) for lo, hi in bounds], dim=1)


# The port whose split kernels sum their blocks in fp64 accumulators
# (PORTING.md, "Long split sums").
LONG_SPLIT_SUM = "sum_sum_sum_ca662cf33758"


def _long_split_block_sums(
    config: dict,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """What the split kernels of ``LONG_SPLIT_SUM`` store in their three
    workspaces at ``config`` and the float64 sums of their blocks' terms, by
    the name of the sum: two blocks of 55797 elements and one of 1000 per
    channel, of a ReLU backward (the gradient is zero where
    ``relu_out <= 0``) whose gradient and centered input have means of 0,
    0.5 and 2 standard deviations."""
    port = _port(LONG_SPLIT_SUM)
    channels, block = 12, port.ELEMS_PER_SPLIT
    elems = 2 * block + 1000
    generator = torch.Generator(device=DEVICE).manual_seed(block)

    def randn() -> torch.Tensor:
        return torch.randn([channels, elems], generator=generator, device=DEVICE)

    offset = torch.tensor([0.0, 0.5, 2.0], device=DEVICE).repeat(channels // 3)
    relu_out = randn().to(torch.bfloat16)
    fill = torch.zeros([], dtype=torch.bfloat16, device=DEVICE)
    grad_out = (offset[:, None] + randn()).to(torch.bfloat16)
    saved_mean = torch.randn([channels], generator=generator, device=DEVICE)
    bn_input = (saved_mean[:, None] + offset[:, None] + randn()).to(torch.bfloat16)
    grad_input = (offset[:, None] + randn()).to(torch.bfloat16)
    dot_partial, grad_partial = output_only(
        port.relu_bn_bwd_partial_sums,
        (relu_out, fill, grad_out, bn_input, saved_mean, block),
        **config,
    )
    partial = output_only(port.grad_input_partial_sums, (grad_input, block), **config)
    # The fp32 terms the kernels add, summed in float64.
    grad = torch.where(relu_out.float() <= 0.0, fill.float(), grad_out.float())
    terms = grad * (bn_input.float() - saved_mean[:, None])
    return {
        "sum(grad * (x - mean))": (
            dot_partial,
            _block_sums(terms.to(torch.float64), block),
        ),
        "sum(grad)": (grad_partial, _block_sums(grad.to(torch.float64), block)),
        "sum(grad_input)": (
            partial,
            _block_sums(grad_input.to(torch.float64), block),
        ),
    }


# The configs of the test below. At its shapes the default config gives
# every lane of the element block an accumulator: on CuTe 16 lanes with a
# thread each, on Triton thousands of lanes per step.
# `folded` has four lanes per CuTe thread: each thread adds its lanes to one
# accumulator and 16 threads' accumulators are summed across threads after
# the loop (64 accumulators per cell on Triton, which ignores num_threads).
# `in_order` adds a block's terms one by one to a single accumulator per
# cell: one element per step and, on CuTe, one thread per cell.
_LONG_SPLIT_CONFIGS = {
    "default": {},
    "folded": {"block_sizes": [64, 4, 4], "num_threads": [16, 4, 4]},
    "in_order": {"block_sizes": [1, 4, 4]},
}


@skipIfNotCUDA()
@pytest.mark.parametrize("layout", list(_LONG_SPLIT_CONFIGS))
def test_the_long_split_blocks_sum_to_their_float64_sums_rounded_once(
    layout: str,
) -> None:
    # Blocks of tens of thousands of terms that are not centered. Whatever
    # order a config adds them in, the fp64 accumulators round at 2**-53 of
    # the partial sums and hold each block's sum within that of its
    # correctly rounded fp32 value. fp32 accumulators would not: one per
    # block that adds each step's sum is off by up to 39 ulps (Triton) and
    # 477 (CuTe) at the default config and by 640 with one element per step;
    # one per lane of the element block, summed after the loop, by 33 and
    # 137 at the default config and by about 600 with one element per step.
    blocks = _long_split_block_sums(_LONG_SPLIT_CONFIGS[layout])
    for what, (cells, exact) in blocks.items():
        assert cells.shape == exact.shape, what
        _assert_correctly_rounded(what, cells, exact)
