"""CPU coverage for the cluster exchange of an integer reduction.  A count of
the valid elements beside an fp32 sum takes the cluster split with the sum,
each through an exchange of its own type, and so do an int64 maximum and
minimum, and a flag, which is an int32 ``or``.  Both emitters of a cluster
reduce accept the types: the rolled row
reduction and the strided lane reduce of a tiled inner loop.  Each render is
also assembled offline, which shows the device half: a remote store of four
or eight bytes into a receive buffer of that alignment, behind an mbarrier that
expects as many bytes a slot."""

from __future__ import annotations

import functools
import re
from typing import TYPE_CHECKING

import pytest
import torch

pytest.importorskip("cutlass")

import cutlass

import helion
from helion._compiler.cute.reduce_helpers import _cluster_exchange_slot_bytes
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_offline import compile_offline
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

# One warp-group of 128 threads on each of two CTAs: 4 warps x 2 CTAs.
THREADS = 128
CLUSTER = 2
SLOTS = (THREADS // 32) * CLUSTER
ROWS = 2
COLUMNS = 4096

INT64_MIN = torch.iinfo(torch.int64).min
INT64_MAX = torch.iinfo(torch.int64).max

# A full-row reduction in one row tile: the rolled emitter.
ROLLED = helion.Config(
    block_sizes=[1],
    num_threads=[1, THREADS],
    reduction_loops=[1024],
    cute_cluster_n=CLUSTER,
)
# A reduction over a tiled inner loop whose threads own strided lanes: the
# lane reduce.
STRIDED = helion.Config(
    block_sizes=[1, COLUMNS],
    num_threads=[0, THREADS],
    cute_vector_widths=[1, 8],
    cute_lane_layouts=["blocked", "strided"],
    cute_cluster_n=CLUSTER,
)


def _masked_sum_and_count(
    values: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, columns = values.shape
    total = torch.empty([rows], dtype=torch.float32, device=values.device)
    count = torch.empty([rows], dtype=torch.int64, device=values.device)
    for row in hl.tile(rows):
        valid = labels[row, :] != -100
        total[row] = torch.sum(torch.where(valid, values[row, :], 0.0), dim=-1)
        count[row] = torch.sum(valid.to(torch.int64), dim=-1)
    return total, count


def _row_extremes(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, columns = values.shape
    high = torch.empty([rows], dtype=torch.int64, device=values.device)
    low = torch.empty([rows], dtype=torch.int64, device=values.device)
    for row in hl.tile(rows):
        high[row] = torch.amax(values[row, :], dim=-1)
        low[row] = torch.amin(values[row, :], dim=-1)
    return high, low


def _flag_and_product(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, columns = values.shape
    flag = torch.empty([rows], dtype=torch.bool, device=values.device)
    product = torch.empty([rows], dtype=torch.float32, device=values.device)
    for row in hl.tile(rows):
        flag[row] = torch.any(values[row, :] > 1, dim=-1)
        product[row] = torch.prod(values[row, :], dim=-1)
    return flag, product


def _tiled_flag(values: torch.Tensor) -> torch.Tensor:
    rows, columns = values.shape
    out = torch.empty([rows], dtype=torch.bool, device=values.device)
    for row in hl.tile(rows, block_size=hl.register_block_size(rows)):
        flag = hl.full([row], False, dtype=torch.bool)
        for column in hl.tile(columns, block_size=hl.register_block_size(columns)):
            flag = flag | (values[row, column] > 1).any(dim=1)
        out[row] = flag
    return out


def _tiled_count(values: torch.Tensor) -> torch.Tensor:
    rows, columns = values.shape
    count = torch.empty([rows], dtype=torch.int64, device=values.device)
    for row in hl.tile(rows, block_size=hl.register_block_size(rows)):
        total = hl.zeros([row], dtype=torch.int64)
        for column in hl.tile(columns, block_size=hl.register_block_size(columns)):
            total = total + (values[row, column] != 0).to(torch.int64).sum(dim=1)
        count[row] = total
    return count


def _double_sum(values: torch.Tensor) -> torch.Tensor:
    rows, columns = values.shape
    out = torch.empty([rows], dtype=torch.float64, device=values.device)
    for row in hl.tile(rows):
        out[row] = torch.sum(values[row, :].to(torch.float64), dim=-1)
    return out


def _tiled_double_sum(values: torch.Tensor) -> torch.Tensor:
    rows, columns = values.shape
    out = torch.empty([rows], dtype=torch.float64, device=values.device)
    for row in hl.tile(rows, block_size=hl.register_block_size(rows)):
        total = hl.zeros([row], dtype=torch.float64)
        for column in hl.tile(columns, block_size=hl.register_block_size(columns)):
            total = total + values[row, column].to(torch.float64).sum(dim=1)
        out[row] = total
    return out


SUM_AND_COUNT_INPUTS = (torch.float32, torch.int64)

# Name -> (kernel body, input dtypes, config, the kernel's index type: None
# for the one chosen by the inputs, which is Int32 at this size).
CASES = {
    "sum_and_count": (_masked_sum_and_count, SUM_AND_COUNT_INPUTS, ROLLED, None),
    "extremes": (_row_extremes, (torch.int64,), ROLLED, None),
    "tiled_count": (_tiled_count, (torch.float32,), STRIDED, None),
    "flag_and_product": (_flag_and_product, (torch.float32,), ROLLED, None),
    "tiled_flag": (_tiled_flag, (torch.float32,), STRIDED, None),
    "double_sum": (_double_sum, (torch.float32,), ROLLED, None),
    "tiled_double_sum": (_tiled_double_sum, (torch.float32,), STRIDED, None),
    "sum_and_count_index64": (
        _masked_sum_and_count,
        SUM_AND_COUNT_INPUTS,
        ROLLED,
        torch.int64,
    ),
    "tiled_count_index64": (_tiled_count, (torch.float32,), STRIDED, torch.int64),
}


@functools.cache
def _rendered(
    case: str, budget: int = 232448
) -> tuple[BoundKernel[object], tuple[torch.Tensor, ...], str]:
    """One bind and render of ``case`` for the module."""
    fn, dtypes, config, index_dtype = CASES[case]
    kernel = helion.kernel(
        fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=index_dtype,
    )
    args = tuple(torch.empty((ROWS, COLUMNS), dtype=dtype) for dtype in dtypes)
    with cpu_render_target(reduction_smem_budget_bytes=budget):
        bound = cpu_bind(kernel, args)
        source = bound.to_code(bound.config_spec.normalized_config(config))
    return bound, args, source


def _exchanges(source: str) -> list[str]:
    """The statements of ``source`` that run a cluster exchange."""
    return [
        line.strip()
        for line in source.splitlines()
        if "= _cute_grouped_reduce_cluster(" in line
    ]


def test_int64_count_is_exchanged_beside_the_fp32_sum() -> None:
    _, _, source = _rendered("sum_and_count")
    assert f"_helion_cute_cluster_shape = (1, {CLUSTER}, 1)" in source
    # A receive buffer per reduction, in the accumulator's own type.
    assert f"cute.arch.alloc_smem(cutlass.Float32, {SLOTS})" in source
    assert f"cute.arch.alloc_smem(cutlass.Int64, {SLOTS})" in source
    calls = _exchanges(source)
    assert len(calls) == 2
    assert all(call.startswith("looped_reduce_result") for call in calls)
    assert sum("'sum', cutlass.Float32(0)," in call for call in calls) == 1
    assert sum("'sum', cutlass.Int64(0)," in call for call in calls) == 1
    assert all(f"cluster_n={CLUSTER})" in call for call in calls)


def test_int64_maximum_and_minimum_are_exchanged() -> None:
    _, _, source = _rendered("extremes")
    assert source.count(f"cute.arch.alloc_smem(cutlass.Int64, {SLOTS})") == 2
    calls = _exchanges(source)
    assert len(calls) == 2
    # Each folds from the identity of its own type.
    assert sum(f"'max', cutlass.Int64({INT64_MIN})," in call for call in calls) == 1
    assert sum(f"'min', cutlass.Int64({INT64_MAX})," in call for call in calls) == 1
    assert all(f"cluster_n={CLUSTER})" in call for call in calls)


def test_cluster_capacity_includes_the_barrier() -> None:
    required = SLOTS * 8 + 8
    with pytest.raises(helion.exc.BackendUnsupported, match="shared-memory budget"):
        _rendered("tiled_count", required - 1)
    assert len(_exchanges(_rendered("tiled_count", required)[2])) == 1


def test_the_lane_reduce_exchanges_an_int64_count() -> None:
    """The strided lane reduce has its own cluster combine, with its own
    check of the accumulator: the count takes it as the rolled one does."""
    _, _, source = _rendered("tiled_count")
    assert f"_helion_cute_cluster_shape = (1, {CLUSTER}, 1)" in source
    assert f"cute.arch.alloc_smem(cutlass.Int64, {SLOTS})" in source
    (call,) = _exchanges(source)
    assert call.startswith("strided_reduce_result = _cute_grouped_reduce_cluster(")
    assert "'sum', cutlass.Int64(0), strided_lane," in call
    assert call.endswith(f"group_span={THREADS}, cluster_n={CLUSTER})")


@pytest.mark.parametrize("case", ["double_sum", "tiled_double_sum"])
def test_fp64_accumulator_is_still_refused(case: str) -> None:
    """Both emitters refuse an accumulator the exchange has no remote store
    for."""
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match="fp32, int32 or int64 reduction accumulator",
    ):
        _rendered(case)


def test_exchange_slot_bytes_follow_the_partial_type() -> None:
    assert _cluster_exchange_slot_bytes(cutlass.Float32) == 4
    assert _cluster_exchange_slot_bytes(cutlass.Int32) == 4
    assert _cluster_exchange_slot_bytes(cutlass.Int64) == 8
    with pytest.raises(TypeError):
        _cluster_exchange_slot_bytes(cutlass.Float64)


# What the assembler is given for one exchange, by the suffix of its remote
# store: the bytes of a partial, which are a receive slot's size, divide its
# alignment and are what the store adds to the transaction count.
PARTIAL_BYTES = {"f32": 4, "s32": 4, "s64": 8}
REMOTE_STORE = re.compile(
    r"st\.async\.shared::cluster\.mbarrier::complete_tx::bytes\.(\w+) "
)
# The byte count is an immediate or a register holding a constant.
EXPECT_TX = re.compile(r"mbarrier\.arrive\.expect_tx\.shared\.b64 [^;]*, (%r\d+|\d+);")
SHARED_BUFFER = re.compile(r"\.shared \.align (\d+) \.b8 \w+\[(\d+)\];")
# A remote address: destination, local address, peer rank.
REMOTE_ADDRESS = re.compile(r"mapa\.shared::cluster\.u32 (%\w+), (%\w+), (%\w+);")


def _expected_tx_bytes(ptx: str) -> list[int]:
    """The transaction bytes each mbarrier arrival of ``ptx`` expects, in
    program order."""
    counts = []
    for arrival in EXPECT_TX.finditer(ptx):
        count = arrival.group(1)
        if not count.isdigit():
            # The register is written once, unguarded, with a constant.
            ((guard, opcode, count),) = re.findall(
                rf"^\s*(@!?%p\d+\s+)?(\S+)\s+{count},\s*([^;]+);",
                ptx,
                flags=re.MULTILINE,
            )
            assert not guard and opcode.startswith("mov.")
        counts.append(int(count))
    return counts


def _check_assembled_exchanges(ptx: str, partials: list[str]) -> None:
    """``ptx`` holds one exchange per entry of ``partials``, each in its
    partial's type."""
    # One remote store an exchange, in program order.
    stores = REMOTE_STORE.findall(ptx)
    assert sorted(stores) == sorted(partials)
    # An exchange arrives at its mbarrier before it stores: the byte counts
    # are in the order of the stores.
    assert _expected_tx_bytes(ptx) == [SLOTS * PARTIAL_BYTES[kind] for kind in stores]
    # A receive buffer an exchange, sized and aligned for its partials.
    buffers = [(int(align), int(size)) for align, size in SHARED_BUFFER.findall(ptx)]
    widths = [PARTIAL_BYTES[kind] for kind in partials]
    for width in set(widths):
        aligns = [align for align, size in buffers if size == SLOTS * width]
        assert len(aligns) == widths.count(width)
        assert all(align % width == 0 for align in aligns)
    # A store maps its buffer and its mbarrier to the peer, whose rank is a
    # 32-bit operand (``%r``; a 64-bit register is ``%rd``).
    ranks = [rank for _, _, rank in REMOTE_ADDRESS.findall(ptx)]
    assert len(ranks) == 2 * len(partials)
    assert all(re.fullmatch(r"%r\d+", rank) for rank in ranks)


@pytest.mark.parametrize(
    ("case", "partials"),
    [
        ("sum_and_count", ["f32", "s64"]),
        ("extremes", ["s64", "s64"]),
        ("tiled_count", ["s64"]),
        ("flag_and_product", ["s32", "f32"]),
        ("tiled_flag", ["s32"]),
    ],
)
def test_the_exchange_assembles_in_the_partial_type(
    case: str, partials: list[str], tmp_path: Path
) -> None:
    """The renders above say which helper is called; what the helper lowers
    to would otherwise show only on a device.  Compiled the way a launch
    compiles it, offline, every exchange stores its partials remotely in
    their own type, and its mbarrier expects exactly the bytes those stores
    complete: a count that expected four bytes a slot would release the
    wait after half of the partials had arrived."""
    bound, args, source = _rendered(case)
    ptx = compile_offline(bound, args, source, tmp_path).ptx
    _check_assembled_exchanges(ptx, partials)


@pytest.mark.parametrize(
    ("case", "lane", "partials"),
    [
        ("sum_and_count_index64", "looped_reduce_lane", ["f32", "s64"]),
        ("tiled_count_index64", "strided_lane", ["s64"]),
    ],
)
def test_the_exchange_assembles_with_a_64_bit_lane(
    case: str, lane: str, partials: list[str], tmp_path: Path
) -> None:
    """Both emitters hand the exchange its lane in the kernel's index type,
    which is 64-bit for inputs past Int32 or by ``index_dtype``, and the
    exchange uses the lane as the peer rank of its remote stores, a 32-bit
    operand: it assembles as it does with a 32-bit lane."""
    bound, args, source = _rendered(case)
    assert f"{lane} = cutlass.Int64(" in source
    ptx = compile_offline(bound, args, source, tmp_path).ptx
    _check_assembled_exchanges(ptx, partials)
