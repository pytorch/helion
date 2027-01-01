"""A scanned row whose threads hold runs of packets (``cute/packet_scans.py``)."""

from __future__ import annotations

import ast
import functools
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.packet_scans import PacketScanRow
from helion._compiler.cute.packet_scans import expand_packet_scans
from helion._compiler.cute.packet_scans import plan_packet_scan
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion._compiler.cute.packet_scans import PacketScanPlan
    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


def _total(x: torch.Tensor, out: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        out[r, :] = torch.cumsum(x[r, :], dim=1)


def _total_in_place(x: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        x[r, :] = torch.cumsum(x[r, :], dim=1)


def _total_beside_a_stored_element(x: torch.Tensor, out: torch.Tensor) -> None:
    """Every column of ``out`` reads the first one, which the row's store writes."""
    for r in hl.tile(x.size(0)):
        out[r, :] = torch.cumsum(x[r, :], dim=1) + out[r, 0][:, None]


def _plus(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The sum, by a keyword."""
    return torch.sub(a, b, alpha=-1)


def _ahead_and_squares(x: torch.Tensor, out: torch.Tensor) -> None:
    """Two scans, one of a computed value, and the row itself after both."""
    for r in hl.tile(x.size(0)):
        row = x[r, :]
        total = torch.cumsum(row, dim=1)
        squares = hl.associative_scan(_plus, row * row, dim=1)
        out[r, :] = total * 2 + squares - row


def _count_above_the_largest_so_far(x: torch.Tensor, out: torch.Tensor) -> None:
    """The second scan reads the first one's result."""
    for r in hl.tile(x.size(0)):
        row = x[r, :]
        largest = hl.associative_scan(torch.maximum, row, dim=1)
        out[r, :] = torch.cumsum((largest > row).to(torch.int32), dim=1)


def _over_the_sum(x: torch.Tensor, out: torch.Tensor) -> None:
    """A reduction that the results wait for, beside the scan."""
    for r in hl.tile(x.size(0)):
        row = x[r, :]
        out[r, :] = torch.cumsum(row, dim=1) - row.sum(-1, keepdim=True)


def _below_the_largest(x: torch.Tensor, out: torch.Tensor) -> None:
    """A reduction that the scanned values wait for, and one of the results."""
    for r in hl.tile(x.size(0)):
        row = x[r, :]
        below = torch.cumsum(row.amax(-1, keepdim=True) - row, dim=1)
        out[r, :] = below - below.amin(-1, keepdim=True)


def _from_the_end(x: torch.Tensor, out: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        out[r, :] = hl.associative_scan(torch.add, x[r, :], dim=1, reverse=True)


def _of_each_column(x: torch.Tensor, out: torch.Tensor) -> None:
    for c in hl.tile(x.size(1)):
        out[:, c] = torch.cumsum(x[:, c], dim=0)


def _largest_so_far(x: torch.Tensor, out: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        out[r, :] = hl.associative_scan(torch.maximum, x[r, :], dim=1)


def _below_the_largest_of_the_tile(x: torch.Tensor, out: torch.Tensor) -> None:
    """A reduction of the columns of a tile, not of its rows."""
    for r in hl.tile(x.size(0)):
        total = torch.cumsum(x[r, :], dim=1)
        out[r, :] = total - total.amax(0, keepdim=True)


def _of_a_batch(x: torch.Tensor, out: torch.Tensor) -> None:
    for b, r in hl.tile([x.size(0), x.size(1)]):
        out[b, r, :] = torch.cumsum(x[b, r, :], dim=-1)


def _beside_another_loop(x: torch.Tensor, out: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        out[r, :] = torch.cumsum(x[r, :], dim=1)
    hl.barrier()
    for r in hl.tile(x.size(0)):
        out[r, :] = out[r, :] * 2


_IN_PACKETS = (
    _total,
    _total_in_place,
    _ahead_and_squares,
    _count_above_the_largest_so_far,
    _over_the_sum,
    _below_the_largest,
)


@functools.cache
def _bound(
    kernel: Callable[..., None], columns: int, dtype: torch.dtype = torch.float32
) -> BoundKernel:
    """``kernel`` bound on the CPU to 64 rows of ``columns`` elements."""
    x = torch.empty(64, columns, dtype=dtype)
    counts = kernel is _count_above_the_largest_so_far
    out = torch.empty(64, columns, dtype=torch.int32 if counts else dtype)
    return cpu_bind(
        helion.kernel(kernel, backend="cute", static_shapes=True),
        (x,) if kernel is _total_in_place else (x, out),
    )


def _config(
    bound: BoundKernel,
    threads: int,
    width: int,
    packets: int = 1,
    rows: int = 1,
    walks: int = 1,
    **options: object,
) -> helion.Config:
    """``rows`` rows to a block, each on ``threads`` threads that take ``packets`` packets
    of ``width`` elements in a round, and ``walks`` rows to a thread."""
    spec = bound.config_spec
    (row,) = spec.cute_scanned_block_ids
    return spec.normalized_config(
        helion.Config.from_dict(
            {
                "block_sizes": [rows],
                "num_threads": [
                    threads if b == row else rows // walks
                    for b in spec.num_threads.valid_block_ids()
                ],
                "cute_vector_widths": [
                    width if b == row else 1
                    for b in spec.cute_vector_widths.valid_block_ids()
                ],
                "cute_lane_unroll": packets,
                "cute_scan_warp_totals": True,
                **options,
            }
        )
    )


def _plan(bound: BoundKernel, config: helion.Config) -> PacketScanPlan | None:
    spec = bound.config_spec
    (row,) = spec.cute_packet_scan_block_ids
    return plan_packet_scan(
        spec,
        row,
        spec.num_threads.config_get(config.num_threads, row, 0),
        spec.cute_vector_widths.config_get(config.config["cute_vector_widths"], row, 1),
        config.config["cute_lane_unroll"],
    )


def _device_code(bound: BoundKernel, config: helion.Config) -> str:
    code = bound.to_code(config)
    return code[code.index("def _helion_") : code.index("_launcher=")]


def test_a_round_takes_runs_of_packets_and_one_barrier() -> None:
    bound = _bound(_total, 4096)
    # 256 threads of two packets of 8 hold the row: one round.
    code = _device_code(bound, _config(bound, 256, 8, 2))
    assert "scan_round" not in code
    assert code.count("sync_threads()") == 1
    assert ".load()" not in code and ".store(" not in code
    # 64 threads of one packet: eight rounds, whose warp totals take turns.
    code = _device_code(bound, _config(bound, 64, 8))
    assert "for scan_round in range(8):" in code
    assert code.count("sync_threads()") == 1
    assert "scan_round % 2 * 32" in code
    # A warp needs no shared memory.
    code = _device_code(bound, _config(bound, 32, 8))
    assert "sync_threads()" not in code and "alloc_smem" not in code


@pytest.mark.parametrize(
    ("threads", "columns", "ahead", "after"),
    [
        # A warp needs no shared memory, so no barrier.
        (32, 4096, 0, 0),
        # The totals of eight rounds take turns: the last ones are not the first ones.
        (64, 4096, 0, 0),
        # Those of three rounds, and of one, are.
        (64, 1536, 1, 0),
        (512, 4096, 1, 1),
    ],
)
def test_a_barrier_keeps_the_totals_of_a_row_from_the_next(
    threads: int, columns: int, ahead: int, after: int
) -> None:
    """Threads that walk several rows fill the same totals for each: ``ahead`` barriers
    before the first round of a row, and one in each round, which one round has in the
    loop over the rows itself (``after``)."""
    bound = _bound(_total, columns)
    code = _device_code(bound, _config(bound, threads, 8, rows=4, walks=4))
    (rows,) = [
        node
        for node in ast.walk(ast.parse(code[: code.index("\ndef _total(")]))
        if isinstance(node, ast.For) and ast.unparse(node.iter) == "range(4)"
    ]
    body = [ast.unparse(stmt) for stmt in rows.body]
    barrier = "cute.arch.sync_threads()"
    first = next(i for i, stmt in enumerate(body) if "scan_values = []" in stmt)
    assert body[:first].count(barrier) == ahead
    assert body[first:].count(barrier) == after
    assert body[first].count(barrier) == (threads == 64)


def test_the_packets_past_a_row_are_masked() -> None:
    bound = _bound(_total, 1000)
    code = _device_code(bound, _config(bound, 32, 8, 2))
    # Two rounds of 32 threads and 16 elements: the last 24 are past the row.
    assert "for scan_round in range(2):" in code
    masks = re.findall(r"mask_\d+ = .* < 1000", code)
    assert masks and all("// 8 * 8" in mask for mask in masks)
    assert ".load()" not in code


@pytest.mark.parametrize("kernel", _IN_PACKETS)
def test_scans_of_computed_values_stay_with_the_threads(
    kernel: Callable[..., None],
) -> None:
    """A fragment (``cute/computed_fragment.py``) has one thread walk the row."""
    bound = _bound(kernel, 4096)
    code = _device_code(bound, _config(bound, 128, 8, 2))
    assert "scan_prefixes" in code and "fragment" not in code
    # What the last part of a round reads of the parts before it is kept there.
    assert ".load()" not in code


@pytest.mark.parametrize("threads", [256, 32])
def test_values_that_the_threads_keep_for_a_reduction(threads: int) -> None:
    """``cute_reduction_reloads`` has a sweep keep what the next one reads, in a list of
    all of a thread's lanes: those of one round, and no list where there are more."""
    bound = _bound(_over_the_sum, 4096)
    config = _config(bound, threads, 8, 2, cute_reduction_reloads="register")
    code = _device_code(bound, config)
    assert "scan_prefixes" in code
    assert ("_lane_stash" in code) == (threads == 256)
    assert ("for scan_round in range(8):" in code) == (threads == 32)


def test_a_kernel_refused_with_packets_keeps_its_lanes() -> None:
    """300 columns on 512 threads: an element to a thread, or packets.  A loop over the
    elements of a thread is refused where all of them read an element that one of them
    stores."""
    bound = _bound(_total_beside_a_stored_element, 300)
    refused = _config(bound, 512, 4, 2)
    assert _plan(bound, refused) == (64, 4, 2, 1)
    code = _device_code(bound, refused)
    assert "scan_prefixes" not in code and "range" not in code
    # The kernels after it are generated with packets again.
    bound = _bound(_total, 300)
    assert "scan_prefixes" in _device_code(bound, _config(bound, 512, 4, 2))


@pytest.mark.parametrize("policy", ["", "first"])
def test_a_row_loaded_with_a_policy_and_stored_in_place_takes_packets(
    policy: str,
) -> None:
    bound = _bound(_total_in_place, 300)
    config = _config(bound, 512, 4, 2, load_eviction_policies=[policy])
    assert "scan_prefixes" in _device_code(bound, config)


def test_the_seeds_and_the_default_scan_in_packets() -> None:
    bound = _bound(_total, 4096)
    seeds = bound.config_spec.compiler_seed_configs
    plans = [
        _plan(bound, seed) for seed in seeds if seed.config.get("cute_scan_warp_totals")
    ]
    assert (256, 8, 2, 1) in plans and (512, 8, 1, 1) in plans
    # A kernel that is not tuned gets the first of them.
    assert _plan(bound, bound.config_spec.default_config()) == (256, 8, 2, 1)


def _bound_batch(*shape: int) -> BoundKernel:
    kernel = helion.kernel(_of_a_batch, backend="cute", static_shapes=True)
    return cpu_bind(kernel, (torch.empty(shape), torch.empty(shape)))


def test_the_seeds_of_a_large_batch_fill_a_block() -> None:
    """The search starts at blocks of several matrices there."""

    bound = _bound_batch(512, 512, 512)
    seeds = [
        seed.config
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("cute_scan_warp_totals")
    ]
    assert [seed["cute_lane_unroll"] for seed in seeds] == [2, 1]
    for seed in seeds:
        assert seed["block_sizes"][0] > 1
        assert 512 <= math.prod(seed["num_threads"]) <= 1024


def test_the_width_of_a_row_leaves_the_search_space_alone() -> None:
    """No packet divides 511 columns, so there is no seed: the kernel's structure opens
    the packets of a round."""
    even, odd = _bound_batch(8, 64, 512), _bound_batch(8, 64, 511)
    fingerprints = [bound.config_spec.structural_fingerprint() for bound in (even, odd)]
    assert fingerprints[0] == fingerprints[1]


def test_a_round_takes_the_packets_that_the_config_names() -> None:
    """Under a knob that takes the lanes of other rows to itself, too."""
    bound = _bound(_total, 4096)
    config = _config(bound, 256, 8, 2, cute_vloop_sink=True)
    assert _plan(bound, config) == (256, 8, 2, 1)
    code = _device_code(bound, config)
    assert "scan_round" not in code and "cutlass.range_constexpr(16)" in code


@pytest.mark.parametrize(
    ("index_dtype", "name"), [(torch.int64, "Int64"), (torch.uint32, "Uint32")]
)
def test_an_offset_into_a_row_has_the_type_of_an_index(
    index_dtype: torch.dtype, name: str
) -> None:
    """The offset of a round, and that of a lane where a thread takes every 32nd element:
    a row of 2**31 elements or more needs 64 bits for both."""
    kernel = helion.kernel(
        _total, backend="cute", static_shapes=True, index_dtype=index_dtype
    )
    bound = cpu_bind(kernel, (torch.empty(64, 4096), torch.empty(64, 4096)))
    code = _device_code(bound, _config(bound, 64, 8))
    assert f"cutlass.{name}(scan_round) * 512" in code
    code = _device_code(bound, _config(bound, 128, 1))
    assert re.search(rf"cutlass\.{name}\(synthetic_lane_\d+\) \* \d+", code)


def test_a_value_for_each_lane_of_all_rounds_is_refused() -> None:
    row = PacketScanRow(
        index_var="indices",
        mask_var=None,
        size=4096,
        threads=64,
        width=8,
        run=8,
        rounds=8,
        round_var="scan_round",
        index_type="cutlass.Int32",
        base_var="lane_base",
    )
    body = ast.parse(
        "for lane in cutlass.range_constexpr(64):\n    kept.append(values)\n"
    ).body
    with pytest.raises(exc.BackendUnsupported, match="each lane of every round"):
        expand_packet_scans(body, {"lane": row}, {}, str)


@pytest.mark.parametrize(
    "kernel",
    [
        _from_the_end,
        _of_each_column,
        _beside_another_loop,
        _below_the_largest_of_the_tile,
    ],
)
def test_other_scans_keep_their_lanes(kernel: Callable[..., None]) -> None:
    bound = _bound(kernel, 4096)
    assert not bound.config_spec.cute_packet_scan_block_ids


def test_unsigned_rows_and_rows_at_any_address_keep_their_lanes() -> None:
    largest = _bound(_largest_so_far, 4096)
    assert largest.config_spec.cute_packet_scan_block_ids
    unsigned = _bound(_largest_so_far, 4096, torch.uint8)
    assert not unsigned.config_spec.cute_packet_scan_block_ids
    bound = cpu_bind(
        helion.kernel(_total, backend="cute", static_shapes=True),
        (torch.empty(64, 4096), torch.empty(64, 4096)),
    )
    spec = bound.config_spec
    (row,) = spec.cute_packet_scan_block_ids
    assert plan_packet_scan(spec, row, 256, 8, 2) == (256, 8, 2, 1)
    spec.unversioned_aot_owner = True
    assert plan_packet_scan(spec, row, 256, 8, 2) is None
    # A stage of that kernel is a binding of its own, planned while the
    # kernel's environment waits: its config spec does not carry the flag.
    stage = cpu_bind(
        helion.kernel(_total, backend="cute", static_shapes=True),
        (torch.empty(64, 4096), torch.empty(64, 4096)),
    ).config_spec
    assert not stage.unversioned_aot_code
    with bound.env, bound.env.suspend():
        assert plan_packet_scan(stage, row, 256, 8, 2) is None
    assert plan_packet_scan(stage, row, 256, 8, 2) == (256, 8, 2, 1)


def test_a_config_names_what_a_round_takes() -> None:
    def named(columns: int, *layout: int) -> tuple[int, ...]:
        """The threads, the packet and the packets of a round."""
        bound = _bound(_total, columns)
        spec = bound.config_spec
        config = _config(bound, *layout)
        assert spec.normalized_config(config).config == config.config
        (row,) = spec.cute_scanned_block_ids
        plan = _plan(bound, config)
        assert plan is not None
        widths = config.config["cute_vector_widths"]
        assert plan.width == spec.cute_vector_widths.config_get(widths, row, 1)
        assert plan.packets == config.config["cute_lane_unroll"]
        return plan[:3]

    assert named(4096, 256, 8, 2) == (256, 8, 2)
    # At most 32 elements to a thread, and no more threads than one round has work for.
    assert named(4096, 256, 8, 16) == (128, 8, 4)
    assert named(4096, 1024, 8, 2) == (256, 8, 2)
    # A tail counts: the last of these threads holds eight elements.
    assert named(4104, 1024, 8, 2) == (512, 8, 2)
    # Vectors that are no packet, or do not divide the row, are several packets.
    assert named(4096, 256, 16, 1) == (256, 8, 2)
    assert named(100, 8, 8, 1) == (8, 4, 2)
    # No packet divides the row, or one thread holds it: the lanes of the other scans.
    for columns in (4097, 16):
        spec = _bound(_total, columns).config_spec
        (row,) = spec.cute_packet_scan_block_ids
        assert plan_packet_scan(spec, row, 256, 8, 2) is None


@functools.cache
def _launched(kernel: Callable[..., None], columns: int) -> BoundKernel:
    args = _inputs(kernel, columns)
    return helion.kernel(
        kernel, backend="cute", static_shapes=True, autotune_effort="none"
    ).bind(args)


def _compiled_code(bound: BoundKernel, config: helion.Config) -> str:
    """What a launch of the config runs: a kernel that is refused with packets has the
    lanes of the other scans."""
    path = bound.get_cached_path(config)
    assert path is not None
    return Path(path).read_text()


def _inputs(kernel: Callable[..., None], columns: int) -> tuple[torch.Tensor, ...]:
    """Small integers, whose sums fp32 holds exactly."""
    generator = torch.Generator().manual_seed(columns)
    x = torch.randint(-3, 4, (9, columns), generator=generator).float().to(DEVICE)
    if kernel is _total_in_place:
        return (x,)
    counts = kernel is _count_above_the_largest_so_far
    dtype = torch.int32 if counts else torch.float32
    return x, torch.full((9, columns), -99, dtype=dtype, device=DEVICE)


_EXPECTED: dict[Callable[..., None], Callable[[torch.Tensor], torch.Tensor]] = {
    _total: lambda x: x.cumsum(1),
    _total_in_place: lambda x: x.cumsum(1),
    _ahead_and_squares: lambda x: x.cumsum(1) * 2 + (x * x).cumsum(1) - x,
    _count_above_the_largest_so_far: lambda x: (x.cummax(1).values > x).cumsum(1),
    _over_the_sum: lambda x: x.cumsum(1) - x.sum(1, keepdim=True),
    # (The first of the sums is the smallest.)
    _below_the_largest: lambda x: (
        (x.amax(1, keepdim=True) - x).cumsum(1) - (x.amax(1, keepdim=True) - x)[:, :1]
    ),
}


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("kernel", "columns", "layout"),
    [
        # Every kernel, with and without a tail, on a warp and on several, in one round
        # and in more; the layouts are the threads, the packet, the packets of a round
        # and the rows of a block.
        (_total, 4096, (256, 8, 2, 1)),
        (_total, 5000, (1024, 4, 1, 1)),
        (_total_in_place, 1000, (32, 8, 2, 2)),
        (_total_in_place, 4096, (64, 8, 1, 4)),
        (_ahead_and_squares, 4096, (128, 8, 1, 2)),
        (_ahead_and_squares, 5000, (8, 2, 8, 1)),
        (_count_above_the_largest_so_far, 1000, (16, 8, 1, 8)),
        (_count_above_the_largest_so_far, 4096, (512, 8, 1, 1)),
        (_over_the_sum, 1000, (64, 8, 1, 2)),
        (_over_the_sum, 4096, (256, 8, 2, 1)),
        (_below_the_largest, 5000, (128, 8, 2, 4)),
        (_below_the_largest, 4096, (32, 4, 4, 1)),
        # (Four and two rows to a thread.)
        (_total, 1000, (64, 8, 1, 4, 4)),
        (_over_the_sum, 4096, (512, 8, 1, 2, 2)),
    ],
)
def test_the_rounds_give_what_pytorch_gives(
    kernel: Callable[..., None], columns: int, layout: tuple[int, ...]
) -> None:
    bound = _launched(kernel, columns)
    args = _inputs(kernel, columns)
    expected = _EXPECTED[kernel](args[0])
    config = _config(bound, *layout)
    bound.compile_config(config)(*args)
    assert "scan_prefixes" in _compiled_code(bound, config)
    torch.testing.assert_close(args[-1], expected.to(args[-1].dtype), rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
def test_a_running_maximum_keeps_a_nan(dtype: torch.dtype) -> None:
    """Through the packets of a thread, its warp and either exchange between warps."""
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(9, 1000, generator=generator).to(DEVICE, dtype)
    for row, column in ((1, 0), (2, 31), (3, 32), (4, 500), (5, 513), (6, 999)):
        x[row, column] = float("nan")
    expected = x.double().cummax(1).values.to(dtype)
    kernel = helion.kernel(
        _largest_so_far, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = kernel.bind((x, torch.empty_like(x)))
    for scan_totals in (True, False):
        config = _config(bound, 64, 8, 2, cute_scan_warp_totals=scan_totals)
        out = torch.zeros_like(x)
        bound.compile_config(config)(x, out)
        code = _compiled_code(bound, config)
        assert "scan_prefixes" in code
        assert ("scan_tot_position" in code) == scan_totals
        torch.testing.assert_close(out, expected, rtol=0, atol=0, equal_nan=True)
