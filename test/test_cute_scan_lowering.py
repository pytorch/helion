"""GPU-free codegen checks for the CuTe ``hl.associative_scan`` lowering.

Every test binds a kernel on CPU tensors and inspects ``bound.to_code`` for the
register / warp-shuffle scan shapes documented in ``cute/scan_ops.py``.
"""

from __future__ import annotations

import ast
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler import tile_strategy
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute import scan_ops
from helion._compiler.cute.lane_loops.markers import HELION_LANE_KEPT_ATTR
from helion._compiler.cute.lane_loops.markers import _ascending_lane_loop_form
from helion._compiler.cute.lane_loops.markers import _create_lane_loop
from helion._compiler.cute.lane_loops.markers import _lane_loop_extent
from helion._compiler.cute.lane_loops.markers import _reverse_lane_loop_iter
from helion._compiler.cute.lane_loops.markers import _static_lane_loop_extent
from helion._compiler.cute.lane_loops.placement import place_kept_lane_loops
from helion._testing import patch_cute_mma_support
from helion._testing import skipUnlessBackends
from helion._testing.cute_reverse_scan_kernels import (
    reverse_row_scan_after_column_bumps,
)
from helion._testing.cute_reverse_scan_kernels import (
    reverse_row_scan_with_column_counts,
)
from helion._testing.cute_reverse_scan_kernels import reverse_scan_then_centering
from helion._testing.cute_reverse_scan_kernels import (
    reverse_scan_then_centering_with_totals,
)
from helion._testing.cute_reverse_scan_kernels import reverse_scan_then_column_sums
from helion._testing.cute_reverse_scan_kernels import reverse_scan_then_row_sums
from helion._testing.cute_reverse_scan_kernels import (
    reverse_scans_in_two_loops_over_one_block,
)
from helion._testing.cute_reverse_scan_kernels import (
    reverse_then_forward_scans_in_two_loops_over_one_block,
)
from helion._testing.cute_reverse_scan_kernels import (
    root_reverse_row_scan_after_column_bumps,
)
from helion._testing.cute_reverse_scan_kernels import (
    root_reverse_row_scan_with_column_counts,
)
from helion._testing.cute_thread_simulator import execute_pointwise_thread_program
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]
CPU_DEVICE = torch.device("cpu")


@pytest.fixture(autouse=True)
def _cpu_only() -> Iterator[None]:
    with (
        patch_cute_mma_support(),
        patch("torch.cuda.is_available", return_value=False),
        patch("torch.cuda._lazy_init", side_effect=AssertionError("CUDA forbidden")),
    ):
        yield


def _add(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Prefix-sum combine (kept a traced function, like the GPU tests)."""
    return left + right


def _segment_combine(
    left_values: torch.Tensor,
    left_indices: torch.Tensor,
    right_values: torch.Tensor,
    right_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.where(
            left_indices == right_indices, left_values + right_values, right_values
        ),
        right_indices,
    )


def _segment_scan(indices: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    num_elements, num_features = x.shape
    out = torch.empty_like(x)
    for tile_e, tile_f in hl.tile([num_elements, num_features]):
        vals = x[tile_e, tile_f]
        idxs = indices[tile_e].float().unsqueeze(1).expand_as(vals)
        out_vals, _ = hl.associative_scan(_segment_combine, (vals, idxs), dim=0)
        out[tile_e, tile_f] = out_vals
    return out


def _segment_scan_reverse(indices: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    num_elements, num_features = x.shape
    out = torch.empty_like(x)
    for tile_e, tile_f in hl.tile([num_elements, num_features]):
        vals = x[tile_e, tile_f]
        idxs = indices[tile_e].float().unsqueeze(1).expand_as(vals)
        out_vals, _ = hl.associative_scan(
            _segment_combine, (vals, idxs), dim=0, reverse=True
        )
        out[tile_e, tile_f] = out_vals
    return out


def _row_cumsum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :] = hl.associative_scan(_add, x[i, :], dim=1)
    return out


def _row_cumsum_reverse(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :] = hl.associative_scan(_add, x[i, :], dim=1, reverse=True)
    return out


def _column_cumsum(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for channel, row in hl.tile([x.size(1), x.size(0)], block_size=[1, 128]):
        out[row, channel] = hl.cumsum(x[row, channel], dim=0)
    return out


def _both_directions(x: torch.Tensor) -> torch.Tensor:
    num_elements, num_features = x.shape
    out = torch.empty_like(x)
    for tile_e, tile_f in hl.tile([num_elements, num_features]):
        vals = x[tile_e, tile_f]
        forward = hl.associative_scan(_add, vals, dim=0)
        backward = hl.associative_scan(_add, vals, dim=0, reverse=True)
        out[tile_e, tile_f] = forward + backward
    return out


def _column_cumsum_reverse(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for channel, row in hl.tile([x.size(1), x.size(0)], block_size=[1, 128]):
        out[row, channel] = hl.cumsum(x[row, channel], dim=0, reverse=True)
    return out


def _device_loop_row_cumsum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        for tile_n in hl.tile(x.size(1)):
            out[tile_m, tile_n] = hl.cumsum(x[tile_m, tile_n], dim=1)
    return out


def _device_loop_row_cumsum_reverse(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        for tile_n in hl.tile(x.size(1)):
            out[tile_m, tile_n] = hl.cumsum(x[tile_m, tile_n], dim=1, reverse=True)
    return out


def _flat_cumsum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = hl.cumsum(x[tile], dim=0)
    return out


def _nothing(left: torch.Tensor, right: torch.Tensor) -> int:
    return 0


def _flat_scan_to_nothing(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = hl.associative_scan(_nothing, x[tile], dim=0)
    return out


def _flat_running_max(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = hl.associative_scan(torch.maximum, x[tile], dim=0)
    return out


def _flat_cumsum_reverse(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = hl.cumsum(x[tile], dim=0, reverse=True)
    return out


def _scan_then_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        row = x[i, :]
        prefix = hl.cumsum(row, dim=1)
        out[i, :] = prefix / prefix.sum(-1, keepdim=True)
    return out


def _scan_and_row_total(x: torch.Tensor, total: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        row = x[i, :]
        out[i, :] = hl.cumsum(row, dim=1)
        total[i] = row.sum(-1)
    return out


def _scan_then_amax(x: torch.Tensor, total: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        prefix = hl.cumsum(x[i, :], dim=1)
        out[i, :] = prefix
        total[i] = prefix.amax(-1)
    return out


def _row_cumsum_reverse_and_total(x: torch.Tensor, total: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        row = x[i, :]
        out[i, :] = hl.cumsum(row, dim=1, reverse=True)
        total[i] = row.sum(-1)
    return out


def _row_cumsum_reverse_counted(x: torch.Tensor, hits: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :] = hl.cumsum(x[i, :], dim=1, reverse=True)
        hl.atomic_add(hits, [i], 1.0)
    return out


def _count_then_reverse_scan(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        for j in hl.tile(x.size(1)):
            hl.atomic_add(x, [i, j.begin + 4], 1.0)
            out[i, j] = hl.cumsum(x[i, j], dim=1, reverse=True)
    return out


def _reverse_scan_then_count_then_load(
    x: torch.Tensor, hits: torch.Tensor
) -> torch.Tensor:
    seen = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        for tile_n in hl.tile(x.size(1)):
            suffix = hl.cumsum(x[tile_m, tile_n], dim=1, reverse=True)
            hl.atomic_add(hits, [tile_m, 63], 1.0)
            seen[tile_m, tile_n] = suffix + hits[tile_m, tile_n]
    return seen


def _reverse_scan_then_count_in_a_second_loop_over_the_block(
    x: torch.Tensor, seen: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    block = hl.register_block_size(x.size(1))
    for i in hl.tile(x.size(0)):
        for j in hl.tile(x.size(1), block_size=block):
            out[i, j] = hl.cumsum(x[i, j], dim=1, reverse=True)
        for k in hl.tile(x.size(1), block_size=block):
            hl.atomic_add(x, [i, k.begin], 1.0)
            hl.atomic_add(seen, [i, k], x[i, k])
    return out


def _reverse_scan_beside_a_count_and_a_nested_sum(
    x: torch.Tensor, y: torch.Tensor, hits: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        for tile_n in hl.tile(x.size(1)):
            hl.atomic_add(hits, [tile_m], 1.0)
            acc = hl.zeros([tile_m], dtype=torch.float32)
            for tile_k in hl.tile(y.size(1)):
                acc = acc + y[tile_m, tile_k].sum(-1)
            suffix = hl.cumsum(x[tile_m, tile_n], dim=1, reverse=True)
            out[tile_m, tile_n] = suffix + acc[:, None]
    return out


def _segment_scan_with_feature_sum(
    indices: torch.Tensor, x: torch.Tensor, total: torch.Tensor
) -> torch.Tensor:
    num_elements, num_features = x.shape
    out = torch.empty_like(x)
    for tile_e, tile_f in hl.tile([num_elements, num_features]):
        vals = x[tile_e, tile_f]
        idxs = indices[tile_e].float().unsqueeze(1).expand_as(vals)
        out_vals, _ = hl.associative_scan(_segment_combine, (vals, idxs), dim=0)
        out[tile_e, tile_f] = out_vals
        total[tile_e] = vals.sum(-1)
    return out


def _segment_scan_with_row_sum(
    indices: torch.Tensor, x: torch.Tensor, total: torch.Tensor
) -> torch.Tensor:
    num_elements, num_features = x.shape
    out = torch.empty_like(x)
    for tile_e, tile_f in hl.tile([num_elements, num_features]):
        vals = x[tile_e, tile_f]
        idxs = indices[tile_e].float().unsqueeze(1).expand_as(vals)
        out_vals, _ = hl.associative_scan(_segment_combine, (vals, idxs), dim=0)
        out[tile_e, tile_f] = out_vals
        total[tile_f] = vals.sum(0)
    return out


def _kernel_body(code: str) -> str:
    """The device kernel only: no host wrapper, no ``# src[...]`` comments."""
    start = code.index("@cute.kernel")
    kernel_def = code.index("\ndef ", start)
    end = code.find("\ndef ", kernel_def + 1)
    if end < 0:
        end = len(code)
    return "\n".join(
        line for line in code[start:end].splitlines() if "# src[" not in line
    )


def _generated(
    fn: Callable[..., torch.Tensor], args: tuple[object, ...], **overrides: Any
) -> str:
    """The module generated for ``fn`` at its default config with ``overrides``."""
    kernel = helion.kernel(fn, backend="cute", static_shapes=True)
    bound = kernel.bind(args)
    config = bound.config_spec.default_config()
    if overrides:
        merged: dict[str, Any] = {**config.config, **overrides}
        config = helion.Config(**merged)
    return bound.to_code(config)


def _codegen(
    fn: Callable[..., torch.Tensor], args: tuple[object, ...], **overrides: Any
) -> str:
    return _kernel_body(_generated(fn, args, **overrides))


def _segment_args(num_elements: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.zeros(num_elements, dtype=torch.int64, device=CPU_DEVICE),
        torch.zeros(num_elements, 128, device=CPU_DEVICE),
    )


_SERIAL_RESCAN = "for scan_i in range("

# A row whose threads each hold every 32nd element of it.  (The default config gives a
# row to its threads in packets: ``test_cute_packet_scans.py``.)
_CYCLIC_LANES: dict[str, Any] = {
    "block_sizes": [32],
    "num_threads": [0, 0],
    "cute_vector_widths": [1, 1],
    "cute_lane_unroll": 1,
}


def test_lane_loop_scan_carries_prefix_without_rereads() -> None:
    # One thread walks the 32 scanned rows (``num_threads[0] == 1``) while 32
    # threads x 4-wide vectors cover the 128 columns: the study winner shape.
    body = _codegen(
        _segment_scan,
        _segment_args(),
        block_sizes=[32, 128],
        num_threads=[1, 32],
        cute_vector_widths=[1, 4],
    )
    assert _SERIAL_RESCAN not in body
    assert "shuffle_sync" not in body
    assert "sync_threads" not in body
    # Both streams keep a per-column prefix in a register fragment indexed by
    # the vector lane, seeded on the first scanned row.
    assert body.count("cute.make_rmem_tensor((4,), cutlass.Float32)") == 2
    assert "scan_slot = cutlass.Int32(vec_lane_1)" in body
    assert "scan_rest = scan_pos != cutlass.Int32(0)" in body
    assert "scan_carry[scan_slot] = scan_out" in body
    # The element loop reuses the values it already loaded: exactly one vector
    # load of ``x`` and one scalar load of ``indices``, no tensor re-indexing.
    assert body.count("cute.arch.load(") == 1
    assert body.count(".load()") == 1
    assert "x[" not in body
    assert "indices[" not in body
    # Validity flags are only needed for reverse scans (masked rows form a
    # suffix); this divisible extent has no mask at all.
    assert "scan_carry_valid" not in body
    assert "mask_0" not in body


def test_lane_loop_scan_inlines_tuple_combine() -> None:
    body = _codegen(
        _segment_scan,
        _segment_args(),
        block_sizes=[32, 128],
        num_threads=[1, 32],
        cute_vector_widths=[1, 4],
    )
    # ``where(left_idx == right_idx, left + right, right)`` on the carried
    # prefix (``scan_prev*``) and the incoming element (``scan_value*``).
    (same,) = re.findall(r"(\w+) = operator\.eq\(scan_prev_1, scan_value_1\)", body)
    (total,) = re.findall(r"(\w+) = scan_prev \+ scan_value$", body, re.MULTILINE)
    assert (
        f" = cutlass.Float32({total}) if {same} else cutlass.Float32(scan_value)"
    ) in body
    # The second stream (segment index) is passed through and carried too.
    assert "scan_carry_1[scan_slot] = scan_out_1" in body


def test_forward_partial_tile_lane_loop_needs_no_validity_flags() -> None:
    body = _codegen(
        _segment_scan,
        _segment_args(num_elements=1000),
        block_sizes=[32, 128],
        num_threads=[1, 32],
        cute_vector_widths=[1, 4],
    )
    assert "mask_0 = indices_0 < 1000" in body
    assert _SERIAL_RESCAN not in body
    assert "scan_carry_valid" not in body


def test_thread_split_scan_emits_warp_shuffle_scan() -> None:
    # Persistent row scan: 32 threads x 4 strided lane steps over 128 columns.
    body = _codegen(
        _row_cumsum, (torch.zeros(64, 128, device=CPU_DEVICE),), **_CYCLIC_LANES
    )
    assert _SERIAL_RESCAN not in body
    assert "for synthetic_lane_1 in range(4):" in body
    assert body.count("cute.arch.shuffle_sync_up(") == 5
    assert "if scan_lane >= 16 else" in body
    # The chunk total (lane 31) is broadcast as the carry for the next chunk.
    assert re.search(r"cute\.arch\.shuffle_sync\(scan_out\w*, 31\)", body)
    assert "scan_rest = cutlass.Int32(synthetic_lane_1) != cutlass.Int32(0)" in body
    assert "sync_threads" not in body


def test_a_combine_function_may_return_a_number() -> None:
    """It takes the scan's dtype, in a warp scan and where a thread folds the row."""
    x = torch.zeros(64, device=CPU_DEVICE)
    body = _codegen(_flat_scan_to_nothing, (x,), block_sizes=[32], num_threads=[32])
    assert "scan_out = cutlass.Float32(0) if scan_lane >= 1 else scan_value" in body
    body = _codegen(_flat_scan_to_nothing, (x,), block_sizes=[32], num_threads=[4])
    assert "scan_next = cutlass.Float32(0) if scan_include and" in body


def test_thread_split_single_chunk_has_no_carry() -> None:
    # 32 threads own the 32 scanned rows outright: a pure warp scan.
    body = _codegen(
        _segment_scan,
        _segment_args(),
        block_sizes=[32, 128],
        num_threads=[32, 4],
    )
    assert _SERIAL_RESCAN not in body
    assert body.count("cute.arch.shuffle_sync_up(") == 10  # 2 streams x log2(32)
    assert "scan_carry" not in body
    assert "sync_threads" not in body


def test_strided_thread_split_scans_chunks_with_carry() -> None:
    body = _codegen(
        _segment_scan,
        _segment_args(),
        block_sizes=[32, 128],
        num_threads=[4, 32],
        cute_lane_layouts=["strided", "blocked"],
    )
    assert _SERIAL_RESCAN not in body
    assert "scan_lane = cutlass.Int32(cute.arch.thread_idx()[0]) % 4" in body
    assert body.count("cute.arch.shuffle_sync_up(") == 4  # 2 streams x log2(4)
    # Per-column carry (4 inner lanes over the feature axis), refreshed from
    # the chunk's last thread.
    assert body.count("cute.make_rmem_tensor((4,), cutlass.Float32)") == 2
    assert "scan_source_lane = cutlass.Int32(cute.arch.lane_idx()) // 4 * 4 + 3" in body


def test_blocked_multi_element_thread_split_keeps_serial_fallback() -> None:
    # Each of the 4 threads owns 8 consecutive rows: needs a second pass, so
    # this stays on the serial rescan.
    body = _codegen(
        _segment_scan,
        _segment_args(),
        block_sizes=[32, 128],
        num_threads=[4, 32],
        cute_lane_layouts=["blocked", "blocked"],
    )
    assert _SERIAL_RESCAN in body
    assert "shuffle_sync" not in body


def _add_as_fp32(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return left.float() + right.float()


def _fp16_column_scan(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_e, tile_f in hl.tile(x.size()):
        out[tile_e, tile_f] = hl.associative_scan(
            _add_as_fp32, x[tile_e, tile_f], dim=0
        )
    return out


def test_serial_fallback_casts_a_combine_result_back_to_its_stream() -> None:
    # The combine returns fp32 for fp16 values.  The rescan carries each
    # stream in its own dtype, as the parallel scan's merge does, so it
    # casts the combined value back; a combine of the stream's dtype is not
    # cast.
    config = {
        "block_sizes": [32, 128],
        "num_threads": [4, 32],
        "cute_lane_layouts": ["blocked", "blocked"],
    }
    x = torch.zeros(4096, 128, dtype=torch.float16, device=CPU_DEVICE)
    body = _codegen(_fp16_column_scan, (x,), **config)
    assert _SERIAL_RESCAN in body
    assert re.search(r"scan_next = cutlass\.Float16\(\w+\) if", body)
    body = _codegen(_segment_scan, _segment_args(), **config)
    assert _SERIAL_RESCAN in body
    assert re.search(r"scan_next = \w+ if", body)


def test_a_reloaded_total_of_unsigned_elements_takes_its_type_back() -> None:
    # The warps of a scan exchange their totals through shared memory, and
    # the DSL types a read through a pointer to an unsigned integer as the
    # signed integer of its width: compared with an unsigned value, as
    # ``torch.maximum`` compares a total, it does not type (the join of
    # ``Uint8`` and ``Int8`` is refused when the kernel is first launched).
    overrides = {"block_sizes": [128], "num_threads": [128]}
    for dtype, name in ((torch.uint8, "Uint8"), (torch.uint32, "Uint32")):
        body = _codegen(
            _flat_running_max, (torch.zeros(1000, dtype=dtype),), **overrides
        )
        reads = re.findall(r"= (.*scan_smem\w*\[.*)\n", body)
        assert reads and all(read.startswith(f"cutlass.{name}(") for read in reads)
    # A signed total is read as it is.
    body = _codegen(
        _flat_running_max, (torch.zeros(1000, dtype=torch.int32),), **overrides
    )
    reads = re.findall(r"= (.*scan_smem\w*\[.*)\n", body)
    assert reads and all(read.startswith("scan_smem") for read in reads)


def test_cross_warp_scan_exchanges_warp_totals_through_smem() -> None:
    # The default config puts the 128 scanned rows on 128 threads (4 warps).
    # Every thread folds the warp totals here; ``cute_scan_warp_totals``, which
    # the default config sets, is ``test_cute_scan_warp_totals.py``'s.
    body = _codegen(
        _column_cumsum,
        (
            torch.zeros(128, 3, device=CPU_DEVICE),
            torch.zeros(128, 3, device=CPU_DEVICE),
        ),
        cute_scan_warp_totals=False,
    )
    assert _SERIAL_RESCAN not in body
    assert body.count("cute.arch.shuffle_sync_up(") == 5
    assert "scan_smem_ptr = cute.arch.alloc_smem(cutlass.Float32, 32)" in body
    assert "scan_cta_warp = cutlass.Int32(cute.arch.warp_idx())" in body
    assert "if scan_lane == 31:" in body
    assert body.count("cute.arch.sync_threads()") == 2
    assert (
        "for scan_j in range(cutlass.Int32(0), cutlass.Int32(4), cutlass.Int32(1)):"
        in body
    )
    assert "scan_before = scan_step < scan_warp" in body


@pytest.mark.parametrize("second_reverse", [True, False])
def test_scans_in_two_loops_over_one_block_each_take_their_own_direction(
    second_reverse: bool,
) -> None:
    # Two loops over one registered block size share the lane variable.  One
    # thread walks the eight columns of each: the first loop's reverse scan
    # runs its lane loop backwards, and the second loop's scan decides for
    # its own lane loop.  With one direction per lane variable, a second
    # reverse scan ran in a forward loop, and a forward one fell back to the
    # serial rescan.
    body = _codegen(
        reverse_scans_in_two_loops_over_one_block
        if second_reverse
        else reverse_then_forward_scans_in_two_loops_over_one_block,
        (torch.zeros(1, 8, device=CPU_DEVICE), torch.zeros(1, 8, device=CPU_DEVICE)),
        block_sizes=[8, 1],
        num_threads=[1, 1],
    )
    assert _SERIAL_RESCAN not in body
    assert re.findall(r"for lane_1 in (range\(.*\)):", body) == [
        "range(7, -1, -1)",
        "range(7, -1, -1)" if second_reverse else "range(8)",
    ]


def test_reverse_thread_split_scan_mirrors_shuffles_and_lane_order() -> None:
    body = _codegen(_row_cumsum_reverse, (torch.zeros(64, 128, device=CPU_DEVICE),))
    assert _SERIAL_RESCAN not in body
    assert "for synthetic_lane_1 in range(3, -1, -1):" in body
    assert body.count("cute.arch.shuffle_sync_down(") == 5
    assert "if scan_lane < 16 else" in body
    assert re.search(r"cute\.arch\.shuffle_sync\(scan_out\w*, 0\)", body)
    assert "scan_rest = cutlass.Int32(synthetic_lane_1) != cutlass.Int32(3)" in body


@pytest.mark.parametrize(("columns", "lanes"), [(250, 8), (1000, 32)])
def test_atomic_beside_a_reverse_scan_leaves_the_reversed_lane_loop(
    columns: int, lanes: int
) -> None:
    # One thread per row and 32 along it, each walking ``lanes`` elements of
    # the row from the last one down.  The count is once per row: left in
    # that lane loop (the distribution used to skip a loop a scan reversed)
    # it added ``lanes`` per row.
    body = _codegen(
        _row_cumsum_reverse_counted,
        (
            torch.zeros(8, columns, device=CPU_DEVICE),
            torch.zeros(8, device=CPU_DEVICE),
        ),
    )
    (function,) = ast.parse(body).body
    assert isinstance(function, ast.FunctionDef)
    (lane_loop,) = [
        index
        for index, statement in enumerate(function.body)
        if isinstance(statement, ast.For)
        and ast.unparse(statement.iter) == f"range({lanes - 1}, -1, -1)"
    ]
    atomics = [
        index
        for index, statement in enumerate(function.body)
        if "cute.arch.atomic_add(" in ast.unparse(statement)
    ]
    assert atomics == [lane_loop + 1], body
    assert "cute.arch.shuffle_sync_down(" in ast.unparse(function.body[lane_loop])


def _executed(
    fn: Callable[..., torch.Tensor], args: tuple[torch.Tensor, ...], **overrides: Any
) -> tuple[str, torch.Tensor]:
    """The kernel generated for ``fn`` (``_codegen``) and what the generated
    module computes on the CPU thread model."""
    code = _generated(fn, args, **overrides)
    result, _ = execute_pointwise_thread_program(code, args)
    return _kernel_body(code), result


def _atomic_guards(body: str) -> list[str]:
    """The tests the atomics of ``body`` are issued under."""
    return re.findall(r"if (.*):\n\s+cute\.arch\.atomic_add\(", body)


def test_atomic_ahead_of_a_reverse_scan_in_a_device_loop_precedes_its_loads() -> None:
    # One thread walks the eight columns from the last one down; the scan
    # reads the element that the count, once per tile, has bumped.  The count
    # is issued in the lane loop's first iteration, lane 7.  At lane 0, that
    # loop's last iteration, it came after the scan had read every element.
    x = torch.zeros(1, 8, device=CPU_DEVICE)
    body, out = _executed(
        _count_then_reverse_scan, (x,), block_sizes=[1, 8], num_threads=[1, 1]
    )
    assert "for lane_1 in range(7, -1, -1):" in body
    assert _atomic_guards(body) == ["lane_1 == 7"]
    expected = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_atomic_between_a_reverse_scan_and_a_load_precedes_the_loads() -> None:
    # The count, once per tile, stands between the scan and the per-element
    # loads of the tensor it bumps: issued in the first iteration, lane 63,
    # it precedes the load of the element it bumps, which is that lane's.
    x = torch.zeros(32, 128, device=CPU_DEVICE)
    hits = torch.zeros(32, 128, device=CPU_DEVICE)
    body, seen = _executed(
        _reverse_scan_then_count_then_load,
        (x, hits),
        block_sizes=[32, 64],
        num_threads=[32, 1],
    )
    assert "for lane_1 in range(63, -1, -1):" in body
    assert _atomic_guards(body) == ["lane_1 == 63"]
    expected = torch.zeros(32, 128)
    expected[:, 63] = 1.0
    torch.testing.assert_close(seen, expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [4, 3], ids=["full", "partial"])
@pytest.mark.parametrize("root", [False, True], ids=["device_loop", "root"])
def test_count_kept_in_a_reversed_lane_loop_runs_in_its_first_iteration(
    root: bool, rows: int
) -> None:
    # One thread walks a 4 x 4 tile, the rows from the last one down for the
    # scan and the columns inside them.  The count per column is the same in
    # every row and stays in the row loop, around the column loop: it is
    # issued in that loop's first iteration, which is row lane 3 (outside a
    # partial tile, where the count still runs).  Unpinned, a root body
    # counted every row; without a first iteration, the config was refused.
    x = torch.ones(rows, 3, device=CPU_DEVICE)
    if root:
        hits = torch.zeros(3, device=CPU_DEVICE)
        body, out = _executed(
            root_reverse_row_scan_with_column_counts,
            (x, hits),
            block_sizes=[4, 4],
            num_threads=[1, 1],
        )
        lane, mask = "lane_0", "mask_1"
    else:
        x = x[None]
        hits = torch.zeros(1, 3, device=CPU_DEVICE)
        body, out = _executed(
            reverse_row_scan_with_column_counts,
            (x, hits),
            block_sizes=[1, 4, 4],
            num_threads=[1, 1, 1],
        )
        lane, mask = "lane_1", "mask_2"
    assert f"for {lane} in range(3, -1, -1):" in body
    assert _atomic_guards(body) == [f"{mask} and {lane} == 3"]
    torch.testing.assert_close(hits, torch.ones_like(hits), rtol=0, atol=0)
    suffix = torch.arange(rows, 0, -1, dtype=torch.float32)[:, None].expand(rows, 3)
    torch.testing.assert_close(out.reshape(rows, 3), suffix, rtol=0, atol=0)


@pytest.mark.parametrize("root", [False, True], ids=["device_loop", "root"])
def test_bump_kept_in_a_reversed_lane_loop_precedes_the_scans_loads(
    root: bool,
) -> None:
    # The bump of the tile's last row, once per column, stands ahead of the
    # scan that reads that row first.  In the row loop's first iteration it
    # precedes every load; at lane 0, that loop's last iteration, the scan
    # had read the whole column.
    if root:
        x = torch.zeros(4, 4, device=CPU_DEVICE)
        body, out = _executed(
            root_reverse_row_scan_after_column_bumps,
            (x,),
            block_sizes=[4, 4],
            num_threads=[1, 1],
        )
        lane = "lane_0"
    else:
        x = torch.zeros(1, 4, 4, device=CPU_DEVICE)
        body, out = _executed(
            reverse_row_scan_after_column_bumps,
            (x,),
            block_sizes=[1, 4, 4],
            num_threads=[1, 1, 1],
        )
        lane = "lane_1"
    assert f"for {lane} in range(3, -1, -1):" in body
    assert _atomic_guards(body) == [f"{lane} == 3"]
    torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=0)
    assert x.sum().item() == 4.0


def test_forward_loop_after_a_reversed_one_over_the_block_starts_at_lane_0() -> None:
    # Two loops over one registered block size share the lane variable.  The
    # scan runs the first loop's lanes backwards; the second loop's run
    # forwards, and its count, once per tile, is issued at lane 0, ahead of
    # the lanes' loads of the element it bumps.
    x = torch.zeros(1, 8, device=CPU_DEVICE)
    seen = torch.zeros(1, 8, device=CPU_DEVICE)
    body, out = _executed(
        _reverse_scan_then_count_in_a_second_loop_over_the_block,
        (x, seen),
        block_sizes=[8, 1],
        num_threads=[1, 1],
    )
    assert re.findall(r"for lane_1 in (range\(.*\)):", body) == [
        "range(7, -1, -1)",
        "range(8)",
    ]
    assert _atomic_guards(body) == ["lane_1 == 0"]
    first = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    torch.testing.assert_close(seen, first, rtol=0, atol=0)
    torch.testing.assert_close(out, torch.zeros_like(out), rtol=0, atol=0)


def test_count_beside_a_reverse_scan_and_a_nested_sum_runs_in_the_first_iteration() -> (
    None
):
    # Beside a nested loop's sum the lane split rebuilds the nest and pins
    # the count of the tiles itself, to the first iteration of the loop the
    # scan runs backwards.
    x = torch.ones(2, 8, device=CPU_DEVICE)
    y = torch.ones(2, 16, device=CPU_DEVICE)
    hits = torch.zeros(2, device=CPU_DEVICE)
    body, out = _executed(
        _reverse_scan_beside_a_count_and_a_nested_sum,
        (x, y, hits),
        block_sizes=[2, 8, 16],
        num_threads=[2, 1, 1],
    )
    assert "for lane_1 in range(7, -1, -1):" in body
    assert _atomic_guards(body) == ["lane_1 == 7"]
    torch.testing.assert_close(hits, torch.ones_like(hits), rtol=0, atol=0)
    suffix = torch.arange(8, 0, -1, dtype=torch.float32).expand(2, 8)
    torch.testing.assert_close(out, suffix + 16.0, rtol=0, atol=0)


@pytest.mark.parametrize(("reverse", "first"), [(False, 0), (True, 3)])
def test_kept_lane_loop_reads_a_pin_to_its_first_iteration_as_issued_once(
    reverse: bool, first: int
) -> None:
    # Rule level: a lane loop the lane split keeps whole is checked with the
    # pin its atomic got; a pin to any other lane would be an atomic that
    # repeats.
    count = (
        "cute.arch.atomic_add((counts.iterator + cute.crd2idx((row,), "
        "counts.layout)).llvm_ptr, val=1, sem='relaxed')"
    )
    loop = _create_lane_loop(
        "lane",
        4,
        list(
            ast.parse(
                "acc_copy = acc\n"
                f"if lane == {first}:\n    {count}\n"
                "share = cute.arch.shuffle_sync(v, 0)\n"
                "acc = acc_copy + share\n"
            ).body
        ),
    )
    if reverse:
        assert _reverse_lane_loop_iter(loop)
    setattr(loop, HELION_LANE_KEPT_ATTR, frozenset({"share"}))
    assert place_kept_lane_loops([loop], rename_groups={}, masks=()) == [loop]
    other = _create_lane_loop(
        "lane", 4, list(ast.parse(f"if lane == {3 - first}:\n    {count}\n").body)
    )
    if reverse:
        assert _reverse_lane_loop_iter(other)
    setattr(other, HELION_LANE_KEPT_ATTR, frozenset({"share"}))
    with pytest.raises(
        helion.exc.BackendUnsupported, match="atomic on counts would repeat"
    ):
        place_kept_lane_loops([other], rename_groups={}, masks=())


def test_reverse_lane_loop_scan_excludes_masked_rows() -> None:
    body = _codegen(
        _segment_scan_reverse,
        _segment_args(num_elements=1000),
        block_sizes=[32, 128],
        num_threads=[1, 32],
        cute_vector_widths=[1, 4],
    )
    assert _SERIAL_RESCAN not in body
    # Lanes are visited in descending order and the prefix is seeded on the
    # last row of the tile.
    assert "for lane_0 in range(31, -1, -1):" in body
    assert "scan_rest = scan_pos != cutlass.Int32(31)" in body
    # Rows past the end of the tensor come first in this order, so their
    # validity is carried next to the values and gates every combine.
    assert "scan_carry_valid = cute.make_rmem_tensor((4,), cutlass.Int32)" in body
    assert "scan_use = scan_rest and scan_prev_valid" in body
    assert "scan_valid = mask_0 or scan_use" in body
    assert re.search(r"if scan_use and mask_0 else scan_prev if scan_use else", body)


def test_conflicting_scan_directions_fall_back_to_serial() -> None:
    body = _codegen(
        _both_directions,
        (torch.zeros(4096, 128, device=CPU_DEVICE),),
        block_sizes=[32, 128],
        num_threads=[1, 32],
    )
    # The forward scan claims the ascending lane loop; the reverse scan over
    # the same lanes cannot flip it and keeps the serial rescan.
    assert "for lane_0 in range(32):" in body
    assert "scan_rest = scan_pos != cutlass.Int32(0)" in body
    assert body.count(_SERIAL_RESCAN) == 1
    # The fallback walks the positions descending for the reverse scan.
    assert "scan_index = cutlass.Int32(31) - scan_i" in body
    assert "scan_include = scan_index >= scan_out_pos" in body


def test_unit_scan_axis_is_the_identity() -> None:
    # A size-1 scan axis has no tile block to resolve and needs no scan at
    # all: the input is stored as is, for scalar and tuple scans alike.
    body = _codegen(_row_cumsum, (torch.zeros(2, 1, device=CPU_DEVICE),))
    assert "scan_" not in body
    assert "shuffle_sync" not in body
    body = _codegen(
        _segment_scan,
        (
            torch.zeros(1, dtype=torch.int64, device=CPU_DEVICE),
            torch.zeros(1, 128, device=CPU_DEVICE),
        ),
    )
    assert "scan_" not in body
    assert "shuffle_sync" not in body


# ---------------------------------------------------------------------------
# Scans sharing a lane loop with a lane reduction keep the serial fallback
# ---------------------------------------------------------------------------


def _rows() -> tuple[torch.Tensor, ...]:
    return (torch.zeros(64, 128, device=CPU_DEVICE),)


def _rows_and_total() -> tuple[torch.Tensor, ...]:
    return (
        torch.zeros(64, 128, device=CPU_DEVICE),
        torch.zeros(64, device=CPU_DEVICE),
    )


@pytest.mark.parametrize(
    "overrides", [_CYCLIC_LANES, {**_CYCLIC_LANES, "num_threads": [0, 128]}]
)
@pytest.mark.parametrize(
    ("fn", "make_args"),
    [
        (_scan_then_sum, _rows),
        (_scan_and_row_total, _rows_and_total),
        (_scan_then_amax, _rows_and_total),
    ],
)
def test_scan_sharing_a_lane_loop_with_a_reduction_keeps_serial_fallback(
    fn: Callable[..., torch.Tensor],
    make_args: Callable[[], tuple[torch.Tensor, ...]],
    overrides: dict[str, Any],
) -> None:
    # The row reduction splits the synthetic lane loop into accumulate /
    # consume passes; a lane-carried scan prefix cannot survive that split,
    # so the scan declines up front and the kernel still compiles.
    body = _codegen(fn, make_args(), **overrides)
    assert "for synthetic_lane_1 in range(4):" in body
    assert _SERIAL_RESCAN in body
    assert "scan_carry" not in body
    assert "shuffle_sync" not in body
    assert re.search(r"_lane_acc = ", body)
    assert re.search(r"cute\.arch\.warp_reduction_(sum|max)\(", body)


def _scan_of_centered_row(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        row = x[i, :]
        out[i, :] = hl.cumsum(row - row.sum(-1, keepdim=True), dim=1)
    return out


def test_computed_scan_sharing_a_lane_reduction_is_refused() -> None:
    # The scanned value is computed, so the serial fallback has no load to
    # re-read; the refusal names the reduction that kept the register scan
    # out, and putting the row on threads (no lane loop) lowers it.  The
    # computed-fragment lowering, which stages the row in shared memory, is
    # disabled to reach the register scan.
    with patch(
        "helion._compiler.cute.computed_fragment.codegen_computed_fragment_root",
        return_value=False,
    ):
        with pytest.raises(
            helion.exc.BackendUnsupported,
            match=r"computed tile.*also hosts a reduction over a lane-looped block",
        ):
            _codegen(_scan_of_centered_row, _rows(), **_CYCLIC_LANES)
        body = _codegen(
            _scan_of_centered_row,
            _rows(),
            block_sizes=[1],
            num_threads=[0, 128],
            cute_vector_widths=[1, 1],
        )
    assert "synthetic_lane" not in body
    assert "cute.arch.shuffle_sync_up(" in body


def test_scan_with_reduction_on_a_thread_split_axis_stays_parallel() -> None:
    # One row per block on 128 threads: no lane loop, so the reduction is a
    # plain cross-thread combine and the scan keeps the warp-shuffle path.
    body = _codegen(
        _scan_and_row_total,
        _rows_and_total(),
        block_sizes=[1],
        num_threads=[0, 128],
        cute_vector_widths=[1, 1],
        cute_scan_warp_totals=False,
    )
    assert "synthetic_lane" not in body
    assert _SERIAL_RESCAN not in body
    assert body.count("cute.arch.shuffle_sync_up(") == 5


def test_lane_loop_scan_declines_only_for_reductions_over_its_lanes() -> None:
    # 32 features on 32 threads: the feature axis has no lane loop, so its
    # reduction is a plain warp combine and the row-lane scan keeps its carry.
    indices = torch.zeros(4096, dtype=torch.int64, device=CPU_DEVICE)
    x = torch.zeros(4096, 32, device=CPU_DEVICE)
    config = {"block_sizes": [32, 32], "num_threads": [1, 32]}
    body = _codegen(
        _segment_scan_with_feature_sum,
        (indices, x, torch.zeros(4096, device=CPU_DEVICE)),
        **config,
    )
    assert _SERIAL_RESCAN not in body
    assert "for lane_0 in range(32):" in body
    assert "scan_carry = scan_out" in body
    assert "cute.arch.warp_reduction_sum(" in body
    # A reduction over the lane-looped rows splits that lane loop: fallback.
    body = _codegen(
        _segment_scan_with_row_sum,
        (indices, x, torch.zeros(32, device=CPU_DEVICE)),
        **config,
    )
    assert _SERIAL_RESCAN in body
    assert "scan_carry" not in body
    assert re.search(r"_lane_acc = ", body)


# ---------------------------------------------------------------------------
# Reverse serial fallbacks walk the axis descending
# ---------------------------------------------------------------------------


def test_reverse_tuple_fallback_walks_positions_descending() -> None:
    # Blocked 4 x 8 rows per thread has no parallel lowering; the fallback
    # must fold ``combine(suffix, current)`` from the last row down so a
    # non-commutative combine sees the reference operand order.
    body = _codegen(
        _segment_scan_reverse,
        _segment_args(),
        block_sizes=[32, 128],
        num_threads=[4, 32],
        cute_lane_layouts=["blocked", "blocked"],
    )
    assert body.count(_SERIAL_RESCAN) == 1
    assert "scan_index = cutlass.Int32(31) - scan_i" in body
    assert "scan_include = scan_index >= scan_out_pos" in body
    assert "x[tile_offset_0 + scan_index, indices_1]" in body
    # The forward fallback is unchanged: ascending positions, no remapping.
    body = _codegen(
        _segment_scan,
        _segment_args(),
        block_sizes=[32, 128],
        num_threads=[4, 32],
        cute_lane_layouts=["blocked", "blocked"],
    )
    assert "scan_index" not in body
    assert "scan_include = scan_i <= scan_out_pos" in body


def test_reverse_scalar_fallback_walks_positions_descending() -> None:
    # The same-row reduction forces the scalar last-dim fallback.
    body = _codegen(_row_cumsum_reverse_and_total, _rows_and_total())
    assert body.count(_SERIAL_RESCAN) == 1
    assert "scan_index = cutlass.Int32(127) - scan_i" in body
    assert "scan_include = scan_index >= scan_out_pos" in body
    assert re.search(r"scan_value = .*x\[indices_0, 0 \+ scan_index\]", body)


def test_multi_tile_flat_fallback_scans_block_local_rows() -> None:
    # Blocked 32 rows per thread has no parallel lowering.  The fallback must
    # rescan *this* tile's rows: the old last-dim rescan indexed the first
    # tile's rows by the global position and was wrong past the first tile.
    body = _codegen(
        _flat_cumsum,
        (torch.zeros(1024, device=CPU_DEVICE),),
        block_sizes=[128],
        num_threads=[4],
    )
    assert body.count(_SERIAL_RESCAN) == 1
    assert "for scan_i in range(cutlass.Int32(0), cutlass.Int32(128)" in body
    assert "scan_out_pos = cutlass.Int32(indices_0 - pid_flat * _BLOCK_SIZE_0)" in body
    assert "x[pid_flat * _BLOCK_SIZE_0 + scan_i]" in body
    assert "x[scan_i]" not in body


# ---------------------------------------------------------------------------
# Reverse lane loops: device loops, vector partitions, masked cross-warp
# ---------------------------------------------------------------------------


def test_device_loop_reverse_scan_reverses_its_lane_loop_in_place() -> None:
    body = _codegen(
        _device_loop_row_cumsum_reverse,
        (torch.zeros(64, 256, device=CPU_DEVICE),),
        block_sizes=[32, 64],
        num_threads=[32, 1],
    )
    assert _SERIAL_RESCAN not in body
    assert "for tile_offset_1 in range(" in body
    assert "for lane_1 in range(63, -1, -1):" in body
    assert "scan_rest = scan_pos != cutlass.Int32(63)" in body
    assert "scan_carry = scan_out" in body


def test_device_loop_vectorised_reverse_scan_keeps_serial_fallback() -> None:
    config = {
        "block_sizes": [8, 128],
        "num_threads": [8, 1],
        "cute_vector_widths": [1, 4],
    }
    x = (torch.zeros(64, 256, device=CPU_DEVICE),)
    # The constexpr vector loop feeds the vector store in iteration order, so
    # it cannot run backwards: a reverse scan over a vectorised axis declines.
    body = _codegen(_device_loop_row_cumsum_reverse, x, **config)
    assert _SERIAL_RESCAN in body
    assert "(3, -1, -1)" not in body
    assert "scan_carry" not in body
    # The forward scan over the same partition keeps the register carry.
    body = _codegen(_device_loop_row_cumsum, x, **config)
    assert _SERIAL_RESCAN not in body
    assert "for vec_lane_1 in cutlass.range_constexpr(4):" in body
    assert "scan_pos = cutlass.Int32(lane_1) * 4 + cutlass.Int32(vec_lane_1)" in body
    assert "scan_carry = scan_out" in body


def test_grid_vectorised_reverse_scan_keeps_serial_fallback() -> None:
    config = {"block_sizes": [128], "num_threads": [1], "cute_vector_widths": [4]}
    x = (torch.zeros(1024, device=CPU_DEVICE),)
    body = _codegen(_flat_cumsum_reverse, x, **config)
    assert _SERIAL_RESCAN in body
    assert "-1, -1)" not in body
    assert "scan_carry" not in body
    # The fallback rescans this tile's block-local rows, descending.
    assert "scan_out_pos = cutlass.Int32(indices_0 - pid_flat * _BLOCK_SIZE_0)" in body
    assert "x[pid_flat * _BLOCK_SIZE_0 + scan_index]" in body
    # The forward scan keeps the pre-built vector partition (the vector-load
    # hoist then turns the plain ``range`` into a constexpr loop).
    body = _codegen(_flat_cumsum, x, **config)
    assert _SERIAL_RESCAN not in body
    assert re.search(r"for lane_0 in (cutlass\.range_constexpr|range)\(32\):", body)
    assert "for vec_lane_0 in cutlass.range_constexpr(4):" in body
    assert "scan_pos = cutlass.Int32(lane_0) * 4 + cutlass.Int32(vec_lane_0)" in body
    assert "scan_rest = scan_pos != cutlass.Int32(0)" in body


def test_reverse_masked_cross_warp_scan_tracks_validity_through_smem() -> None:
    # 100 rows on 128 threads (4 warps): the padded rows come first in scan
    # order, so validity rides next to the values through the shuffles, the
    # shared-memory warp totals and the exclusive warp prefix.
    body = _codegen(
        _column_cumsum_reverse,
        (
            torch.zeros(100, 3, device=CPU_DEVICE),
            torch.zeros(100, 3, device=CPU_DEVICE),
        ),
        cute_scan_warp_totals=False,
    )
    assert _SERIAL_RESCAN not in body
    assert re.search(r"mask_1 = .*indices_1 < 100", body)
    assert body.count("cute.arch.shuffle_sync_down(") == 10  # values + validity
    assert "cute.arch.shuffle_sync_down(cutlass.Int32(mask_1), 1)" in body
    assert "scan_smem_valid_ptr = cute.arch.alloc_smem(cutlass.Int32, 32)" in body
    assert "if scan_lane == 0:" in body
    assert "scan_step = cutlass.Int32(3) - scan_j" in body
    assert "scan_before = scan_step > scan_warp" in body
    assert body.count("cute.arch.sync_threads()") == 2


# ---------------------------------------------------------------------------
# Transactional lane-loop reversal
# ---------------------------------------------------------------------------


def _device_loop_owner(device_loop: ast.For) -> Any:
    return SimpleNamespace(for_node=device_loop, scan_lane_directions={})


def _geometry(owner: Any, lane_var: str) -> Any:
    return scan_ops._CuteScanGeometry(
        block_id=1,
        extent=8,
        threads=1,
        lane_var=lane_var,
        lane_steps=8,
        vec_lane_var=None,
        vec_width=1,
        strided=False,
        inner_lanes=(),
        mask_expr=None,
        owner=owner,
    )


def _for(source: str) -> ast.For:
    return cast("ast.For", ast.parse(source).body[0])


def _grid(lane_var: str = "lane_0") -> tile_strategy.DeviceGridState:
    grid = tile_strategy.DeviceGridState(
        strategy=cast("Any", SimpleNamespace(block_ids=[0])), block_id_to_info={}
    )
    grid.lane_loops.append((lane_var, 8))
    return grid


def _vector_partition(grid: tile_strategy.DeviceGridState, lane_var: str) -> None:
    outer = _create_lane_loop(lane_var, 2, [_for("for i in x:\n pass")])
    vloop = _for("for vec_lane_0 in cutlass.range_constexpr(4):\n    pass")
    grid.vec_lane_wrappers[lane_var] = tile_strategy.VecLaneWrapper(
        outer_for=outer,
        vloop=vloop,
        vec_lane_var="vec_lane_0",
        base_index_var="lane_base_0",
    )


def test_device_loop_reversal_flips_every_lane_loop_and_records_the_direction() -> None:
    inner = _for("for i in x:\n    pass")
    lane_loop = _create_lane_loop("lane_1", 8, [inner])
    tail_loop = _create_lane_loop("lane_1", 8, [_for("for j in y:\n pass")])
    device_loop = _for("for tile_offset_1 in range(0, 256, 64):\n    pass")
    device_loop.body = [lane_loop, tail_loop]
    owner = _device_loop_owner(device_loop)
    assert scan_ops._cute_scan_prepare_lane_direction(_geometry(owner, "lane_1"), True)
    # Every loop over the scan lanes runs backwards; unrelated loops are kept.
    assert ast.unparse(lane_loop.iter) == "range(7, -1, -1)"
    assert ast.unparse(tail_loop.iter) == "range(7, -1, -1)"
    assert ast.unparse(inner.iter) == "x"
    assert ast.unparse(device_loop.iter) == "range(0, 256, 64)"
    assert owner.scan_lane_directions == {"lane_1": True}
    # A second reverse scan over the same lanes agrees without touching them;
    # a forward scan disagrees and must fall back.
    assert scan_ops._cute_scan_prepare_lane_direction(_geometry(owner, "lane_1"), True)
    assert ast.unparse(lane_loop.iter) == "range(7, -1, -1)"
    assert not scan_ops._cute_scan_prepare_lane_direction(
        _geometry(owner, "lane_1"), False
    )


def test_failed_device_loop_reversal_mutates_nothing() -> None:
    lane_loop = _create_lane_loop("lane_1", 8, [_for("for i in x:\n pass")])
    stale = _create_lane_loop("lane_1", 8, [_for("for j in y:\n pass")])
    assert _reverse_lane_loop_iter(stale)
    device_loop = _for("for tile_offset_1 in range(0, 256, 64):\n    pass")
    device_loop.body = [lane_loop, stale]
    owner = _device_loop_owner(device_loop)
    # ``stale`` is not in the plain ascending form: the whole request fails
    # before ``lane_loop`` is rewritten and no direction is recorded.
    assert not scan_ops._cute_scan_prepare_lane_direction(
        _geometry(owner, "lane_1"), True
    )
    assert ast.unparse(lane_loop.iter) == "range(8)"
    assert ast.unparse(stale.iter) == "range(7, -1, -1)"
    assert owner.scan_lane_directions == {}
    # No lane loop at all is a failure too, not a silent forward scan.
    device_loop.body = []
    assert not scan_ops._cute_scan_prepare_lane_direction(
        _geometry(owner, "lane_1"), True
    )
    assert owner.scan_lane_directions == {}


def test_a_later_loop_over_the_same_lanes_claims_and_reverses_its_own_loops() -> None:
    # Two device loops over one block share the lane variable.  The second
    # loop's scans claim that loop's lane loops, whatever the first claimed.
    def device_loop() -> tuple[ast.For, ast.For]:
        lane_loop = _create_lane_loop("lane_1", 8, [_for("for i in x:\n pass")])
        loop = _for("for tile_offset_1 in range(0, 256, 64):\n    pass")
        loop.body = [lane_loop]
        return loop, lane_loop

    first, first_lanes = device_loop()
    assert scan_ops._cute_scan_prepare_lane_direction(
        _geometry(_device_loop_owner(first), "lane_1"), True
    )
    second, second_lanes = device_loop()
    owner = _device_loop_owner(second)
    assert scan_ops._cute_scan_prepare_lane_direction(_geometry(owner, "lane_1"), True)
    assert ast.unparse(first_lanes.iter) == "range(7, -1, -1)"
    assert ast.unparse(second_lanes.iter) == "range(7, -1, -1)"
    third, third_lanes = device_loop()
    owner = _device_loop_owner(third)
    assert scan_ops._cute_scan_prepare_lane_direction(_geometry(owner, "lane_1"), False)
    assert ast.unparse(third_lanes.iter) == "range(8)"
    assert owner.scan_lane_directions == {"lane_1": False}


def test_grid_reversal_is_recorded_and_applied_when_the_loop_is_built() -> None:
    grid = _grid()
    assert scan_ops._cute_scan_prepare_lane_direction(_geometry(grid, "lane_0"), True)
    assert grid.reversed_lane_vars == {"lane_0"}
    assert grid.scan_lane_directions == {"lane_0": True}
    body = ast.parse("value = lane_0 + 1").body
    # ``wrap_body`` runs the compile environment's backend passes.
    with CompileEnvironment(torch.device("cpu"), helion.Settings(backend="cute")):
        (loop,) = grid.wrap_body(cast("list[ast.AST]", list(body)))
    assert isinstance(loop, ast.For)
    assert ast.unparse(loop.iter) == "range(7, -1, -1)"
    assert ast.unparse(loop.body[0]) == "value = lane_0 + 1"


def test_grid_reversal_declines_a_vector_partition_without_recording() -> None:
    grid = _grid()
    _vector_partition(grid, "lane_0")
    assert not scan_ops._cute_scan_prepare_lane_direction(
        _geometry(grid, "lane_0"), True
    )
    assert grid.reversed_lane_vars == set()
    assert grid.scan_lane_directions == {}
    wrapper = grid.vec_lane_wrappers["lane_0"]
    assert ast.unparse(wrapper.outer_for.iter) == "range(2)"
    assert ast.unparse(wrapper.vloop.iter) == "cutlass.range_constexpr(4)"


def test_wrap_body_refuses_to_reverse_a_vector_partition() -> None:
    grid = _grid()
    _vector_partition(grid, "lane_0")
    grid.reversed_lane_vars.add("lane_0")
    body = ast.parse("value = lane_base_0 + vec_lane_0").body
    # The refusal names the backend of the compile environment.
    with (
        CompileEnvironment(torch.device("cpu"), helion.Settings(backend="cute")),
        pytest.raises(helion.exc.BackendUnsupported, match="vectorised lane loop"),
    ):
        grid.wrap_body(cast("list[ast.AST]", list(body)))


# ---------------------------------------------------------------------------
# Reversed lane loops: extent, and the interchanged reductions they wrap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("constexpr", [False, True])
def test_static_extent_reads_a_reversed_lane_loop(constexpr: bool) -> None:
    loop = _create_lane_loop(
        "lane_0", 8, [_for("for i in x:\n    pass")], constexpr=constexpr
    )
    assert _static_lane_loop_extent(loop) == 8
    assert _reverse_lane_loop_iter(loop)
    # The reversed bounds parse as negated literals, not as constants.
    assert isinstance(cast("ast.Call", loop.iter).args[1], ast.UnaryOp)
    assert _static_lane_loop_extent(loop) == 8
    assert _lane_loop_extent(loop) == 8
    # Passes that re-emit the lanes ascending match only the ascending form.
    assert _ascending_lane_loop_form(loop) is None


def test_lane_loop_extent_reads_a_reversed_one_lane_loop() -> None:
    """``_reverse_lane_loop_iter`` turns ``range(1)`` into ``range(0, -1, -1)``,
    whose extent read asserted a single range argument."""
    loop = _create_lane_loop("lane_0", 1, [_for("for i in x:\n    pass")])
    assert _lane_loop_extent(loop) == 1
    assert _reverse_lane_loop_iter(loop)
    assert ast.unparse(loop.iter) == "range(0, -1, -1)"
    assert _lane_loop_extent(loop) == 1


@pytest.mark.parametrize(
    "iterator",
    [
        "range(1)",
        "range(0, -1, -1)",
        "range(7, -1, -2)",
        "range(7, 0, -1)",
        "range(7, --1, -1)",
        "range(n - 1, -1, -1)",
        "range(0, 8)",
        "cutlass.range(8)",
    ],
)
def test_static_extent_rejects_other_lane_loop_iterators(iterator: str) -> None:
    loop = _for(f"for lane_0 in {iterator}:\n    pass")
    assert _static_lane_loop_extent(loop) is None


def _rows_and_slabs() -> tuple[torch.Tensor, ...]:
    return (
        torch.zeros(64, 128, device=CPU_DEVICE),
        torch.zeros(64, 32, 128, device=CPU_DEVICE),
    )


# One thread walks the 128 scanned columns of a row: a grid lane loop that
# also wraps the device loop over ``tile_k``.
_ROW_LANES = {"block_sizes": [32, 32], "num_threads": [32, 32, 1]}
# Eight rows of a tile on one thread: a lane loop around the column loop.
_COLUMN_LANES = {
    "block_sizes": [8, 32],
    "num_threads": [1, 32],
    "cute_vector_widths": [1, 1],
    "cute_lane_layouts": ["strided", "strided"],
}


def test_reversed_lane_loop_drops_interchanged_first_pass_stores() -> None:
    # The device loop's sums over the reversed lanes are interchanged: a
    # second nest runs the lanes inside ``tile_k``, so the first nest's
    # per-lane partial stores of ``totals`` (and the loads feeding them) are
    # overwritten and go, as they do for an ascending lane loop.
    # Their emptied loop over ``tile_k`` goes too: the first nest keeps the scan.
    body = _codegen(reverse_scan_then_row_sums, _rows_and_slabs(), **_ROW_LANES)
    assert body.count("for synthetic_lane_1 in range(127, -1, -1):") == 2
    assert "scan_rest = scan_pos != cutlass.Int32(127)" in body
    assert "scan_carry = scan_out" in body
    assert body.count("(totals.iterator") == 1
    assert body.count("(y.iterator") == 1
    assert body.count("for tile_offset_2 in range(") == 1
    assert "sum_1_lane_acc = sum_1_lane_acc + cutlass.Float32(" in body


def test_reversed_lane_loop_drops_a_first_pass_left_without_effects() -> None:
    # The atomic consumer leaves the first nest; its column loop then holds
    # only dead loads and goes, and the reversed lane loop keeps the scan.
    body = _codegen(
        reverse_scan_then_column_sums,
        (torch.zeros(37, 100, device=CPU_DEVICE), torch.zeros(37, device=CPU_DEVICE)),
        **_COLUMN_LANES,
    )
    assert body.count("for lane_0 in range(7, -1, -1):") == 2
    assert "scan_carry_valid = scan_valid" in body
    assert body.count("for tile_offset_1 in range(") == 1
    assert body.count("(x.iterator") == 1
    assert body.count("cute.arch.atomic_add(") == 1


def test_reversed_interchanged_in_place_update_drops_its_partial_store() -> None:
    # The final nest loads ``y``, so the first nest's partial store of it goes
    # (the final nest would read it back) and the final nest updates ``y`` in
    # place over the descending lanes; the first nest keeps only the scan.
    body = _codegen(reverse_scan_then_centering, _rows_and_slabs(), **_ROW_LANES)
    assert body.count("for synthetic_lane_1 in range(127, -1, -1):") == 3
    assert "scan_carry = scan_out" in body
    assert body.count("for tile_offset_2 in range(") == 1
    # The final nest's accumulate load and its consume load and store.
    assert body.count("(y.iterator") == 3
    # ``out`` (the scan) and ``y`` (the update).
    assert body.count(").store(") == 2


def _reverse_scan_then_recentering(
    x: torch.Tensor, y: torch.Tensor, passes: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Every pass re-centers the same rows in place and adds up what it read.
    out = torch.empty_like(x)
    totals = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :] = hl.cumsum(x[i, :], dim=1, reverse=True)
        acc = hl.zeros([i, y.size(1)], dtype=torch.float32)
        for _ in hl.grid(passes):
            row = y[i, :]
            acc = acc + row
            y[i, :] = row - row.sum(-1, keepdim=True)
        totals[i, :] = acc
    return out, y, totals


# One thread walks a row's 128 scanned columns around the ``hl.grid`` loop.
_ROW_LANES_AROUND_A_GRID = {"num_threads": [32, 1]}


def test_reversed_interchanged_in_place_update_keeps_a_load_of_its_own_row() -> None:
    # The first nest adds up the rows it loads ahead of the update.  Each
    # iteration loads only the row ``y[i, k, :]`` it updates, which no other
    # iteration writes, so the load still reads what the kernel started from
    # once the partial store is dropped.
    body = _codegen(
        reverse_scan_then_centering_with_totals,
        (
            torch.zeros(64, 128, device=CPU_DEVICE),
            torch.zeros(64, 8, 128, device=CPU_DEVICE),
        ),
        **_ROW_LANES_AROUND_A_GRID,
    )
    assert body.count("for synthetic_lane_1 in range(127, -1, -1):") == 3
    # The first nest's load and the final nest's accumulate and consume
    # loads and store.
    assert body.count("(y.iterator") == 4
    # ``out``, ``totals`` and ``y`` once each.
    assert body.count(").store(") == 3


def test_reversed_interchanged_update_of_the_same_row_in_every_pass_is_refused() -> (
    None
):
    # Every pass of the loop loads the row the previous one updated; the
    # first nest's load would read the value the kernel started from.
    with pytest.raises(helion.exc.BackendUnsupported, match="another serial iteration"):
        _codegen(
            _reverse_scan_then_recentering,
            (
                torch.zeros(64, 128, device=CPU_DEVICE),
                torch.zeros(64, 128, device=CPU_DEVICE),
                3,
            ),
            **_ROW_LANES_AROUND_A_GRID,
        )
