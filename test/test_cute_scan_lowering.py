"""GPU-free codegen checks for the CuTe ``hl.associative_scan`` lowering.

Every test binds a kernel on CPU tensors and inspects ``bound.to_code`` for the
register / warp-shuffle scan shapes documented in ``cute/scan_ops.py``.
"""

from __future__ import annotations

import ast
import math
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from unittest.mock import patch

import numpy as np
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
from helion._compiler.cute.state import cute_env_state
from helion._compiler.tile_dependency import kernel_evaluator
from helion._testing import patch_cute_mma_support
from helion._testing import skipUnlessBackends
from helion._testing import skipUnlessCuteAvailable
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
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
from helion._testing.cute_stored_row_kernels import clear_ahead_of_a_cumsum
from helion._testing.cute_stored_row_kernels import clear_ahead_of_a_sort
from helion._testing.cute_stored_row_kernels import clear_ahead_of_a_top_1
from helion._testing.cute_stored_row_kernels import cumsum_beside_a_gathered_row
from helion._testing.cute_stored_row_kernels import cumsum_in_place
from helion._testing.cute_stored_row_kernels import cumsum_into
from helion._testing.cute_stored_row_kernels import sort_in_a_branch
from helion._testing.cute_stored_row_kernels import sort_in_place
from helion._testing.cute_stored_row_kernels import sort_into_a_view
from helion._testing.cute_stored_row_kernels import sort_into_the_next_columns
from helion._testing.cute_stored_row_kernels import sort_later_rows
from helion._testing.cute_stored_row_kernels import stored_row_results
from helion._testing.cute_thread_model import execute_thread_program
from helion._testing.cute_thread_simulator import execute_pointwise_thread_program
from helion.autotuner.aot_cache import AOTAutotuneCache
import helion.language as hl
from helion.language import memory_ops
from helion.runtime.ref_mode import RefMode

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from pathlib import Path

    from torch.fx import Node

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
    fn: Callable[..., torch.Tensor | None],
    args: tuple[object, ...],
    *,
    static_shapes: bool = True,
    **overrides: Any,
) -> str:
    """The module generated for ``fn`` at its default config with ``overrides``."""
    kernel = helion.kernel(fn, backend="cute", static_shapes=static_shapes)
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


@skipUnlessCuteAvailable("compiles the serial reread offline")
def test_serial_scan_replays_integer_to_bf16_rounding(tmp_path: Path) -> None:
    from helion._testing.cute_offline import compile_offline

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scan(x, out):
        for rows, cols in hl.tile(x.size()):
            values = x[rows, cols].float().bfloat16()
            out[rows, cols] = hl.associative_scan(_add, values, dim=0)
        return out

    x = torch.full((64, 128), 16842753, dtype=torch.int64)
    args = (x, torch.empty_like(x, dtype=torch.bfloat16))
    with cpu_target():
        bound = cpu_bind(scan, args)
        config = helion.Config(
            block_sizes=[32, 128],
            num_threads=[4, 32],
            cute_lane_layouts=["blocked", "blocked"],
        )
        source = bound.to_code(config)
    assert _SERIAL_RESCAN in source
    ptx = compile_offline(bound, args, source, tmp_path).ptx
    assert "cvt.rn.f32.s64" in ptx and "cvt.rn.bf16.s64" not in ptx, ptx


def _permuted_rows(columns: int = 16) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.stack(
        [torch.randperm(columns, generator=generator) + 1.0 for _ in range(4)]
    )


@pytest.mark.parametrize(
    ("kernel", "threads", "copied"),
    [
        # A thread stores the elements of its first lane before it ranks the row
        # for its second one, unless it has one lane.
        (sort_in_place, 4, True),
        (sort_in_place, 16, False),
        (sort_into_a_view, 4, True),
        (sort_into_the_next_columns, 4, True),
        (sort_into_the_next_columns, 16, False),
        # The copy stands ahead of the branch, and reads no row behind the last.
        (sort_in_a_branch, 4, True),
        (sort_later_rows, 4, True),
        # A store between the load and the sort, for one lane too.
        (clear_ahead_of_a_sort, 16, True),
    ],
)
def test_a_sort_reads_its_row_as_it_was_loaded(
    kernel: Callable[..., None], threads: int, copied: bool
) -> None:
    x = _permuted_rows()
    out = torch.zeros_like(x)
    expected = stored_row_results(kernel, x)
    code = _generated(kernel, (x, out), block_sizes=[1], num_threads=[1, threads])
    execute_thread_program(code, (x, out))
    assert torch.equal(x, expected[0]) and torch.equal(out, expected[1])
    assert ("reread_row" in code) is copied


def test_a_top_k_of_one_element_keeps_the_loaded_value() -> None:
    x = _permuted_rows()
    out = torch.zeros_like(x)
    expected = stored_row_results(clear_ahead_of_a_top_1, x)
    code = _generated(
        clear_ahead_of_a_top_1, (x, out), block_sizes=[1], num_threads=[1]
    )
    execute_thread_program(code, (x, out))
    assert torch.equal(x, expected[0]) and torch.equal(out, expected[1])


@pytest.mark.parametrize("kernel", [cumsum_in_place, clear_ahead_of_a_cumsum])
def test_the_serial_scan_reads_its_row_as_it_was_loaded(
    kernel: Callable[..., None],
) -> None:
    x = _permuted_rows()
    out = torch.zeros_like(x)
    expected = stored_row_results(kernel, x)
    code = _generated(
        kernel,
        (x, out),
        block_sizes=[1, 16],
        num_threads=[1, 4],
        cute_lane_layouts=["blocked", "blocked"],
    )
    execute_thread_program(code, (x, out))
    assert torch.equal(x, expected[0]) and torch.equal(out, expected[1])
    assert _SERIAL_RESCAN in code and "reread_row" in code


def test_a_disjoint_output_keeps_the_serial_scan_code() -> None:
    x = torch.empty(3, 64)
    args = (x, torch.empty_like(x))
    kernel = helion.kernel(cumsum_into, backend="cute", static_shapes=True)
    bound = cpu_bind(kernel, args)
    config = helion.Config(block_sizes=[1, 64], num_threads=[1, 8])
    code = bound.to_code(config)
    assert _SERIAL_RESCAN in code
    # Compare the entire module with the walk when no store reaches the load.
    with patch.object(scan_ops, "_stores_before_reread", return_value=set()):
        assert code == bound.to_code(config)


def test_the_copy_of_a_row_stands_where_a_packet_took_the_statement_ahead() -> None:
    # The packet of ``source`` takes the load of its row index, the last
    # statement ahead of the scanned load, out of the loop over its lanes.
    code = _generated(
        cumsum_beside_a_gathered_row,
        (torch.zeros(4, 64), torch.zeros(4, 64)),
        block_sizes=[1, 64],
        num_threads=[1, 16],
        cute_vector_widths=[1, 4],
    )
    assert "reread_row" in code


def _clear_behind_a_top_3(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        out[row, :3], _ = torch.topk(x[row, :], 3, dim=-1)
        x[row, :] = 0


def _clear_behind_a_top_1_and_a_reverse_scan(
    x: torch.Tensor, out: torch.Tensor
) -> None:
    source = x.clone()
    for row in hl.tile(x.size(0)):
        out[row, :1], _ = torch.topk(x[row, :], 1, dim=-1)
        x[row, :] = hl.cumsum(source[row, :], dim=1, reverse=True)


def _top_1_in_place_and_a_reverse_scan(x: torch.Tensor, out: torch.Tensor) -> None:
    source = x + 0.5
    for row in hl.tile(x.size(0)):
        x[row, :1], _ = torch.topk(x[row, :], 1, dim=-1)
        whole = source[row, :].int().float()
        out[row, :] = hl.cumsum(whole, dim=1, reverse=True)


def test_a_reverse_scan_behind_a_top_1_turns_the_lanes() -> None:
    # It runs the lanes from the last one on.  With the lanes held in their order for
    # the top-1, each element of a thread would read all of ``source`` again.
    x = _permuted_rows()
    out = torch.zeros_like(x)
    expected = x.flip(-1).cumsum(-1).flip(-1)
    code = _generated(
        _top_1_in_place_and_a_reverse_scan,
        (x, out),
        block_sizes=[1],
        num_threads=[1, 1],
    )
    execute_thread_program(code, (x, out))
    assert torch.equal(out, expected) and _SERIAL_RESCAN not in code
    # Only the lane that holds the top-1 stores to the row, so it may come last.
    assert "range(15, -1, -1)" in code and "reread_row" not in code


def _top_1_in_place_of_each_slice_and_a_reverse_scan(
    x: torch.Tensor, z: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        factor = scale[row, :]
        x[row, :, :1], _ = torch.topk(x[row, :, :], 1, dim=-1)
        back = hl.cumsum(z[row, :, :], dim=2, reverse=True)
        out[row, :, :] = back * factor[:, None, :]


def _top_1_in_place_in_a_branch_and_a_reverse_scan(
    x: torch.Tensor, z: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0) - 1):
        if scale[0, 0] == 0:
            x[row + 1, :1], _ = torch.topk(x[row + 1, :], 1, dim=-1)
        out[row, :] = hl.cumsum(z[row, :], dim=1, reverse=True)


@pytest.mark.parametrize(
    ("kernel", "shape", "static_shapes"),
    [
        (_top_1_in_place_of_each_slice_and_a_reverse_scan, (4, 3, 16), False),
        (_top_1_in_place_in_a_branch_and_a_reverse_scan, (4, 16), True),
    ],
)
def test_a_top_1_in_place_needs_no_copy_in_either_order(
    kernel: Callable[..., None], shape: tuple[int, ...], static_shapes: bool
) -> None:
    # The copy would have no place in these.
    x = torch.stack([torch.randperm(16) + 1.0 for _ in range(math.prod(shape) // 16)])
    x, z = x.view(shape), torch.arange(math.prod(shape)).view(shape) % 5 + 1.0
    scale, out = torch.arange(64.0).view(4, 16), torch.zeros(shape)
    args = (x, z, scale, out)
    top, back = x.amax(-1), z.flip(-1).cumsum(-1).flip(-1)
    code = _generated(
        kernel,
        args,
        static_shapes=static_shapes,
        block_sizes=[1],
        num_threads=[1] * len(shape),
    )
    execute_thread_program(code, args)
    assert "range(15, -1, -1)" in code and "reread_row" not in code
    if kernel is _top_1_in_place_of_each_slice_and_a_reverse_scan:
        assert torch.equal(x[..., 0], top) and torch.equal(out, back * scale[:, None])
    else:
        assert torch.equal(x[1:, 0], top[1:]) and torch.equal(out[:-1], back[:-1])


def _clear_behind_a_top_1_and_a_scan_of_the_rows(
    x: torch.Tensor, out: torch.Tensor
) -> None:
    source = x.clone()
    for row in hl.tile(x.size(0)):
        out[row, :1], _ = torch.topk(x[row, :], 1, dim=-1)
        x[row, :] = hl.cumsum(source[row, :], dim=0, reverse=True)


def _clear_behind_a_top_1_and_a_reverse_scan_of_a_sorted_row(
    x: torch.Tensor, out: torch.Tensor
) -> None:
    source = x.clone()
    for row in hl.tile(x.size(0)):
        for column in hl.tile(x.size(1)):
            out[row, :1], _ = torch.topk(x[row, column], 1, dim=-1)
            ordered, _ = torch.sort(source[row, column], dim=-1)
            x[row, column] = hl.cumsum(ordered, dim=1, reverse=True)


def _clear_behind_a_top_1_and_a_reverse_scan_of_one_column(
    x: torch.Tensor, out: torch.Tensor
) -> None:
    source = x[:, 5:6].clone()
    for row in hl.tile(x.size(0)):
        out[row, :1], _ = torch.topk(x[row, :], 1, dim=-1)
        x[row, :] = 0
        out[row, 1:2] = hl.cumsum(source[row, :], dim=1, reverse=True)


def _clear_behind_a_top_3_of_a_tile(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        for column in hl.tile(x.size(1)):
            out[row, :3], _ = torch.topk(x[row, column], 3, dim=-1)
            x[row, column] = 0


@pytest.mark.parametrize(
    ("kernel", "k", "blocks", "threads", "copied"),
    [
        # The first lanes of four threads hold the first four elements, and the
        # later ones pick none, whatever they read.
        (_clear_behind_a_top_3, 3, [1], 4, False),
        (_clear_behind_a_top_3, 3, [1], 2, True),
        # A tile gives each thread neighbors.
        (_clear_behind_a_top_3_of_a_tile, 3, [1, 16], 4, True),
        # The scan runs the lanes from the last one on.
        (_clear_behind_a_top_1_and_a_reverse_scan, 1, [1], 1, True),
        # These do not: they run along the rows, along one element, and by reading the
        # sorted row again for each lane.
        (_clear_behind_a_top_1_and_a_scan_of_the_rows, 1, [1], 1, False),
        (_clear_behind_a_top_1_and_a_reverse_scan_of_one_column, 1, [1], 1, False),
        (
            _clear_behind_a_top_1_and_a_reverse_scan_of_a_sorted_row,
            1,
            [1, 16],
            1,
            False,
        ),
    ],
)
def test_a_top_k_that_the_first_lanes_hold_reads_memory_again(
    kernel: Callable[..., None], k: int, blocks: list[int], threads: int, copied: bool
) -> None:
    x = _permuted_rows()
    out = torch.zeros_like(x)
    expected = x.topk(k, -1).values
    code = _generated(kernel, (x, out), block_sizes=blocks, num_threads=[1, threads])
    execute_thread_program(code, (x, out))
    assert torch.equal(out[:, :k], expected)
    assert ("reread_row" in code) is copied


def _store_ahead_of_a_sort(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        x[row, :] = x[row, :] + 1
        out[row, :], _ = torch.sort(x[row, :], dim=-1)


def _store_ahead_of_a_top_3(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        x[row, :] = x[row, :] + 1
        out[row, :3], _ = torch.topk(x[row, :], 3, dim=-1)


def _store_ahead_of_a_sort_in_a_branch(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        if out[0, 0] == 0:
            x[row, :] = x[row, :] + 1
            x[row, :], _ = torch.sort(x[row, :], dim=-1)


def _store_through_a_view_ahead_of_a_sort(x: torch.Tensor, out: torch.Tensor) -> None:
    left, right = x[:, :-1], x[:, 1:]
    for row in hl.tile(x.size(0)):
        right[row, :] = 5
        if row.begin >= 0:
            if out[0, 0] == 0:
                out[row, 1:], _ = torch.sort(left[row, :], dim=-1)


def _sort_a_row_named_in_a_branch(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0) - 1):
        if out[0, 0] == 0:
            x[row + 1, :], _ = torch.sort(x[row + 1, :], dim=-1)


@pytest.mark.parametrize(
    "kernel",
    [
        _store_ahead_of_a_sort,
        _store_ahead_of_a_top_3,
        _store_ahead_of_a_sort_in_a_branch,
        _store_through_a_view_ahead_of_a_sort,
        _sort_a_row_named_in_a_branch,
    ],
)
def test_a_row_without_a_place_for_its_copy_needs_one_lane_to_a_thread(
    kernel: Callable[..., None],
) -> None:
    # The copy belongs behind the stores of all lanes, inside their loop, or
    # behind the row's index, inside the branch.
    x = _permuted_rows()
    out = torch.zeros_like(x)
    expected = x.clone(), out.clone()
    helion.kernel(kernel, ref_mode=RefMode.EAGER)(*expected)
    with pytest.raises(helion.exc.BackendUnsupported, match="would repeat"):
        _generated(kernel, (x, out), block_sizes=[1], num_threads=[1, 4])
    code = _generated(kernel, (x, out), block_sizes=[1], num_threads=[1, 16])
    execute_thread_program(code, (x, out))
    assert torch.equal(x, expected[0]) and torch.equal(out, expected[1])


def _sort_beside_a_store(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        x[row, 8:] = 0
        out[row, :8], _ = torch.sort(x[row, :8], dim=-1)


def _sort_beside_every_second_column(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        x[row, 1::2] = 0
        out[row, :8], _ = torch.sort(x[row, ::2], dim=-1)


def _sort_beside_later_steps(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        x[row, 8::2] = 0
        out[row, :4], _ = torch.sort(x[row, :8:2], dim=-1)


def _sort_the_even_columns(x: torch.Tensor, out: torch.Tensor) -> None:
    even, odd = x[:, ::2], x[:, 1::2]
    for row in hl.tile(x.size(0)):
        odd[row, :] = 0
        out[row, :8], _ = torch.sort(even[row, :], dim=-1)


def _sort_beside_a_later_tile(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        for column in hl.tile(8):
            x[row, column + 8] = 0
            out[row, column], _ = torch.sort(x[row, column], dim=-1)


def _sort_the_left_half(x: torch.Tensor, out: torch.Tensor) -> None:
    left, middle = x[:, :8], x[:, 8:12]
    for row in hl.tile(x.size(0)):
        middle[row, :] = 0
        out[row, :8], _ = torch.sort(left[row, :], dim=-1)


def _sort_the_right_half(x: torch.Tensor, out: torch.Tensor) -> None:
    left, right = x[:, :8], x[:, 8:]
    for row in hl.tile(x.size(0)):
        left[row, :] = 0
        out[row, 8:], _ = torch.sort(right[row, :], dim=-1)


# Each kernel is another step of the proof, which compares symbols with dynamic shapes.
@pytest.mark.parametrize("static_shapes", [True, False])
@pytest.mark.parametrize(
    ("kernel", "blocks"),
    [
        (_sort_beside_a_store, [1]),
        (_sort_beside_every_second_column, [1]),
        (_sort_beside_later_steps, [1]),
        (_sort_the_even_columns, [1]),
        (_sort_beside_a_later_tile, [1, 8]),
        (_sort_the_left_half, [1]),
        (_sort_the_right_half, [1]),
    ],
)
def test_a_store_beside_the_sorted_elements_needs_no_copy_of_them(
    kernel: Callable[..., None], blocks: list[int], static_shapes: bool
) -> None:
    x = _permuted_rows()
    out = torch.zeros_like(x)
    half = slice(8, 16) if kernel is _sort_the_right_half else slice(0, 8)
    loaded = x[:, half]
    if kernel in (_sort_beside_every_second_column, _sort_the_even_columns):
        loaded = x[:, ::2]
    elif kernel is _sort_beside_later_steps:
        half, loaded = slice(0, 4), x[:, :8:2]
    expected = loaded.sort(-1).values
    bound = helion.kernel(kernel, backend="cute", static_shapes=static_shapes).bind(
        (x, out)
    )
    code = bound.to_code(helion.Config(block_sizes=blocks, num_threads=[1, 2]))
    execute_thread_program(code, (x, out))
    assert torch.equal(out[:, half], expected) and "reread_row" not in code


@pytest.mark.parametrize("rows", [1, 2])
def test_every_second_column_of_padded_rows(rows: int) -> None:
    # The rows are 17 columns apart: the odd columns miss the even ones of each row, for
    # no row reaches the next one.
    x, out = torch.arange(68.0).view(4, 17)[:, :16], torch.zeros(4, 16)
    expected = x[:, ::2].clone()
    code = _generated(
        _sort_the_even_columns, (x, out), block_sizes=[rows], num_threads=[1, 2]
    )
    execute_thread_program(code, (x, out))
    assert torch.equal(out[:, :8], expected) and "reread_row" not in code


def _sort_the_first_heads(x: torch.Tensor, out: torch.Tensor) -> None:
    left, right = x[:, :2], x[:, 2:]
    for row, head in hl.tile([x.size(0), 2]):
        right[row, head, :] = 0
        out[row, head, :], _ = torch.sort(left[row, head, :], dim=-1)


def test_a_tensor_that_is_split_along_a_middle_dimension() -> None:
    # (With static shapes this kernel takes another sort, in shared memory.)
    x, out = torch.arange(128.0).flip(0).view(2, 4, 16), torch.zeros(2, 2, 16)
    expected = x[:, :2].sort(-1).values
    bound = helion.kernel(
        _sort_the_first_heads, backend="cute", static_shapes=False
    ).bind((x, out))
    code = bound.to_code(helion.Config(block_sizes=[1, 1], num_threads=[1, 1, 2]))
    execute_thread_program(code, (x, out))
    assert torch.equal(out, expected) and "reread_row" not in code
    assert not x[:, 2:].any()


def _sort_behind_a_store_from_the_end(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        loaded = x[row.begin, :]
        x[row.begin - 4, :] = 0  # the same one of four rows
        out[row.begin, :], _ = torch.sort(loaded, dim=-1)


def _sort_behind_a_store_to_a_window(x: torch.Tensor, out: torch.Tensor) -> None:
    windows = x.view(-1).unfold(0, 16, 8)
    for row in hl.tile(windows.size(0) - 1):
        loaded = windows[row, 8:]
        windows[row + 1, :8] = 0  # the same elements
        out[row, :8], _ = torch.sort(loaded, dim=-1)


def _sort_behind_a_store_to_every_fourth(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        loaded = x[row, ::2]
        x[row, ::4] = 0
        out[row, :8], _ = torch.sort(loaded, dim=-1)


@pytest.mark.parametrize("static_shapes", [True, False])
@pytest.mark.parametrize(
    "kernel",
    [
        _sort_behind_a_store_from_the_end,
        _sort_behind_a_store_to_a_window,
        _sort_behind_a_store_to_every_fourth,
    ],
)
def test_a_store_to_the_sorted_elements_by_other_indices(
    kernel: Callable[..., None], static_shapes: bool
) -> None:
    x, out = _permuted_rows(), torch.zeros(6, 16)
    bound = helion.kernel(kernel, backend="cute", static_shapes=static_shapes).bind(
        (x, out)
    )
    code = bound.to_code(helion.Config(block_sizes=[1], num_threads=[1, 1]))
    assert "reread_row" in code
    if not static_shapes:
        return
    # On one thread: nothing orders the threads of the windows
    # (KNOWN_GAPS.md, cute-ranked-row-beside-a-store-through-another-name).
    if kernel is _sort_behind_a_store_from_the_end:
        expected = x.sort(-1).values
    elif kernel is _sort_behind_a_store_to_every_fourth:
        expected = x[:, ::2].sort(-1).values
    else:
        expected = x.view(-1).unfold(0, 16, 8)[:6, 8:].sort(-1).values
    execute_thread_program(code, (x, out))
    assert torch.equal(out[: len(expected), : expected.size(1)], expected)


def _sort_into(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        out[row, :], _ = torch.sort(x[row, :], dim=-1)


def test_a_store_to_a_second_slice_asks_for_no_copy() -> None:
    # Two slices of one buffer may overlap for all that the trace knows.  Nothing would
    # order a copy and the stores of other threads through the other name.
    both = torch.stack([_permuted_rows(), torch.zeros(4, 16)])
    expected = both[0].sort(-1).values
    code = _generated(
        _sort_into, (both[0], both[1]), block_sizes=[1], num_threads=[1, 4]
    )
    execute_thread_program(code, (both[0], both[1]))
    assert torch.equal(both[1], expected) and "reread_row" not in code


def _store_by_another_name_ahead_of_a_sort(
    x: torch.Tensor, same: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        same[row, :] = x[row, :] + 1
        out[row, :], _ = torch.sort(x[row, :], dim=-1)


def test_a_store_by_another_name_ahead_of_the_load_is_read_again() -> None:
    # A copy would move ahead of the store, which has another name, and keep the old row.
    x, out = torch.arange(64.0).view(4, 16), torch.zeros(4, 16)
    expected = x + 1
    code = _generated(
        _store_by_another_name_ahead_of_a_sort,
        (x, x, out),
        block_sizes=[1],
        num_threads=[1, 1],
    )
    execute_thread_program(code, (x, x, out))
    assert torch.equal(out, expected) and "reread_row" not in code


def _sort_in_place_behind_a_store_by_another_name(
    x: torch.Tensor, same: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        same[row, :] = 0
        x[row, :], _ = torch.sort(x[row, :], dim=-1)


def test_a_sort_in_place_behind_a_store_by_another_name() -> None:
    # It needs the copy, which would move ahead of the store.
    x = torch.arange(64.0).view(4, 16)
    kernel = _sort_in_place_behind_a_store_by_another_name
    with pytest.raises(helion.exc.BackendUnsupported, match="may have the same memory"):
        _generated(kernel, (x, x), block_sizes=[1], num_threads=[1, 1])
    code = _generated(kernel, (x, x), block_sizes=[1], num_threads=[1, 16])
    execute_thread_program(code, (x, x))
    assert torch.equal(x, torch.zeros(4, 16))
    # Two tensors with memory of their own.
    x, other = _permuted_rows(), torch.ones(4, 16)
    expected = x.sort(-1).values
    code = _generated(kernel, (x, other), block_sizes=[1], num_threads=[1, 1])
    execute_thread_program(code, (x, other))
    assert torch.equal(x, expected) and torch.equal(other, torch.zeros(4, 16))


def _clear_by_two_names_in_a_branch(
    x: torch.Tensor, same: torch.Tensor, flag: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        if flag[0] == 0:
            same[row, :] = 0
            loaded = x[row, :]
            x[row, :] = 1
            out[row, :], _ = torch.sort(loaded, dim=-1)


@pytest.mark.parametrize("threads", [1, 16])
def test_a_copy_behind_a_store_by_another_name_is_refused(threads: int) -> None:
    # No barrier stands between the store of one thread and the copy of another.
    x = _permuted_rows()
    kernel, args = _clear_by_two_names_in_a_branch, (torch.zeros(1), torch.ones(4, 16))
    config = {"block_sizes": [1], "num_threads": [1, threads]}
    with pytest.raises(helion.exc.BackendUnsupported, match="may have the same memory"):
        _generated(kernel, (x, x, *args), **config)
    # Two tensors with memory of their own.
    expected = x.sort(-1).values
    code = _generated(kernel, (x, torch.ones(4, 16), *args), **config)
    execute_thread_program(code, (x, torch.ones(4, 16), *args))
    assert torch.equal(args[1], expected) and "reread_row" in code


def _store_by_another_name_behind_the_load(
    x: torch.Tensor, same: torch.Tensor, source: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        loaded = x[row, :]
        same[row, :] = 0
        x[row, :] = source[row, :]
        out[row, :], _ = torch.sort(loaded, dim=-1)


def test_a_copy_ahead_of_a_store_by_another_name_is_refused() -> None:
    # Nor does a barrier stand between the copy and a store behind the load.
    x = _permuted_rows()
    with pytest.raises(helion.exc.BackendUnsupported, match="may have the same memory"):
        _generated(
            _store_by_another_name_behind_the_load,
            (x, x, x.clone(), torch.zeros(4, 16)),
            block_sizes=[1],
            num_threads=[1, 16],
        )


def _sort_beside_a_sum(x: torch.Tensor, scale: torch.Tensor, y: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        factor = scale[row, :]
        value, _ = torch.sort(x[row, :], dim=-1)
        x[row, :] = value * factor + y[row, :].sum(-1, keepdim=True)


def _sort_a_stored_row_beside_a_sum(
    x: torch.Tensor, scale: torch.Tensor, y: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        factor = scale[row, :]
        x[row, :] = x[row, :] + 1
        value, _ = torch.sort(x[row, :], dim=-1)
        x[row, :] = value * factor + y[row, :].sum(-1, keepdim=True)


def _sort_and_scan_beside_a_sum(
    x: torch.Tensor, scale: torch.Tensor, y: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.sort(x[row, :], dim=-1)
        factor = hl.cumsum(scale[row, :], dim=1)
        x[row, :] = value * factor + y[row, :].sum(-1, keepdim=True)
        scale[row, :] = factor


@pytest.mark.parametrize(
    ("kernel", "threads", "y_columns", "copies"),
    [
        # The loop of the sum stands in that over the row, which would copy the row
        # again for each of its elements.
        (_sort_beside_a_sum, [1, 1, 1], 8, 1),
        # One loop adds up and one stores: the copy stands ahead of both.
        (_sort_beside_a_sum, [1, 1], 16, 1),
        (_sort_and_scan_beside_a_sum, [1, 1, 1], 8, 2),
    ],
)
def test_a_copy_beside_a_sum_stands_ahead_of_the_stores_to_its_row(
    kernel: Callable[..., None], threads: list[int], y_columns: int, copies: int
) -> None:
    x, scale = _permuted_rows(), torch.arange(64.0).view(4, 16) % 3 + 1
    y = torch.arange(4.0 * y_columns).view(4, y_columns)
    factor = scale.clone() if copies == 1 else scale.cumsum(1)
    expected = x.sort(-1).values * factor + y.sum(-1, keepdim=True)
    code = _generated(kernel, (x, scale, y), block_sizes=[1], num_threads=threads)
    execute_thread_program(code, (x, scale, y))
    assert torch.equal(x, expected) and torch.equal(scale, factor)
    assert code.count("= cute.make_rmem_tensor(") == copies


def test_a_copy_beside_a_sum_leaves_a_loop_that_stores_in_packets() -> None:
    # The loop collects the row, and the packets are stored behind it: the row was right
    # without a copy too.
    code = _generated(
        _sort_beside_a_sum,
        (_permuted_rows(), torch.ones(4, 16), torch.ones(4, 16)),
        block_sizes=[1],
        num_threads=[1, 1],
        cute_vector_widths=[4, 4],
    )
    copied = code.index("for reread_i in")
    collected = code.index("for synthetic_lane_1 in", copied)
    assert collected < code.index("_cute_store_u32_vec(x.iterator")


def _sort_in_a_branch_beside_a_sum(
    x: torch.Tensor, scale: torch.Tensor, y: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0), block_size=1):
        if row.begin == 0:
            value, _ = torch.sort(x[row, :], dim=-1)
            x[row, :] = value
        else:
            scale[row, 0] = y[row, :].sum(-1)


def test_a_copy_leaves_the_loop_of_a_branch_without_the_sum() -> None:
    # One loop runs over the elements of both rows.  It was cloned into both branches.
    x, total, y = _permuted_rows(), torch.zeros(4, 16), torch.arange(64.0).view(4, 16)
    expected = torch.cat((x[:1].sort(-1).values, x[1:]))
    code = _generated(_sort_in_a_branch_beside_a_sum, (x, total, y), num_threads=[1])
    execute_thread_program(code, (x, total, y))
    assert torch.equal(x, expected) and "reread_row" in code
    assert torch.equal(total[:, 0], y.sum(-1) * torch.tensor([0, 1, 1, 1]))


def _sort_a_masked_row_beside_a_sum(
    x: torch.Tensor, y: torch.Tensor, flag: torch.Tensor, stored: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        stored[row, 0] = 1
        live = flag[row, 0] != 0
        loaded = hl.load(x, [row, slice(None)], extra_mask=live[:, None])
        value, _ = torch.sort(loaded, dim=-1)
        x[row, :] = value + y[row, :].sum(-1, keepdim=True)


def test_a_copy_beside_a_sum_takes_its_mask_along() -> None:
    x, y = _permuted_rows(), torch.arange(64.0).view(4, 16)
    flag = torch.tensor([[0.0], [1.0], [0.0], [2.0]])
    kernel, args = _sort_a_masked_row_beside_a_sum, (x, y, flag, torch.zeros(4, 1))
    config = helion.Config(block_sizes=[1], num_threads=[1, 1])
    expected = x.sort(-1).values * (flag != 0) + y.sum(-1, keepdim=True)
    bound = helion.kernel(kernel, backend="cute", static_shapes=True).bind(args)
    code = bound.to_code(config)
    execute_thread_program(code, args)
    assert torch.equal(x, expected)
    ahead = code[: code.index("for synthetic_lane_1 in")]
    assert "for reread_i in" in ahead and "(flag.iterator" in ahead
    # A store ahead of the mask that writes the flag stays ahead of both.
    x = _permuted_rows()
    expected = x.sort(-1).values + y.sum(-1, keepdim=True)
    args = (x, y, flag, flag)
    code = _generated(kernel, args, block_sizes=[1], num_threads=[1, 1])
    execute_thread_program(code, args)
    assert torch.equal(x, expected) and "reread_row" in code


def _sort_a_masked_row_of_a_new_tensor(
    y: torch.Tensor, flag: torch.Tensor, stored: torch.Tensor
) -> torch.Tensor:
    x = torch.ones_like(y)
    for row in hl.tile(x.size(0)):
        stored[row, 0] = 1
        live = flag[row, 0] != 0
        loaded = hl.load(x, [row, slice(None)], extra_mask=live[:, None])
        value, _ = torch.sort(loaded, dim=-1)
        x[row, :] = value + y[row, :].sum(-1, keepdim=True)
    return x


def test_a_mask_stays_behind_a_store_in_a_module_that_checks_no_call() -> None:
    # No argument has the memory of the row, but two may have that of the flag.
    y = torch.arange(64.0).view(4, 16)
    args = (y, torch.zeros(4, 1), torch.zeros(4, 1))
    kernel = helion.kernel(
        _sort_a_masked_row_of_a_new_tensor, backend="cute", static_shapes=True
    )
    bound = kernel.bind(args)
    config = helion.Config(block_sizes=[1], num_threads=[1, 1])
    with bound.env.without_storage_facts():
        code = bound.to_code(config)
    flag = torch.zeros(4, 1)
    result = execute_thread_program(code, (y, flag, flag)).result
    assert "reread_row" in code and isinstance(result, torch.Tensor)
    assert torch.equal(result, 1 + y.sum(-1, keepdim=True).expand(4, 16))


def _sort_beside_a_sum_of_equal_numbers(x: torch.Tensor, scale: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.sort(x[row, :], dim=-1)
        total = value.sum(-1, keepdim=True)
        count = scale[row, 0][:, None].expand(-1, x.size(1)).sum(-1, keepdim=True)
        x[row, :] = value * count + total


def test_a_copy_leaves_the_loop_that_adds_up_its_row() -> None:
    # The loop adds up both sums.  All that leaves it is the copy: one sum has the same
    # addend for each element, and counts it 16 times.
    x, scale = _permuted_rows(), torch.arange(64.0).view(4, 16)
    expected = x.sort(-1).values * 16 * scale[:, :1] + x.sum(-1, keepdim=True)
    code = _generated(
        _sort_beside_a_sum_of_equal_numbers,
        (x, scale),
        block_sizes=[1],
        num_threads=[1, 1],
    )
    execute_thread_program(code, (x, scale))
    assert torch.equal(x, expected) and "reread_row" in code


def _scan_rows_of_a_slice_backwards_beside_a_sum(
    x: torch.Tensor, scale: torch.Tensor, y: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        factor = scale[row, :]
        value = hl.cumsum(x[row, :, :], dim=2, reverse=True)
        total = y[row, :].sum(-1)
        x[row, :, :] = value * factor[:, None, :] + total[:, None, None]


def _scan_rows_of_a_slice_backwards_twice_beside_a_sum(
    x: torch.Tensor, scale: torch.Tensor, y: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        factor = scale[row, :]
        value = hl.cumsum(x[row, :, :], dim=2, reverse=True)
        value = value + hl.cumprod(x[row, :, :], dim=2, reverse=True)
        total = y[row, :].sum(-1)
        x[row, :, :] = value * factor[:, None, :] + total[:, None, None]


@pytest.mark.parametrize(
    ("kernel", "slices"),
    [
        (_scan_rows_of_a_slice_backwards_beside_a_sum, 3),
        # More than a parallel scan could carry.
        (_scan_rows_of_a_slice_backwards_beside_a_sum, 300),
        (_scan_rows_of_a_slice_backwards_twice_beside_a_sum, 3),
    ],
)
def test_a_reverse_scan_on_one_thread_needs_no_copy(
    kernel: Callable[..., None], slices: int
) -> None:
    # Each element takes those behind it, and the loop stores from the first one on.
    x = torch.arange(64.0 * slices).view(4, slices, 16) % 3
    scale, y = torch.arange(64.0).view(4, 16) % 3, torch.arange(32.0).view(4, 8)
    value = x.flip(2).cumsum(2).flip(2)
    if kernel is _scan_rows_of_a_slice_backwards_twice_beside_a_sum:
        value = value + x.flip(2).cumprod(2).flip(2)
    expected = value * scale[:, None] + y.sum(-1)[:, None, None]
    code = _generated(kernel, (x, scale, y), block_sizes=[1], num_threads=[1, 1, 1, 1])
    execute_thread_program(code, (x, scale, y))
    assert torch.equal(x, expected) and "reread_row" not in code


def _scan_a_row_backwards_and_store_its_first_element(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, first: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        value = hl.cumsum(x[row, :], dim=1, reverse=True)
        value = value + y[row, :].sum(-1, keepdim=True)
        out[row, :] = value
        hl.store(x, [row, slice(None)], value, extra_mask=first[row, :] > 0)


def test_a_reverse_scan_of_a_row_in_one_address_needs_the_copy() -> None:
    # What the first lane stores is the whole row for the lanes behind it.
    x, first = torch.ones(4, 1).expand(4, 16), torch.eye(1, 16).expand(4, 16)
    out = torch.zeros(4, 16)
    args = (x, torch.zeros(4, 16), out, first)
    kernel = _scan_a_row_backwards_and_store_its_first_element
    code = _generated(kernel, args, block_sizes=[1], num_threads=[1, 1])
    execute_thread_program(code, args)
    assert torch.equal(out, torch.arange(16.0, 0.0, -1.0).expand(4, 16))
    assert torch.equal(x[:, 0], torch.full((4,), 16.0)) and "reread_row" in code


def _scan_a_row_backwards_in_a_loop(x: torch.Tensor, weight: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        total = hl.zeros([row, 16])
        for i in hl.grid(weight.size(0)):
            total = total + hl.cumsum(x[row, :], dim=1, reverse=True) * weight[i]
        x[row, :] = total


@pytest.mark.parametrize("threads", [1, 4])
def test_a_reverse_scan_in_a_loop_ahead_of_the_store_needs_no_copy(
    threads: int,
) -> None:
    # Each lane of a thread runs the loop, and stores its element behind it.
    x, weight = _permuted_rows(), torch.tensor([1.0, 2.0])
    expected = 3 * x.flip(1).cumsum(1).flip(1)
    kernel, config = _scan_a_row_backwards_in_a_loop, {"num_threads": [1, threads]}
    code = _generated(kernel, (x, weight), block_sizes=[1], **config)
    execute_thread_program(code, (x, weight))
    assert torch.equal(x, expected) and "reread_row" not in code


def _scan_backwards_behind_a_scan_in_a_loop(
    x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        total = hl.zeros([row, 16])
        for i in hl.grid(weight.size(0)):
            total = total + hl.cumsum(x[row, :16], dim=1, reverse=True) * weight[i]
        x[row, 16:] = total
        out[row, :] = hl.cumsum(y[row, :].int().float(), dim=1, reverse=True)


def test_a_scan_of_what_no_store_reaches_leaves_the_lanes_to_others() -> None:
    # The second scan runs the thread's lanes from the last one on.
    x, y = torch.arange(128.0).view(4, 32) % 5, torch.full((4, 16), 1.5)
    weight, out = torch.tensor([1.0, 2.0]), torch.zeros(4, 16)
    expected = 3 * x[:, :16].flip(1).cumsum(1).flip(1)
    code = _generated(
        _scan_backwards_behind_a_scan_in_a_loop,
        (x, y, weight, out),
        block_sizes=[1],
        num_threads=[1, 1],
    )
    execute_thread_program(code, (x, y, weight, out))
    assert torch.equal(x[:, 16:], expected) and "reread_row" not in code
    assert "range(15, -1, -1)" in code
    assert torch.equal(out, torch.arange(16.0, 0.0, -1.0).expand(4, 16))


def _scan_forward_behind_a_reverse_scan(x: torch.Tensor, z: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        back = hl.cumsum(z[row, :], dim=1, reverse=True)
        x[row, :] = back + hl.cumsum(x[row, :], dim=1)


def test_a_scan_forward_needs_no_copy_where_the_lanes_run_down() -> None:
    # Each element takes those ahead of it, and the loop stores from the last one on.
    x, z = _permuted_rows(), torch.arange(64.0).view(4, 16) % 3
    expected = x.cumsum(1) + z.flip(1).cumsum(1).flip(1)
    code = _generated(
        _scan_forward_behind_a_reverse_scan,
        (x, z),
        block_sizes=[1],
        num_threads=[1, 1],
    )
    execute_thread_program(code, (x, z))
    assert torch.equal(x, expected) and "reread_row" not in code
    assert "range(15, -1, -1)" in code


def _rank_beside_a_reverse_scan(
    x: torch.Tensor,
    z: torch.Tensor,
    scale: torch.Tensor,
    y: torch.Tensor,
    out: torch.Tensor,
) -> None:
    for row in hl.tile(x.size(0)):
        factor = scale[row, :]
        out[row, :, :1], _ = torch.topk(x[row, :, :], 1, dim=-1)
        value = hl.cumsum(z[row, :, :], dim=2, reverse=True)
        total = y[row, :].sum(-1)
        x[row, :, :] = value * factor[:, None, :] + total[:, None, None]


def _rank_in_a_branch_beside_a_reverse_scan(
    x: torch.Tensor,
    z: torch.Tensor,
    scale: torch.Tensor,
    y: torch.Tensor,
    out: torch.Tensor,
) -> None:
    for row in hl.tile(x.size(0)):
        factor = scale[row, :]
        if row.block_size == 1:
            out[row, :, :1], _ = torch.topk(x[row, :, :], 1, dim=-1)
        value = hl.cumsum(z[row, :, :], dim=2, reverse=True)
        total = y[row, :].sum(-1)
        x[row, :, :] = value * factor[:, None, :] + total[:, None, None]


@pytest.mark.parametrize(
    "kernel", [_rank_beside_a_reverse_scan, _rank_in_a_branch_beside_a_reverse_scan]
)
def test_a_top_1_beside_a_reverse_scan_that_the_fallback_takes_needs_no_copy(
    kernel: Callable[..., None],
) -> None:
    # The sum leaves the scan to the fallback, which runs the lanes upward.
    x = torch.stack([torch.randperm(16) for _ in range(12)]).view(4, 3, 16).float()
    z, scale = torch.arange(192.0).view(4, 3, 16) % 5, torch.arange(64.0).view(4, 16)
    y, out = torch.arange(32.0).view(4, 8), torch.zeros(4, 3, 16)
    expected = z.flip(2).cumsum(2).flip(2) * scale[:, None] + y.sum(-1)[:, None, None]
    args = (x, z, scale, y, out)
    code = _generated(
        kernel,
        args,
        static_shapes=False,
        block_sizes=[1],
        num_threads=[1, 1, 1, 1],
    )
    execute_thread_program(code, args)
    assert torch.equal(x, expected) and "reread_row" not in code
    assert torch.equal(out[..., 0], torch.full((4, 3), 15.0))


def _scan_backwards_in_a_loop_beside_a_sum(
    x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        total = hl.zeros([row, 16])
        for i in hl.grid(weight.size(0)):
            total = total + hl.cumsum(x[row, :], dim=1, reverse=True) * weight[i]
        back = hl.cumsum(y[row, :], dim=1, reverse=True)
        out[row, :] = back + y[row, :].sum(-1, keepdim=True)
        x[row, :] = total


def test_two_reverse_scans_beside_a_sum_need_no_copy() -> None:
    # The sum leaves the second scan to the fallback too.
    x, y = _permuted_rows(), torch.arange(64.0).view(4, 16) % 5
    weight, out = torch.tensor([1.0, 2.0]), torch.zeros(4, 16)
    expected = 3 * x.flip(1).cumsum(1).flip(1)
    code = _generated(
        _scan_backwards_in_a_loop_beside_a_sum,
        (x, y, weight, out),
        block_sizes=[1],
        num_threads=[1, 1],
    )
    execute_thread_program(code, (x, y, weight, out))
    assert torch.equal(x, expected) and "reread_row" not in code
    back = y.flip(1).cumsum(1).flip(1)
    assert torch.equal(out, back + y.sum(-1, keepdim=True))


def _rank_ahead_of_a_reverse_scan_in_a_while_loop(
    x: torch.Tensor, z: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        out[row, :1], _ = torch.topk(x[row, :], 1, dim=-1)
        total, step = hl.zeros([row, 16]), hl.full([], 0, dtype=torch.int32)
        while step < 1:
            total = total + hl.cumsum(z[row, :], dim=1, reverse=True)
            step = step + 1
        x[row, :] = total


def test_a_top_1_ahead_of_a_scan_that_turns_the_lanes_gets_the_copy() -> None:
    # The lane that holds the top-1 comes last, behind the stores of all others.  The
    # kernel is generated again when the scan turns the loop.
    x, z, out = _permuted_rows(), torch.arange(64.0).view(4, 16) % 3, torch.zeros(4, 16)
    expected = z.flip(1).cumsum(1).flip(1)
    bound = helion.kernel(
        _rank_ahead_of_a_reverse_scan_in_a_while_loop,
        backend="cute",
        static_shapes=True,
    ).bind((x, z, out))
    config = helion.Config(block_sizes=[1], num_threads=[1, 1])
    code = bound.to_code(config)
    assert "range(15, -1, -1)" in code and "reread_row" in code
    execute_thread_program(code, (x, z, out))
    assert torch.equal(x, expected)
    assert torch.equal(out[:, 0], torch.full((4,), 16.0))
    assert not cute_env_state(bound.env).turned_lane_loops
    assert bound.to_code(config) == code


def _rank_a_stored_reverse_scan(
    x: torch.Tensor, z: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        x[row, :] = hl.cumsum(z[row, :], dim=1, reverse=True)
        out[row, :1], _ = torch.topk(x[row, :], 1, dim=-1)


def _replace_and_rank_ahead_of_a_reverse_scan(
    x: torch.Tensor, z: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        x[row, :] = z[row, :] * 2
        out[row, :1], _ = torch.topk(x[row, :], 1, dim=-1)
        z[row, :] = hl.cumsum(z[row, :], dim=1, reverse=True)


def _rank_behind_another_top_1(
    x: torch.Tensor, z: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        x[row, :1], _ = torch.topk(z[row, :], 1, dim=-1)
        out[row, :1], _ = torch.topk(x[row, :], 1, dim=-1)


def _rank_ahead_of_another_top_1(
    x: torch.Tensor, z: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        out[row, :1], _ = torch.topk(x[row, :], 1, dim=-1)
        z[row, :] = hl.cumsum(z[row, :], dim=1, reverse=True)
        x[row, :1], _ = torch.topk(x[row, :], 1, dim=-1)


@pytest.mark.parametrize(
    ("kernel", "downward"),
    [
        # The lane that holds the top-1 comes last, behind the stores of all others.
        (_rank_a_stored_reverse_scan, True),
        # The same, but the scan that turns the lanes comes later.
        (_replace_and_rank_ahead_of_a_reverse_scan, True),
        # The same lane holds both, and no other one stores to the row.
        (_rank_behind_another_top_1, False),
        (_rank_ahead_of_another_top_1, True),
    ],
)
def test_a_top_1_finds_what_the_lanes_ahead_of_it_stored(
    kernel: Callable[..., None], downward: bool
) -> None:
    # ``out`` and ``x`` are slices of one buffer: a copy would be refused.
    x, out = torch.stack((_permuted_rows(), torch.zeros(4, 16)))
    z = _permuted_rows().flip(0) + 1
    if kernel is _rank_a_stored_reverse_scan:
        stored = z.flip(1).cumsum(1).flip(1)
    elif kernel in (_rank_behind_another_top_1, _rank_ahead_of_another_top_1):
        ranked = z if kernel is _rank_behind_another_top_1 else x
        stored = torch.cat((ranked.amax(-1, keepdim=True), x[:, 1:]), -1)
    else:
        stored = z * 2
    code = _generated(
        kernel,
        (x, z, out),
        static_shapes=False,
        block_sizes=[1],
        num_threads=[1, 1],
    )
    execute_thread_program(code, (x, z, out))
    assert ("range(15, -1, -1)" in code) == downward and "reread_row" not in code
    assert torch.equal(x, stored) and torch.equal(out[:, 0], stored.amax(-1))


def _rank_three_behind_a_top_1(
    x: torch.Tensor, z: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        x[row, :1], _ = torch.topk(z[row, :], 1, dim=-1)
        out[row, :3], _ = torch.topk(x[row, :], 3, dim=-1)


def _sort_behind_a_top_1(x: torch.Tensor, z: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        x[row, :1], _ = torch.topk(z[row, :], 1, dim=-1)
        out[row, :], _ = torch.sort(x[row, :], dim=-1)


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("kernel", [_rank_three_behind_a_top_1, _sort_behind_a_top_1])
def test_a_reader_behind_a_stored_top_1_needs_no_copy(
    kernel: Callable[..., None], threads: int
) -> None:
    # The first lane stores the top-1 before it ranks the row.  A copy would have to
    # stand behind that store.
    x, z, out = _permuted_rows(), _permuted_rows().flip(0) + 1, torch.zeros(4, 16)
    stored = torch.cat((z.amax(-1, keepdim=True), x[:, 1:]), -1)
    code = _generated(
        kernel,
        (x, z, out),
        static_shapes=False,
        block_sizes=[1],
        num_threads=[1, threads],
    )
    execute_thread_program(code, (x, z, out))
    assert torch.equal(x, stored) and "reread_row" not in code
    if kernel is _sort_behind_a_top_1:
        assert torch.equal(out, stored.sort(-1).values)
    else:
        assert torch.equal(out[:, :3], stored.topk(3, dim=-1).values)


def _clear_a_part_and_sort(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        x[row, :8] = 0
        out[row, :], _ = torch.sort(x[row, :], dim=-1)


def _sort_and_clear_a_column(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        out[row, :], _ = torch.sort(x[row, :], dim=-1)
        x[row, 3] = 0


@pytest.mark.parametrize(
    ("kernel", "cleared", "num_threads"),
    [
        (_clear_a_part_and_sort, slice(0, 8), [1, 8, 1]),
        (_clear_a_part_and_sort, slice(0, 8), [1, 8, 4]),
        (_sort_and_clear_a_column, 3, [1, 1]),
        (_sort_and_clear_a_column, 3, [1, 4]),
    ],
)
def test_a_store_that_no_lane_owns_needs_no_copy(
    kernel: Callable[..., None], cleared: slice | int, num_threads: list[int]
) -> None:
    # It stands ahead of the loop over the row's elements, or behind it.  ``x`` and
    # ``out`` are slices of one buffer: a copy would be refused.
    x, out = torch.stack((_permuted_rows(), torch.zeros(4, 16)))
    stored = x.clone()
    stored[:, cleared] = 0
    ranked = stored if kernel is _clear_a_part_and_sort else x.clone()
    code = _generated(kernel, (x, out), block_sizes=[1], num_threads=num_threads)
    execute_thread_program(code, (x, out))
    assert "reread_row" not in code
    assert torch.equal(x, stored) and torch.equal(out, ranked.sort(-1).values)


def _rank_in_place_beside_packets(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        x[row, :1], _ = torch.topk(x[row, :], 1, dim=-1)
        out[row, :] = y[row, :] * 2


@pytest.mark.parametrize("threads", [1, 4])
def test_a_top_1_beside_packets_needs_no_copy(threads: int) -> None:
    # Each thread has the row in packets of four.  The first lane of all stores the top-1,
    # and no other lane picks one.  (The CPU thread model has no packets.)
    code = _generated(
        _rank_in_place_beside_packets,
        (torch.zeros(4, 16), torch.zeros(4, 16), torch.zeros(4, 16)),
        block_sizes=[1],
        num_threads=[1, threads],
        cute_vector_widths=[4, 1],
    )
    assert f"in cutlass.range_constexpr({16 // threads}):" in code
    assert "_cute_store_u32_vec(out.iterator" in code and "reread_row" not in code


def _scan_behind_a_top_1(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        x[row, :1], _ = torch.topk(y[row, :], 1, dim=-1)
        out[row, :] = hl.cumsum(x[row, :], dim=1)


def test_a_scan_in_packets_behind_a_stored_top_1_needs_no_copy() -> None:
    # A packet is stored behind all of its lanes, but the first lane stores the top-1 at
    # once.  A copy would have to stand behind that store.
    code = _generated(
        _scan_behind_a_top_1,
        (torch.zeros(4, 16), torch.zeros(4, 16), torch.zeros(4, 16)),
        block_sizes=[1],
        num_threads=[1, 4],
        cute_vector_widths=[4, 1],
    )
    assert "_cute_store_u32_vec(out.iterator" in code and "reread_row" not in code
    assert _SERIAL_RESCAN in code


def _clear_behind_a_sort_in_a_branch_beside_a_sum(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0), block_size=1):
        if row.begin == 0:
            out[row, :], _ = torch.sort(x[row, :], dim=-1)
            x[row, 0] = 0
        else:
            out[row, 0] = y[row, :].sum(-1)


def _clear_behind_a_sort_beside_a_sum(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.sort(x[row, :], dim=-1)
        x[row, 0] = 0
        out[row, :] = value + y[row, :].sum(-1, keepdim=True)


@pytest.mark.parametrize(
    ("kernel", "added", "config"),
    [
        # One loop for the row and the sum, and one inside the other.
        (_clear_behind_a_sort_in_a_branch_beside_a_sum, 16, {"num_threads": [1]}),
        (
            _clear_behind_a_sort_beside_a_sum,
            8,
            {"block_sizes": [1], "num_threads": [1, 1, 1]},
        ),
    ],
)
def test_a_store_that_no_lane_owns_needs_a_copy_beside_a_sum(
    kernel: Callable[..., None], added: int, config: dict[str, list[int]]
) -> None:
    # The passes that split the lanes of the sum may leave the store in the loop that
    # ranks the row.  The branch was wrong: the first lane cleared the element.
    x = torch.arange(16.0, 0, -1) + torch.arange(4.0)[:, None]
    y, out = torch.arange(4.0 * added).view(4, added), torch.zeros(4, 16)
    cleared = torch.cat((torch.zeros(4, 1), x[:, 1:]), -1)
    ranked, total = x.sort(-1).values, y.sum(-1, keepdim=True)
    if kernel is _clear_behind_a_sort_beside_a_sum:
        expected = ranked + total
    else:
        cleared = torch.cat((cleared[:1], x[1:]))
        ahead = torch.cat((total[1:], torch.zeros(3, 15)), -1)
        expected = torch.cat((ranked[:1], ahead))
    code = _generated(kernel, (x, y, out), **config)
    execute_thread_program(code, (x, y, out))
    assert torch.equal(x, cleared) and torch.equal(out, expected)
    assert "reread_row" in code


def _store_a_value_from_outside_of_the_branch(
    x: torch.Tensor, z: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        first = z[row, 0]
        if row.block_size == 1:
            x[row, 3] = first
        out[row, :], _ = torch.sort(x[row, :], dim=-1)


def _store_a_value_from_outside_of_the_loop(
    x: torch.Tensor, z: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        first = z[row, 0]
        for step in hl.grid(2):
            x[row, step + 3] = first
        out[row, :], _ = torch.sort(x[row, :], dim=-1)


def _store_a_value_from_outside_of_the_while_loop(
    x: torch.Tensor, z: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        first, step = z[row, 0], hl.full([], 0, dtype=torch.int32)
        while step < 1:
            x[row, 3] = first
            step = step + 1
        out[row, :], _ = torch.sort(x[row, :], dim=-1)


def _store_a_value_that_the_loop_changes(
    x: torch.Tensor, z: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        value = z[row, 0] - 1
        for step in hl.grid(2):
            value = value + 1
            x[row, 3] = value - step
        out[row, :], _ = torch.sort(x[row, :], dim=-1)


def _store_a_sum(x: torch.Tensor, z: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        x[row, 3] = z[row, :].sum(-1)
        out[row, :], _ = torch.sort(x[row, :], dim=-1)


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize(
    ("kernel", "columns"),
    [
        (_store_a_value_from_outside_of_the_branch, 1),
        (_store_a_value_from_outside_of_the_loop, 2),
        (_store_a_value_from_outside_of_the_while_loop, 1),
        (_store_a_value_that_the_loop_changes, 1),
        (_store_a_sum, 1),
    ],
)
def test_a_value_that_is_the_same_for_all_lanes_needs_no_copy(
    kernel: Callable[..., None], columns: int, threads: int
) -> None:
    # As above, ``x`` and ``out`` are slices of one buffer: a copy would be refused.  Each
    # kernel hands the value over in another way.  One thread has the whole row, and of
    # four each has a part: in both, each lane has to rank the row with the value in it.
    x, out = torch.stack((_permuted_rows(), torch.zeros(4, 16)))
    z = torch.arange(20.0, 84.0).view(4, 16)
    stored = x.clone()
    stored[:, 3 : 3 + columns] = (
        z.sum(-1, keepdim=True) if kernel is _store_a_sum else z[:, :1]
    )
    code = _generated(kernel, (x, z, out), block_sizes=[1], num_threads=[1, threads])
    execute_thread_program(code, (x, z, out))
    assert torch.equal(x, stored) and torch.equal(out, stored.sort(-1).values)
    assert "reread_row" not in code


def _count_and_sort(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        hl.atomic_add(x, [row, 0], 1)
        out[row, :], _ = torch.sort(x[row, :], dim=-1)


def test_an_atomic_on_one_element_needs_no_copy() -> None:
    x, out = torch.stack((_permuted_rows(), torch.zeros(4, 16)))
    stored = torch.cat((x[:, :1] + 1, x[:, 1:]), -1)
    code = _generated(_count_and_sort, (x, out), block_sizes=[1], num_threads=[1, 4])
    execute_thread_program(code, (x, out))
    assert torch.equal(x, stored) and torch.equal(out, stored.sort(-1).values)
    assert "reread_row" not in code


def _add_a_row_and_sort(x: torch.Tensor, z: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        hl.atomic_add(x, [row, slice(None)], z[row, :])
        out[row, :], _ = torch.sort(x[row, :], dim=-1)


def test_an_atomic_on_the_row_is_one_of_each_lane() -> None:
    # The first lane would rank the row before the others add to it.
    args = torch.zeros(4, 16), torch.zeros(4, 16), torch.zeros(4, 16)
    with pytest.raises(helion.exc.BackendUnsupported, match="would repeat"):
        _generated(_add_a_row_and_sort, args, block_sizes=[1], num_threads=[1, 4])


def _repeat_a_top_1_and_clear_its_row(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        out[row, :] = value
        x[row, :] = 0


def _repeat_a_top_1_in_place(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        x[row, :] = value


@pytest.mark.parametrize(
    "kernel", [_repeat_a_top_1_and_clear_its_row, _repeat_a_top_1_in_place]
)
def test_a_top_1_of_every_lane_ranks_a_copy(kernel: Callable[..., None]) -> None:
    # Each lane needs the element for its own column.  (Only the first lane stores it so
    # far: the other columns are not checked.)
    x, out = _permuted_rows(), torch.zeros(4, 16)
    top = x.amax(-1)
    code = _generated(kernel, (x, out), block_sizes=[1], num_threads=[1, 1])
    execute_thread_program(code, (x, out))
    assert "reread_row" in code
    stored = x if kernel is _repeat_a_top_1_in_place else out
    assert torch.equal(stored[:, 0], top)


def _repeat_a_top_1_and_sort(
    x: torch.Tensor, z: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.topk(z[row, :], 1, dim=-1)
        x[row, :] = value
        out[row, :], _ = torch.sort(x[row, :], dim=-1)


def _repeat_a_top_1_along_a_middle_dim_and_sort(
    x: torch.Tensor, z: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.topk(z[row, None, :], 1, dim=-1)
        x[row, :, None] = value
        out[row, :], _ = torch.sort(x[row, :], dim=-1)


@pytest.mark.parametrize(
    "kernel", [_repeat_a_top_1_and_sort, _repeat_a_top_1_along_a_middle_dim_and_sort]
)
def test_a_sort_does_not_find_a_top_1_that_every_lane_stores(
    kernel: Callable[..., None],
) -> None:
    # The first lane would rank the row before the others store it, and a copy would have
    # to stand behind their stores.
    args = _permuted_rows(), _permuted_rows(), torch.zeros(4, 16)
    with pytest.raises(helion.exc.BackendUnsupported, match="would repeat"):
        _generated(
            kernel,
            args,
            static_shapes=False,
            block_sizes=[1],
            num_threads=[1, 1],
        )


def _rank_through_a_stack_tensor_and_clear(
    x: torch.Tensor, pointers: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        stacked = hl.stacktensor_like(x, pointers[0])
        value, _ = torch.topk(x[row, :], 3, dim=-1)
        stacked[row, :3] = value
        x[row, :] = 0


def test_a_top_3_through_a_stack_tensor_ranks_a_copy() -> None:
    # Such a store has no guard for the lane, so the later lanes store too.
    code = _generated(
        _rank_through_a_stack_tensor_and_clear,
        (torch.zeros(4, 16), torch.zeros(1, dtype=torch.uint64)),
        block_sizes=[1],
        num_threads=[1, 4],
    )
    assert "reread_row" in code


def _rank_one_row_for_each_and_clear_it(z: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(out.size(0)):
        out[row, :3], _ = torch.topk(z[:, :], 3, dim=-1)
        z[:, :] = 0


def test_a_top_3_for_each_row_needs_no_copy() -> None:
    # The first lane of the threads holds all three, for each row of the tile.
    z, out = _permuted_rows()[:1].clone(), torch.zeros(4, 16)
    ranked = z.topk(3).values
    code = _generated(
        _rank_one_row_for_each_and_clear_it,
        (z, out),
        static_shapes=False,
        block_sizes=[4],
        num_threads=[4, 4],
    )
    execute_thread_program(code, (z, out))
    assert torch.equal(out[:, :3], ranked.expand(4, 3)) and not z.any()
    assert "reread_row" not in code


def _rank_a_row_for_each_row(
    x: torch.Tensor, z: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        x[row, :3], _ = torch.topk(z[:, :], 3, dim=-1)
        out[row, :], _ = torch.sort(x[row, :], dim=-1)


def _take_the_largest_for_each_row(
    x: torch.Tensor, z: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        x[row, :1], _ = torch.topk(z[:, :], 1, dim=-1)
        out[row, :], _ = torch.sort(x[row, :], dim=-1)


@pytest.mark.parametrize(
    ("kernel", "k"),
    [(_rank_a_row_for_each_row, 3), (_take_the_largest_for_each_row, 1)],
)
def test_a_sort_finds_a_top_k_that_is_stored_into_each_row(
    kernel: Callable[..., None], k: int
) -> None:
    # The store repeats the elements over the rows of the tile.  Of the row's lanes the
    # first ones store them still, before one ranks the row.
    x, z, out = _permuted_rows(), _permuted_rows()[:1] + 5, torch.zeros(4, 16)
    stored = torch.cat((z.topk(k).values.expand(4, k), x[:, k:]), -1)
    code = _generated(
        kernel, (x, z, out), static_shapes=False, block_sizes=[2], num_threads=[2, 4]
    )
    execute_thread_program(code, (x, z, out))
    assert torch.equal(x, stored) and torch.equal(out, stored.sort(-1).values)
    assert "reread_row" not in code


def _sort_a_cleared_row_a_different_number_of_times(
    x: torch.Tensor, length: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        for _step in hl.grid(length[row]):
            if x[row, 0] > 3:
                loaded = x[row, :]
                x[row, :] = 0
                x[row, :], _ = torch.sort(loaded, dim=-1)


def test_a_copy_in_a_loop_of_uneven_length_is_refused() -> None:
    # The copy needs a barrier in the loop, and the threads run it a different number of
    # times: it would wait forever.
    args = _permuted_rows(), torch.tensor([1, 3, 2, 0], dtype=torch.int32)
    with pytest.raises(helion.exc.BackendUnsupported, match="some threads may skip"):
        _generated(
            _sort_a_cleared_row_a_different_number_of_times,
            args,
            block_sizes=[4],
            num_threads=[4, 16],
        )


def _sum_and_sort_a_stored_row(
    x: torch.Tensor, z: torch.Tensor, out: torch.Tensor, total: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        added = z[row, :].sum(-1)
        x[row, :] = z[row, :]
        out[row, :], _ = torch.sort(x[row, :], dim=-1)
        total[row, 0] = added


@pytest.mark.parametrize("threads", [1, 4])
def test_a_copy_stands_between_the_two_passes_of_a_sum(threads: int) -> None:
    # The first pass over the elements stores the row, the second one ranks the copy.
    x, z, out = torch.zeros(4, 16), _permuted_rows(), torch.zeros(4, 16)
    total = torch.zeros(4, 1)
    code = _generated(
        _sum_and_sort_a_stored_row,
        (x, z, out, total),
        block_sizes=[1],
        num_threads=[1, threads],
    )
    execute_thread_program(code, (x, z, out, total))
    assert torch.equal(x, z) and "reread_row" in code
    assert torch.equal(out, z.sort(-1).values)
    assert torch.equal(total[:, 0], z.sum(-1))


def _sum_and_scan_a_row_beside_two_more(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, total: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        y[row, ::2] = y[row, 1::2]
        total[row] = x[row, :].sum(-1)
        x[row, :] = hl.cumsum(x[row, :], dim=1)
        column = hl.arange(16)
        z[row, column] = z[row, column] + 1


def test_a_sum_beside_a_copy_reads_the_row_before_a_lane_stores_it() -> None:
    # The lanes of ``y[row, ::2]`` have a loop around the sum and the scan.  Both leave it,
    # as long as the store to ``y`` is not taken for one to the copy of the row.
    x, y = torch.arange(128.0).view(4, 32) % 5, torch.arange(128.0).view(4, 32)
    z, total = torch.zeros(4, 16), torch.zeros(4)
    results = x.cumsum(1), y.clone(), torch.ones(4, 16), x.sum(-1)
    results[1][:, ::2] = y[:, 1::2]
    args = (x, y, z, total)
    code = _generated(
        _sum_and_scan_a_row_beside_two_more,
        args,
        block_sizes=[1],
        num_threads=[1, 1, 1],
    )
    execute_thread_program(code, args)
    assert "reread_row" in code
    for value, expected in zip(args, results, strict=True):
        assert torch.equal(value, expected), code


def _sort_beside_a_row_of_another_length(
    x: torch.Tensor, y: torch.Tensor, first: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        first[row, 0] = x[row, 0]
        loaded = x[row, :]
        x[row, :] = 0
        out[row, :], _ = torch.sort(loaded, dim=-1)
        y[row, :] = y[row, :] + 1


def _sort_a_tile_beside_its_columns(x: torch.Tensor, y: torch.Tensor) -> None:
    for tile in hl.tile(x.size(0)):
        y[:, tile] = y[:, tile] + 1
        x[tile] = torch.sort(x[tile], dim=-1).values + 1


def _sort_each_row_of_a_slice(x: torch.Tensor) -> None:
    for tile in hl.tile(x.size(1)):
        x[:, tile] = torch.sort(x[:, tile], dim=-1).values


def _scan_each_row_of_a_slice(x: torch.Tensor) -> None:
    for tile in hl.tile(x.size(1)):
        x[:, tile] = hl.cumsum(x[:, tile], dim=1)


def test_a_copy_takes_the_lanes_of_a_slice_from_around_a_vector_of_rows() -> None:
    # Else each of the four lanes of ``y[row, :]`` runs all of the body, and the second
    # one copies the zeros that the first one stored.
    x, y = _permuted_rows(), torch.arange(32.0).view(4, 8)
    first, out = torch.zeros(4, 2), torch.zeros(4, 16)
    results = torch.zeros(4, 16), y + 1, torch.zeros(4, 2), x.sort(-1).values
    results[2][:, 0] = x[:, 0]
    args = (x, y, first, out)
    code = _generated(
        _sort_beside_a_row_of_another_length,
        args,
        block_sizes=[4],
        num_threads=[1, 16, 2],
        cute_vector_widths=[1, 1, 4],
    )
    execute_thread_program(code, args)
    for value, expected in zip(args, results, strict=True):
        assert torch.equal(value, expected), code


def test_a_copy_of_a_tile_takes_the_lanes_of_a_slice_from_around_it() -> None:
    x, y = torch.arange(16.0).flip(0), torch.zeros(8, 16)
    args = (x, y)
    expected = x.view(4, 4).sort(-1).values.flatten() + 1
    code = _generated(
        _sort_a_tile_beside_its_columns,
        args,
        block_sizes=[4],
        num_threads=[1, 1],
        reduction_loops=[None],
        cute_vector_widths=[1, 4],
    )
    execute_thread_program(code, args)
    assert torch.equal(x, expected) and torch.equal(y, torch.ones(8, 16)), code


@pytest.mark.parametrize(
    "kernel", [_sort_each_row_of_a_slice, _scan_each_row_of_a_slice]
)
def test_a_slice_with_a_row_for_each_element_has_no_register_tile(
    kernel: Callable[[torch.Tensor], None],
) -> None:
    # In one, each lane of the slice would copy a row of its own.  The rows of the two
    # tests above are the same for all lanes of the slice.
    bound = helion.kernel(kernel, backend="cute", static_shapes=True).bind(
        (_permuted_rows(),)
    )
    assert not bound.config_spec.reduction_loops
    assert not bound.config_spec.cute_register_tile_reduction_blocks


def test_a_refusal_waits_for_a_scan_that_turns_the_lanes() -> None:
    # With static shapes the two slices of one buffer are two memories to the trace: the
    # first pass has a copy that nothing orders with the store to ``out``.  The scan then
    # turns the lanes, and no copy is needed.
    x, out = torch.stack((_permuted_rows(), torch.zeros(4, 16)))
    z = _permuted_rows().flip(0) + 1
    stored = z * 2
    code = _generated(
        _replace_and_rank_ahead_of_a_reverse_scan,
        (x, z, out),
        block_sizes=[1],
        num_threads=[1, 1],
    )
    execute_thread_program(code, (x, z, out))
    assert "range(15, -1, -1)" in code and "reread_row" not in code
    assert torch.equal(x, stored) and torch.equal(out[:, 0], stored.amax(-1))


def _scan_in_a_loop_and_rank_in_place(
    x: torch.Tensor, z: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        total = x[row, :] * 0
        for i in hl.grid(z.size(1)):
            total = total + hl.cumsum(x[row, :], dim=1, reverse=True) * z[0, i]
        out[row, :] = total
        x[row, :1], _ = torch.topk(x[row, :], 1, dim=-1)


def _scan_in_a_loop_and_rank_three_in_place(
    x: torch.Tensor, z: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        total = x[row, :] * 0
        for i in hl.grid(z.size(1)):
            total = total + hl.cumsum(x[row, :], dim=1, reverse=True) * z[0, i]
        out[row, :] = total
        x[row, :3], _ = torch.topk(x[row, :], 3, dim=-1)


@pytest.mark.parametrize(
    ("kernel", "threads", "k"),
    [
        (_scan_in_a_loop_and_rank_in_place, 1, 1),
        (_scan_in_a_loop_and_rank_three_in_place, 4, 3),
    ],
)
def test_a_reverse_scan_needs_no_copy_beside_a_top_k_of_its_row(
    kernel: Callable[..., None], threads: int, k: int
) -> None:
    # Each lane that holds one of the k elements stores it to its own.  In the inner loop
    # a copy would be refused.
    x, z, out = _permuted_rows(), torch.tensor([[1.0, 2.0]]), torch.zeros(4, 16)
    top, _ = x.topk(k, dim=-1)
    expected = x.flip(1).cumsum(1).flip(1) * 3, torch.cat((top, x[:, k:]), -1)
    code = _generated(kernel, (x, z, out), block_sizes=[1], num_threads=[1, threads])
    execute_thread_program(code, (x, z, out))
    assert "reread_row" not in code
    assert torch.equal(out, expected[0]) and torch.equal(x, expected[1])


def _rank_in_two_loops_over_one_block(
    x: torch.Tensor,
    best: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    out: torch.Tensor,
) -> None:
    block = hl.register_block_size(x.size(1))
    for row in hl.tile(x.size(0)):
        for column in hl.tile(x.size(1), block_size=block):
            best[row, :1], _ = torch.topk(x[row, column], 1, dim=-1)
            x[row, column] = 0
        for column in hl.tile(y.size(1), block_size=block):
            top, _ = torch.topk(y[row, column], 1, dim=-1)
            y[row, column] = 0
            y[row, :1] = top
            out[row, column] = hl.cumsum(z[row, column], dim=1, reverse=True)


def test_a_scan_that_turns_one_loop_leaves_the_others_as_they_were() -> None:
    # ``best`` and ``x`` are slices of one buffer: a copy in the first loop is refused.
    both = torch.stack((_permuted_rows(8), torch.zeros(4, 8)))
    y, z, out = _permuted_rows(8), torch.arange(32.0).view(4, 8) % 3, torch.zeros(4, 8)
    args = (both[0], both[1], y, z, out)
    top_x, top_y = both[0].amax(-1), y.amax(-1)
    code = _generated(
        _rank_in_two_loops_over_one_block,
        args,
        block_sizes=[8, 1],
        num_threads=[1, 1],
    )
    execute_thread_program(code, args)
    assert code.count("reread_row = ") == 1 and "range(7, -1, -1)" in code
    assert torch.equal(both[1][:, 0], top_x) and not both[0].any()
    assert torch.equal(y[:, 0], top_y) and torch.equal(out, z.flip(1).cumsum(1).flip(1))


def _scan_columns_backwards_twice(x: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        value = hl.cumsum(x[row, :, :], dim=1, reverse=True)
        x[row, :, :] = value + hl.cumprod(x[row, :, :], dim=1, reverse=True)


def test_two_reverse_scans_that_the_fallback_takes_need_no_copy() -> None:
    # Neither turns the loop over the thread's elements: 300 slices are more than a
    # parallel scan could carry.
    x = torch.arange(4.0 * 16 * 300).view(4, 16, 300) % 3
    back = x.flip(1)
    expected = (back.cumsum(1) + back.cumprod(1)).flip(1)
    code = _generated(
        _scan_columns_backwards_twice, (x,), block_sizes=[1], num_threads=[1, 1, 1]
    )
    execute_thread_program(code, (x,))
    assert torch.equal(x, expected) and "reread_row" not in code


def _scan_a_sorted_row_backwards(x: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.sort(x[row, :], dim=-1)
        x[row, :] = hl.cumsum(value, dim=1, reverse=True)


def test_a_reverse_scan_of_a_sorted_row_needs_the_copy() -> None:
    # The sort takes all elements of the row for each one that it selects.  (With static
    # shapes the sorted row of a scan comes out of shared memory.)
    x = _permuted_rows()
    expected = x.sort(-1).values.flip(1).cumsum(1).flip(1)
    code = _generated(
        _scan_a_sorted_row_backwards,
        (x,),
        static_shapes=False,
        block_sizes=[1],
        num_threads=[1, 1],
    )
    execute_thread_program(code, (x,))
    assert torch.equal(x, expected) and "reread_row" in code


def _scan_rows_of_a_slice_beside_a_sum(
    x: torch.Tensor, scale: torch.Tensor, y: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        factor = scale[row, :]
        value = hl.cumsum(x[row, :, :], dim=2)
        total = y[row, :].sum(-1)
        x[row, :, :] = value * factor[:, None, :] + total[:, None, None]


def _scan_beside_a_sum_and_sort_a_stored_row(
    x: torch.Tensor, scale: torch.Tensor, y: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        x[row, :] = hl.cumsum(x[row, :], dim=1) + y[row, :].sum(-1, keepdim=True)
        scale[row, :] = scale[row, :] + 1
        scale[row, :], _ = torch.sort(scale[row, :], dim=-1)


@pytest.mark.parametrize(
    ("kernel", "shape", "config", "refused"),
    [
        # The loop over the row stores to it ahead of the copy and behind it.
        (
            _sort_a_stored_row_beside_a_sum,
            (4, 16),
            {"num_threads": [1, 1, 1], "reduction_loops": [8]},
            "a lane-invariant load of x",
        ),
        # The copy stands in the loop over the slices, and the loop over the elements of
        # their rows around that.
        (
            _scan_rows_of_a_slice_beside_a_sum,
            (4, 3, 16),
            {"num_threads": [1, 1, 1, 1]},
            "a lane-invariant load of x would repeat after",
        ),
        # Of two copies one could leave the loop.
        (
            _scan_beside_a_sum_and_sort_a_stored_row,
            (4, 16),
            {"num_threads": [1, 1, 1]},
            "a lane-invariant load of scale would repeat after",
        ),
    ],
)
def test_a_copy_that_would_repeat_is_refused(
    kernel: Callable[..., None],
    shape: tuple[int, ...],
    config: dict[str, Any],
    refused: str,
) -> None:
    args = (torch.zeros(shape), torch.ones(4, 16), torch.ones(4, 8))
    with pytest.raises(helion.exc.BackendUnsupported, match=refused):
        _generated(kernel, args, block_sizes=[1], **config)


def test_a_standalone_row_copy_checks_its_other_writers() -> None:
    x = _permuted_rows()
    bound = helion.kernel(
        _store_by_another_name_behind_the_load,
        backend="cute",
        static_shapes=True,
        autotune_cache="AOTAutotuneCache",
    ).bind((x, torch.zeros(4, 16), x.clone(), torch.zeros(4, 16)))
    config = helion.Config(block_sizes=[1], num_threads=[1, 16])
    # The binding's calls are already checked. An unversioned module
    # with a store to x itself must check its other writers before launch:
    # replacing x with a private argument would also redirect its store.
    assert "reread_row" in bound.to_code(config)
    with bound.env.without_storage_facts():
        code = bound.to_code(config)
    out = torch.zeros_like(x)
    source = torch.full_like(x, -12)
    value = x.clone()
    execute_thread_program(code, (value, out.clone(), source, out))
    assert torch.equal(out, x.sort(-1).values)
    assert torch.equal(value, source)
    with pytest.raises(ValueError, match="aliasing"):
        execute_thread_program(code, (x, x, source, out))
    cache = object.__new__(AOTAutotuneCache)
    cache.kernel = bound
    cache._hold_to_exported_code(bound)
    with pytest.raises(ValueError, match="aliasing"):
        execute_thread_program(bound.to_code(config), (x, x, source, out))
    # As a structural policy leaves these two flags: its module checks each call.
    bound.config_spec.unversioned_aot_bundle = False
    bound.config_spec.unversioned_aot_owner = False
    assert "reread_row" in bound.to_code(config)


def test_a_store_beside_the_row_ahead_of_one_to_a_second_slice() -> None:
    # The two slices of one buffer may overlap for all that the trace knows, and a copy
    # would have no place behind the store beside the row.
    both = torch.stack([_permuted_rows(), torch.zeros(4, 16)])
    expected = both[0, :, :8].sort(-1).values
    code = _generated(
        _sort_beside_a_store, (both[0], both[1]), block_sizes=[1], num_threads=[1, 4]
    )
    execute_thread_program(code, (both[0], both[1]))
    assert torch.equal(both[1, :, :8], expected) and "reread_row" not in code


def _sort_in_place_and_store_through_a_pointer(
    x: torch.Tensor, pointers: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        x[row, :], _ = torch.sort(x[row, :], dim=-1)
        target = hl.stacktensor_like(x, pointers[0])
        target[row, :] = 0


@pytest.mark.parametrize("threads", [4, 16])
def test_a_store_through_a_pointer_is_none_to_a_loaded_row(threads: int) -> None:
    # ``hl.store`` rules out that a pointer leads to memory that the kernel loads.
    args = torch.zeros(4, 16), torch.zeros(1, dtype=torch.uint64)
    kernel = _sort_in_place_and_store_through_a_pointer
    code = _generated(kernel, args, block_sizes=[1], num_threads=[1, threads])
    assert ("reread_row" in code) == (threads == 4)


def test_the_bound_of_a_sorted_dimension_has_the_type_of_an_index() -> None:
    def sort_a_slice(x: torch.Tensor, out: torch.Tensor) -> None:
        for row in hl.tile(x.size(0)):
            out[row, :], _ = torch.sort(x[row, :16], dim=-1)

    args = torch.zeros(4, 1).expand(4, 2**31), torch.zeros(4, 16)
    code = _generated(sort_a_slice, args, block_sizes=[1], num_threads=[1, 4])
    assert "cutlass.Int64(2147483648)" in code
    assert "cutlass.Int32(2147483648)" not in code


def _addresses(view: torch.Tensor, index: tuple[slice, slice]) -> set[int]:
    size = view.element_size()
    rows, columns = (
        range(*e.indices(n)) for e, n in zip(index, view.shape, strict=True)
    )
    first, second = view.stride()
    return {
        size * (view.storage_offset() + row * first + column * second) + byte
        for row in rows
        for column in columns
        for byte in range(size)
    }


def test_views_that_share_an_element_do_not_lie_apart() -> None:
    bound = helion.kernel(sort_in_place, backend="cute", static_shapes=True).bind(
        (torch.zeros(4, 16), torch.zeros(4, 16))
    )

    def access(target: Callable[..., object], view: torch.Tensor, index: Any) -> Node:
        graph = torch.fx.Graph()
        tensor = graph.placeholder("tensor")
        tensor.meta["val"] = view
        value = (0.0,) if target is memory_ops.store else ()
        return graph.call_function(target, (tensor, [*index], *value, None))

    with bound.env, bound.host_function:
        buffer = torch.zeros(96)
        x = buffer.view(6, 16)
        shifted = buffer[8:88].view(5, 16)
        windows = buffer.unfold(0, 16, 8)
        halves = buffer.view(torch.int16).view(12, 16)
        padded, next_to_it = buffer[:85].view(5, 17), buffer[1:86].view(5, 17)
        one, repeated = (buffer.as_strided((4, n), (1, 0)) for n in (1, 2))
        wide = buffer.as_strided((3, 24), (16, 1), 0)
        wide_below = buffer.as_strided((3, 24), (16, 1), 16)
        s = np.s_
        meeting = [
            # The first row's end is the second one's begin.
            (x, s[1:2, :8], shifted, s[:1, 8:]),
            (windows, s[:1, 8:], windows, s[1:2, :8]),
            (x[:, 4:12], s[1:2, :4], wide, s[:1, 20:]),
            (x, s[2:3, :4], wide_below, s[:1, 16:20]),
            (x[2:], s[1:2, 4:12], x, s[3:4, :8]),
            # Other strides or elements.
            (x, s[:1, 1:2], x.t(), s[1:2, :1]),
            (x, s[:1, :8], halves, s[:1, 8:]),
            # Every second or third column.
            (x, s[:1, ::2], x, s[:1, 2::4]),
            (x, s[:1, ::2], x, s[:1, 1::3]),
            (x, s[:1, ::2], x[:, 1:], s[:1, 1::2]),
            (x, s[:1, ::2], x, s[:1, 4:5]),
            (x, s[:1, :9:2], x, s[:1, 8::2]),
            (x[:, ::2], s[:1, :], x[:, 2::2], s[:1, :]),
            # Both columns of ``repeated`` are one element.
            (one, s[:2, :], repeated, s[:2, 1:]),
            # Column 16 of ``next_to_it`` is column 0 of the next padded row.
            (padded[:, ::2], s[:2, :], next_to_it[:, ::2], s[:2, :]),
        ]
        apart = [
            (x, s[:2, :8], x, s[:2, 8:]),
            (x[:, :8], s[:2, :], x[:, 8:], s[:2, :]),
            (x[:, 8:], s[:2, :], x[:, :8], s[:2, :]),
            (x[2:], s[:1, :], x, s[1:2, :]),
            (x[2:], s[1:2, 8:12], x, s[3:4, :8]),
            (x, s[:2, ::2], x, s[:2, 1::4]),
            (x, s[:2, ::2], x[:, 1:], s[:2, ::2]),
            (x[:, 1:], s[:2, 1::4], x, s[:2, ::4]),
            (x, s[:2, :8:2], x, s[:2, 8::2]),
            (x[:, ::2], s[:2, :], x[:, 1::2], s[:2, :]),
            (padded[:, ::2], s[:2, :], padded[:, 1::2], s[:2, :]),
            (padded[:, 1::2], s[:2, :], padded[:, ::2], s[:2, :]),
            (padded[:, ::2], s[:2, :8], padded[:, 1::2], s[:2, :]),
        ]
        evaluator = kernel_evaluator()
        for pairs, answer in ((meeting, False), (apart, True)):
            for read, index, written, other in pairs:
                shared = _addresses(read, index) & _addresses(written, other)
                assert (not shared) is answer
                load = access(memory_ops.load, read, index)
                store = access(memory_ops.store, written, other)
                assert scan_ops._lie_apart(evaluator, load, store) is answer


def _sort_in_the_branch_of_a_config(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        if out[0, 0] == 0:
            if row.block_size > 1:
                x[row, :] = 0
            else:
                x[row, :], _ = torch.sort(x[row, :], dim=-1)


def test_a_sort_in_the_branch_that_a_config_takes() -> None:
    x = _permuted_rows()
    out = torch.zeros_like(x)
    expected = x.sort(-1).values
    code = _generated(
        _sort_in_the_branch_of_a_config, (x, out), block_sizes=[1], num_threads=[1, 4]
    )
    execute_thread_program(code, (x, out))
    assert torch.equal(x, expected)


def test_a_sort_whose_call_passes_its_row_as_the_output() -> None:
    # The barrier needs what a static shape hides: that the two arguments are one memory
    # (KNOWN_GAPS.md, cute-static-shapes-leave-overlapping-arguments-unordered).
    x = _permuted_rows()
    expected = x.sort(-1).values
    bound = helion.kernel(_sort_into, backend="cute", static_shapes=False).bind((x, x))
    code = bound.to_code(helion.Config(block_sizes=[1], num_threads=[1, 4]))
    execute_thread_program(code, (x, x))
    assert torch.equal(x, expected)


def _sort_beside_a_store_that_a_config_drops(
    x: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        if row.block_size > 1:
            x[row, :] = 0
        out[row, :], _ = torch.sort(x[row, :], dim=-1)


def test_a_store_that_a_config_drops_needs_no_copy_of_the_row() -> None:
    x = _permuted_rows()
    out = torch.zeros_like(x)
    code = _generated(
        _sort_beside_a_store_that_a_config_drops,
        (x, out),
        block_sizes=[1],
        num_threads=[1, 4],
    )
    execute_thread_program(code, (x, out))
    assert torch.equal(out, x.sort(-1).values) and "reread_row" not in code


def _sort_and_store_later(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        out[row, :], _ = torch.sort(x[row, :], dim=-1)
    hl.barrier()
    for row in hl.tile(x.size(0)):
        x[row, :] = out[row, :]


def test_a_store_of_a_later_launch_needs_no_copy_of_the_row() -> None:
    args = torch.zeros(4, 16), torch.zeros(4, 16)
    code = _generated(
        _sort_and_store_later, args, block_sizes=[1, 1], num_threads=[1, 1, 4]
    )
    assert "sort_rank" in code and "reread_row" not in code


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
