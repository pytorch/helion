"""A tile axis held in registers: the runs of a BatchNorm's tile (CPU codegen;
the ``cuda`` test runs it).

A BatchNorm in training over an NCHW tensor reads each channel's row as a
tile of its runs, ``x[tile_x, tile_q, :]`` (the ``Q`` images on ``tile_q``,
its block the whole axis, a persistent row of ``W`` pixels), and sums every
run over the row, then the runs.  With a thread per run, the sum over the
runs combines across threads between the levels of the two-pass variance
(``lane_loops/split.py``, ``_between_levels``).  With one thread on the axis
(its ``num_threads`` slot 1, ``ConfigSpec.cute_register_run_blocks``) every
thread holds all the runs of its row elements: the runs unroll into the body
(``lane_loops/run_lanes.py``), are summed before the row's one cross-thread
combine a pass, and load and store as the row's packets.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
from itertools import starmap
import re
import types
from typing import Any
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute_register_runs import (
    CuteRegisterRunsHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_register_runs import (
    register_run_seed_configs,
)
from helion._compiler.cute.lane_loops import run_lanes
from helion._compiler.cute.lane_loops.run_lanes import _unroll
from helion._compiler.cute.lane_loops.split import _between_levels
from helion._compiler.cute.search_surface import RegisterRunThreadsSpec
from helion._compiler.host_function import NoCurrentFunction
from helion._testing import DEVICE
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.cpu_render(reduction_smem_budget_bytes=232448),
]

TWO_STAGE = "_cute_grouped_reduce_shared_two_stage"
WARP_SUM = "cute.arch.warp_reduction_sum"
# The runs of the BatchNorm below: 4 images of 14x14 pixels, 8 channels.
_C, _Q, _HW = 8, 4, 196


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bn_runs(
    in0: torch.Tensor,
    in1: torch.Tensor,
    in2: torch.Tensor,
    in3: torch.Tensor,
    in4: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
    out2: torch.Tensor,
) -> None:
    # A BatchNorm in training over the runs of a tile, its running
    # statistics updated in place, then a ReLU: in0 is the [C, Q, HW] view
    # of the NCHW input.
    for tile_x, tile_q in hl.tile([8, 4], block_size=[None, 4]):
        tmp0 = in0[tile_x, tile_q, :].to(torch.float32)
        tmp19 = in1[tile_x]
        tmp24 = in2[tile_x]
        tmp29 = in3[tile_x]
        tmp32 = in4[tile_x]
        tmp3 = torch.sum(tmp0, -1)
        tmp4 = torch.sum(tmp3, -1)
        tmp5 = tmp4 / 784.0
        tmp7 = tmp0 - tmp5.reshape([tile_x, 1, 1])
        tmp8 = tmp7 * tmp7
        tmp9 = torch.sum(tmp8, -1)
        tmp10 = torch.sum(tmp9, -1)
        tmp11 = tmp10 / 784.0
        tmp14 = torch.rsqrt(tmp11 + 0.001)
        tmp22 = tmp11 * 1.0012771392081736 * 0.1 + tmp19 * 0.9
        tmp26 = tmp5 * 0.1 + tmp24 * 0.9
        tmp28 = tmp7 * tmp14.reshape([tile_x, 1, 1])
        tmp34 = tmp28 * tmp29.reshape([tile_x, 1, 1]) + tmp32.reshape([tile_x, 1, 1])
        out2[tile_x, tile_q, :] = torch.relu(tmp34).to(torch.bfloat16)
        out0[tile_x] = tmp5
        out1[tile_x] = tmp14
        in1[tile_x] = tmp22
        in2[tile_x] = tmp26


def _bn_runs_args(
    device: torch.device | str = "cpu", hw: int = _HW
) -> tuple[torch.Tensor, ...]:
    """The [C, Q, HW] view of an NCHW input, the running variance and mean
    (updated in place), the weight and bias, the mean and rstd outputs and
    the [C, Q, HW] view of the NCHW output."""
    x = torch.randn(_Q, _C, hw, device=device).to(torch.bfloat16)
    running_var = torch.rand(_C, device=device) + 0.5
    weight_bias = [torch.randn(_C, device=device) for _ in range(2)]
    stats = [torch.empty(_C, device=device) for _ in range(2)]
    y = torch.empty_like(x).permute(1, 0, 2)
    return (
        x.permute(1, 0, 2),
        running_var,
        torch.randn(_C, device=device),
        *weight_bias,
        *stats,
        y,
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bn_affine(
    in0: torch.Tensor, in1: torch.Tensor, in2: torch.Tensor, out0: torch.Tensor
) -> None:
    # test_inductor_backend's bn_affine (F.batch_norm(x, None, None, w, b,
    # True), a ReLU) over bf16 [16, 96, 30, 30] with its runs a tile: 16
    # runs of 900 pixels a channel.
    for tile_x, tile_q in hl.tile([96, 16], block_size=[None, 16]):
        tmp0 = in0[tile_x, tile_q, :].to(torch.float32)
        tmp17 = in1[tile_x]
        tmp20 = in2[tile_x]
        tmp3 = torch.sum(tmp0, -1)
        tmp4 = torch.sum(tmp3, -1)
        tmp5 = tmp4 / 14400.0
        tmp7 = tmp0 - tmp5.reshape([tile_x, 1, 1])
        tmp8 = tmp7 * tmp7
        tmp9 = torch.sum(tmp8, -1)
        tmp10 = torch.sum(tmp9, -1)
        tmp14 = torch.rsqrt(tmp10 / 14400.0 + 1e-05)
        tmp16 = tmp7 * tmp14.reshape([tile_x, 1, 1])
        tmp22 = tmp16 * tmp17.reshape([tile_x, 1, 1]) + tmp20.reshape([tile_x, 1, 1])
        out0[tile_x, tile_q, :] = torch.relu(tmp22).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bn_mask(
    in0: torch.Tensor,
    in1: torch.Tensor,
    in2: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
) -> None:
    # Its bn_mask (the BatchNorm's ReLU and its mask) over bf16 [4, 32, 6, 4]
    # with its runs a tile: 4 runs of 24 pixels a channel.
    for tile_x, tile_q in hl.tile([32, 4], block_size=[None, 4]):
        tmp0 = in0[tile_x, tile_q, :].to(torch.float32)
        tmp17 = in1[tile_x]
        tmp20 = in2[tile_x]
        tmp3 = torch.sum(tmp0, -1)
        tmp4 = torch.sum(tmp3, -1)
        tmp5 = tmp4 / 96.0
        tmp7 = tmp0 - tmp5.reshape([tile_x, 1, 1])
        tmp8 = tmp7 * tmp7
        tmp9 = torch.sum(tmp8, -1)
        tmp10 = torch.sum(tmp9, -1)
        tmp14 = torch.rsqrt(tmp10 / 96.0 + 1e-05)
        tmp16 = tmp7 * tmp14.reshape([tile_x, 1, 1])
        tmp22 = tmp16 * tmp17.reshape([tile_x, 1, 1]) + tmp20.reshape([tile_x, 1, 1])
        tmp23 = torch.relu(tmp22)
        out0[tile_x, tile_q, :] = tmp23.to(torch.bfloat16)
        out1[tile_x, tile_q, :] = tmp23 > 0.0


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bn_runs_3(
    in0: torch.Tensor, in1: torch.Tensor, in2: torch.Tensor, out0: torch.Tensor
) -> None:
    # bn_affine over 3 images of 14x14 pixels: the block is exactly the 3
    # runs, with no lane of the tile past them.
    for tile_x, tile_q in hl.tile([8, 3], block_size=[None, 3]):
        tmp0 = in0[tile_x, tile_q, :].to(torch.float32)
        tmp17 = in1[tile_x]
        tmp20 = in2[tile_x]
        tmp3 = torch.sum(tmp0, -1)
        tmp4 = torch.sum(tmp3, -1)
        tmp5 = tmp4 / 588.0
        tmp7 = tmp0 - tmp5.reshape([tile_x, 1, 1])
        tmp8 = tmp7 * tmp7
        tmp9 = torch.sum(tmp8, -1)
        tmp10 = torch.sum(tmp9, -1)
        tmp14 = torch.rsqrt(tmp10 / 588.0 + 1e-05)
        tmp16 = tmp7 * tmp14.reshape([tile_x, 1, 1])
        tmp22 = tmp16 * tmp17.reshape([tile_x, 1, 1]) + tmp20.reshape([tile_x, 1, 1])
        out0[tile_x, tile_q, :] = torch.relu(tmp22).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bn_heights(
    in0: torch.Tensor, in1: torch.Tensor, in2: torch.Tensor, out0: torch.Tensor
) -> None:
    # A BatchNorm over x + w * h, h a value per height ([1, 1, 14, 1]), its
    # runs a tile: h[r // 14] is a value of a run's pixels alone, the same in
    # every run, broadcast over the runs.
    for tile_x, tile_q in hl.tile([8, 4], block_size=[None, 4]):
        rdim = hl.zeros([tile_q, 196]).size(1)
        tmp0 = in0[tile_x, tile_q, :].to(torch.float32)
        tmp1 = in1[tile_x]
        tmp2 = in2[hl.arange(rdim) // 14]
        tmp3 = tmp1.reshape([tile_x, 1])
        tmp4 = tmp3 * tmp2
        tmp5 = tmp4.reshape([tile_x, 1, rdim])
        tmp6 = tmp0 + tmp5
        tmp9 = torch.sum(tmp6, -1)
        tmp10 = torch.sum(tmp9, -1)
        tmp11 = tmp10 / 784.0
        tmp13 = tmp6 - tmp11.reshape([tile_x, 1, 1])
        tmp14 = tmp13 * tmp13
        tmp15 = torch.sum(tmp14, -1)
        tmp16 = torch.sum(tmp15, -1)
        tmp32 = torch.rsqrt(tmp16 / 784.0 + 1e-05)
        out0[tile_x, tile_q, :] = torch.relu(tmp13 * tmp32.reshape([tile_x, 1, 1]))


def _affine_args(n: int, c: int, hw: int) -> tuple[torch.Tensor, ...]:
    x = torch.randn(n, c, hw).to(torch.bfloat16)
    return (
        x.permute(1, 0, 2),
        torch.randn(c),
        torch.randn(c),
        torch.empty_like(x).permute(1, 0, 2),
    )


def _mask_args() -> tuple[torch.Tensor, ...]:
    x, w, b, y = _affine_args(4, 32, 24)
    return (x, w, b, y, torch.empty(4, 32, 24, dtype=torch.bool).permute(1, 0, 2))


def _heights_args() -> tuple[torch.Tensor, ...]:
    x = torch.randn(_Q, _C, _HW).to(torch.bfloat16)
    y = torch.empty(_Q, _C, _HW)
    return x.permute(1, 0, 2), torch.randn(_C), torch.randn(14), y.permute(1, 0, 2)


def _code(bound: Any, config: dict[str, object] | None) -> str:
    """The kernel of ``bound`` at ``config`` (None: the default config)."""
    spec = bound.config_spec
    code = bound.to_code(
        spec.default_config()
        if config is None
        else spec.normalized_config(helion.Config(**config))
    )
    return code[code.index("@cute.kernel") :]


def _runs(threads: int, vec: int, **extra: object) -> dict[str, object]:
    """The runs on one thread over a persistent row of ``threads`` x ``vec``."""
    return {
        "block_sizes": [1],
        "num_threads": [1, threads, 1],
        "cute_vector_widths": [vec, 1, 1],
        "reduction_loops": [None],
        "cute_reduction_reloads": ["register"],
        **extra,
    }


def _lane_loop_vars(code: str) -> set[str]:
    return {
        node.target.id
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name)
    }


@pytest.mark.parametrize(
    ("kernel", "args"),
    [(_bn_affine, lambda: _affine_args(16, 96, 900)), (_bn_mask, _mask_args)],
    ids=["16_runs_of_900", "4_runs_of_24"],
)
def test_a_tile_of_runs_compiles_at_its_default_config(kernel: Any, args: Any) -> None:
    # The default config runs a thread per run beside the persistent row:
    # each level of the variance sums its runs across their threads once,
    # between the levels, which the lane split refused ("owned lane
    # reduction has no proved complete per-lane restore").  (The short runs start
    # in the register layout of computed fragments, which has no lanes to split.)
    bound = cpu_bind(kernel, args())
    default = bound.config_spec.default_config().config
    code = _code(bound, {**default, "cute_fragment_register_lanes": 0})
    # The combine of the runs' threads: once a level, outside the lanes.
    combines = [
        node
        for node in ast.parse(code).body[0].body  # pyrefly: ignore[missing-attribute]
        if TWO_STAGE in ast.unparse(node) and "strided_lane" in ast.unparse(node)
    ]
    assert len(combines) == 2, code


def test_runs_on_threads_combine_between_the_levels() -> None:
    # A persistent row of 64 threads x 4 beside a thread per run: the runs'
    # combine of the mean runs once before the centered sum's pass, which
    # reads the mean from it.
    bound = cpu_bind(_bn_runs, _bn_runs_args())
    code = _code(
        bound,
        {
            "block_sizes": [1],
            "num_threads": [1, 64, 0],
            "cute_vector_widths": [4, 1, 1],
            "reduction_loops": [None],
            "cute_reduction_reloads": ["register"],
        },
    )
    assert "block=(64, 4, 1)" in code
    first = code.index("strided_reduce_result = " + TWO_STAGE)
    mean = code.index("v_2 = tmp4 / v_1", first)
    second_pass = code.index("tmp9_lane_acc = cutlass.Float32(0)")
    assert first < mean < second_pass, code


def test_runs_on_one_thread_unroll_into_the_row() -> None:
    # One thread holds the 4 runs of its 4-element chunk: a packet a run,
    # the runs summed before the row's one combine a pass, the running
    # statistics written back after one barrier, a packet store a run.
    bound = cpu_bind(_bn_runs, _bn_runs_args())
    code = _code(bound, _runs(64, 4))
    assert "block=(64, 1, 1)" in code
    assert not {var for var in _lane_loop_vars(code) if var.startswith("lane_")}
    loads = [line for line in code.splitlines() if "_cute_load_v8b_if(in0" in line]
    assert len(loads) == 4, code
    for run, load in enumerate(loads):
        assert f"cutlass.Int32(cutlass.Int32({run})) * cutlass.Int32(in0" in load
    assert code.count(TWO_STAGE + "(") == 2, code
    assert "group_span=64, group_count=1" in code
    assert "strided_reduce" not in code
    load = code.index("in1.layout.stride[0])).load()")
    barrier = code.index("cute.arch.sync_threads()", load)
    store = code.index("in1.layout.stride[0])).store(", load)
    assert load < barrier < store, code
    assert code.count("cute.arch.sync_threads()") == 1, code
    assert code.count("_cute_store_u16_vec(out2.iterator") == 4, code


def test_runs_on_one_thread_sum_before_a_row_without_lanes() -> None:
    # 24 pixels on one warp: no row lanes, the row sum a warp shuffle of
    # the runs' total, once a level.
    bound = cpu_bind(_bn_mask, _mask_args())
    code = _code(bound, _runs(32, 1))
    assert code.count(WARP_SUM + "(") == 2, code
    assert code.count("out1.iterator") == 4, code


def test_runs_on_one_thread_sum_into_a_rolled_rows_accumulator() -> None:
    # 49 pixels in chunks of 64, a loop of one trip: the runs unroll inside
    # the device loops, each pass sums them into the row's one accumulator,
    # whose warp combine runs once after the loop.
    bound = cpu_bind(_bn_runs_49, _bn_runs_args(hw=49))
    code = _code(
        bound,
        {
            "block_sizes": [4],
            "num_threads": [4, 32, 1],
            "cute_vector_widths": [1, 1, 1],
            "reduction_loops": [64],
            "cute_reduction_reloads": ["register"],
        },
    )
    assert "block=(32, 4, 1)" in code
    assert not {var for var in _lane_loop_vars(code) if var.startswith("lane_")}
    assert code.count("for roffset_") == 3, code
    accumulates = [
        line.strip()
        for line in code.splitlines()
        if "_acc = " in line and "_acc + cutlass.Float32(" in line
    ]
    assert accumulates == [
        "tmp3_acc = tmp3_acc + cutlass.Float32(tmp4_runs)",
        "tmp9_acc = tmp9_acc + cutlass.Float32(tmp10_runs)",
    ], code
    assert code.count(WARP_SUM + "(") == 2, code
    first_pass = code[: code.index("tmp3 = cutlass")]
    assert first_pass.count("in0.iterator") == _Q, first_pass


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _kept_run_sums(x: torch.Tensor, runs: torch.Tensor, out: torch.Tensor) -> None:
    # Each run's sum stored, then the sum of the runs.
    for tile_x, tile_q in hl.tile([8, 4], block_size=[None, 4]):
        run_sum = x[tile_x, tile_q, :].to(torch.float32).sum(-1)
        runs[tile_x, tile_q] = run_sum
        out[tile_x] = run_sum.sum(-1)


def test_runs_on_one_thread_sum_row_sums_read_elsewhere_in_a_tree() -> None:
    # The store reads each run's row sum too, so the runs are not summed
    # before the row: each run combines its row once, and the run sum adds
    # the four row sums in a balanced tree, a statement a sum.
    args = (torch.randn(8, 4, 64), torch.empty(8, 4), torch.empty(8))
    bound = cpu_bind(_kept_run_sums, args)
    code = _code(
        bound,
        {"block_sizes": [1], "num_threads": [1, 32, 1], "reduction_loops": [None]},
    )
    assert code.count(WARP_SUM + "(") == _Q, code
    tree = re.findall(
        r"^ *(\w+)_runs_t = cutlass\.Float32\((\w+)_q0\) \+ cutlass\.Float32\(\2_q1\)$"
        r"\n^ *\1_runs_t_1 = cutlass\.Float32\(\2_q2\) \+ cutlass\.Float32\(\2_q3\)$"
        r"\n^ *\1_runs = \1_runs_t \+ \1_runs_t_1$",
        code,
        re.MULTILINE,
    )
    assert len(tree) == 1, code


# The runs on one thread over a row rolled in one chunk of 256, stored in
# packets of two elements.
_ROLLED_PACKETS = {
    "block_sizes": [1],
    "num_threads": [1, 64, 1],
    "cute_vector_widths": [2, 1, 1],
    "reduction_loops": [256],
    "cute_lane_layouts": ["strided", "blocked", "blocked"],
}


def test_runs_on_one_thread_flush_a_packet_store_each() -> None:
    # A rolled row's packet store collects its lanes' values in a list that
    # one store flushes after the lanes.  Each run collects into a list of
    # its own and flushes it at its own address: one list for the runs would
    # store all their values at each run's address.
    bound = cpu_bind(_bn_runs, _bn_runs_args())
    code = _code(bound, _ROLLED_PACKETS)
    flushes = re.findall(
        r"_cute_store_u16_vec\(out2\.iterator.*cutlass\.Int32\(cutlass\.Int32\((\d+)\)\)"
        r" \* cutlass\.Int32\(out2\.layout\.stride\[1\]\).*, (\w+)\)$",
        code,
        re.MULTILINE,
    )
    assert [run for run, _values in flushes] == ["0", "1", "2", "3"], code
    assert len({values for _run, values in flushes}) == _Q, code


def test_runs_appending_to_a_list_bound_outside_the_body_keep_the_lane_loop() -> None:
    # A statement that differs from run to run appends to a list.  Bound in
    # the body, the list takes a name per run; bound outside it (here ahead
    # of the lane loops), it would be one list for all the runs, so the
    # unroll declines.  With the list in the body the unroll goes on to name
    # the runs' copies, which takes the device function codegen provides
    # (none here).
    def parse(*lines: str) -> list[ast.AST]:
        return [ast.parse(line).body[0] for line in lines]

    body = parse(
        "v = cutlass.Float32(load(indices_1))",
        "vals.append(v)",
        "s = _helion_lane_reduce(v, 'sum', cutlass.Float32(0),"
        " threads_in_group=1, owner_lane='lane_1')",
    )
    state = types.SimpleNamespace(
        lane_setup_statements=parse("indices_1 = tile_offset_1 + lane_1"),
        tile_masks=frozenset(),
        outer_prefix=parse("vals = []"),
        outer_suffix=[],
        hoist_parent_statements=None,
        vec_lane_wrappers={},
    )
    assert _unroll(cast("Any", state), body, "lane_1", _Q) is None
    state.outer_prefix = []
    with pytest.raises(NoCurrentFunction):
        _unroll(cast("Any", state), [*parse("vals = []"), *body], "lane_1", _Q)


def test_three_runs_in_a_block_of_three_unroll_into_the_row() -> None:
    # The axis covers its block, so the 3 runs take the slot: the default
    # config compiles, and on one thread each run loads its packet at its
    # constant index, summed before the row's one combine a pass; the
    # family seeds it.
    bound = cpu_bind(_bn_runs_3, _affine_args(3, _C, _HW))
    assert list(bound.config_spec.cute_register_run_blocks.values()) == [3]
    _code(bound, None)
    code = _code(bound, _runs(64, 4))
    loads = [line for line in code.splitlines() if "_cute_load_v8b_if(in0" in line]
    assert len(loads) == 3, code
    for run, load in enumerate(loads):
        assert f"cutlass.Int32(cutlass.Int32({run})) * cutlass.Int32(in0" in load
    assert code.count(TWO_STAGE + "(") == 2, code
    seeds = _family_seeds(bound)
    assert seeds
    _code(bound, dict(seeds[0].config))


def test_a_value_of_a_runs_pixels_alone_loads_once_for_the_runs() -> None:
    # h[r // 14] beside the runs: the default config, a thread per run,
    # compiles; on one thread each row element loads h once for its 4 runs,
    # beside a packet a run.
    bound = cpu_bind(_bn_heights, _heights_args())
    _code(bound, None)
    code = _code(bound, _runs(64, 4))
    assert code.count("_cute_load_v8b_if(in0") == _Q, code
    assert code.count("in2.iterator") == 1, code
    assert code.count(TWO_STAGE + "(") == 2, code


def test_the_run_slot_is_last_and_old_configs_keep_threads_per_run() -> None:
    bound = cpu_bind(_bn_runs, _bn_runs_args())
    spec = bound.config_spec
    (run_block,) = spec.cute_register_run_blocks
    assert spec.cute_register_run_blocks[run_block] == _Q
    assert isinstance(spec.num_threads[-1], RegisterRunThreadsSpec)
    assert spec.num_threads.valid_block_ids()[-1] == run_block
    assert spec.num_threads[-1]._fragment(spec).choices == (0, 1)
    # A config saved before the slot existed: a thread per run, as then.
    old = spec.normalized_config(
        helion.Config(block_sizes=[1], num_threads=[1, 64], reduction_loops=[None])
    )
    assert spec.num_threads.config_get(old.num_threads, run_block, 0) == 0
    # The runs take no vector width of their own.
    vector = spec.normalized_config(
        helion.Config(**{**_runs(64, 4), "cute_vector_widths": [4, 1, 4]})
    )
    assert vector.config["cute_vector_widths"] == [4, 1, 1]


def _run_load_hints(code: str, pattern: str) -> dict[str, set[str]]:
    """Run -> the hints of its loads matching ``pattern`` (groups: the run
    index, the hint)."""
    found: dict[str, set[str]] = {}
    for run, hint in re.findall(pattern, code, re.MULTILINE):
        found.setdefault(run, set()).add(hint)
    return found


def test_every_runs_load_takes_its_slots_hint() -> None:
    # The unroll copies the tile's one load for each run: the copies differ
    # in the run's constant index alone and take the hint of the load's
    # load_eviction_policies slot, as the load had on a thread per run.
    bound = cpu_bind(_bn_runs, _bn_runs_args())
    config = {
        **_ROLLED_PACKETS,
        "load_eviction_policies": ["l2_last"]
        * bound.config_spec.load_eviction_policies.length,
    }
    code = _code(bound, config)
    assert _run_load_hints(
        code, r"^\s*_unroll_vec_\d+_q(\d) = (cute\.arch\.load|\w+)\(in0"
    ) == {str(run): {"_cute_load_l2_evict_last_4b"} for run in range(_Q)}, code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _run_sums(x: torch.Tensor) -> torch.Tensor:
    # Each row's sum over all the runs of x, however many: the tile's block
    # is the whole axis at every shape.
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile_x, tile_q in hl.tile([x.size(0), x.size(1)], block_size=[None, x.size(1)]):
        out[tile_x] = x[tile_x, tile_q, :].to(torch.float32).sum(-1).sum(-1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _run_groups(x: torch.Tensor) -> torch.Tensor:
    # Each row's sums over the groups of four runs of x: the block covers
    # the axis only where x has four runs.
    out = torch.empty([x.size(0), x.size(1) // 4], dtype=torch.float32, device=x.device)
    for tile_x, tile_q in hl.tile([x.size(0), x.size(1)], block_size=[None, 4]):
        out[tile_x, tile_q.id] = x[tile_x, tile_q, :].to(torch.float32).sum(-1).sum(-1)
    return out


def _slot_value(bound: Any, config: helion.Config) -> object:
    spec = bound.config_spec
    slot = spec.num_threads[-1]
    assert isinstance(slot, RegisterRunThreadsSpec)
    return spec.num_threads.config_get(config.num_threads, slot.block_id, 0)


@pytest.mark.parametrize(
    ("kernel", "extents", "holding"),
    [(_run_sums, (4, 32), 4), (_run_groups, (4, 8), 4)],
    ids=["a_block_of_every_run", "a_literal_block"],
)
def test_the_run_slot_is_the_same_at_every_extent(
    kernel: Any, extents: tuple[int, int], holding: int
) -> None:
    # One kernel bound at two extents: at the first its block covers 2 to
    # 16 runs and one thread may hold them, at the second it covers 32 runs
    # or only part of the axis.  Both have the slot with the same choices,
    # so autotune_multi takes the two specializations (one
    # structural_fingerprint) and a flat config of one is a config of the
    # other, where one thread normalizes to a thread per run.
    first, second = (cpu_bind(kernel, (torch.randn(8, q, 64),)) for q in extents)
    assert (
        first.config_spec.structural_fingerprint()
        == second.config_spec.structural_fingerprint()
    )
    assert list(first.config_spec.cute_register_run_blocks.values()) == [holding]
    spec = second.config_spec
    assert not spec.cute_register_run_blocks
    slot = spec.num_threads[-1]
    assert isinstance(slot, RegisterRunThreadsSpec)
    assert slot._fragment(spec).choices == (0, 1)
    held = first.config_spec.normalized_config(
        helion.Config(block_sizes=[1], num_threads=[1, 32, 1], reduction_loops=[None])
    )
    assert _slot_value(first, held) == 1
    flat = first.config_spec.create_config_generation().flatten(held)
    config = spec.create_config_generation().unflatten(flat)
    assert _slot_value(second, config) == 0
    _code(second, dict(config.config))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _runs_from_two(x: torch.Tensor) -> torch.Tensor:
    # Each row's sum over runs 2 to 5 of x: the tile begins at 2.
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile_x, tile_q in hl.tile([0, 2], [8, 6], block_size=[None, 4]):
        out[tile_x] = x[tile_x, tile_q, :].to(torch.float32).sum(-1).sum(-1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _runs_from_two_spread(x: torch.Tensor) -> torch.Tensor:
    # _runs_from_two with its ranges spread into the call.
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    ranges = ([0, 2], [8, 6])
    for tile_x, tile_q in hl.tile(*ranges, block_size=[None, 4]):
        out[tile_x] = x[tile_x, tile_q, :].to(torch.float32).sum(-1).sum(-1)
    return out


@pytest.mark.parametrize(
    "kernel", [_runs_from_two, _runs_from_two_spread], ids=["listed", "spread"]
)
def test_runs_that_begin_past_zero_keep_a_thread_per_run(kernel: Any) -> None:
    # The run unroll writes each run's index from the tile's begin taken as
    # 0, which would read runs 0 to 3 here: the axis has the slot, but one
    # thread normalizes to a thread per run, which reads runs 2 to 5.  The
    # same where the iterator does not show the begin (hl.tile(*ranges)).
    bound = cpu_bind(kernel, (torch.randn(8, 6, 24),))
    spec = bound.config_spec
    assert not spec.cute_register_run_blocks
    config = spec.normalized_config(
        helion.Config(block_sizes=[1], num_threads=[1, 32, 1], reduction_loops=[None])
    )
    assert _slot_value(bound, config) == 0
    code = _code(bound, dict(config.config))
    assert re.search(r"tile_offset_\d+ = begin_\d+ \+", code), code
    assert "load_q0" not in code, code


def test_the_run_slot_takes_zero_or_one() -> None:
    # A count other than a thread per run (0) or one thread (1) is refused.
    spec = cpu_bind(_bn_runs, _bn_runs_args()).config_spec
    with pytest.raises(helion.exc.InvalidConfig, match="must be 0 or 1, got 2"):
        spec.normalized_config(
            helion.Config(
                block_sizes=[1], num_threads=[1, 32, 2], reduction_loops=[None]
            )
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_run_sums(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # Each row's sums over all the runs of x and of y: the two row sums keep
    # threads of their own on x and y, which pushes the tile onto z.
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile_x, tile_q in hl.tile([x.size(0), x.size(1)], block_size=[None, x.size(1)]):
        rows = x[tile_x, tile_q, :].to(torch.float32).sum(-1).sum(-1)
        out[tile_x] = rows + y[tile_x, tile_q, :].to(torch.float32).sum(-1).sum(-1)
    return out


def test_the_shrink_leaves_the_run_slot_zero_or_one() -> None:
    # A random draw, raw as random_flat hands it to the shrink: one thread for
    # tile_x, the run axis first in the loop order, so its 128 runs, a thread
    # each, land on z beside the row sums' axes, past the 64 threads z
    # launches.  The shrink cut the widest count on z, the run slot's, to 64,
    # and normalization refused the draw ("must be 0 or 1, got 64").  The
    # slot holds no count: nothing is cut, the runs keep a thread each.
    bound = cpu_bind(_two_run_sums, (torch.randn(64, 128, 4), torch.randn(64, 128, 8)))
    spec = bound.config_spec
    assert isinstance(spec.num_threads[-1], RegisterRunThreadsSpec)
    drawn = {"block_sizes": [64], "num_threads": [1, 2, 0, 0]}
    with bound.env:
        generation = ConfigGeneration(spec)
        flat = generation.flatten(
            helion.Config(**drawn, loop_orders=[[1, 0]], reduction_loops=[8])
        )
        for key, raw in drawn.items():
            indices, _is_sequence = generation._key_to_flat_indices[key]
            for index, value in zip(indices, raw, strict=True):
                flat[index] = value
        generation.shrink_config(flat, 64)
        config = generation.unflatten(flat)
    assert config.num_threads == [1, 2, 0, 0]


def _family_seeds(bound: Any) -> list[helion.Config]:
    spec = bound.config_spec
    if CuteRegisterRunsHeuristic.name not in spec.autotuner_heuristics:
        return []
    with bound.env:
        return register_run_seed_configs(bound.env, bound.host_function.device_ir, [])


def test_runs_get_twins_launched_as_programmatic_dependents() -> None:
    # Where the target searches cute_pdl, each seed of the family has a twin
    # launched as a programmatic dependent: its kernel waits for the kernel
    # before it and releases its own dependents, its shared memory padded
    # to one wave's density.  Where the target does not (sm_80), no twin.
    bound = cpu_bind(_bn_runs, _bn_runs_args())
    seeds = _family_seeds(bound)
    twins = [seed for seed in seeds if seed.config.get("cute_pdl") is True]
    assert twins and len(seeds) == 2 * len(twins)
    (run_block,) = bound.config_spec.cute_register_run_blocks
    for twin in twins:
        assert twin.config.get("cute_pdl_spread") is True
        normalized = bound.config_spec.normalized_config(twin)
        assert (
            bound.config_spec.num_threads.config_get(
                normalized.num_threads, run_block, 0
            )
            == 1
        )
    code = _code(bound, dict(twins[0].config))
    assert "cute.arch.griddepcontrol_wait()" in code, code
    assert "cute.arch.griddepcontrol_launch_dependents()" in code, code
    assert "pdl_spread_pad" in code, code
    sm80 = cpu_bind(_bn_runs, _bn_runs_args(), capability=(8, 0))
    assert _family_seeds(sm80)
    assert not any(seed.config.get("cute_pdl") for seed in _family_seeds(sm80))


@helion.kernel(backend="cute", static_shapes=True)
def _runs_beside_a_second_root(
    x: torch.Tensor,
    y: torch.Tensor,
    mean: torch.Tensor,
    out: torch.Tensor,
    doubled: torch.Tensor,
) -> None:
    # A centring over the runs of a tile ([C, Q, W]: 4 runs of 3136 pixels a
    # channel) beside a second root loop, which shares the launch.
    for tile_x, tile_q in hl.tile([64, 4], block_size=[None, 4]):
        v = x[tile_x, tile_q, :].to(torch.float32)
        m = torch.sum(torch.sum(v, -1), -1) / 12544.0
        out[tile_x, tile_q, :] = (v - m.reshape([tile_x, 1, 1])).to(torch.bfloat16)
        mean[tile_x] = m
    for tile in hl.tile(1024):
        doubled[tile] = y[tile] * 2


def test_runs_keep_no_seed_whose_row_normalization_relays() -> None:
    # Beside a second root the launch is shared, so normalization rolls the
    # persistent row of 3136 pixels to a loop of 1024 on any threads.
    # Without the family's check of the normalized config its persistent
    # seeds (512 threads of 8 pixels, 1024 of 4) and their twins would join
    # the rolled ones; with it every seed keeps its chunk.
    x = torch.empty(64, 4, 3136, dtype=torch.bfloat16)
    y = torch.empty(1024)
    bound = cpu_bind(
        _runs_beside_a_second_root,
        (x, y, torch.empty(64), torch.empty_like(x), torch.empty_like(y)),
    )
    seeds = _family_seeds(bound)
    assert seeds
    for seed in seeds:
        normalized = bound.config_spec.normalized_config(seed)
        assert normalized.config["reduction_loops"] == seed.config["reduction_loops"]


@pytest.mark.parametrize(
    ("hw", "layouts", "rendered"),
    [
        (
            196,
            [
                ([1], 64, 4, [None]),
                ([1], 128, 2, [None]),
                ([1], 64, 2, [256]),
                ([1], 32, 8, [256]),
                ([1], 64, 4, [256]),
                ([1], 128, 2, [256]),
            ],
            (0, 2),
        ),
        (
            49,
            [
                ([1], 64, 1, [None]),
                ([4], 32, 1, [None]),
                ([4], 32, 1, [64]),
                ([1], 64, 1, [64]),
                ([1], 32, 2, [64]),
            ],
            (0, 2, 3),
        ),
    ],
    ids=["packets_of_4", "scalars"],
)
def test_runs_get_seeds_after_the_others(
    hw: int,
    layouts: list[tuple[list[int], int, int, list[int | None]]],
    rendered: tuple[int, ...],
) -> None:
    # The fewest warps giving each thread a chunk of the row at the widest
    # packet dividing it (196 bf16 pixels: 4; 49: scalars), one row a CTA;
    # half the packet on twice the threads; a short row of scalars on one
    # warp, four rows a CTA, persistent and rolled in one chunk; then the
    # hand-indexed form's seeds: 64 threads over the row's power of two in
    # one chunk at the lane vector (16 lanes' loads first), and a thread per
    # packet over that chunk on strided lanes; the runs on one thread.
    kernel = _bn_runs if hw == _HW else _bn_runs_49
    bound = cpu_bind(kernel, _bn_runs_args(hw=hw))
    spec = bound.config_spec
    (run_block,) = spec.cute_register_run_blocks
    seeds = _family_seeds(bound)
    # Each seed, then each seed's twin launched as a programmatic dependent
    # (cute_pdl spread, where the target has the knob).
    assert [
        (
            seed.config["block_sizes"],
            seed.config["num_threads"][1],
            seed.config["cute_vector_widths"][0],
            seed.config["reduction_loops"],
            seed.config.get("cute_pdl", False),
        )
        for seed in seeds
    ] == [(*layout, False) for layout in layouts] + [
        (*layout, True) for layout in layouts
    ]
    assert all(
        seed.config.get("cute_pdl_spread") is True for seed in seeds[len(layouts) :]
    )
    assert spec.compiler_seed_configs[-len(seeds) :] == seeds
    for seed in seeds:
        normalized = spec.normalized_config(seed)
        assert normalized.reduction_loops == seed.config["reduction_loops"]
        assert spec.num_threads.config_get(normalized.num_threads, run_block, 0) == 1
    # One seed of each layout rendered (the first persistent one, the rolled
    # short row's, the first of the hand-indexed form's; a twin's launch is
    # test_runs_get_twins_launched_as_programmatic_dependents'): the row's
    # one combine a pass, shared memory across warps, a warp shuffle on one
    # warp.
    for index in rendered:
        code = _code(bound, dict(seeds[index].config))
        assert code.count(TWO_STAGE + "(") + code.count(WARP_SUM + "(") == 2, code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bn_runs_49(
    in0: torch.Tensor,
    in1: torch.Tensor,
    in2: torch.Tensor,
    in3: torch.Tensor,
    in4: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
    out2: torch.Tensor,
) -> None:
    # The same BatchNorm over 4 images of 7x7 pixels.
    for tile_x, tile_q in hl.tile([8, 4], block_size=[None, 4]):
        tmp0 = in0[tile_x, tile_q, :].to(torch.float32)
        tmp19 = in1[tile_x]
        tmp24 = in2[tile_x]
        tmp29 = in3[tile_x]
        tmp32 = in4[tile_x]
        tmp3 = torch.sum(tmp0, -1)
        tmp4 = torch.sum(tmp3, -1)
        tmp5 = tmp4 / 196.0
        tmp7 = tmp0 - tmp5.reshape([tile_x, 1, 1])
        tmp8 = tmp7 * tmp7
        tmp9 = torch.sum(tmp8, -1)
        tmp10 = torch.sum(tmp9, -1)
        tmp11 = tmp10 / 196.0
        tmp14 = torch.rsqrt(tmp11 + 0.001)
        tmp22 = tmp11 * 1.0051282051282051 * 0.1 + tmp19 * 0.9
        tmp26 = tmp5 * 0.1 + tmp24 * 0.9
        tmp28 = tmp7 * tmp14.reshape([tile_x, 1, 1])
        tmp34 = tmp28 * tmp29.reshape([tile_x, 1, 1]) + tmp32.reshape([tile_x, 1, 1])
        out2[tile_x, tile_q, :] = torch.relu(tmp34).to(torch.bfloat16)
        out0[tile_x] = tmp5
        out1[tile_x] = tmp14
        in1[tile_x] = tmp22
        in2[tile_x] = tmp26


def _bn_reference(
    x: torch.Tensor, args: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, ...]:
    """Eager float64 of ``_bn_runs``: mean, rstd, running variance and mean,
    and the normalized ReLU."""
    _view, rv, rm, w, b = args[:5]
    v = x.double()
    mean = v.mean(dim=(1, 2))
    var = v.var(dim=(1, 2), correction=0)
    rstd = torch.rsqrt(var + 0.001)
    y = torch.relu(
        (v - mean[:, None, None]) * rstd[:, None, None] * w.double()[:, None, None]
        + b.double()[:, None, None]
    )
    running_var = var * (784.0 / 783.0) * 0.1 + rv.double() * 0.9
    running_mean = mean * 0.1 + rm.double() * 0.9
    return mean, rstd, running_var, running_mean, y


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernel")
@pytest.mark.parametrize(
    "config",
    [
        _runs(64, 4),
        _runs(64, 2),
        {
            "block_sizes": [1],
            "num_threads": [1, 64, 0],
            "cute_vector_widths": [4, 1, 1],
            "reduction_loops": [None],
        },
        _ROLLED_PACKETS,
    ],
    ids=[
        "runs_one_thread_v4",
        "runs_one_thread_v2",
        "runs_on_threads",
        "runs_one_thread_rolled_packets",
    ],
)
def test_tiles_of_runs_match_eager_and_repeat_bitwise(config: dict) -> None:
    torch.manual_seed(0)
    args = _bn_runs_args(DEVICE)
    expected = _bn_reference(args[0], args)
    bound = _bn_runs.bind(args)
    compiled = bound.compile_config(
        bound.config_spec.normalized_config(helion.Config(**config))
    )
    results = []
    for _ in range(3):
        trial = [a.clone() for a in args]
        compiled(*trial)
        results.append(trial)
    for other in results[1:]:
        assert all(starmap(torch.equal, zip(results[0], other, strict=True)))
    _x, running_var, running_mean, _w, _b, mean, rstd, y = results[0]
    for got, want in zip(
        (mean, rstd, running_var, running_mean), expected[:4], strict=True
    ):
        torch.testing.assert_close(got.double(), want, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(y.double(), expected[4], rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    ("source", "once"),
    [
        # The runs' combine and what follows it read no lane: once, between
        # the levels.
        ("m = cute.arch.warp_reduction_sum(s)\nmean = m / 8", 2),
        # A collective over the lane's own values cannot run once.
        ("m = cute.arch.warp_reduction_sum(v)", None),
        # Nor can a lane-invariant side effect beside the combine.
        ("m = cute.arch.warp_reduction_sum(s)\n(out0.iterator + 0).store(m)", None),
    ],
    ids=["invariant-combine", "lane-collective", "invariant-store"],
)
def test_a_dependent_levels_statements_that_run_once(
    source: str, once: int | None
) -> None:
    stage: list[ast.AST] = list(ast.parse(source).body)
    found = _between_levels(stage, "lane_1", {"v"}, {})
    assert (None if found is None else len(found)) == once


_RUN = (
    "s = _helion_lane_reduce(v, 'sum', cutlass.Float32(0), threads_in_group=1,"
    " owner_lane='lane_1')"
)


@pytest.mark.parametrize(
    ("setup", "body", "state"),
    [
        # Every setup statement that reads the lane binds one name once.
        (("indices_1, x = tile_offset_1 + lane_1, 0",), (), {}),
        (("indices_1 = lane_1", "indices_1 = tile_offset_1 + lane_1"), (), {}),
        # A tile mask of the lane is the lane loop's own.
        (("mask_1 = lane_1 < 4",), (), {"tile_masks": frozenset({"mask_1"})}),
        # A statement around the body that reads the lane keeps the loop.
        ((), (), {"outer_suffix": ["out = indices_1 + 1"]}),
        # No run copies a while loop or a loop's else.
        ((), ("while c:\n    c = c - 1",), {}),
        # A lane reduction that is no marker assignment of its own.
        ((), ("consume(" + _RUN.split(" = ", 1)[1] + ")",), {}),
        # A run sum over a max, or over the threads of a group, is no plain
        # sum of the runs.
        ((), (_RUN.replace("'sum'", "'max'"),), {"drop_run": True}),
        # A device loop whose trips differ from run to run.
        ((), ("for k in range(indices_1):\n    pass",), {}),
        # A value bound twice in a run takes no single copy per run.
        ((), ("v = v + cutlass.Float32(1)",), {}),
    ],
    ids=[
        "tuple-setup",
        "rebound-setup",
        "tile-mask",
        "outer-read",
        "while-loop",
        "nested-reduce",
        "max-run",
        "varying-loop",
        "rebound-value",
    ],
)
def test_runs_the_unroll_declines(
    setup: tuple[str, ...], body: tuple[str, ...], state: dict[str, Any]
) -> None:
    # Each body keeps its lane loop (None); the control proceeds to name the
    # runs' copies, which takes the device function codegen provides.
    def parse(*lines: str) -> list[ast.AST]:
        return [ast.parse(line).body[0] for line in lines]

    drop_run = state.pop("drop_run", False)
    namespace = types.SimpleNamespace(
        lane_setup_statements=parse(
            *(setup or ("indices_1 = tile_offset_1 + lane_1",))
        ),
        tile_masks=frozenset(),
        outer_prefix=[],
        outer_suffix=[],
        hoist_parent_statements=None,
        vec_lane_wrappers={},
    )
    for key, value in state.items():
        setattr(namespace, key, parse(*value) if key.startswith("outer") else value)
    statements = parse("v = cutlass.Float32(load(indices_1))", *body)
    if not drop_run:
        statements += parse(_RUN)
    assert _unroll(cast("Any", namespace), statements, "lane_1", _Q) is None
    control = types.SimpleNamespace(
        **{
            **vars(namespace),
            "lane_setup_statements": parse("indices_1 = tile_offset_1 + lane_1"),
            "tile_masks": frozenset(),
            "outer_suffix": [],
        }
    )
    with pytest.raises(NoCurrentFunction):
        _unroll(
            cast("Any", control),
            parse("v = cutlass.Float32(load(indices_1))", _RUN),
            "lane_1",
            _Q,
        )


@pytest.mark.parametrize(
    "change",
    [
        # The configuration holds another run count on the block.
        {"runs": {1: 2}},
        # A lane loop over two blocks.
        {"lane_loop_block_ids": {"lane_1": frozenset({1, 2})}},
        # A lane loop another lowering owns: a vector lane wrapper, a
        # constexpr, undistributable, reversed or component lane, or a grid
        # with deferred vector ops or relocations pending.
        {"vec_lane_wrappers": {"lane_1": None}},
        {"constexpr_lane_vars": {"lane_1"}},
        {"undistributable_lane_vars": {"lane_1"}},
        {"reversed_lane_vars": {"lane_1"}},
        {"component_lane_vars": {"lane_1"}},
        {"deferred_vector_ops": [None]},
        {"pending_relocations": [None]},
        # A body the unroll declines (a while loop).
        {"body": ("while c:\n    c = c - 1",)},
    ],
    ids=[
        "other-count",
        "two-blocks",
        "vector-wrapper",
        "constexpr-lane",
        "undistributable-lane",
        "reversed-lane",
        "component-lane",
        "deferred-ops",
        "pending-relocations",
        "declined-body",
    ],
)
def test_runs_unroll_only_the_lane_loops_they_own(change: dict[str, Any]) -> None:
    # Each lane loop keeps its loop and its place in the grid state; the
    # control goes on to name the runs' copies, which takes the device
    # function codegen provides.
    def parse(*lines: str) -> list[ast.AST]:
        return [ast.parse(line).body[0] for line in lines]

    def state(**fields: object) -> Any:
        return types.SimpleNamespace(
            **{
                "lane_loops": [("lane_1", _Q)],
                "lane_loop_block_ids": {"lane_1": frozenset({1})},
                "lane_loop_blocks": {1},
                "vec_lane_wrappers": {},
                "constexpr_lane_vars": set(),
                "undistributable_lane_vars": set(),
                "reversed_lane_vars": set(),
                "component_lane_vars": set(),
                "deferred_vector_ops": [],
                "pending_relocations": [],
                "lane_setup_statements": parse("indices_1 = tile_offset_1 + lane_1"),
                "tile_masks": frozenset(),
                "outer_prefix": [],
                "outer_suffix": [],
                "hoist_parent_statements": None,
                **fields,
            }
        )

    change = dict(change)
    runs = change.pop("runs", {1: _Q})
    extra = change.pop("body", ())
    body = parse("v = cutlass.Float32(load(indices_1))", *extra, _RUN)
    kept = state(**change)
    assert run_lanes.unroll_register_runs(kept, body, runs) is body
    assert kept.lane_loops == [("lane_1", _Q)]
    with pytest.raises(NoCurrentFunction):
        run_lanes.unroll_register_runs(
            state(), parse("v = cutlass.Float32(load(indices_1))", _RUN), {1: _Q}
        )


# The forms of the mean's row sum under its run sum: a reduction over the
# lanes of a persistent row (32 threads of 8 lanes), and a rolled row's
# accumulator combined across the CTA (196 pixels) or a warp (49 pixels).
_FOLD_FORMS: dict[str, tuple[Any, int, dict[str, object]]] = {
    "lanes": (_bn_runs, _HW, _runs(32, 8)),
    "cta": (_bn_runs, _HW, _ROLLED_PACKETS),
    "warp": (
        _bn_runs_49,
        49,
        {
            "block_sizes": [1],
            "num_threads": [1, 32, 1],
            "cute_vector_widths": [1, 1, 1],
            "reduction_loops": [64],
        },
    ),
}


@functools.cache
def _fold_arguments(form: str) -> tuple[Any, ...]:
    """The arguments of the run unroll's first ``_row_sum_fold`` call (the
    mean's run sum) in ``form``."""
    kernel, hw, config = _FOLD_FORMS[form]
    calls: list[tuple[Any, ...]] = []
    original = run_lanes._row_sum_fold

    def capture(*arguments: Any) -> object:
        calls.append(arguments)
        return original(*arguments)

    with patch.object(run_lanes, "_row_sum_fold", capture):
        _code(cpu_bind(kernel, _bn_runs_args(hw=hw)), config)
    return calls[0]


def _row_marker(f: Any, **fields: object) -> None:
    """Change ``fields`` of the marker of the run sum's row sum."""
    statement = f.producers[f.marker.input_name]
    f.markers[id(statement)] = dataclasses.replace(f.markers[id(statement)], **fields)


def _combine_name(f: Any) -> str:
    """The name bound to the cross-thread combine whose casts the run sum
    reads."""
    name = f.marker.input_name
    while match := re.fullmatch(
        r"cutlass\.Float32\((\w+)\)", ast.unparse(f.producers[name].value)
    ):
        name = match.group(1)
    return name


def _combine(f: Any, old: str, new: str) -> None:
    """Replace ``old`` by ``new`` in the run sum's cross-thread combine."""
    name = _combine_name(f)
    text = ast.unparse(f.producers[name])
    assert old in text, text
    f.producers[name] = ast.parse(text.replace(old, new)).body[0]


def _accumulator(f: Any) -> str:
    """The rolled row's accumulator the combine reads."""
    match = re.search(r"\((\w+_acc)\b", ast.unparse(f.producers[_combine_name(f)]))
    assert match is not None
    return match.group(1)


@pytest.mark.parametrize(
    ("form", "change", "folds"),
    [
        ("lanes", lambda f: None, True),
        # The row sum read twice, in a device loop or of no varying input.
        ("lanes", lambda f: f.readers.update({f.marker.input_name: 2}), False),
        ("lanes", lambda f: f.in_loop.add(id(f.producers[f.marker.input_name])), False),
        ("lanes", lambda f: f.varying.discard(f.row_input), False),
        # A row marker of the runs' own lane, of another op, identity or
        # cast, or a matmul's contribution.
        ("lanes", lambda f: _row_marker(f, owner_lane=f.marker.owner_lane), False),
        ("lanes", lambda f: _row_marker(f, reduction_type="max"), False),
        ("lanes", lambda f: _row_marker(f, identity_expr="cutlass.Float32(1)"), False),
        ("lanes", lambda f: _row_marker(f, wrap_template="cutlass.BFloat16(x)"), False),
        ("lanes", lambda f: _row_marker(f, matmul_contribution=True), False),
        ("cta", lambda f: None, True),
        # A combine of another op or identity, or one whose arguments vary
        # by run.
        ("cta", lambda f: _combine(f, "'sum'", "'max'"), False),
        (
            "cta",
            lambda f: _combine(f, "cutlass.Float32(0)", "cutlass.Float32(1)"),
            False,
        ),
        (
            "cta",
            lambda f: _combine(f, "group_count=1", "group_count=1, x=lane_1"),
            False,
        ),
        # The accumulator read past its update and the combine.
        ("cta", lambda f: f.readers.update({_accumulator(f): 3}), False),
        ("warp", lambda f: None, True),
        (
            "warp",
            lambda f: _combine(f, "warp_reduction_sum", "warp_reduction_max"),
            False,
        ),
    ],
    ids=[
        "lanes",
        "read-twice",
        "in-a-device-loop",
        "uniform-input",
        "same-lane",
        "max",
        "other-identity",
        "other-cast",
        "matmul",
        "cta",
        "cta-max",
        "cta-other-identity",
        "cta-varying-argument",
        "accumulator-read-twice",
        "warp",
        "warp-max",
    ],
)
def test_a_run_sum_folds_only_a_plain_row_sum(
    form: str, change: Any, folds: bool
) -> None:
    # Summing the runs' row inputs before the row's one reduction adds the
    # same values only for a sum of the run sum's identity and cast whose
    # partial results nothing else reads; the run unroll then folds the
    # run sum into the row's (lane_loops/run_lanes._row_sum_fold).
    run, marker, markers, producers, readers, bindings, varying, in_loop, body = (
        _fold_arguments(form)
    )
    f = types.SimpleNamespace(
        marker=marker,
        markers=dict(markers),
        producers=dict(producers),
        readers=dict(readers),
        varying=set(varying),
        in_loop=set(in_loop),
        row_input=None,
    )
    row = markers.get(id(producers[marker.input_name]))
    f.row_input = None if row is None else row.input_name
    change(f)
    fold = run_lanes._row_sum_fold(
        run,
        marker,
        f.markers,
        f.producers,
        f.readers,
        bindings,
        f.varying,
        f.in_loop,
        body,
    )
    assert (fold is not None) is folds
