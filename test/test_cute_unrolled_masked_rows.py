"""Unrolled masked persistent rows (CPU codegen; the ``cuda`` tests run them).

A padded persistent row (its extent no power of two) given more than a
warp's threads folded them to one warp and walked the rest in a runtime loop
of scalar lanes, reloading the row in every sweep, and a row past CuTe's
1024-thread reduction cap was rolled.  A row whose explicit ``num_threads``
are whole warps and whose ``cute_vector_widths`` entry divides it now keeps
its threads (``CutePersistentReductionEmitter._plan_unrolled_masked_row``):
each thread holds chunks of V elements ``threads * V`` apart in one constexpr
loop, loaded and stored as packets predicated on the chunk's first index,
its values kept in registers across the sweeps, and the threads combine with
the cross-warp two-stage shared reduce.  A one-warp row takes the layout at
V > 1.  Unmasked rows keep their layouts.
"""

from __future__ import annotations

import ast
from itertools import starmap
from typing import Any
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.autotune.search_surface import (
    cute_config_forms_unrolled_masked_row,
)
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.cute.chunk_lanes import chunk_constant
from helion._compiler.cute.chunk_lanes import chunk_lane_form
from helion._compiler.cute.chunk_lanes import chunk_uniform_compare
from helion._compiler.cute.chunk_lanes import reads_name
from helion._testing import DEVICE
from helion._testing import import_example
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.cpu_render(reduction_smem_budget_bytes=232448),
]

rms_norm_fwd = import_example("rms_norm").rms_norm_fwd

# An NCHW BatchNorm's channel rows: 12 images of 7x8 pixels, 672 elements
# per channel (padded to 1024), the runs of 56 pixels holding whole packets
# of 8 bf16.  The kernels spell the extents as literals, as the inductor
# lowering emits them.
_C, _HW, _N = 4, 56, 12
_NHW = _N * _HW
TWO_STAGE = "_cute_grouped_reduce_shared_two_stage"


@helion.kernel(backend="cute", static_shapes=True)
def _bn_train(
    x: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    mean_out: torch.Tensor,
    rstd_out: torch.Tensor,
    y: torch.Tensor,
) -> None:
    # The mean, the variance about it, the running statistics updated in
    # place and the normalized row, from one block of each channel's row.
    for tile_c in hl.tile(4):
        rdim = hl.zeros([tile_c, 672]).size(1)
        r = hl.arange(rdim)
        index = 56 * tile_c.index.reshape([tile_c, 1]) + 224 * (r // 56) + r % 56
        v = x[index].to(torch.float32)
        mean = torch.sum(v, -1) / 672.0
        d = v - mean.reshape([tile_c, 1])
        var = torch.sum(d * d, -1) / 672.0
        rstd = torch.rsqrt(var + 1e-5)
        mean_out[tile_c] = mean
        rstd_out[tile_c] = rstd
        rm = running_mean[tile_c]
        rv = running_var[tile_c]
        running_mean[tile_c] = rm * 0.9 + mean * 0.1
        running_var[tile_c] = rv * 0.9 + var * (672.0 / 671.0) * 0.1
        y[index] = (d * rstd.reshape([tile_c, 1])).to(y.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _cat_bn(
    a: torch.Tensor,
    b: torch.Tensor,
    mean_out: torch.Tensor,
    rstd_out: torch.Tensor,
    y: torch.Tensor,
) -> None:
    # The same statistics of a cat of two channel ranges (DenseNet's
    # BatchNorm after a cat): each part loads under its channel range.
    for tile_c in hl.tile(4):
        rdim = hl.zeros([tile_c, 672]).size(1)
        r = hl.arange(rdim)
        c = tile_c.index.reshape([tile_c, 1])
        in_a = c < 2
        va = hl.load(a, [56 * c + 112 * (r // 56) + r % 56], extra_mask=in_a)
        vb = hl.load(b, [56 * (c - 2) + 112 * (r // 56) + r % 56], extra_mask=c >= 2)
        v = torch.where(in_a, va.to(torch.float32), vb.to(torch.float32))
        mean = torch.sum(v, -1) / 672.0
        d = v - mean.reshape([tile_c, 1])
        var = torch.sum(d * d, -1) / 672.0
        rstd = torch.rsqrt(var + 1e-5)
        mean_out[tile_c] = mean
        rstd_out[tile_c] = rstd
        y[56 * c + 224 * (r // 56) + r % 56] = (d * rstd.reshape([tile_c, 1])).to(
            y.dtype
        )


def _bn_args(device: torch.device | str = "cpu") -> tuple[torch.Tensor, ...]:
    x = torch.randn(_N * _C * _HW, device=device).to(torch.bfloat16)
    running_mean = torch.randn(_C, device=device)
    running_var = torch.randn(_C, device=device).abs() + 0.5
    stats = [torch.empty(_C, device=device) for _ in range(2)]
    return (x, running_mean, running_var, *stats, torch.empty_like(x))


def _cat_args(device: torch.device | str = "cpu") -> tuple[torch.Tensor, ...]:
    parts = [
        torch.randn(_N * 2 * _HW, device=device).to(torch.bfloat16) for _ in range(2)
    ]
    stats = [torch.empty(_C, device=device) for _ in range(2)]
    y = torch.empty(_N * _C * _HW, device=device, dtype=torch.bfloat16)
    return (*parts, *stats, y)


def _config(threads: int, vec: int, **extra: object) -> dict[str, object]:
    return {
        "block_sizes": [1],
        "num_threads": [1, threads],
        "cute_vector_widths": [vec, 1],
        **extra,
    }


def _normalized(bound: Any, config: dict[str, object]) -> helion.Config:
    return bound.config_spec.normalized_config(helion.Config.from_dict(config))


def _code(kernel: helion.Kernel, args: tuple[object, ...], config: dict) -> str:
    bound = cpu_bind(kernel, args)
    with patch(
        "helion._compiler.cute.thread_budget.shared_memory_budget_bytes",
        return_value=232448,
    ):
        code = bound.to_code(_normalized(bound, config))
    return code[code.index("@cute.kernel") :]


def _lane_loops(code: str) -> list[str]:
    """``range(...)`` / ``cutlass.range_constexpr(...)`` of every lane loop."""
    return [
        ast.unparse(node.iter)
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id.startswith("synthetic_lane_")
    ]


def _lines(code: str, needle: str) -> list[str]:
    return [line.strip() for line in code.splitlines() if needle in line]


def test_a_padded_row_past_one_warp_holds_packets_on_all_its_threads() -> None:
    # 64 threads x 2 chunks of 8 cover the 672 elements: the second chunk is
    # live in the first 20 threads.  Each sweep unrolls the 16 lanes; the
    # loads are one predicated 16-byte packet per chunk, the stores one
    # flush per chunk, and the two warps combine in shared memory.
    code = _code(_bn_train, _bn_args(), _config(64, 8))
    assert "block=(64, 1, 1)" in code
    assert set(_lane_loops(code)) == {"cutlass.range_constexpr(16)"}
    loads = _lines(code, "_cute_load_v16b_if(x.iterator")
    assert len(loads) == 2, code
    assert "cutlass.Int32(0)" in loads[0]
    assert "cutlass.Int32(512)" in loads[1]
    # The flat NCHW index is the chunk's own: its run of 56 pixels and the
    # pixel offset in it.
    assert "// 56 * 224" in loads[0]
    assert len(_lines(code, "_cute_store_u16_vec(y.iterator")) == 2
    assert code.count(TWO_STAGE + "(") == 2
    assert "group_span=64, group_count=1" in code
    assert "warp_reduction" not in code


def test_the_padded_chunks_are_decided_at_their_first_index() -> None:
    # 672 is a multiple of the width, so a chunk lies wholly inside the row
    # or past it: its first index decides its packet, its flush and the
    # lanes' mask, with no per-lane compare.
    code = _code(_bn_train, _bn_args(), _config(64, 8))
    (second,) = [
        line
        for line in _lines(code, "_cute_load_v16b_if(x.iterator")
        if "cutlass.Int32(512)" in line
    ]
    assert "reduction_lane_base_1 + cutlass.Int32(512) < 672" in second
    assert "cutlass.Int32(519)" not in code
    assert "if reduction_lane_base_1 + cutlass.Int32(512) < 672:" in code
    masks = set(_lines(code, "mask_1 = "))
    chunk_mask = (
        "mask_1 = reduction_lane_base_1 + cutlass.Int32(synthetic_lane_1 // 8 * 512)"
        " < 672"
    )
    assert masks == {chunk_mask}
    # The packet's zeros are the masked lanes' value: no select per lane.
    assert ".bitcast(cutlass.BFloat16) if" not in code


def test_running_statistics_of_an_unrolled_row_wait_at_one_barrier() -> None:
    """Every thread reads the running statistics before the reductions; the
    owner writes them back after one CTA barrier, which the barrier pass
    defers past the reductions of the unrolled lane loop."""
    code = _code(_bn_train, _bn_args(), _config(64, 8))
    load = code.index("running_mean.layout.stride[0])).load()")
    barrier = code.index("cute.arch.sync_threads()", load)
    store = code.index("running_mean.layout.stride[0])).store(", load)
    assert load < barrier < store, code
    assert code.count("cute.arch.sync_threads()") == 1, code


def test_the_parts_of_a_cat_load_under_their_channel_range() -> None:
    # Each part's packet loads predicated on its channel range, so the part
    # a channel does not read issues no load.
    code = _code(
        _cat_bn, _cat_args(), _config(64, 8, cute_reduction_reloads=["register"])
    )
    for part, test in (
        ("a", "operator.lt(indices_0, 2)"),
        ("b", "operator.ge(indices_0, 2)"),
    ):
        loads = _lines(code, f"_cute_load_v16b_if({part}.iterator")
        assert len(loads) == 2, code
        assert all(test in load for load in loads), loads


def test_scalar_lanes_of_a_padded_row_unroll_on_several_warps() -> None:
    # At V = 1 the 128 threads walk 6 cyclic scalar lanes (672 / 128,
    # rounded up), unrolled; they used to fold to one warp and 21 lanes.
    code = _code(_bn_train, _bn_args(), _config(128, 1))
    assert "block=(128, 1, 1)" in code
    assert set(_lane_loops(code)) == {"cutlass.range_constexpr(6)"}
    assert "group_span=128, group_count=1" in code


def test_a_one_warp_padded_row_takes_vectors() -> None:
    # 32 threads x 3 chunks of 8: one warp at V > 1 takes the layout too,
    # and folds its lanes with a warp shuffle.
    code = _code(_bn_train, _bn_args(), _config(32, 8))
    assert "block=(32, 1, 1)" in code
    assert set(_lane_loops(code)) == {"cutlass.range_constexpr(24)"}
    assert len(_lines(code, "_cute_load_v16b_if(x.iterator")) == 3
    assert "threads_in_group=32" in code
    assert TWO_STAGE not in code


def test_a_one_warp_row_of_scalar_lanes_keeps_its_runtime_loop() -> None:
    code = _code(_bn_train, _bn_args(), _config(32, 1))
    assert "block=(32, 1, 1)" in code
    assert set(_lane_loops(code)) == {"range(21)"}


def _rms_bound(width: int, **settings: Any) -> tuple[Any, tuple[torch.Tensor, ...]]:
    kernel = helion.kernel(
        rms_norm_fwd.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
        **settings,
    )
    args = (
        torch.empty((8, width), dtype=torch.bfloat16),
        torch.empty(width, dtype=torch.bfloat16),
    )
    return cpu_bind(kernel, args), args


def _rms_config(bound: Any, threads: int, vec: int) -> helion.Config:
    spec = bound.config_spec
    (reduction,) = [b.block_id for b in bound.env.block_sizes if b.reduction]
    return spec.normalized_config(
        helion.Config(
            block_sizes=[1 for _ in spec.block_sizes.valid_block_ids()],
            num_threads=[
                threads if block_id == reduction else 0
                for block_id in spec.num_threads.valid_block_ids()
            ],
            cute_vector_widths=[
                vec if block_id == reduction else 1
                for block_id in spec.cute_vector_widths.valid_block_ids()
            ],
            reduction_loops=[None],
        )
    )


def test_a_row_past_the_thread_cap_stays_persistent_in_registers() -> None:
    # 3136 elements on 256 threads hold two packets of 8 per thread: the row
    # stays persistent, where any other layout of a row past 1024 elements
    # rolls (49 scalar lanes per thread at 64 threads pass the budget).
    bound, _args = _rms_bound(3136)
    config = _rms_config(bound, 256, 8)
    assert config.reduction_loops == [None]
    code = bound.to_code(config)
    assert "block=(256, 1, 1)" in code
    assert set(_lane_loops(code)) == {"cutlass.range_constexpr(16)"}
    assert len(_lines(code, "_cute_load_v16b_if(x.iterator")) == 2
    assert _rms_config(bound, 64, 1).reduction_loops == [1024]


@helion.kernel(backend="cute", static_shapes=True)
def _bn_train_wide(
    x: torch.Tensor,
    running_mean: torch.Tensor,
    mean_out: torch.Tensor,
    y: torch.Tensor,
) -> None:
    # A channel row of 4 images of 28x28 pixels (3136 elements, padded to
    # 4096), with a running mean updated in place.
    for tile_c in hl.tile(2):
        rdim = hl.zeros([tile_c, 3136]).size(1)
        r = hl.arange(rdim)
        index = 784 * tile_c.index.reshape([tile_c, 1]) + 1568 * (r // 784) + r % 784
        v = x[index].to(torch.float32)
        mean = torch.sum(v, -1) / 3136.0
        mean_out[tile_c] = mean
        running_mean[tile_c] = running_mean[tile_c] * 0.9 + mean * 0.1
        y[index] = (v - mean.reshape([tile_c, 1])).to(y.dtype)


def test_a_wide_row_beside_a_tile_lane_loop_rolls_where_it_needs_a_barrier() -> None:
    # The in-place running mean takes a CTA barrier, which has no place in a
    # tile lane loop: with two channels per thread the 3136-wide row rolls,
    # as before; with a channel per CTA it stays persistent and unrolled.
    x = torch.randn(4 * 2 * 784).to(torch.bfloat16)
    args = (x, torch.randn(2), torch.empty(2), torch.empty_like(x))
    bound = cpu_bind(_bn_train_wide, args)
    assert _normalized(bound, _config(256, 8)).reduction_loops == [None]
    lanes = {**_config(256, 8), "block_sizes": [2]}
    assert _normalized(bound, lanes).reduction_loops == [1024]
    code = _code(_bn_train_wide, args, _config(256, 8))
    assert "block=(256, 1, 1)" in code
    assert set(_lane_loops(code)) == {"cutlass.range_constexpr(16)"}
    assert code.count("cute.arch.sync_threads()") == 1


def test_a_backend_without_the_lane_walk_keeps_no_unrolled_row() -> None:
    # The unrolled masked row walks its lanes on its requested threads, so a
    # backend that withholds the lane walk of a row wider than its threads
    # (Backend.walks_wide_persistent_reductions) keeps no such row
    # persistent: normalization rolls the layout it would otherwise keep.
    x = torch.randn(4 * 2 * 784).to(torch.bfloat16)
    args = (x, torch.randn(2), torch.empty(2), torch.empty_like(x))
    bound = cpu_bind(_bn_train_wide, args)
    spec = bound.config_spec
    (row,) = [b.block_id for b in bound.env.block_sizes if b.reduction]
    config = _config(256, 8)
    surface = spec.search_surface
    assert surface.keeps_wide_persistent_reduction(spec, config, row)
    with patch.object(CuteBackend, "walks_wide_persistent_reductions", False):
        assert not surface.keeps_wide_persistent_reduction(spec, config, row)


_PLAN = (
    "helion._compiler.cute.reduction_emitter.CutePersistentReductionEmitter"
    "._plan_unrolled_masked_row"
)
_OVERRIDE = {"autotune_config_overrides": {"reduction_loops": [None]}}
_SPEC_LOG = "helion.autotuner.config_spec"


def _refusals(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == _SPEC_LOG and "refused" in record.getMessage()
    ]


@pytest.mark.parametrize("override", [False, True])
def test_a_refused_unrolled_row_renders_rolled(
    override: bool, caplog: pytest.LogCaptureFixture
) -> None:
    # A row past the thread cap that the backend refuses in the unrolled
    # layout renders rolled, as normalization rolled it before that layout,
    # with one warning per binding: the override's under an override entry
    # of None for the row.  The rolled form normalizes with the layout
    # withheld (_wide_persistent_rows); withholding only the override's
    # persistence leaves the layout keeping the row.
    bound, _args = _rms_bound(3136, **(_OVERRIDE if override else {}))
    spec = bound.config_spec
    config = _rms_config(bound, 256, 8)
    assert config.reduction_loops == [None]
    kept = spec.normalized_config(config, _override_persistence=False)
    assert kept.reduction_loops == [None]
    rolled = spec.normalized_config(
        config, _override_persistence=False, _wide_persistent_rows=False
    )
    assert rolled.reduction_loops == [1024]
    expected = bound.to_code(rolled)
    assert "for roffset_" in expected
    refusal = helion.exc.BackendUnsupported("cute", "an unrolled masked row")
    with (
        patch(_PLAN, side_effect=refusal),
        caplog.at_level("WARNING", logger=_SPEC_LOG),
    ):
        code = bound.to_code(config)
        again = bound.to_code(config)
    assert code == again == expected
    # The compile path keys the config's rolled form.
    assert bound._normalized_config_copy(config) == rolled
    (warning,) = _refusals(caplog)
    assert "reduction_loops[0] persistent" in warning
    assert "an unrolled masked row" in warning
    assert ("autotune_config_overrides" in warning) is override


@helion.kernel(backend="cute", static_shapes=True)
def _reread_then_overwrite(
    x: torch.Tensor, tmp: torch.Tensor, out: torch.Tensor
) -> None:
    # Every thread reads back an element of the row its owner stored, after
    # the reduction, and the owner then overwrites it.  On the unrolled
    # masked row a CTA barrier lands in the statement the lane-loop split
    # must guard to the owner thread, which the owner guard cannot predicate
    # (lane_loops/owner_guards.py), so the backend refuses the persistent
    # nest.
    for c in hl.tile(x.size(0)):
        v = x[c, :].float()
        tmp[c, :] = v * 2
        total = v.sum(-1)
        head = tmp[c, 5]
        tmp[c, 5] = total
        out[c] = head


@pytest.mark.parametrize(
    ("width", "channels", "chunk"), [(3136, 1, 1024), (1000, 2, 512)]
)
@pytest.mark.parametrize("override", [False, True])
def test_a_row_refused_unrolled_renders_the_chunk_it_had(
    width: int,
    channels: int,
    chunk: int,
    override: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # On 256 threads at V = 8, a row past the thread cap (3136 wide) and a
    # row within it past the threads two channels per CTA leave (1000 wide,
    # 512 threads) keep the unrolled masked row, whose barriers the backend
    # refuses here.  Each renders the code of the chunk normalization gave
    # it before that layout, with or without an override entry of None for
    # it, and warns once.
    kernel = helion.kernel(
        _reread_then_overwrite.fn,
        backend="cute",
        static_shapes=True,
        **(_OVERRIDE if override else {}),
    )
    x = torch.randn(2 * channels, width).to(torch.bfloat16)
    out = torch.empty(2 * channels, dtype=torch.bfloat16)
    bound = cpu_bind(kernel, (x, torch.empty_like(x), out))
    config = {
        "block_sizes": [channels],
        "num_threads": [channels, 256],
        "cute_vector_widths": [8, 1],
    }
    assert _normalized(bound, config).reduction_loops == [None]
    with caplog.at_level("WARNING", logger=_SPEC_LOG):
        code = bound.to_code(_normalized(bound, config))
    looped = {**config, "reduction_loops": [chunk]}
    assert code == bound.to_code(_normalized(bound, looped))
    assert "for roffset_" in code
    (warning,) = _refusals(caplog)
    assert "cannot predicate a statement containing sync_threads" in warning
    assert ("autotune_config_overrides" in warning) is override


def test_a_resident_schedule_keeps_the_resident_layout() -> None:
    # A config naming a resident schedule for a block the resident family
    # plans runs that block's row resident (supports_resident_threads),
    # which _plan_unrolled_masked_row declines, so the prediction declines
    # it too; under the scalar schedule the same layout is predicted.  No
    # padded row is resident on this stack, so the block is marked here.
    x = torch.randn(4 * 2 * 784).to(torch.bfloat16)
    args = (x, torch.randn(2), torch.empty(2), torch.empty_like(x))
    bound = cpu_bind(_bn_train_wide, args)
    spec = bound.config_spec
    (row,) = [b.block_id for b in bound.env.block_sizes if b.reduction]
    spec.cute_resident_reduction_blocks.add(row)
    try:
        for schedule, unrolled in (
            ("scalar", True),
            ("resident", False),
            ("pipelined", False),
        ):
            config = _config(256, 8, cute_reduction_schedule=schedule)
            assert (
                cute_config_forms_unrolled_masked_row(spec, config, row) is unrolled
            ), schedule
    finally:
        spec.cute_resident_reduction_blocks.discard(row)


def test_unmasked_rows_keep_their_layouts() -> None:
    # A power-of-two row is unmasked: several vectors per thread past one
    # warp still fold to a warp, and one vector per thread keeps its warps.
    bound, _args = _rms_bound(1024)
    folded = bound.to_code(_rms_config(bound, 64, 8))
    assert "block=(32, 1, 1)" in folded
    assert set(_lane_loops(folded)) == {"cutlass.range_constexpr(32)"}
    vector = bound.to_code(_rms_config(bound, 128, 8))
    assert "block=(128, 1, 1)" in vector
    assert set(_lane_loops(vector)) == {"cutlass.range_constexpr(8)"}
    assert "_cute_load_v16b_if" not in folded + vector


def _bn_reference(
    x: torch.Tensor, running_mean: torch.Tensor, running_var: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    rows = x.float().view(_N, _C, _HW).permute(1, 0, 2).reshape(_C, _NHW)
    mean = rows.mean(-1)
    var = rows.var(-1, unbiased=False)
    rstd = torch.rsqrt(var + 1e-5)
    y = ((rows - mean[:, None]) * rstd[:, None]).to(torch.bfloat16)
    y = y.view(_C, _N, _HW).permute(1, 0, 2).reshape(-1)
    return (
        running_mean * 0.9 + mean * 0.1,
        running_var * 0.9 + var * (_NHW / (_NHW - 1)) * 0.1,
        mean,
        rstd,
        y,
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernel")
@pytest.mark.parametrize(
    "config",
    [_config(64, 8), _config(128, 1), _config(32, 8)],
    ids=["two_warps_v8", "four_warps_scalar", "one_warp_v8"],
)
def test_unrolled_rows_match_eager_and_repeat_bitwise(config: dict) -> None:
    torch.manual_seed(0)
    args = _bn_args(DEVICE)
    expected = _bn_reference(*args[:3])
    bound = _bn_train.bind(args)
    compiled = bound.compile_config(_normalized(bound, config))
    results = []
    for _ in range(3):
        trial = [a.clone() for a in args]
        compiled(*trial)
        results.append(trial)
    for other in results[1:]:
        assert all(starmap(torch.equal, zip(results[0], other, strict=True)))
    _x, running_mean, running_var, mean, rstd, y = results[0]
    for got, want in zip(
        (running_mean, running_var, mean, rstd), expected[:4], strict=True
    ):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(y.float(), expected[4].float(), rtol=1e-2, atol=1e-2)


def _expr(source: str) -> ast.expr:
    return ast.parse(source, mode="eval").body


@pytest.mark.parametrize(
    ("source", "form"),
    [
        # The lane's index negated, and a negated form that is none.
        ("-i", (-1, 0)),
        ("-(i * i)", None),
        # Any call but the integer casts and the Python remainder.
        ("abs(i)", None),
        # A product of two lane-dependent factors, or by an unknown scale.
        ("i * i", None),
        ("i * n", None),
        # A product of known residues.
        ("3 * 5", (0, 7)),
        # A remainder of a chunk value by a multiple of the width keeps its
        # residue, by another divisor loses it; of a scaled index, no form.
        ("_cute_python_mod(24, 16)", (0, 0)),
        ("_cute_python_mod(24, 12)", (0, None)),
        ("_cute_python_mod(2 * i, 16)", None),
        # A quotient of the index by a multiple of the width is one value per
        # chunk; by another divisor, of a scaled index or by another operator
        # it is no form.
        ("i // 16", (0, None)),
        ("i // 12", None),
        ("(2 * i) // 16", None),
        ("i << 1", None),
        # A cycle of definitions is cut off.
        ("a", None),
    ],
    ids=[
        "negated",
        "negated-none",
        "other-call",
        "two-varying",
        "unknown-scale",
        "known-residues",
        "remainder-multiple",
        "remainder-other",
        "remainder-scaled",
        "quotient-multiple",
        "quotient-other",
        "quotient-scaled",
        "other-operator",
        "cycle",
    ],
)
def test_chunk_lane_forms(source: str, form: tuple[int, int | None] | None) -> None:
    definitions = {"a": _expr("b + i"), "b": _expr("a")}
    assert chunk_lane_form(_expr(source), "i", 8, definitions) == form


def test_chunk_constants_and_reads_stop_at_a_cycle() -> None:
    cycle = {"a": _expr("b"), "b": _expr("a")}
    assert chunk_constant(_expr("a"), cycle) is None
    # Through a cycle, the name may be read: the conservative answer.
    assert reads_name(_expr("a"), "i", cycle)


@pytest.mark.parametrize(
    ("source", "uniform"),
    [
        ("i < 16", True),
        ("16 > i", True),
        ("i <= 16", False),
        ("i == 16", False),
        ("i < 16 < 32", False),
    ],
    ids=["below", "bound-left", "inclusive", "equality", "chained"],
)
def test_chunk_uniform_compares(source: str, uniform: bool) -> None:
    node = _expr(source)
    assert isinstance(node, ast.Compare)
    assert chunk_uniform_compare(node, "i", 8) is uniform
