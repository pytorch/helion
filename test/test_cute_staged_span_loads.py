"""CPU tests: ``cute_staged_load`` reads a window kernel's taps from a
shared-memory image of the span its CTA reads (``staged_span_loads``), filled
in aligned packets from the packet boundary at or below the span's start, with
the packets that reach past the kernel's first or last element moved by
element; it declines where the taps read each element once, where one
statement broadcasts an element or the tile is flattened; and the autotuner
seeds the tiles of whole window dimensions that the form takes."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute import staged_span_loads
from helion._compiler.cute.autotune.heuristics.cute_window_span_seeds import (
    CuteWindowSpanSeedsHeuristic,
)
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from typing import Any

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def max_pool(
    x: torch.Tensor, out: torch.Tensor, size: hl.constexpr, stride: hl.constexpr
) -> None:
    for tile_p, tile_h, tile_w in hl.tile(out.size()):
        row = (tile_h.index * stride)[:, None]
        col = (tile_w.index * stride)[None, :]
        best = x[tile_p, row, col].to(torch.float32)
        for offset in hl.static_range(1, size * size):
            value = x[tile_p, row + offset // size, col + offset % size]
            best = torch.maximum(best, value.to(torch.float32))
        out[tile_p, tile_h, tile_w] = best.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def scaled_max_pool(
    x: torch.Tensor,
    s: torch.Tensor,
    out: torch.Tensor,
    size: hl.constexpr,
    stride: hl.constexpr,
) -> None:
    """``max_pool`` of ``x`` scaled and shifted by a tensor without
    dimensions, which two statements load ahead of the taps."""
    for tile_p, tile_h, tile_w in hl.tile(out.size()):
        low = s[()] * 2.0
        high = s[()] + 1.0
        row = (tile_h.index * stride)[:, None]
        col = (tile_w.index * stride)[None, :]
        best = x[tile_p, row, col].to(torch.float32) * low
        for offset in hl.static_range(1, size * size):
            value = x[tile_p, row + offset // size, col + offset % size]
            best = torch.maximum(best, value.to(torch.float32) + high)
        out[tile_p, tile_h, tile_w] = best.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def strided_plus_bias(x: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_p, tile_h, tile_w in hl.tile(out.size()):
        row = (tile_h.index * 2)[:, None]
        col = (tile_w.index * 2)[None, :]
        out[tile_p, tile_h, tile_w] = x[tile_p, row, col] + b[tile_w]


def _args(
    planes: int = 8,
    side: int = 55,
    size: int = 3,
    stride: int = 2,
    plane_stride: int | None = None,
    offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """``[planes, side, side]`` bf16 planes ``plane_stride`` elements apart
    (contiguous by default) at ``offset`` elements of their storage, and the
    output of a ``size`` x ``size`` window of stride ``stride``."""
    plane_stride = side * side if plane_stride is None else plane_stride
    storage = torch.empty(
        offset + (planes - 1) * plane_stride + side * side, dtype=torch.bfloat16
    )
    x = storage.as_strided((planes, side, side), (plane_stride, side, 1), offset)
    extent = (side - size) // stride + 1
    out = torch.empty(planes, extent, extent, dtype=torch.bfloat16)
    return x, out, size, stride


# One whole 27x27 output plane a CTA (a tile of 32x32 lanes) on 4 x 32
# threads: the layout ``CuteWindowSpanSeedsHeuristic`` plants.
_PLANE = {
    "block_sizes": [1, 32, 32],
    "num_threads": [1, 4, 32],
    "cute_lane_layouts": ["strided", "strided", "strided"],
    "flatten_loops": [False],
    "cute_staged_load": True,
}


def _bound(args: tuple[object, ...]) -> BoundKernel[Any]:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        return cpu_bind(max_pool, args)


def _code(
    args: tuple[object, ...], config: dict[str, object], kernel: Any = max_pool
) -> str:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(kernel, args)
        return bound.to_code(
            bound.config_spec.normalized_config(helion.Config.from_dict(config))
        )


def test_the_taps_of_a_window_read_the_image_of_their_plane() -> None:
    code = _code(_args(), _PLANE)
    # A plane of 3025 bf16 starts anywhere on the packet grid: the image holds
    # the 379 packets from the boundary at or below its first element, which
    # the CTA's 128 threads fill in three rounds before one barrier.
    assert "_cta_span = cute.arch.alloc_smem(cutlass.BFloat16, 3032, alignment=16)" in (
        code
    )
    assert "_cta_span_origin = _cta_span_base - (_cta_span_base & 7)" in code
    assert code.count("cute.arch.load(x.iterator + (_cta_span_origin + ") == 3
    assert "if _cta_span_thread + 256 < 379:" in code
    assert code.count("cute.arch.sync_threads()") == 1
    # Every tap reads the image at its element offset less the origin; x is
    # named by the fill alone, and no packet needs a guard: the first plane
    # starts on the grid and the last one ends on it.
    taps = re.findall(r" = (\(_cta_span \+ \(.*)\.load\(\)", code)
    assert len(taps) == 9
    assert all(tap.endswith("- _cta_span_origin))") for tap in taps)
    assert code.count("x.iterator") == 3
    assert "<= 24199" not in code
    # The threads relabeled so that a warp stores 32 neighbours of a row.
    assert "_cta_thread_1 = _cta_span_thread // 1 % 32" in code


def test_an_unversioned_aot_bundle_keeps_the_taps_direct() -> None:
    """An unversioned AOT bundle launches a binding's code for inputs at any
    base residue (``ConfigSpec.unversioned_aot_code``), and the span's fill
    loads packets from the base the binding proved aligned, where a config
    with ``cute_staged_load`` and no box to stage loaded every tap by
    element.  The code such a bundle may hold renders the code it renders
    without the knob, and so does a stage of it, which is rendered in an
    environment of its own while the kernel's waits
    (``CompileEnvironment.owners``: a companion root's code is the
    kernel's)."""
    on = helion.Config.from_dict(_PLANE)
    off = helion.Config.from_dict({**_PLANE, "cute_staged_load": False})
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        staged_span = cpu_bind(max_pool, _args()).to_code(on)
        assert "_cta_span" in staged_span
        held = cpu_bind(max_pool, _args())
        held.config_spec.unversioned_aot_owner = True
        assert held.config_spec.unversioned_aot_code
        code = held.to_code(on)
        assert "_cta_span" not in code and code == held.to_code(off)
        stage = cpu_bind(max_pool, _args())
        assert not stage.config_spec.unversioned_aot_code
        with held.env, held.env.suspend():
            assert CompileEnvironment.owners() == (held.env,)
            inner = stage.to_code(on)
            assert inner == stage.to_code(off)
        assert "_cta_span" not in inner
        assert stage.to_code(on) == staged_span


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def placed_max_pool(
    x: torch.Tensor, out: torch.Tensor, size: hl.constexpr, stride: hl.constexpr
) -> None:
    """``max_pool`` over planes that the wrapper places in an allocation of
    its own by the storage offset of ``x``: a number of the call, which a
    trace with static shapes reads as 0."""
    v = x.new_zeros(x.numel() + 8).as_strided(x.shape, x.stride(), x.storage_offset())
    for tile_p, tile_h, tile_w in hl.tile(out.size()):
        row = (tile_h.index * stride)[:, None]
        col = (tile_w.index * stride)[None, :]
        best = v[tile_p, row, col].to(torch.float32)
        for offset in hl.static_range(1, size * size):
            value = v[tile_p, row + offset // size, col + offset % size]
            best = torch.maximum(best, value.to(torch.float32))
        out[tile_p, tile_h, tile_w] = best.to(out.dtype)


def test_planes_the_wrapper_places_keep_their_taps_direct() -> None:
    """The fill loads packets from the base that the trace proved aligned.
    The planes of ``placed_max_pool`` start one bf16 element into their
    storage in this call and at offset 0 in the trace,
    and with ``cute_staged_load`` and no box to stage every tap loaded its
    element at any base: the code is the one the config renders without
    the knob, while the planes of the kernel's own input are staged."""
    args = _args(offset=1)
    code = _code(args, _PLANE, placed_max_pool)
    assert "_cta_span" not in code
    assert code == _code(args, {**_PLANE, "cute_staged_load": False}, placed_max_pool)
    assert "_cta_span" in _code(_args(), _PLANE)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def sized_max_pool(
    x: torch.Tensor,
    out: torch.Tensor,
    size: hl.constexpr,
    stride: hl.constexpr,
    pitch: int,
) -> None:
    """``max_pool`` over the planes of an allocation that a plain number of
    the call sizes: a binding keys ``pitch`` by its type, so the planes of
    ``v`` are as far apart as those of ``x`` in a trace at a smaller
    ``pitch`` and ``pitch`` rows apart in a later call with a larger one."""
    planes, side, _ = x.shape
    v = torch.zeros((planes, max(pitch, side), side), dtype=x.dtype, device=x.device)
    for tile_p, tile_h, tile_w in hl.tile(out.size()):
        row = (tile_h.index * stride)[:, None]
        col = (tile_w.index * stride)[None, :]
        best = v[tile_p, row, col].to(torch.float32)
        for offset in hl.static_range(1, size * size):
            value = v[tile_p, row + offset // size, col + offset % size]
            best = torch.maximum(best, value.to(torch.float32))
        out[tile_p, tile_h, tile_w] = best.to(out.dtype)


def test_planes_a_number_sizes_keep_their_taps_direct() -> None:
    """The fill addresses the span by its tensor's strides as the trace saw
    them, where the taps load their elements by the launched strides.  A
    binding keys a plain number argument by its type alone (KNOWN_GAPS.md,
    dispatch-does-not-key-guarded-values), so the planes of
    ``sized_max_pool`` are 3025 elements apart in this trace, at a pitch of
    50, and 3080 in a call at 56, which the same binding serves.  A tensor
    that not every launch has with the layout of the trace, as one that
    the wrapper sizes by such a number, has no span staged: the code is
    the one the config renders without the knob."""
    args = (*_args(), 50)
    code = _code(args, _PLANE, sized_max_pool)
    assert "_cta_span" not in code
    assert code == _code(args, {**_PLANE, "cute_staged_load": False}, sized_max_pool)
    assert "v.layout.stride[0]" in code


def test_packets_past_the_last_element_move_by_element() -> None:
    # Planes padded to 3072 elements start on the grid, so the origin has no
    # phase; the last packet of a plane holds one element of it, and at the
    # last plane the seven behind it are past the tensor's last element
    # (2 * 3072 + 3024): that round moves its packets whole where they end
    # inside the kernel's reads and by element where they do not.
    code = _code(_args(planes=3, plane_stride=3072), _PLANE)
    assert "_cta_span_base" not in code
    assert re.search(r"_cta_span_origin = .*\* 3072", code)
    assert len(re.findall(r"\+ \d <= 9168:", code)) == 1 + 8
    assert code.count(".store((x.iterator + (") == 8
    # The two whole rounds have no guard.
    assert code.count("cute.arch.load(x.iterator + (_cta_span_origin + ") == 3


def test_a_partial_last_tile_reads_a_part_of_the_span() -> None:
    # Five planes in tiles of two: the last CTA holds one plane, so its masks
    # differ from the other CTAs'.  The span is the full tiles'; the last
    # element the kernel reads is the last plane's (5 * 3025 - 1), which the
    # packets of the last CTA's second plane lie past.
    config = {**_PLANE, "block_sizes": [2, 32, 32], "num_threads": [2, 4, 32]}
    code = _code(_args(planes=5), config)
    assert "cute.arch.alloc_smem(cutlass.BFloat16, 6056, alignment=16)" in code
    assert "<= 15124:" in code
    assert code.count(" = (_cta_span + (") == 9


def test_the_fill_of_a_partial_tile_stays_in_the_index_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The last CTA of five planes in tiles of two holds one plane, and its
    image of two reaches a plane past the last element the kernel reads
    (15124): its fill computes addresses up to 12096 + 6056.  Those are
    integers of the staged code like the others, so they stay inside the
    index range: with a range that ends below them the form declines."""
    config = {**_PLANE, "block_sizes": [2, 32, 32], "num_threads": [2, 4, 32]}
    monkeypatch.setattr(staged_span_loads, "_INDEX_RANGE", (-18152, 18152))
    assert "_cta_span" not in _code(_args(planes=5), config)
    monkeypatch.setattr(staged_span_loads, "_INDEX_RANGE", (-18153, 18153))
    assert "_cta_span = cute.arch.alloc_smem(" in _code(_args(planes=5), config)


def test_a_tensor_without_dimensions_is_left_and_the_taps_are_staged() -> None:
    """Two statements load ``s[()]``, which makes it a candidate ahead of
    ``x``: its loads have no index and read one element, so the form leaves
    it and stages the taps."""
    x, out, size, stride = _args()
    code = _code(
        (x, torch.empty((), dtype=torch.float32), out, size, stride),
        _PLANE,
        scaled_max_pool,
    )
    assert code.count("s.iterator.load()") == 2
    assert "_cta_span = cute.arch.alloc_smem(cutlass.BFloat16, 3032, alignment=16)" in (
        code
    )
    assert code.count(" = (_cta_span + (") == 9


def test_taps_in_a_branch_on_the_lane_masks_are_staged() -> None:
    # Guarded lanes put the taps in a branch the threads disagree on: the
    # proof runs it under its mask.
    code = _code(_args(), {**_PLANE, "cute_guarded_lanes": True})
    assert "if mask_1 and mask_2:" in code
    assert code.count(" = (_cta_span + (") == 9


@pytest.mark.parametrize(
    "case", ["knob_off", "disjoint_windows", "flattened", "unaligned_base"]
)
def test_declines_leave_the_taps_direct(case: str) -> None:
    args, config, taps = _args(), dict(_PLANE), 9
    if case == "knob_off":
        config["cute_staged_load"] = False
    elif case == "disjoint_windows":
        # A 2x2 window of stride 2 reads each element once.
        args, taps = _args(side=54, size=2), 4
    elif case == "flattened":
        # A flattened tile cuts the planes anywhere: no CTA-uniform span.
        config["flatten_loops"] = [True]
    else:
        # Planes one element into their storage: no aligned packets.
        args = _args(offset=1)
    code = _code(args, config)
    assert "_cta_span" not in code
    assert "cute.arch.sync_threads()" not in code
    assert code.count("(x.iterator + ") == taps


def test_one_statement_that_reads_an_element_many_times_is_no_window() -> None:
    # A bias along the rows of a tile is read once a row by one statement:
    # a broadcast, which stays a direct load beside the strided gather (each
    # element of x read once).
    args = (
        torch.empty(8, 54, 54, dtype=torch.bfloat16),
        torch.empty(27, dtype=torch.bfloat16),
        torch.empty(8, 27, 27, dtype=torch.bfloat16),
    )
    code = _code(args, _PLANE, strided_plus_bias)
    assert "_cta_span" not in code
    assert "(b.iterator + " in code


def test_the_autotuner_seeds_whole_planes_with_the_knob() -> None:
    bound = _bound(_args())
    spec = bound.config_spec
    assert CuteWindowSpanSeedsHeuristic.name in spec.autotuner_heuristics
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        seeds = CuteWindowSpanSeedsHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    # One and two planes a CTA: a warp along the rows, and eight lanes of the
    # 32x32 tile a thread.
    assert [(seed["block_sizes"], seed["num_threads"]) for seed in seeds] == [
        ([1, 32, 32], [1, 4, 32]),
        ([2, 32, 32], [2, 4, 32]),
    ]
    for seed in seeds:
        assert seed["cute_staged_load"] is True
        assert seed["flatten_loops"] == [False]
        # The masked lanes skip their taps, and a tap's maximum is one
        # instruction: the layout needs both.
        assert seed["cute_guarded_lanes"] is True
        assert seed["cute_fmnmx_extrema"] is True
        assert seed in spec.compiler_seed_configs
        code = bound.to_code(spec.normalized_config(seed))
        assert "_cta_span = cute.arch.alloc_smem(" in code
    # Other planes: 64 threads at least for a small tile (13x13 outputs in
    # 16x16 lanes), 512 for a tile of 64x64 lanes (55x55 outputs), whose
    # plane of 111x111 bf16 leaves no room for a second one in the image.
    for side, expected in (
        (27, [([1, 16, 16], [1, 4, 16]), ([2, 16, 16], [2, 4, 16])]),
        (111, [([1, 64, 64], [1, 16, 32])]),
    ):
        other = _bound(_args(side=side))
        with cpu_render_target(reduction_smem_budget_bytes=232448):
            layouts = [
                (seed["block_sizes"], seed["num_threads"])
                for seed in CuteWindowSpanSeedsHeuristic.get_seed_configs(
                    other.env, other.host_function.device_ir
                )
            ]
        assert layouts == expected
    # Windows that do not overlap have no such seed.
    disjoint = _bound(_args(side=54, size=2))
    assert (
        CuteWindowSpanSeedsHeuristic.name
        not in disjoint.config_spec.autotuner_heuristics
    )
