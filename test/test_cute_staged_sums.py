"""CPU tests: ``cute_staged_load`` beside a reduction over a slice, whose tensors
are contiguous along different axes, and the seeds that turn it on."""

from __future__ import annotations

import ast
import itertools
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
from torch._inductor.codecache import PyCodeCache

import helion
from helion import exc
from helion._compiler.cute import staged_loads
from helion._compiler.cute.autotune.heuristic_search_policy import CUTE_HEURISTIC_POLICY
from helion._compiler.cute.autotune.heuristics.cute_transposed_sum_seeds import (
    CuteTransposedSumSeedsHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_transposed_sum_seeds import (
    sums_without_an_image,
)
from helion._compiler.cute.backend import CuteBackend
from helion._testing import cpu_render_target
from helion._testing import patch_target_facts
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import multi_shape_fingerprint
import helion.language as hl

if TYPE_CHECKING:
    from typing import Any

    from helion.autotuner.config_spec import ConfigSpec
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def dot(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        product = a[tile_y, tile_x, :].float() * b[tile_y, tile_x, :].float()
        out[tile_y, tile_x] = torch.sum(product, -1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def column_dot(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        product = a[tile_y, :, tile_x].float() * b[tile_y, :, tile_x].float()
        out[tile_y, tile_x] = torch.sum(product, -2)


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def dot_of_any_shape(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        product = a[tile_y, tile_x, :].float() * b[tile_y, tile_x, :].float()
        out[tile_y, tile_x] = torch.sum(product, -1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=a.dtype, device=a.device)
    for tile_y, tile_x in hl.tile(out.size()):
        total = hl.zeros([tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(a.size(1)):
            total = torch.addmm(total, a[tile_y, tile_r], b[tile_r, tile_x])
        out[tile_y, tile_x] = total.to(a.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def transposed_copy_and_sum(
    a: torch.Tensor, out: torch.Tensor, total: torch.Tensor
) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        out[tile_y, tile_x] = a[tile_y, tile_x]
        total[tile_y, tile_x] = torch.sum(a[tile_y, :], -1)[:, None]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def weighted(b: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        product = b[tile_y, :, tile_x].float() * weight[tile_y, :, None].float()
        out[tile_y, tile_x] = torch.sum(product, -2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def four_dims(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_z, tile_y, tile_x in hl.tile(out.size()):
        product = (
            a[tile_z, tile_y, tile_x, :].float() * b[tile_z, tile_y, tile_x, :].float()
        )
        out[tile_z, tile_y, tile_x] = torch.sum(product, -1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def sum_of_rows_and_columns(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    """Slices of two layouts, and no reduction of either."""
    for tile_y, tile_x in hl.tile([a.size(0), a.size(1)]):
        out[tile_y, tile_x, :] = a[tile_y, tile_x, :] + b[tile_y, tile_x, :]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def dot_added_to(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        product = a[tile_y, tile_x, :].float() * b[tile_y, tile_x, :].float()
        hl.atomic_add(out, [tile_y, tile_x], torch.sum(product, -1))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def dot_in_two_loops(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        product = a[tile_y, tile_x, :].float() * b[tile_y, tile_x, :].float()
        out[tile_y, tile_x] = torch.sum(product, -1)
    hl.barrier()
    for tile_y, tile_x in hl.tile(out.size()):
        out[tile_y, tile_x] = out[tile_y, tile_x] + 1.0


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def rows_and_their_sum(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, total: torch.Tensor
) -> None:
    for tile_y, tile_x in hl.tile(total.size()):
        row = a[tile_y, tile_x, :].float() * b[tile_y, tile_x, :].float()
        out[tile_y, tile_x, :] = row
        total[tile_y, tile_x] = torch.sum(row, -1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def three(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        product = b[tile_y, tile_x, :].float() * c[tile_y, tile_x, :].float()
        out[tile_y, tile_x] = torch.sum(a[tile_y, tile_x, :].float() + product, -1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def part_and_whole(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """One load of ``b`` stops at column 40, the other does not."""
    for tile_y, tile_x in hl.tile(out.size()):
        some = (tile_x.index < 40)[None, :, None]
        part = hl.load(b, [tile_y, tile_x, slice(None)], extra_mask=some).float()
        product = a[tile_y, tile_x, :].float() * part
        out[tile_y, tile_x] = torch.sum(product + b[tile_y, tile_x, :].float(), -1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def from_a_column_on(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        some = (tile_x.index >= 5)[None, :, None]
        part = hl.load(b, [tile_y, tile_x, slice(None)], extra_mask=some).float()
        out[tile_y, tile_x] = torch.sum(a[tile_y, tile_x, :].float() * part, -1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def weighted_by_a_view(
    b: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        row = weight[tile_y, :].float()
        product = b[tile_y, :, tile_x].float() * row[:, :, None]
        out[tile_y, tile_x] = torch.sum(product, -2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def scaled(b: torch.Tensor, c: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        total = torch.sum(b[tile_y, tile_x, :].float(), -1)
        out[tile_y, tile_x] = c[tile_y, tile_x].float() * total


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def centered_twice(a: torch.Tensor, out: torch.Tensor, again: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile([a.size(0), a.size(1)]):
        row = a[tile_y, tile_x, :]
        row = row - torch.sum(row, -1, keepdim=True)
        out[tile_y, tile_x, :] = row
        again[tile_y, tile_x, :] = row


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def dot_of_tiles(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        total = hl.zeros([tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(a.size(2)):
            part = a[tile_y, tile_x, tile_r].float() * b[tile_y, tile_x, tile_r].float()
            total = total + torch.sum(part, -1)
        out[tile_y, tile_x] = total


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def dot_and_a_transposed_copy(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    out: torch.Tensor,
    d: torch.Tensor,
) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        product = a[tile_y, tile_x, :].float() * b[tile_y, tile_x, :].float()
        out[tile_y, tile_x] = torch.sum(product, -1)
        d[tile_y, tile_x] = c[tile_y, tile_x]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def three_and_weights(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        product = b[tile_y, tile_x, :].float() * c[tile_y, tile_x, :].float()
        row = weight[tile_y, :].float()[:, None, :]
        out[tile_y, tile_x] = torch.sum(
            a[tile_y, tile_x, :].float() * row + product, -1
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def dot_and_a_shorter_sum(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor
) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        product = a[tile_y, tile_x, :].float() * b[tile_y, tile_x, :].float()
        total = torch.sum(c[tile_y, tile_x, :].float(), -1)
        out[tile_y, tile_x] = torch.sum(product, -1) + total


def _args(
    y: int = 4,
    x: int = 96,
    r: int = 128,
    gap: int = 0,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``a[y, x, r]`` contiguous along the sum, ``b`` contiguous along x, with
    ``gap`` elements behind each of its rows."""
    b = torch.empty(y, r, x + gap, dtype=dtype)[:, :, :x].transpose(1, 2)
    return torch.empty(y, x, r, dtype=dtype), b, torch.empty(y, x)


def _bound(kernel: Any, args: tuple[Any, ...]) -> BoundKernel[Any]:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        return cpu_bind(kernel, args)


# Packets along the sum, 32 values of ``tile_x`` in a block.
_ROW_PACKETS: dict[str, object] = {
    "block_sizes": [1, 32],
    "num_threads": [1, 16, 16],
    "loop_orders": [[1, 0]],
    "reduction_loops": [None],
    "cute_vector_widths": [8, 1, 1],
    "cute_lane_layouts": ["strided", "blocked", "blocked"],
    "cute_reduction_reloads": ["register"],
}


def _code(
    kernel: Any,
    args: tuple[torch.Tensor, ...],
    capability: tuple[int, int] = (10, 0),
    **config: object,
) -> str:
    """The generated kernel, with the packets of ``b`` in shared memory."""
    layout = {**_ROW_PACKETS, "cute_staged_load": True}
    with cpu_render_target(capability=capability, reduction_smem_budget_bytes=232448):
        bound = cpu_bind(kernel, args, capability=capability)
        code = bound.to_code(
            bound.config_spec.normalized_config(
                helion.Config.from_dict({**layout, **config})
            )
        )
    return code[code.index("@cute.kernel") : code.rindex("\ndef ")]


def _fills(code: str) -> list[str]:
    return [line for line in code.splitlines() if "_cta_image_packet" in line]


def _reads(code: str) -> list[str]:
    return [
        line.strip()
        for line in code.splitlines()
        if "(_cta_image + " in line and ".load()" in line
    ]


def test_the_option_is_offered_beside_a_sum_over_two_layouts() -> None:
    a, b, out = _args()
    spec = _bound(dot, (a, b, out)).config_spec
    assert spec.cute_transposed_sum_sites
    assert not spec.cute_transposed_load_sites
    assert "cute_staged_load" in spec._flat_fields()
    spec = _bound(column_dot, (a.mT, b.mT, out)).config_spec
    assert spec.cute_transposed_sum_sites
    # Both contiguous along the sum, or both along x.
    for one in (a, b):
        spec = _bound(dot, (one, one.clone(), out)).config_spec
        assert not spec.cute_transposed_sum_sites
        assert "cute_staged_load" not in spec._flat_fields()
    # The proof needs a static launch.
    spec = _bound(dot_of_any_shape, (a, b, out)).config_spec
    assert not spec.cute_transposed_sum_sites


def test_a_kernel_with_a_transposed_copy_keeps_the_forms_for_copies() -> None:
    out = torch.empty(96, 128, dtype=torch.bfloat16)
    a = torch.empty(128, 96, dtype=out.dtype).mT
    args = (a, out, torch.empty(96, 128))
    spec = _bound(transposed_copy_and_sum, args).config_spec
    assert spec.cute_transposed_load_sites
    assert not spec.cute_transposed_sum_sites


def test_weights_of_the_rows_are_no_second_layout() -> None:
    # ``weight[tile_y, :]`` is contiguous along the sum, but has no ``tile_x``:
    # packets of ``b`` along it take one weight for all their lanes.
    b = torch.empty(4, 128, 96, dtype=torch.bfloat16)
    weight = torch.empty(4, 128, dtype=torch.bfloat16)
    spec = _bound(weighted, (b, weight, torch.empty(4, 96))).config_spec
    assert not spec.cute_transposed_sum_sites
    # A transposed ``b`` alone is loaded in packets along the sum.
    b = torch.empty(4, 96, 128, dtype=torch.bfloat16).mT
    spec = _bound(weighted, (b, weight, torch.empty(4, 96))).config_spec
    assert not spec.cute_transposed_sum_sites


def test_the_weights_of_the_rows_have_no_tile_x_to_load_along() -> None:
    # The same with a load of ``weight`` of two dims, which the option looks at.
    b = torch.empty(4, 128, 96, dtype=torch.bfloat16)
    weight = torch.empty(4, 128, dtype=torch.bfloat16)
    spec = _bound(weighted_by_a_view, (b, weight, torch.empty(4, 96))).config_spec
    assert not spec.cute_transposed_sum_sites


def test_no_option_where_the_second_layout_is_not_of_the_sum() -> None:
    # ``b`` is contiguous along y and ``c``, which has no slice, along x.
    b = torch.empty(128, 96, 4, dtype=torch.bfloat16).permute(2, 1, 0)
    c = torch.empty(4, 96, dtype=torch.bfloat16)
    out = torch.empty(4, 192)[:, ::2]
    spec = _bound(scaled, (b, c, out)).config_spec
    assert not spec.cute_transposed_load_sites
    assert not spec.cute_transposed_sum_sites
    # Two outputs in two layouts, and no load that is contiguous along either axis.
    a = torch.empty(4, 96, 256)[:, :, ::2]
    out, again = torch.empty(4, 96, 128), torch.empty(4, 128, 96).mT
    spec = _bound(centered_twice, (a, out, again)).config_spec
    assert not spec.cute_transposed_sum_sites


def test_no_option_for_a_sum_of_tiles() -> None:
    spec = _bound(dot_of_tiles, _args()).config_spec
    assert not spec.cute_transposed_sum_sites


def test_a_transposed_copy_beside_a_dot_keeps_the_forms_for_copies() -> None:
    a, b, out = _args()
    c = torch.empty(96, 4, dtype=torch.bfloat16).mT
    args = (a, b, c, out, torch.empty(4, 96, dtype=torch.bfloat16))
    spec = _bound(dot_and_a_transposed_copy, args).config_spec
    assert spec.cute_transposed_load_sites
    assert not spec.cute_transposed_sum_sites


def test_the_option_needs_a_reduction_of_the_slice() -> None:
    a, b, out = _args()
    args = (a, b, torch.empty_like(a))
    spec = _bound(sum_of_rows_and_columns, args).config_spec
    assert not spec.cute_transposed_sum_sites
    # The slices of these two loads are what the kernels with the option have, too.
    total = torch.empty(4, 96)
    spec = _bound(rows_and_their_sum, (*args, total)).config_spec
    assert spec.cute_transposed_sum_sites
    # The atomic writes through a pointer that the pass does not follow.
    spec = _bound(dot_added_to, (a, b, out)).config_spec
    assert not spec.cute_transposed_sum_sites


# Each launch runs the host code again and reads ``limits`` and ``weights`` again. No key
# of a binding holds them.
_DOT_BEHIND_HOST_CODE = """
import types

import torch

import helion
from helion import exc
import helion.language as hl

limits = types.ModuleType("limits")
limits.start = 0
limits.empty = torch.empty
weights = torch.empty(4, 128, 96, dtype=torch.bfloat16).transpose(1, 2)


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[exc.TensorOperationInWrapper],
)
def kernel(a: torch.Tensor, b: torch.Tensor, view: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, 96], dtype=torch.float32, device=a.device)
    HOST_CODE
    for tile_y, tile_x in hl.tile([4, 96]):
        product = a[tile_y, tile_x, :].float() * view[tile_y, tile_x, :].float()
        out[tile_y, tile_x] = torch.sum(product, -1)
    AFTER
    return out
"""
_VIEW = "view = b.transpose(1, 2)"
_PICKED = "view.as_strided_ if limits.start else view.as_strided"
_FACTORY = "limits.empty if limits.start else torch.empty"


@pytest.mark.parametrize(
    ("offered", "host_code"),
    [
        (True, ""),
        (True, _VIEW),
        (True, "y, r, x = b.size(); view = b.view(y, r, x).permute(0, 2, 1)"),
        (True, "view = torch.empty_like(b).transpose(1, 2)"),
        # At 8 elements into the storage of ``b`` a view is 16 bytes from an argument
        # that begins there, and 10 from one that begins 3 elements later.
        (False, "view = b.as_strided((4, 96, 128), (13312, 1, 104), 8)"),
        # With another ``limits.start``, ``limits.empty`` or ``weights`` a call gets the
        # binding of this one and a tensor whose packets can begin 2 bytes behind a
        # multiple of 16.
        (False, "view = b[:, :, limits.start :].transpose(1, 2)"),
        (False, f"{_VIEW}; out = ({_FACTORY})([4, 96], dtype=torch.float32)"),
        (False, f"{_VIEW}; ({_PICKED})((4, 96, 128), (13312, 1, 104), 1)"),
        (False, "a = b if limits.start else a"),
        (False, "view = weights"),
        # The trace has ``view`` as this leaves it.
        (False, f"{_VIEW}; AFTER; view.squeeze_()"),
    ],
)
def test_the_tensors_lie_where_the_trace_has_them(
    offered: bool, host_code: str
) -> None:
    before, _, after = host_code.partition("AFTER; ")
    source = _DOT_BEHIND_HOST_CODE.replace("HOST_CODE", before).replace("AFTER", after)
    a, view, _ = _args()
    b = torch.empty(4, 128, 104, dtype=torch.bfloat16)
    spec = _bound(PyCodeCache.load(source).kernel, (a, b, view)).config_spec
    assert spec.cute_transposed_sum_sites is offered


def test_one_search_space_for_every_binding_with_a_transposed_input() -> None:
    # ``autotune_multi`` refuses two bindings of a kernel whose fingerprints
    # differ. (The seeds of a lone row tell ``a`` from ``b`` on their own.) A
    # binding without a transposed input still has different seeds. Joint
    # lane choices are covered by test_multi_shape_lane_choices_follow_both_seed_sets.
    kernel = helion.kernel(
        dot.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        disable_autotuner_heuristics=True,
    )
    a, b, out = _args()
    bounds = [
        _bound(kernel, args)
        for args in (
            (a, b, out),
            (b, a, out),
            (b, b.clone(), out),
            _args(x=53, r=67),
            _args(x=256, r=256, dtype=torch.float32),
        )
    ]
    offered = ["cute_staged_load" in b.config_spec._flat_fields() for b in bounds]
    assert offered == [True, True, False, True, True]
    assert len(set(map(multi_shape_fingerprint, bounds))) == 1


@pytest.mark.parametrize("first", ["transposed", "contiguous"])
def test_autotune_multi_takes_an_output_in_either_layout(first: str) -> None:
    class ReachedSearch(Exception):
        pass

    a, b, total = _args()
    transposed = (a, a.clone(), b, total)
    contiguous = (a, a.clone(), a.clone(), total)
    cases = [transposed, contiguous]
    if first == "contiguous":
        cases.reverse()
    kernel = rows_and_their_sum
    with patch_target_facts(capability=(10, 3), num_sm=152, is_hip=False):
        bounds = [kernel.bind(args) for args in cases]
        keys = [
            kernel._get_bound_kernel_cache_key(
                args, kernel._base_specialization_key(args)
            )
            for args in cases
        ]
    with (
        patch.object(kernel, "bind", side_effect=bounds),
        patch.object(kernel, "_get_bound_kernel_cache_key", side_effect=keys),
        patch(
            "helion.runtime.kernel._canonicalize_multi_shape_device",
            return_value=torch.device("cuda", 0),
        ),
        patch("helion.runtime.kernel._current_device_index", return_value=0),
        patch("helion.runtime.kernel.target_device_capability", return_value=(10, 3)),
        patch.object(CuteBackend, "autotune", side_effect=ReachedSearch),
        pytest.raises(ReachedSearch),
    ):
        kernel.autotune_multi(cases, cache_tag="output-layouts")
    # A config of the search installs on both, and stages nothing in the second.
    assert "_cta_store = cute.arch.alloc_smem" in _code(kernel, transposed)
    direct = _code(kernel, contiguous, cute_staged_load=False)
    assert _code(kernel, contiguous) == direct


def test_a_block_loads_its_rows_in_packets_and_sums_the_image() -> None:
    code = _code(dot, _args())
    # 128 rows of 32 values, 512 packets for 256 threads.
    assert "_cta_image = cute.arch.alloc_smem(cutlass.BFloat16, 4096" in code
    assert len(_fills(code)) == 4
    assert code.count("cute.arch.sync_threads()") == 1
    (read,) = _reads(code)
    assert " if " not in read
    # ``warp_reduction_sum`` adds the threads that a warp holds. The pass may
    # not deal out the coordinates to other threads, as it does for a copy.
    assert "threads_in_group=16" in code
    assert "_cta_thread_" not in code
    direct = _code(dot, _args(), cute_staged_load=False)
    assert "alloc_smem" not in direct
    assert direct.count("(b.iterator + ") == 1


def test_the_masks_of_the_lanes_meet_in_one_limit() -> None:
    # 100 of 128 columns: the last tile ends inside a packet of 16 bytes, not
    # inside one of 8.
    code = _code(dot, _args(x=100))
    (first, *_) = _fills(code)
    assert "_cute_load_v8b_if(" in first and " < 100, " in first
    # The packets behind column 100 are zeros, and so are the values that the
    # kernel puts where its mask is false.
    (read,) = _reads(code)
    assert " if " not in read
    # 160 values in four lanes of 64: every thread reads in lanes 0 and 1, some
    # in lane 2, none in lane 3.
    code = _code(
        dot,
        _args(r=160),
        num_threads=[1, 16, 8],
        reduction_loops=[256],
        cute_lane_unroll=4,
    )
    (first, *_) = _fills(code)
    assert " < 160, " in first
    (read,) = _reads(code)
    assert " if " not in read


def test_a_load_without_a_mask_along_an_axis_reads_all_of_it() -> None:
    # Two planes in a block and 24 of 32 values. The lane past 24 never reads. Its first
    # place is column 24, and it is row 0 as well, which the other lanes read.
    code = _code(
        dot,
        _args(y=12, x=144, r=24, gap=16),
        block_sizes=[2, 16],
        num_threads=[1, 16, 8],
        reduction_loops=[32],
        cute_lane_layouts=["blocked", "blocked", "blocked"],
        cute_lane_unroll=8,
        cute_reduction_reloads=["auto"],
    )
    (fill,) = [line for line in _fills(code) if "a.iterator" in line]
    assert "_cta_image_packet = cute.arch.load(" in fill


def test_a_lane_that_never_reads_bounds_the_image() -> None:
    # 24 rows in passes of 16: the second lane of the last threads starts at row 24 or
    # behind it in every pass, and the box has 32 rows.
    a, b, out = _args(y=1, x=144, r=24, gap=4, dtype=torch.float32)
    code = _code(
        column_dot,
        (b.mT, a.mT, out),
        block_sizes=[1, 16],
        num_threads=[1, 16, 4],
        reduction_loops=[16],
        cute_vector_widths=[1, 1, 4],
        cute_lane_unroll=8,
        cute_reduction_reloads=["auto"],
        cute_vloop_sink=False,
    )
    loads = [line for line in _fills(code) if "a.iterator" in line]
    assert loads
    assert all(" < 24, " in line for line in loads)


@pytest.mark.parametrize("kernel", [part_and_whole, from_a_column_on])
def test_a_mask_that_is_no_limit_of_the_box_keeps_the_loads(kernel: Any) -> None:
    # The whole load needs the columns from 40 on, which the other one has no value for.
    # A mask that starts at column 5 is no upper limit.
    assert "_cta_image" not in _code(kernel, _args())


def test_a_fill_value_by_value_leaves_the_masks_on_the_reads() -> None:
    # 53 values end inside a packet of 8 bytes, and the fill stores nothing where the
    # tile ends. What is there is what the block before has left.
    a, b, out = _args(y=1, x=53, r=64)
    code = _code(
        column_dot,
        (b.mT, a.mT, out),
        block_sizes=[1, 32],
        num_threads=[1, 32, 4],
        cute_vector_widths=[1, 1, 4],
        cute_lane_unroll=8,
        cute_reduction_reloads=["auto"],
        cute_vloop_sink=True,
    )
    # The image of ``a`` takes a value at a time, the one of ``b`` packets.
    assert not any("a.iterator" in line for line in _fills(code))
    (read,) = [line for line in _reads(code) if ".store(" not in line]
    assert " if mask" in read


def test_the_threads_of_a_sum_keep_their_coordinates() -> None:
    # A copy may deal the packets out to other threads. Here each warp adds up its own.
    a, b, out = _args(x=40, r=64, gap=28)
    code = _code(
        rows_and_their_sum,
        (a, b, torch.empty_like(a), out),
        num_threads=[1, 8, 16],
        reduction_loops=[32],
        cute_vector_widths=[1, 1, 4],
        cute_lane_unroll=8,
        cute_vloop_sink=True,
    )
    assert "_cta_image = " in code
    assert "_cta_thread_" not in code


def test_an_image_of_whole_rows_is_kept_beside_a_sum() -> None:
    # A copy gets none for a tile of whole rows: its loads run along them. The sum steps
    # from row to row.
    a, b, out = _args(y=1, x=100, r=112, gap=8, dtype=torch.float32)
    code = _code(
        column_dot,
        (b.mT, a.mT, out),
        block_sizes=[1, 16],
        num_threads=[1, 16, 16],
        reduction_loops=[64],
        cute_vector_widths=[1, 1, 1],
        cute_lane_unroll=1,
        cute_reduction_reloads=["auto"],
        cute_vloop_sink=False,
    )
    assert "_cta_image_1 = cute.arch.alloc_smem(" in code


def test_a_single_row_beside_a_sum_is_no_transposed_tensor() -> None:
    # One thread along ``tile_x`` and packets along it: a block reads rows of ``a`` whole
    # as well, which is contiguous along the sum.
    a, b, out = _args(y=12, x=32, r=24, gap=28, dtype=torch.float32)
    code = _code(
        rows_and_their_sum,
        (a, b, torch.empty_like(a), out),
        block_sizes=[1, 16],
        num_threads=[1, 1, 16],
        reduction_loops=[16],
        cute_vector_widths=[1, 1, 2],
        cute_lane_layouts=["blocked", "blocked", "blocked"],
        cute_lane_unroll=1,
        cute_reduction_reloads=["auto"],
        cute_vloop_sink=True,
    )
    assert "(a.iterator + " in code
    assert not any("a.iterator" in line for line in _fills(code))


def test_rows_without_a_gap_keep_the_masks_of_their_reads() -> None:
    # Rows of 112 values without a gap: the lanes 112 to 127 of a tile of 128
    # would read the next row, and the box of what the kernel reads has no zeros
    # for them.
    a, b, out = _args(x=32, r=112)
    code = _code(
        column_dot,
        (b.mT, a.mT, out),
        cute_vector_widths=[1, 1, 8],
        cute_lane_layouts=["blocked", "blocked", "blocked"],
        block_sizes=[1, 32],
        num_threads=[1, 4, 16],
        reduction_loops=[64],
        cute_vloop_sink=True,
    )
    # 32 rows of 112 values, which is 14 packets. The image puts two more behind
    # each row, for the banks of the threads that read a column.
    assert "alloc_smem(cutlass.BFloat16, 4096, alignment=16)" in code
    (read,) = _reads(code)
    assert " if mask" in read


def test_a_block_with_several_planes_fills_the_image_once_for_each() -> None:
    # 8 planes of 32 rows of 128 values are 64 KiB, one is 8. The threads take
    # the planes one after another, in a loop around the sums.
    config = {"block_sizes": [8, 32], "loop_orders": [[0, 1]]}
    code = _code(dot, _args(y=16, x=100), **config)
    image = code.index("_cta_image = cute.arch.alloc_smem(cutlass.BFloat16, 4096")
    assert image < code.index("for lane_0 in") < code.index("_cta_image_packet")
    # Behind the fill, and before the next plane overwrites the image.
    assert code.count("cute.arch.sync_threads()") == 2
    loads = [fill for fill in _fills(code) if "_cute_load_v8b_if(" in fill]
    assert len(loads) == 4
    assert all(" < 100, " in load for load in loads)
    # 20 planes leave a block with 4: a mask of whole planes is no limit of a box.
    assert "_cta_image" not in _code(dot, _args(y=20, x=100), **config)


def test_a_row_read_one_chunk_ahead_stages() -> None:
    # ``ahead = offset + 32 + ... if offset + 32 < 128 else ...`` of the first
    # packet of each chunk.
    code = _code(
        dot,
        _args(),
        num_threads=[1, 32, 4],
        reduction_loops=[32],
        cute_pipeline_row_packets=False,
    )
    assert "_pipe_load" in code
    assert "_cta_image = cute.arch.alloc_smem" in code


def test_the_partials_of_a_sum_over_several_warps_count_as_shared_memory() -> None:
    config = {
        "num_threads": [1, 4, 64],
        "cute_vector_widths": [1, 1, 8],
        "cute_lane_layouts": ["blocked", "blocked", "blocked"],
        "cute_vloop_sink": True,
    }
    code = _code(dot, _args(r=256), **config)
    assert "_cute_grouped_reduce_shared_" in code
    assert "_cta_image = cute.arch.alloc_smem(cutlass.BFloat16, 8192" in code
    # 32 columns of 768 bf16 values are the 48 KiB that a block may hold. They
    # leave no room for partials, which a sum of one warp does not need.
    assert "_cta_image" not in _code(dot, _args(r=768), **config)
    assert "_cta_image" in _code(dot, _args(r=768))


def test_a_sum_in_an_unrolled_loop_counts_once_for_each_trip() -> None:
    # Each thread sums 16 rows of ``tile_x`` and can pick their values from packets, for
    # which the loop over the rows unrolls: 16 times the partials of a sum beside images
    # of 46 and of 47 KiB. A block may hold 48, so at 120 the loads read the image.
    config = {
        "block_sizes": [1, 64],
        "num_threads": [1, 4, 0],
        "cute_vector_widths": [1, 1, 1],
        "cute_lane_layouts": ["blocked", "blocked", "blocked"],
        "cute_reduction_reloads": ["auto"],
    }
    for r, strips in ((112, True), (120, False)):
        a, b, out = _args(y=4, x=256, r=r)
        # A target below sm_90 compiles no more than that.
        code = _code(
            rows_and_their_sum, (a, b, a.clone(), out), capability=(8, 0), **config
        )
        assert "_cta_image_1 = " in code
        assert "_cta_store = " in code
        assert ("_cta_strip" in code) == strips


def _staged(loop: str, smem_budget: int = 8192, counted: bool = True) -> str:
    """A body that sums up 32 rows of ``x``, bf16 values in rows of 64, for 16 of its
    columns, as the pass leaves it. 8 threads with four rows each share a column."""
    source = f"""
y_t = cutlass.Int32(cute.arch.thread_idx()[0])
x_t = cutlass.Int32(cute.arch.thread_idx()[1])
total = cutlass.Float32(0)
{loop}
total = cute.arch.warp_reduction_sum(total, threads_in_group=8)
"""
    body = ast.parse(source).body
    names = itertools.count()
    staged_loads.stage_cta_loads(
        body,
        tensors={"x": torch.empty(64, 64, dtype=torch.bfloat16)},
        parameters={"x"},
        base_aligned=lambda tensor: True,
        addresses_are_traced=True,
        proven_disjoint_tensor_pairs=set(),
        proven_tensor_stride_values={},
        constexpr_values={},
        thread_block_dims=(8, 16, 1),
        block_grid_dims=(4, 1, 1),
        index_type="cutlass.Int32",
        dtype_str=lambda dtype: "cutlass.BFloat16",
        smem_budget=smem_budget,
        new_var=lambda name: f"{name}_{next(names)}",
        packet_policies={},
        reductions=True,
        reduction_smem=lambda: 0 if counted else None,
    )
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


_FILL_LIST = "for i in cutlass.range_constexpr(4):\n    rows.append(y_t * 4 + i)"
_SUM_LIST = """
for i in cutlass.range_constexpr(4):
    value = (x.iterator + rows[i] * 64 + x_t).load()
    total = total + cutlass.Float32(value)
"""


@pytest.mark.parametrize(
    ("stages", "source"),
    [
        (True, f"rows = []\n{_FILL_LIST}\n{_SUM_LIST}"),
        # The list has another element first, which came by another name, or on some
        # threads only.
        (False, f"rows = []\nq = rows\nq.append(9)\n{_FILL_LIST}\n{_SUM_LIST}"),
        (
            False,
            f"rows = []\nif x_t < 3:\n    rows.append(9)\n{_FILL_LIST}\n{_SUM_LIST}",
        ),
        # ... or behind the loop that fills it, by another name.
        (False, f"rows = []\n{_FILL_LIST}\nq = rows\nq[0] = 9\n{_SUM_LIST}"),
    ],
    ids=["own", "another-name", "some-threads", "stored-by-another-name"],
)
def test_a_row_index_from_a_list_is_the_one_appended(stages: bool, source: str) -> None:
    assert ("_cta_image" in _staged(source)) is stages


def test_a_column_that_the_loop_fills_in_is_read_in_the_loop() -> None:
    """The hardware's read stands ahead of the loop, where the list is still empty."""
    loop = """
t = y_t + 8 * x_t
cols = []
{ahead}
for i in cutlass.range_constexpr(8):
    {inside}
    value = (x.iterator + ((t % 4) * 8 + i) * 64 + cols[0]).load()
    total = total + cutlass.Float32(value)
"""
    fill = "cols.append(t // 4)"
    assert "_cute_ldsm_x4_trans_b16(" in _staged(loop.format(ahead=fill, inside="pass"))
    code = _staged(loop.format(ahead="pass", inside=fill))
    assert "value = (_cta_image" in code and "_cute_ldsm_x4_trans_b16(" not in code


def test_a_list_that_grows_over_the_planes_keeps_the_loads() -> None:
    # ``rows[i]`` stays the row of the first plane. 32 rows of 16 values are 1 KiB, and
    # both planes, which the other load reads, do not fit.
    planes = """
for plane in cutlass.range_constexpr(2):
    {fresh}
    for i in cutlass.range_constexpr(4):
        rows.append(plane * 32 + y_t * 4 + i)
    for i in cutlass.range_constexpr(4):
        value = (x.iterator + rows[i] * 64 + x_t).load()
        other = (x.iterator + (plane * 32 + y_t * 4 + i) * 64 + x_t).load()
        total = total + cutlass.Float32(value) + cutlass.Float32(other)
"""
    assert "_cta_image" not in _staged("rows = []" + planes.format(fresh="pass"), 1024)
    assert "_cta_image" in _staged(planes.format(fresh="rows = []"), 1024)


def test_an_index_that_the_threads_choose_keeps_the_loads() -> None:
    loop = """
for i in cutlass.range_constexpr(4):
    row = y_t * 4 + i + 32 if {test} else y_t * 4 + i
    value = (x.iterator + row * 64 + x_t).load()
    total = total + cutlass.Float32(value)
"""
    assert "_cta_image" not in _staged(loop.format(test="x_t < 3"))
    assert "_cta_image" in _staged(loop.format(test="i < 0"))


@pytest.mark.parametrize("other", ["0", "1"])
def test_only_a_zero_is_what_the_image_holds_past_its_limit(other: str) -> None:
    code = _staged(f"""
for i in cutlass.range_constexpr(4):
    row = y_t * 4 + i
    value = (x.iterator + row * 64 + x_t).load() if row < 30 else cutlass.BFloat16({other})
    total = total + cutlass.Float32(value)
""")
    (read,) = [line for line in code.splitlines() if "value = (_cta_image" in line]
    assert (" if row < 30 else " in read) is (other == "1")


def test_a_kernel_whose_shared_memory_nobody_counts_gets_no_image() -> None:
    source = f"rows = []\n{_FILL_LIST}\n{_SUM_LIST}"
    assert "_cta_image" not in _staged(source, counted=False)


def _seeds(kernel: Any, args: tuple[torch.Tensor, ...]) -> list[dict[str, object]]:
    bound = _bound(kernel, args)
    with bound.env:
        seeds = CuteTransposedSumSeedsHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    return [seed.config for seed in seeds]


@pytest.mark.parametrize(
    ("dtype", "r", "count"),
    [
        # Blocks of a whole, a half and a quarter of a cache line with 128, 256 and 512
        # threads, with packets along the sum and along x. A pass over the sum has 16
        # bytes for each thread: 32 threads would take 256 values of bf16.
        (torch.bfloat16, 112, 17),
        (torch.bfloat16, 256, 18),
        (torch.float32, 512, 18),
    ],
)
def test_the_seeds_stage_the_transposed_tensor(
    dtype: torch.dtype, r: int, count: int
) -> None:
    args = _args(y=16, x=1200, r=r, gap=16, dtype=dtype)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(dot, args)
        spec = bound.config_spec
        with bound.env:
            seeds = CuteTransposedSumSeedsHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        assert len(seeds) == count
        configs = [spec.normalized_config(seed) for seed in seeds]
        for config, seed in zip(configs, seeds, strict=True):
            assert config.config["block_sizes"] == seed.config["block_sizes"]
            assert config.config["num_threads"] == seed.config["num_threads"]
        # Packets along the sum, and along x: the first seed of either kind.
        for config in (configs[0], configs[count - 9]):
            assert "_cta_image" in bound.to_code(config), config
        # The search times them. The untuned config stays what it was.
        assert "cute_transposed_sum" in spec.autotuner_heuristics
        assert spec.compiler_default_config is None


def test_the_seeds_read_packets_along_the_axis_of_most_tensors() -> None:
    a, b, out = _args(y=16, x=1200)
    along_sum = _seeds(three, (a, a.clone(), b, out))
    along_x = _seeds(three, (a, b, b.clone(), out))
    assert along_sum[0]["cute_vector_widths"] == [8, 1, 1]
    assert along_x[0]["cute_vector_widths"] == [1, 1, 4]
    assert sorted(map(str, along_sum)) == sorted(map(str, along_x))
    # One row of ``tile_y`` in a block, and the next block takes the next columns.
    for seed in (*along_sum, *along_x):
        assert seed["block_sizes"][0] == 1  # type: ignore[index]
        assert seed["loop_orders"] == [[1, 0]]


def test_the_seeds_fit_the_kernel() -> None:
    a, b, out = _args(y=16, x=1200)
    seed = _seeds(dot, (a, b, out))[0]
    assert seed["cute_vector_widths"] == [8, 1, 1]
    assert seed["cute_reduction_reloads"] == ["register"]
    # Slices of 100 bf16 values do not end with a packet.
    seed = _seeds(dot, _args(y=16, x=1200, r=100))[0]
    assert seed["cute_vector_widths"] == [1, 1, 1]
    # 8 threads with four elements each: no register takes four int8 of a packet.
    seed = _seeds(dot, (a.to(torch.int8), b, out))[0]
    assert seed["reduction_loops"] == [32]
    # No tile is twice as wide as the output, no thread has less than a value.
    seeds = _seeds(dot, _args(y=16, x=20))
    assert {s["block_sizes"][1] for s in seeds} == {16, 32}  # type: ignore[index]
    seeds = _seeds(dot, _args(y=16, x=1200, r=48))
    assert max(s["num_threads"][2] for s in seeds) == 64  # type: ignore[index]
    # Two sums, over 128 and over 96 values: a seed has threads and a pass for one.
    c = torch.empty(16, 1200, 96, dtype=torch.bfloat16)
    assert not _seeds(dot_and_a_shorter_sum, (a, b, c, out))
    # Two axes that transposed tensors are contiguous along.
    along_y = torch.empty(128, 1200, 16, dtype=torch.bfloat16).permute(2, 1, 0)
    assert not _seeds(three, (a, b, along_y, out))


def test_weights_are_no_tensor_to_load_in_packets_beside_the_image() -> None:
    a, b, out = _args(y=16, x=1200)
    weight = torch.empty(16, 128, dtype=torch.bfloat16)
    seeds = _seeds(three_and_weights, (a, b, b.clone(), weight, out))
    # Two transposed tensors and one along the sum: packets along ``tile_x`` first.
    assert seeds[0]["cute_vector_widths"] == [1, 1, 4]


def test_a_search_can_leave_the_image_for_packets_along_x() -> None:
    a, b, out = _args(y=16, x=1200, gap=16)
    bound = _bound(dot, (a, b, out))
    spec = bound.config_spec
    bundle, *others = spec.search_surface.heuristic_search_policy(spec).bundles
    assert tuple(others) == CUTE_HEURISTIC_POLICY.bundles
    assert bundle == {
        "cute_staged_load": False,
        "cute_vloop_sink": True,
        "cute_lane_unroll": 8,
        "cute_vector_widths": [1, 1, 4],
    }
    seeds = _seeds(dot, (a, b, out))
    for seed in seeds:
        config = spec.normalized_config(helion.Config.from_dict({**seed, **bundle}))
        assert not config.config["cute_staged_load"]
    along_x = next(seed for seed in seeds if "cute_vloop_sink" in seed)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        staged, direct = (
            bound.to_code(spec.normalized_config(helion.Config.from_dict(config)))
            for config in (along_x, {**along_x, **bundle})
        )
    assert "_cta_image" in staged
    assert "_cta_image" not in direct
    assert "_vsink_vec = cute.arch.load(b.iterator + " in direct
    # Nothing to leave without a transposed input, or without an image.
    for kernel, args in (
        (dot, (a, a.clone(), out)),
        (rows_and_their_sum, (a, a.clone(), b, out)),
    ):
        spec = _bound(kernel, args).config_spec
        policy = spec.search_surface.heuristic_search_policy(spec)
        assert policy.bundles == CUTE_HEURISTIC_POLICY.bundles
    spec = _bound(dot, (a, b, out)).config_spec
    spec.unversioned_aot_owner = True
    policy = spec.search_surface.heuristic_search_policy(spec)
    assert policy.bundles == CUTE_HEURISTIC_POLICY.bundles


def test_a_tile_as_long_as_the_sum_is_not_taken_for_the_sum() -> None:
    # ``tile_y`` and the slice both have 128 elements.
    b = torch.empty(64, 2, 128, 128, dtype=torch.bfloat16).permute(0, 3, 1, 2)
    a = torch.empty(64, 128, 2, 128, dtype=torch.bfloat16)
    seeds = _seeds(four_dims, (a, b, torch.empty(64, 128, 2)))
    assert seeds
    assert all(seed["block_sizes"][1] >= 16 for seed in seeds)  # type: ignore[index]


@pytest.mark.parametrize(("r", "fits", "does_not"), [(384, 32, 64), (768, 16, 32)])
def test_a_seed_whose_image_does_not_fit_reads_without_one(
    r: int, fits: int, does_not: int
) -> None:
    # The seeds with packets along x take images of 64, 32 and 16 rows. At 384 bf16
    # values 64 rows are all of the 48 KiB of a block, which has partials of the sum,
    # too, and at 768 so are 32.
    a, b, out = _args(y=16, x=1200, r=r)
    bound = _bound(three, (a, b, b.clone(), out))
    seeds = [
        seed
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("cute_staged_load") and "cute_vloop_sink" in seed.config
    ]
    assert len(seeds) == 9
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        for wide in (fits, does_not):
            seed = next(s for s in seeds if s.config["block_sizes"][1] == wide)
            code = bound.to_code(bound.config_spec.normalized_config(seed))
            assert ("_cta_image" in code) == (wide == fits)


def test_no_option_for_a_kernel_with_a_second_loop() -> None:
    # Each loop is a branch of the threads, in which the pass stages nothing.
    args = _args(y=16, x=1200)
    assert not _bound(dot_in_two_loops, args).config_spec.cute_transposed_sum_sites


def test_no_seed_opens_the_sink_where_only_an_output_is_transposed() -> None:
    a, b, out = _args(y=16, x=1200)
    args = (a, a.clone(), b, out)
    bound = _bound(rows_and_their_sum, args)
    assert bound.config_spec.cute_transposed_sum_sites
    seeds = _seeds(rows_and_their_sum, args)
    assert seeds
    assert not any("cute_vloop_sink" in seed for seed in seeds)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        config = helion.Config.from_dict(seeds[0])
        code = bound.to_code(bound.config_spec.normalized_config(config))
    assert "_cta_store = cute.arch.alloc_smem" in code
    # The options of the search are those of a kernel without a transposed output.
    same = _bound(rows_and_their_sum, (a, a.clone(), a.clone(), out))
    assert multi_shape_fingerprint(bound) == multi_shape_fingerprint(same)


def test_no_option_for_tensors_that_the_image_does_not_take() -> None:
    args = _args(dtype=torch.float64)
    spec = _bound(dot, args).config_spec
    assert not spec.cute_transposed_sum_sites
    assert not _seeds(dot, args)


def test_an_unversioned_bundle_gets_no_image() -> None:
    # It launches the code for inputs at any address, and the packets that fill the
    # image need the one of the binding.
    bound = _bound(dot, _args(y=16, x=1200, r=128))
    spec = bound.config_spec
    seeds = [s for s in spec.compiler_seed_configs if s.config.get("cute_staged_load")]
    assert seeds
    assert spec.seeds_rest_on_addresses
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        config = spec.normalized_config(seeds[0])
        assert "_cta_image" in bound.to_code(config)
        spec.unversioned_aot_owner = True
        assert "_cta_image" not in bound.to_code(config)
        with bound.env:
            assert not CuteTransposedSumSeedsHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        # A stage of that kernel is a binding of its own, rendered while the
        # kernel's environment waits: its config spec does not carry the flag.
        stage = _bound(dot, _args(y=16, x=2000, r=128))
        assert not stage.config_spec.unversioned_aot_code
        assert "_cta_image" in stage.to_code(config)
        assert sums_without_an_image(stage.config_spec)
        with bound.env, bound.env.suspend():
            assert "_cta_image" not in stage.to_code(config)
            assert not sums_without_an_image(stage.config_spec)
            with stage.env:
                assert not CuteTransposedSumSeedsHeuristic.get_seed_configs(
                    stage.env, stage.host_function.device_ir
                )
        with stage.env:
            assert CuteTransposedSumSeedsHeuristic.get_seed_configs(
                stage.env, stage.host_function.device_ir
            )


def test_the_option_needs_static_shapes_and_no_matmul() -> None:
    option = "cute_staged_load"

    def normalized(spec: ConfigSpec, value: object) -> dict[str, object]:
        config = {**spec.default_config().config, option: value}
        return spec.normalized_config(helion.Config.from_dict(config)).config

    a, b, out = _args()
    for kernel, args in ((dot_of_any_shape, (a, b, out)), (matmul, (a[0], a[1].mT))):
        spec = _bound(kernel, args).config_spec
        with pytest.raises(exc.InvalidConfig, match=f"{option} requires a kernel"):
            normalized(spec, True)
    # A kernel with nothing to stage drops it, but takes no other value.
    spec = _bound(dot, (a, a.clone(), out)).config_spec
    assert option not in normalized(spec, True)
    with pytest.raises(exc.InvalidConfig, match=f"{option} must be a boolean"):
        normalized(spec, "yes")


@helion.kernel(backend="cute", static_shapes=True)
def _row_affine(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for row, col in hl.tile(x.shape):
        out[row, col] = x[row, col] * weight[col] + bias[col]
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _loop_sum(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for z, x in hl.tile(out.size()):
        acc = hl.zeros([z, x], dtype=torch.float32)
        for r in hl.tile(a.size(1)):
            row = a[z, r, x].float() + b[z, r, x].float()
            acc = acc + torch.sum(row, dim=1)
        out[z, x] = acc


@pytest.mark.parametrize(
    ("case", "dtype"),
    [
        ("pointwise", torch.float32),
        ("pointwise", torch.bfloat16),
        ("reduction", torch.bfloat16),
        ("reduction", torch.float16),
        ("reduction", torch.float32),
        ("reduction", torch.float64),
        ("reduction", torch.int32),
        ("loop", torch.bfloat16),
    ],
)
def test_multi_shape_lane_choices_follow_both_seed_sets(
    case: str, dtype: torch.dtype
) -> None:
    if case == "pointwise":
        weight, bias = torch.empty(256, dtype=dtype), torch.empty(256, dtype=dtype)
        kernel = _row_affine
        cases = [(torch.empty(n, 256, dtype=dtype), weight, bias) for n in (24, 64)]
    elif case == "loop":
        kernel = _loop_sum
        cases = [
            (
                torch.empty(z, 4, 104, dtype=dtype),
                torch.empty(4, 104, z, dtype=dtype).permute(2, 0, 1),
                torch.empty(z, 104),
            )
            for z in (288, 320)
        ]
    else:
        a, b, out = _args(dtype=dtype)
        kernel = dot
        cases = [(a, b.contiguous(), out), (a, b, out)]
    lane_keys = ("cute_lane_unroll", "cute_vloop_sink", "cute_grid_lane_jam")

    def lane_choices(spec: ConfigSpec) -> dict[str, tuple[object, ...]]:
        fields = spec._flat_fields()
        return {name: tuple(fields[name].search_values() or ()) for name in lane_keys}

    captured = []

    def sample(bound: Any, *args: Any, **kwargs: Any) -> helion.Config:
        spec = bound.config_spec
        generation = spec.create_config_generation()
        choices = {}
        for key in lane_keys:
            (index,), sequence = generation._key_to_flat_indices[key]
            assert not sequence
            choices[key] = tuple(generation.flat_spec[index].search_values())
        assert choices == lane_choices(spec)
        captured.append(choices)
        return spec.default_config()

    with (
        cpu_render_target(
            reduction_smem_budget_bytes=232448, fake_device_sm_count=152, num_sm=152
        ),
        patch(
            "helion.runtime.kernel._canonicalize_multi_shape_device",
            return_value=torch.device("cuda", 0),
        ),
        patch("helion.runtime.kernel._current_device_index", return_value=0),
        patch(
            "helion.runtime.kernel.BoundKernel.compile_config",
            return_value=lambda *args: None,
        ),
        patch.object(CuteBackend, "autotune", side_effect=sample),
        patch.object(CuteBackend, "make_ephemeral_cache", return_value=None),
        patch.object(CuteBackend, "finalize_ephemeral_cache"),
    ):
        bindings = [kernel.bind(args) for args in cases]
        single = [lane_choices(bound.config_spec) for bound in bindings]
        assert single[0] != single[1]
        for order in (cases, cases[::-1]):
            kernel.autotune_multi(order, force=True)
        assert len(captured) == 2
        assert captured[0] == captured[1]
        for key in lane_keys:
            assert set(captured[0][key]) == set(single[0][key]) | set(single[1][key])
        assert [lane_choices(bound.config_spec) for bound in bindings] == single
        specs = [bound.config_spec for bound in bindings]
        original = [spec.cache_fingerprint_hash() for spec in specs]
        with (
            pytest.raises(RuntimeError, match="stop tuning"),
            specs[0].search_surface.multi_shape_search(specs),
        ):
            for index, spec in enumerate(specs):
                assert lane_choices(spec) == captured[0]
                if single[index] != captured[0]:
                    assert spec.cache_fingerprint_hash() != original[index]
                for key in lane_keys:
                    for choice in captured[0][key]:
                        spec.normalized_config(
                            spec.default_config().config | {key: choice}
                        )
            raise RuntimeError("stop tuning")
        assert [spec.cache_fingerprint_hash() for spec in specs] == original
