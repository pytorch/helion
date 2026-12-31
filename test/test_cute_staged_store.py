"""CPU tests: ``cute_staged_store`` writes a CTA's stores through a
shared-memory image flushed as packets, declining wherever the generated
kernel is not proved to write one aligned span of an output no load can
alias; the autotuner offers the knob, and the packet loads of the gather, on
the kernel's structure and seeds the register tile only with the staged
store."""

from __future__ import annotations

import ast
from collections import Counter
import math
import re
import textwrap
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute import staged_stores
from helion._compiler.cute.autotune.heuristics import cute as heuristics
from helion._compiler.cute.pair_lane_math import _LIBRARY_PAIRS
from helion._compiler.cute.staged_stores import stage_cta_stores
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import codes_not_held_to_the_storage_facts
from helion._testing.cute_codegen import cpu_bind
from helion._testing.unfold_kernels import register_tile_config
from helion._testing.unfold_kernels import sliding_windows
from helion._testing.unfold_kernels import sliding_windows_and_copy
from helion._testing.unfold_kernels import sliding_windows_into
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any

    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cpu_only

# 8 threads of one 8-lane bf16 packet each on 64 flat elements, the 3 window
# slots a per-thread lane loop over one 4-slot tile.
_TILE = register_tile_config(threads=8, window_block=4)
_SCALAR = {"block_sizes": [64, 4], "num_threads": [8, 1]}


def _bound(
    kernel: Kernel[Any], args: tuple[object, ...], **settings: object
) -> BoundKernel[Any]:
    return cpu_bind(
        helion.kernel(kernel.fn, backend="cute", **{"static_shapes": True, **settings}),
        args,
    )


def _code(
    kernel: Kernel[Any],
    args: tuple[object, ...],
    config: dict[str, object],
    **settings: object,
) -> str:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = _bound(kernel, args, **settings)
        return bound.to_code(
            bound.config_spec.normalized_config(helion.Config.from_dict(config))
        )


def _windows(batch: int = 2, seq: int = 8, channels: int = 16) -> torch.Tensor:
    return torch.empty(batch, seq, channels, dtype=torch.bfloat16)


def _direct_stores(code: str) -> int:
    return code.count("(out.iterator + ") - code.count("cute.arch.store(out.iterator")


# ---------------------------------------------------------------------------
# The staged store
# ---------------------------------------------------------------------------


def test_a_tile_is_staged_in_shared_memory_and_flushed_in_packets() -> None:
    code = _code(sliding_windows, (_windows(), 3, 1), _TILE)
    # 64 elements x 3 slots of bf16: the image of a CTA's tile.
    assert "= cute.arch.alloc_smem(cutlass.BFloat16, 192, alignment=16)" in code
    # Its base is the tile's first element: 192 elements per tile of 64.
    assert "_cta_stage_base = cutlass.Int32(pid_0) * 192 + " in code
    # Every store goes to the image at the element's offset in the tile; the
    # slot of the padded tile that no window has stores nothing.
    assert _direct_stores(code) == 0
    assert code.count("- _cta_stage_base)).store(") == 3
    assert (
        "(_cta_stage + (cutlass.Int32(indices_0_u0) * cutlass.Int32(3) + "
        "cutlass.Int32(indices_1_u0) * cutlass.Int32(1) - _cta_stage_base))"
        ".store(cutlass.BFloat16(" in code
    )
    # One barrier, then 24 packets over 8 threads: thread t moves packets t,
    # t + 8 and t + 16, so a warp's stores are consecutive.
    assert code.count("cute.arch.sync_threads()") == 1
    flush = code[code.index("cute.arch.sync_threads()") :]
    assert flush.count("cute.arch.load(_cta_stage + ") == 3
    assert flush.count("cute.arch.store(out.iterator + (_cta_stage_base + ") == 3
    for first in (0, 8, 16):
        assert f"(_cta_stage_thread + {first}) * 8" in flush
    assert "ir.VectorType.get([8], cutlass.Uint16.mlir_type)" in flush
    assert "_cta_stage_full" not in code


def test_fp32_tiles_flush_four_element_packets() -> None:
    config = register_tile_config(threads=8, window_block=4, vec=4)
    code = _code(sliding_windows, (torch.empty(2, 8, 16), 3, 1), config)
    assert "= cute.arch.alloc_smem(cutlass.Float32, 96, alignment=16)" in code
    assert "ir.VectorType.get([4], cutlass.Uint32.mlir_type)" in code
    assert "(_cta_stage_thread + 16) * 4" in code
    assert _direct_stores(code) == 0


def test_scalar_layouts_stage_too() -> None:
    # One flat element per thread and its slots as lanes; then the slots on
    # threads as well (a 32 x 4 thread block, linear thread ids).
    for config in (
        {"block_sizes": [64, 4], "num_threads": [64, 1]},
        {"block_sizes": [32, 4], "num_threads": [32, 4]},
    ):
        code = _code(
            sliding_windows, (_windows(), 3, 1), {**config, "cute_staged_store": True}
        )
        assert _direct_stores(code) == 0
        assert code.count("cute.arch.sync_threads()") == 1
    assert (
        "_cta_stage_thread = cutlass.Int32(cute.arch.thread_idx()[0]) * 1 + "
        "cutlass.Int32(cute.arch.thread_idx()[1]) * 32" in code
    )
    # 96 elements are 12 packets: the first 12 of the 128 threads flush.
    assert "if _cta_stage_thread < 12:" in code


def test_a_partial_last_tile_keeps_its_direct_stores() -> None:
    # 144 elements in tiles of 64: the third CTA has 16.
    code = _code(sliding_windows, (_windows(1, 9, 16), 3, 1), _TILE)
    # A CTA stages when its whole tile lies inside the tensor (its last
    # packet starts at element 56 of the tile, below 144) ...
    assert "_cta_stage_full = (cutlass.Int32(pid_0) * 64 < 88) & " in code
    tree = ast.parse(code)
    guards = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "_cta_stage_full"
    ]
    # ... each store keeps its direct, masked form in the other CTAs (the
    # padded tile's fourth slot, which no CTA stores, is left as it was) ...
    stores = [node for node in guards if node.orelse]
    assert len(stores) == 3
    assert _direct_stores(code) == 4
    for node in stores:
        assert "(_cta_stage + (" in ast.unparse(node.body[0])
        assert "(out.iterator + " in ast.unparse(node.orelse[0])
    # ... and the barrier and the flush run for the CTAs that staged.
    (flush,) = [node for node in guards if not node.orelse]
    assert "cute.arch.sync_threads()" in ast.unparse(flush.body[0])
    assert ast.unparse(flush).count("cute.arch.store(out.iterator") == 3


def _lanes_under_a_staged_store(code: str) -> int:
    """The ``if`` statements of the kernel that end in a store into the
    staged image and hold the statements that compute its value."""
    return sum(
        isinstance(node, ast.If)
        and len(node.body) > 1
        and isinstance(node.body[-1], ast.Expr)
        and "(_cta_stage + (" in ast.unparse(node.body[-1])
        for node in ast.walk(ast.parse(code))
    )


def test_guarded_lanes_keep_the_staged_form() -> None:
    # ``stage_cta_stores`` runs before ``guard_lanes``: the proof takes a
    # store alone under its mask, so lanes moved under that mask first would
    # leave the kernel with its direct stores, and ``cute_guarded_lanes``
    # would switch the staged form off.  A staged store is a store under the
    # same mask: the gather's lanes move under it.
    args = (_windows(), 3, 1)
    staged = _code(sliding_windows, args, _TILE)
    both = _code(sliding_windows, args, _TILE | {"cute_guarded_lanes": True})
    assert _lanes_under_a_staged_store(staged) == 0
    # One per window slot of the per-thread lane loop.
    assert _lanes_under_a_staged_store(both) == 3
    # The same image, barrier and flush, and no direct store.
    assert both.count("cute.arch.sync_threads()") == 1
    assert both.count("cute.arch.store(out.iterator") == staged.count(
        "cute.arch.store(out.iterator"
    )
    assert _direct_stores(both) == 0
    # A store the staged form split by CTA is no group of stores: with a
    # partial last tile the lanes stay ahead of it and the kernel still
    # stages.
    args = (_windows(1, 9, 16), 3, 1)
    partial = _code(sliding_windows, args, _TILE | {"cute_guarded_lanes": True})
    assert "_cta_stage_full" in partial
    assert _lanes_under_a_staged_store(partial) == 0
    assert _direct_stores(partial) == 4
    # ``hint_element_loads`` runs after both: the element load that moved
    # under the staged store's mask takes its cache hint there (a hinted
    # helper ahead of ``guard_lanes`` would end the run that moves).
    args = (torch.empty(2, 8, 16), 3, 1)
    hinted = _code(
        sliding_windows,
        args,
        _SCALAR
        | {
            "cute_staged_store": True,
            "cute_guarded_lanes": True,
            "cute_scalar_load_hints": True,
            "load_eviction_policies": ["l2_last"]
            * _spec(sliding_windows, args).load_eviction_policies.length,
        },
    )
    assert _lanes_under_a_staged_store(hinted) == 1
    (guard,) = [
        node
        for node in ast.walk(ast.parse(hinted))
        if isinstance(node, ast.If) and "(_cta_stage + (" in ast.unparse(node.body[-1])
    ]
    assert ast.unparse(guard).count("_cute_element_policy_load_if(flat.iterator") == 1
    assert hinted.count(".load()") == 0


@helion.kernel(backend="cute", static_shapes=True)
def _doubled_windows(x: torch.Tensor, window: int, pad: int) -> torch.Tensor:
    """``sliding_windows`` with an fp32 product on every element."""
    window, pad = hl.specialize(window), hl.specialize(pad)
    _, seq, channels = x.shape
    flat = x.view(-1)
    n = flat.size(0)
    out = torch.empty([n, window], dtype=x.dtype, device=x.device)
    for tile_n, tile_k in hl.tile([n, window]):
        i = tile_n.index
        k = tile_k.index
        src = ((i // channels) % seq)[:, None] + k[None, :] - pad
        in_seq = (src >= 0) & (src < seq)
        offset = i[:, None] + channels * (k[None, :] - pad)
        value = hl.load(flat, [offset], extra_mask=in_seq).to(torch.float32)
        out[tile_n, tile_k] = (value * 2.0).to(x.dtype)
    return out


def test_paired_lanes_keep_the_staged_form() -> None:
    # ``pair_lane_math`` runs before ``stage_cta_stores`` and is on unless a
    # config says otherwise.  A 4-slot window fills its 4-slot tile, so the
    # stores have no mask and the V-loops are bodies the pairs take: each
    # slot's product is one packed multiply per two lanes.  The proof takes
    # that call for the product it replaces, and the tile stages as it does
    # with scalar lanes.
    args = (_windows(), 4, 1)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_doubled_windows, args, capability=(10, 3))
        paired, scalar = (
            bound.to_code(
                bound.config_spec.normalized_config(
                    helion.Config.from_dict(_TILE | knob)
                )
            )
            for knob in ({}, {"cute_pair_lane_math": False})
        )
    assert paired.count("cute.arch.mul_packed_f32x2(") == 4
    assert "_packed_f32x2(" not in scalar
    for code in (paired, scalar):
        assert "= cute.arch.alloc_smem(cutlass.BFloat16, 256, alignment=16)" in code
        assert code.count("cute.arch.sync_threads()") == 1
        assert _direct_stores(code) == 0
    # Both lanes of a pair store into the image.
    assert paired.count("- _cta_stage_base)).store(") == 8
    assert scalar.count("- _cta_stage_base)).store(") == 4


def _declines(
    kernel: Kernel[Any],
    args: tuple[object, ...],
    config: dict[str, object],
    **settings: object,
) -> None:
    code = _code(kernel, args, config, **settings)
    assert "_cta_stage" not in code
    assert "cute.arch.sync_threads()" not in code
    # Where the proof fails the knob is inert.
    assert code == _code(
        kernel, args, {**config, "cute_staged_store": False}, **settings
    )


def test_several_tiles_on_the_last_dimension_decline() -> None:
    # Two-slot tiles of three slots: a CTA writes two of every three elements.
    _declines(
        sliding_windows,
        (_windows(), 3, 1),
        register_tile_config(threads=8, window_block=2),
    )


@pytest.mark.parametrize(
    ("args", "config"),
    [
        # An empty batch, and windows without a slot: no CTA is launched.
        ((_windows(0, 40, 16), 9, 4), _SCALAR | {"cute_staged_store": True}),
        ((_windows(), 0, 0), register_tile_config(threads=8, window_block=1)),
    ],
    ids=["empty_batch", "empty_window"],
)
def test_an_empty_tensor_declines(
    args: tuple[object, ...], config: dict[str, object]
) -> None:
    _declines(sliding_windows, args, config)


def test_an_image_over_the_shared_memory_budget_declines() -> None:
    # 16384 elements x 3 slots x 2 bytes: twice the 48 KiB planners' budget.
    _declines(
        sliding_windows,
        (_windows(8, 256, 16), 3, 1),
        register_tile_config(threads=128, window_block=4, block_sizes=[16384, 4]),
    )


def test_two_outputs_get_an_image_each_and_share_the_barrier() -> None:
    code = _code(sliding_windows_and_copy, (_windows(), 3, 1), _TILE)
    assert code.count("cute.arch.alloc_smem(cutlass.BFloat16, 192, alignment=16)") == 2
    assert code.count("cute.arch.sync_threads()") == 1
    staged, flush = code.split("cute.arch.sync_threads()")
    for output, stage in (("out", "_cta_stage"), ("first", "_cta_stage_1")):
        assert staged.count(f"({stage} + (") == 3
        assert f"{output}.iterator" not in staged
        assert flush.count(f"cute.arch.load({stage} + ") == 3
        assert flush.count(f"cute.arch.store({output}.iterator + ") == 3


@helion.kernel(backend="cute", static_shapes=True)
def _windows_and_negated_into(
    flat: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> None:
    for tile_n, tile_k in hl.tile([128, 4]):
        value = flat[tile_n.index[:, None] + 128 * tile_k.index[None, :]]
        a[tile_n, 0, tile_k] = value
        b[tile_n, 0, tile_k] = -value
        b[tile_n, 1, tile_k] = -value
        a[tile_n, 1, tile_k] = value


@helion.kernel(backend="cute", static_shapes=True)
def _windows_and_negated(flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    a = torch.empty([128, 2, 4], dtype=flat.dtype, device=flat.device)
    b = torch.empty([128, 2, 4], dtype=flat.dtype, device=flat.device)
    for tile_n, tile_k in hl.tile([128, 4]):
        value = flat[tile_n.index[:, None] + 128 * tile_k.index[None, :]]
        a[tile_n, 0, tile_k] = value
        b[tile_n, 0, tile_k] = -value
        b[tile_n, 1, tile_k] = -value
        a[tile_n, 1, tile_k] = value
    return a, b


@pytest.mark.parametrize("own", [False, True], ids=["arguments", "allocations"])
def test_code_that_asks_no_call_stages_only_outputs_of_its_own(own: bool) -> None:
    # An ahead-of-time export without a policy and a captured graph ask no call whether
    # its outputs are one tensor.  With ``f(flat, out, out)`` the last store of an element
    # is ``a``'s, and a flush of ``b`` behind that of ``a`` would overwrite it.
    flat = torch.empty(512, dtype=torch.bfloat16)
    outputs = [torch.empty(128, 2, 4, dtype=torch.bfloat16) for _ in range(2)]
    options = {
        "block_sizes": [32, 4],
        "num_threads": [32, 4],
        "cute_staged_store": True,
    }
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = (
            _bound(_windows_and_negated, (flat,))
            if own
            else _bound(_windows_and_negated_into, (flat, *outputs))
        )
        config = bound.config_spec.normalized_config(helion.Config.from_dict(options))

        def images() -> int:
            return bound.to_code(config).count("cute.arch.alloc_smem(")

        assert images() == 2
        staged = {}
        for served, entered in codes_not_held_to_the_storage_facts(bound).items():
            with entered():
                staged[served] = images()
        bound.config_spec.unversioned_aot_owner = True
        staged["a bundle that took the binding"] = images()
    assert staged == dict.fromkeys(staged, 2 if own else 0)


def test_images_that_exceed_the_budget_together_decline() -> None:
    # 32 KiB of images for each output, of 48 KiB for both.
    config = register_tile_config(threads=128, window_block=4, block_sizes=[4096, 4])
    windows = (_windows(4, 64, 16), 4, 1)
    assert "_cta_stage" in _code(sliding_windows, windows, config)
    _declines(sliding_windows_and_copy, windows, config)


def test_an_output_that_may_alias_the_input_declines() -> None:
    buffer = torch.empty(256 * 4, dtype=torch.bfloat16)
    # The output begins with the input's last packet: no packet load moves above
    # a store, no store waits for a flush.
    flat, out = buffer[:256], buffer[248 : 248 + 768].view(256, 3)
    _declines(sliding_windows_into, (flat, out, 8, 16, 1), _TILE)
    # Two arguments with storages of their own, or two views of one buffer that
    # share no element, are proven apart (the bound kernel is keyed on it).
    code = _code(
        sliding_windows_into, (flat, buffer[256:].view(256, 3), 8, 16, 1), _TILE
    )
    assert _direct_stores(code) == 0
    apart = torch.empty(256, 3, dtype=torch.bfloat16)
    code = _code(sliding_windows_into, (flat, apart, 8, 16, 1), _TILE)
    assert _direct_stores(code) == 0


def test_an_output_view_stages_only_at_an_aligned_offset() -> None:
    flat = torch.empty(256, dtype=torch.bfloat16)
    buffer = torch.empty(256 * 3 + 16, dtype=torch.bfloat16)
    # 6 bytes into the storage: no 16-byte store may start a tile there.
    _declines(sliding_windows_into, (flat, buffer[3:771].view(256, 3), 8, 16, 1), _TILE)
    code = _code(
        sliding_windows_into, (flat, buffer[8:776].view(256, 3), 8, 16, 1), _TILE
    )
    assert _direct_stores(code) == 0


# ---------------------------------------------------------------------------
# The proof on hand-written bodies
# ---------------------------------------------------------------------------


def _stage(source: str, **overrides: Any) -> tuple[bool, str]:
    """``stage_cta_stores`` over a kernel body of 4 threads on a 6-CTA grid
    writing the bf16 tensor ``out`` (strides ``(2, 1)``), beside a tensor
    ``x`` proven apart from it."""
    body = ast.parse(textwrap.dedent(source)).body
    names = iter(range(100))
    arguments: dict[str, Any] = {
        "tensors": {
            "out": torch.empty(24, 2, dtype=torch.bfloat16),
            "x": torch.empty(48, dtype=torch.bfloat16),
        },
        "parameters": {"out", "x"},
        "base_aligned": lambda tensor: True,
        "proven_disjoint_tensor_pairs": {frozenset(("out", "x"))},
        "proven_tensor_stride_values": {("out", 0): 2, ("out", 1): 1},
        "constexpr_values": {"_BLOCK_SIZE_0": 4},
        "thread_block_dims": (4, 1, 1),
        "block_grid_dims": (6, 1, 1),
        "index_type": "cutlass.Int32",
        "dtype_str": lambda dtype: "cutlass.BFloat16",
        "smem_budget": 49152,
        "new_var": lambda name: f"{name}_{next(names)}",
        "apart_in_every_call": lambda stored: True,
    }
    staged = stage_cta_stores(body, **{**arguments, **overrides})
    return staged, ast.unparse(ast.Module(body=body, type_ignores=[]))


_ROWS = """
    tile_offset_0 = cutlass.Int32(cute.arch.block_idx()[0]) * _BLOCK_SIZE_0
    indices_0 = tile_offset_0 + cutlass.Int32(cute.arch.thread_idx()[0])
    for lane_1 in range(2):
        value = (x.iterator + cutlass.Int32(indices_0) * 2 + lane_1).load()
        {store}
"""
_STORE = (
    "(out.iterator + cutlass.Int32(indices_0) * cutlass.Int32(out.layout.stride[0])"
    " + cutlass.Int32(lane_1) * cutlass.Int32(out.layout.stride[1]))"
    ".store(cutlass.BFloat16(value))"
)


# Column 0 stored first, then column 1 under a mask over ``limit_0``, which
# is defined between the two stores: 22 rows in tiles of 4.
_LATE_MASK = """
    tile_offset_0 = cutlass.Int32(cute.arch.block_idx()[0]) * _BLOCK_SIZE_0
    indices_0 = tile_offset_0 + cutlass.Int32(cute.arch.thread_idx()[0])
    (out.iterator + cutlass.Int32(indices_0) * 2).store(cutlass.BFloat16(0))
    limit_0 = cutlass.Int32(cute.arch.block_idx()[0]) * _BLOCK_SIZE_0
    mask_0 = limit_0 + cutlass.Int32(cute.arch.thread_idx()[0]) < 22
    if mask_0:
        (out.iterator + cutlass.Int32(indices_0) * 2 + 1).store(cutlass.BFloat16(0))
"""


def test_the_proof_stages_a_row_tile() -> None:
    source = _ROWS.format(store=_STORE)
    staged, code = _stage(source)
    assert staged
    # 4 rows x 2 columns: one packet, which thread 0 flushes.
    assert "alloc_smem(cutlass.BFloat16, 8, alignment=16)" in code
    assert "_cta_stage_base_1 = cutlass.Int32(tile_offset_0) * 2" in code
    assert "if _cta_stage_thread_2 < 1:" in code
    assert "(out.iterator + cutlass.Int32(indices_0)" not in code


# The two lanes of ``_ROWS`` as ``cute_pair_lane_math`` leaves them: one trip
# of the pair loop, a packet of the two elements, one call for both lanes.
_PAIRED_ROWS = """
    tile_offset_0 = cutlass.Int32(cute.arch.block_idx()[0]) * _BLOCK_SIZE_0
    indices_0 = tile_offset_0 + cutlass.Int32(cute.arch.thread_idx()[0])
    packet = cute.arch.load(x.iterator + cutlass.Int32(indices_0) * 2, ir.VectorType.get([2], cutlass.Uint16.mlir_type))
    for lane_1_pair in cutlass.range_constexpr(1):
        value = cutlass.Float32(cutlass.Uint16(packet[2 * lane_1_pair]).bitcast(cutlass.BFloat16))
        value_b = cutlass.Float32(cutlass.Uint16(packet[2 * lane_1_pair + 1]).bitcast(cutlass.BFloat16))
        {pair}
        {store}
        {store_b}
"""
_LANES = "(value, value_b)"
_PAIRS = {
    "product": f"value, value_b = cute.arch.mul_packed_f32x2({_LANES}, {_LANES})",
    "sum": f"value, value_b = cute.arch.add_packed_f32x2({_LANES}, {_LANES})",
    "difference": f"value, value_b = cute.arch.sub_packed_f32x2({_LANES}, {_LANES})",
    "fma": (
        f"value, value_b = cute.arch.fma_packed_f32x2({_LANES}, {_LANES}, {_LANES})"
    ),
    "exp": f"value, value_b, scale, scale_b = _cute_exp_f32x2_parts{_LANES}",
    **{
        call.removeprefix("cute.math."): f"value, value_b = {helper}{_LANES}"
        for call, helper in _LIBRARY_PAIRS.items()
    },
    "half_extremum": (
        "value = cute.arch.fmax(value, _cute_half_packet_extremum_f32("
        "packet, 2, cutlass.BFloat16, 'max'), nan=True)"
    ),
    # The exact division's pair, and the scalar helper it replaces.
    "division": (
        "value, value_b = _cute_exact_div_fast_f32x2(value, value_b, divisor, recip)"
    ),
    "scalar_division": "value = _cute_exact_div_fast_f32(value, divisor, recip)",
}


def _paired_rows(pair: str) -> str:
    return _PAIRED_ROWS.format(
        pair=_PAIRS[pair],
        store=_STORE.replace("lane_1", "2 * lane_1_pair"),
        store_b=_STORE.replace("lane_1", "2 * lane_1_pair + 1").replace(
            "(value)", "(value_b)"
        ),
    )


# 9 cases: every packed call the two passes emit.
@pytest.mark.parametrize(
    "pair",
    [
        "product",
        "sum",
        "difference",
        "fma",
        "exp",
        "erf",
        "log1p",
        "tanh",
        "half_extremum",
    ],
)
def test_the_proof_takes_the_packed_calls_of_paired_lanes(pair: str) -> None:
    # What ``pair_lane_math`` and ``pack_half_extremum_folds`` put into a
    # lane loop for arithmetic the proof takes (``*``, ``+``, ``-``,
    # ``cute.math.fma``, ``cute.math.exp`` and the library calls,
    # ``cute.arch.fmax``): register arithmetic as well, so the body stages as
    # ``_ROWS`` does.
    staged, code = _stage(_paired_rows(pair))
    assert staged
    assert "alloc_smem(cutlass.BFloat16, 8, alignment=16)" in code
    assert "(out.iterator + cutlass.Int32(indices_0)" not in code
    assert _PAIRS[pair] in code


@pytest.mark.parametrize("pair", ["division", "scalar_division"])
def test_the_proof_declines_the_exact_division_paired_or_not(pair: str) -> None:
    # No rule of the relocation proofs covers the exact division's helper,
    # so its pair is not taken either: the knob does not decide the staging.
    source = _paired_rows(pair)
    before = ast.unparse(ast.parse(textwrap.dedent(source)))
    staged, code = _stage(source)
    assert not staged
    assert code == before


@pytest.mark.parametrize(
    "case", ["name_bound_in_the_body", "name_of_a_parameter", "half_fold_of_a_tensor"]
)
def test_the_proof_takes_a_packed_call_only_for_what_the_pairs_emit(case: str) -> None:
    # The proof knows a packed call by its name and runs apart from the
    # passes that emit it.  It takes one only in a body the pairing takes,
    # where neither a statement nor a parameter of the kernel binds a name
    # the pairing reads as the generated module's: bound to
    # ``cute.arch.lane_idx``, the exp pair's name is no arithmetic.  And it
    # takes the half fold only of a loaded packet, a register value: the
    # helper reads a tensor's lanes from memory.
    overrides: dict[str, Any] = {}
    source = _paired_rows("exp")
    if case == "name_bound_in_the_body":
        source = "\n    _cute_exp_f32x2_parts = cute.arch.lane_idx" + source
    elif case == "name_of_a_parameter":
        overrides["parameters"] = {"out", "x", "_cute_exp_f32x2_parts"}
    else:
        source = _paired_rows("half_extremum").replace(
            "_cute_half_packet_extremum_f32(packet,",
            "_cute_half_packet_extremum_f32(x,",
        )
        assert "_cute_half_packet_extremum_f32(x," in source
    before = ast.unparse(ast.parse(textwrap.dedent(source)))
    staged, code = _stage(source, **overrides)
    assert not staged
    assert code == before


@pytest.mark.parametrize(
    ("source", "overrides"),
    [
        # Without the launch shape or a static grid there is nothing to run.
        (_ROWS.format(store=_STORE), {"thread_block_dims": None}),
        (_ROWS.format(store=_STORE), {"block_grid_dims": None}),
        # An unaligned base, a load that may alias the output, an unproven
        # stride.
        (_ROWS.format(store=_STORE), {"base_aligned": lambda tensor: False}),
        (_ROWS.format(store=_STORE), {"proven_disjoint_tensor_pairs": set()}),
        (_ROWS.format(store=_STORE), {"proven_tensor_stride_values": {}}),
        # Tiles of 3 rows on the 4 threads: the CTAs' spans start 12 bytes
        # apart.
        (_ROWS.format(store=_STORE), {"constexpr_values": {"_BLOCK_SIZE_0": 3}}),
        # A barrier, a load of the output, a second column written twice, a
        # store under a test that is no mask of it, an early return.
        (_ROWS.format(store=_STORE) + "    cute.arch.sync_threads()\n", {}),
        (
            _ROWS.format(store=_STORE)
            + "    again = (out.iterator + cutlass.Int32(indices_0)).load()\n",
            {},
        ),
        (_ROWS.format(store=_STORE.replace("cutlass.Int32(lane_1) *", "0 *")), {}),
        (
            _ROWS.format(
                store=f"if value > 0:\n            {_STORE}\n        else:\n"
                "            other = value"
            ),
            {},
        ),
        (_ROWS.format(store=_STORE) + "    return\n", {}),
        # A loop the proof cannot count around the store.
        (_ROWS.format(store=_STORE).replace("range(2)", "range(rows)"), {}),
        # A grid without a CTA, and an element type without a packet.
        (_ROWS.format(store=_STORE), {"block_grid_dims": (0, 1, 1)}),
        (
            _ROWS.format(store=_STORE),
            {
                "tensors": {
                    "out": torch.empty(24, 2, dtype=torch.float64),
                    "x": torch.empty(48, dtype=torch.bfloat16),
                }
            },
        ),
        # Three threads on the tiles of 4 rows: spans of 12 bytes, each
        # starting on a packet.
        (_ROWS.format(store=_STORE), {"thread_block_dims": (3, 1, 1)}),
        # The last thread's first element moved onto the one before it:
        # elements 0 to 7 with 5 written twice and 6 never.
        (
            _ROWS.format(
                store=_STORE.replace(
                    ").store(",
                    " + cutlass.Int32(cute.arch.thread_idx()[0]) // 3 * (lane_1 - 1)"
                    ").store(",
                )
            ),
            {},
        ),
        # A store that data skips, by a ``continue`` the proof never runs.
        (
            _ROWS.format(
                store=f"if value > 0:\n            continue\n        {_STORE}"
            ),
            {},
        ),
        # A tile origin assigned again ahead of the stores, and a mask over
        # a value defined after the first store: the staged code would read
        # either where it does not hold the value the proof used.
        (
            _ROWS.format(store=_STORE).replace(
                "    for lane_1",
                "    tile_offset_0 = tile_offset_0 * 3\n    for lane_1",
            ),
            {},
        ),
        (_LATE_MASK, {}),
        # A mask over a sum that leaves 32 bits from the second tile on: its
        # 32-bit cast wraps there, so stores the exact integers would stage
        # in every CTA run in the first one only.  Then a 32-bit sum over
        # the thread index that wraps for the last two threads, which never
        # store.
        (
            _ROWS.format(
                store="if cutlass.Int32(cutlass.Int64(indices_0) + 2147483644) >= 0:\n"
                f"            {_STORE}"
            ),
            {},
        ),
        (
            _ROWS.format(
                store="if cutlass.Int32(cute.arch.thread_idx()[0]) + 2147483646 >= 0:\n"
                f"            {_STORE}"
            ),
            {},
        ),
        # A mask whose two sides fit 32 bits at every row while the staging
        # test over the tile origin, ``origin * 160000000 < 520000000``,
        # would wrap from the fifth tile on and stage tiles that store
        # nothing.
        (
            _ROWS.format(
                store="if indices_0 * 80000000 < 1000000000 - indices_0 * 80000000:\n"
                f"            {_STORE}"
            ),
            {},
        ),
        # An element offset whose constant term puts the span's base, which
        # the staged code computes in the index type, past 32 bits from the
        # second tile on.
        (
            _ROWS.format(store=_STORE.replace(").store(", " + 2147483640).store(")),
            {},
        ),
        # An unsigned operand: ``Uint32(0) - 1`` is not below 3 in the
        # kernel, so the first thread never stores.
        (
            _ROWS.format(
                store="if cutlass.Uint32(cute.arch.thread_idx()[0]) - 1 < 3:\n"
                f"            {_STORE}"
            ),
            {},
        ),
    ],
    ids=[
        "no_launch_shape",
        "no_static_grid",
        "unaligned_base",
        "may_alias_a_load",
        "unproven_stride",
        "unaligned_spans",
        "barrier",
        "loads_the_output",
        "element_written_twice",
        "store_under_a_data_test",
        "early_return",
        "uncounted_loop",
        "empty_grid",
        "element_type_without_a_packet",
        "span_not_whole_packets",
        "element_written_twice_in_a_gapless_span",
        "store_skipped_by_continue",
        "rebound_tile_origin",
        "mask_defined_after_a_store",
        "mask_over_a_wrapping_cast",
        "thread_mask_over_a_wrapping_sum",
        "staging_test_that_would_wrap",
        "span_base_past_32_bits",
        "unsigned_mask_operand",
    ],
)
# One case per proof obligation of ``staged_stores``: each fails alone.
def test_the_proof_declines(source: str, overrides: dict[str, Any]) -> None:
    before = ast.unparse(ast.parse(textwrap.dedent(source)))
    staged, code = _stage(source, **overrides)
    assert not staged
    assert code == before


_TWO_OUTPUTS = {
    "tensors": {
        "out": torch.empty(24, 2, dtype=torch.bfloat16),
        "wide": torch.empty(24, 2),
        "x": torch.empty(48, dtype=torch.bfloat16),
    },
    "parameters": {"out", "wide", "x"},
    "proven_tensor_stride_values": {
        ("out", 0): 2,
        ("out", 1): 1,
        ("wide", 0): 2,
        ("wide", 1): 1,
    },
    "dtype_str": lambda dtype: "cutlass." + str(dtype).split(".")[1],
}
_APART = {frozenset(pair) for pair in (("out", "x"), ("wide", "x"), ("out", "wide"))}
_WIDE_STORE = _STORE.replace("(out.", "(wide.").replace("cutlass.BFloat16", "")


def test_the_proof_stages_two_outputs_of_different_types() -> None:
    source = _ROWS.format(store=_STORE + "\n        " + _WIDE_STORE)
    staged, code = _stage(source, proven_disjoint_tensor_pairs=_APART, **_TWO_OUTPUTS)
    assert staged
    assert "alloc_smem(cutlass.bfloat16, 8, alignment=16)" in code
    assert "alloc_smem(cutlass.float32, 8, alignment=16)" in code
    # 8 elements: one packet as bf16 and two as fp32, for 4 threads.
    flush = code[code.index("sync_threads()") :]
    assert "< 1:" in flush and "< 2:" in flush
    assert flush.count("cute.arch.store(") == 2


def test_outputs_with_the_same_partial_tiles_share_the_test() -> None:
    # 22 rows in tiles of 4: the last block stages neither output.
    mask = "if indices_0 < 22:\n            "
    source = _ROWS.format(store=f"{mask}{_STORE}\n        {mask}{_WIDE_STORE}")
    staged, code = _stage(source, proven_disjoint_tensor_pairs=_APART, **_TWO_OUTPUTS)
    assert staged
    (test,) = re.findall(r"^(_cta_stage_full_\d+) = ", code, re.MULTILINE)
    # (two stores and what follows them, the barrier included)
    assert code.count(f"if {test}:") == 3
    assert code.index(f"\nif {test}:\n    cute.arch.sync_threads()") > 0


def test_an_output_without_partial_tiles_flushes_in_every_block() -> None:
    mask = "if indices_0 < 22:\n            "
    source = _ROWS.format(store=f"{mask}{_STORE}\n        {_WIDE_STORE}")
    staged, code = _stage(source, proven_disjoint_tensor_pairs=_APART, **_TWO_OUTPUTS)
    assert staged
    (test,) = re.findall(r"^(_cta_stage_full_\d+) = ", code, re.MULTILINE)
    _, flush = code.split("\ncute.arch.sync_threads()\n")
    narrow = flush.index(f"\nif {test}:\n")
    assert narrow < flush.index("cute.arch.store(out.iterator")
    assert re.search(r"^if _cta_stage_thread_\d+ < 2:$", flush, re.MULTILINE)


@pytest.mark.parametrize(
    ("budget", "offered", "images"),
    [
        pytest.param(95, [], None, id="too_little"),
        pytest.param(96, [32, 64], [16, 16], id="the_images_alone"),
        # The gap of the first image takes what the two leave.
        pytest.param(112, [48, 64], [24, 16], id="one_gap"),
        pytest.param(128, [64, 80], [24, 20], id="two_gaps"),
    ],
)
def test_the_gaps_take_what_the_images_leave(
    monkeypatch: pytest.MonkeyPatch,
    budget: int,
    offered: list[int],
    images: list[int] | None,
) -> None:
    # The images need 32 and 64 bytes, and each would have a gap of one packet.
    budgets = []

    def spread(
        executions: Any, shape: Any, lo: int, length: int, itemsize: int, budget: int
    ) -> staged_stores._Spread | None:
        budgets.append(budget)
        if length * itemsize + 16 > budget:
            return None
        # A thread stores two elements, so four threads fill a period.
        group = "cutlass.Int32(cute.arch.thread_idx()[0]) // 4"
        groups = {id(instance.site): group for instance, _ in executions}
        return staged_stores._Spread(8, 16 // itemsize, groups)

    monkeypatch.setattr(staged_stores, "_bank_spread", spread)
    source = _ROWS.format(store=_STORE + "\n        " + _WIDE_STORE)
    overrides = {
        "proven_disjoint_tensor_pairs": _APART,
        "constexpr_values": {"_BLOCK_SIZE_0": 8},
        "thread_block_dims": (8, 1, 1),
        "block_grid_dims": (3, 1, 1),
        **_TWO_OUTPUTS,
    }
    staged, code = _stage(source, smem_budget=budget, **overrides)
    assert staged == (images is not None) and budgets == offered
    sizes = re.findall(r"alloc_smem\([\w.]+, (\d+)", code)
    assert [int(size) for size in sizes] == (images or [])


@pytest.mark.parametrize("pair", [("out", "wide"), ("wide", "x")])
def test_the_proof_declines_outputs_that_may_meet(pair: tuple[str, str]) -> None:
    source = _ROWS.format(store=_STORE + "\n        " + _WIDE_STORE)
    apart = _APART - {frozenset(pair)}
    staged, code = _stage(source, proven_disjoint_tensor_pairs=apart, **_TWO_OUTPUTS)
    assert not staged
    assert "alloc_smem" not in code


def test_the_proof_declines_one_output_that_reads_another() -> None:
    # The second store would read ``out`` ahead of its flush.
    load = "(out.iterator + cutlass.Int32(indices_0) * 2).load()"
    source = _ROWS.format(
        store=_STORE + "\n        " + _WIDE_STORE.replace("value", load)
    )
    assert not _stage(source, proven_disjoint_tensor_pairs=_APART, **_TWO_OUTPUTS)[0]


def test_the_proof_guards_tiles_past_the_end() -> None:
    # 22 rows in tiles of 4: the sixth CTA's last two rows are masked off.
    masked = f"mask_0 = indices_0 < 22\n        if mask_0:\n            {_STORE}"
    staged, code = _stage(_ROWS.format(store=masked))
    assert staged
    assert "_cta_stage_full_2 = cutlass.Int32(tile_offset_0) * 1 < 19" in code
    assert code.count("if _cta_stage_full_2:") == 2
    assert "(out.iterator + cutlass.Int32(indices_0)" in code


# ---------------------------------------------------------------------------
# The image's gaps over the shared-memory banks
# ---------------------------------------------------------------------------


def test_an_eight_slot_window_stages_into_a_gapped_image() -> None:
    # Rows of eight bf16, one packet: the 32 threads' rows of one lane are
    # 128 bytes apart, every one on the same bank.  A gap of a packet behind
    # each thread's eight rows (64 elements) leaves four threads to a bank.
    config = register_tile_config(threads=32, window_block=8)
    code = _code(sliding_windows, (_windows(2, 32, 16), 8, 4), config)
    assert "= cute.arch.alloc_smem(cutlass.BFloat16, 2296, alignment=16)" in code
    assert (
        "- _cta_stage_base) + cutlass.Int32(1 * cutlass.Int32("
        "cute.arch.thread_idx()[0])) * 8).store(" in code
    )
    assert "// cutlass.Uint32(8)) * 1) * 8" in code
    # Nine slots (rows of 18 bytes) keep the span's layout: no gap of one
    # to three packets lowers their conflicts.
    plain = _code(
        sliding_windows,
        (_windows(2, 32, 16), 9, 4),
        _TILE | {"block_sizes": [256, 16], "num_threads": [32, 1]},
    )
    assert "= cute.arch.alloc_smem(cutlass.BFloat16, 2304, alignment=16)" in plain
    assert "// cutlass.Uint32(" not in plain


class _Memory:
    """Elements by offset, each written once."""

    def __init__(self, size: int | None = None) -> None:
        self.cells: dict[int, object] = {}
        self.size = size

    def write(self, offset: int, value: object) -> None:
        assert offset not in self.cells, f"element {offset} written twice"
        assert self.size is None or 0 <= offset < self.size, offset
        self.cells[offset] = value


class _Pointer:
    def __init__(self, memory: _Memory, offset: int = 0) -> None:
        self.memory = memory
        self.offset = offset

    def __add__(self, offset: int) -> _Pointer:
        return _Pointer(self.memory, self.offset + int(offset))

    def store(self, value: object) -> None:
        self.memory.write(self.offset, value)


def _run_block(
    code: str, threads: tuple[int, int, int], block: int, strides: tuple[int, ...]
) -> tuple[dict[int, object], list[list[int]]]:
    """Run a kernel body for every thread of block ``block``, the code up
    to its barrier for all of them first: the elements of ``out`` it writes
    and, per execution of a shared-memory store by a warp, the 4-byte words
    it goes to (bf16 elements)."""
    out = _Memory()
    images: list[_Memory] = []
    stores: dict[tuple[int, int], list[int]] = {}

    def run(source: str, spaces: list[dict[str, Any]]) -> None:
        for thread, space in enumerate(spaces):
            index = (
                thread % threads[0],
                thread // threads[0] % threads[1],
                thread // (threads[0] * threads[1]),
            )
            counter = iter(range(1 << 20))

            class Image(_Pointer):
                def store(
                    self,
                    value: object,
                    warp: int = thread // 32,
                    counter: Iterator[int] = counter,
                ) -> None:
                    stores.setdefault((next(counter), warp), []).append(
                        self.offset // 2
                    )
                    super().store(value)

                def __add__(self, offset: int) -> _Pointer:
                    return Image(self.memory, self.offset + int(offset))

            def alloc(dtype: object, size: int, alignment: int) -> _Pointer:
                if not images:
                    images.append(_Memory(size))
                assert images[0].size == size and alignment == 16
                return Image(images[0])

            def load(pointer: _Pointer, width: int) -> list[object]:
                return [pointer.memory.cells[pointer.offset + i] for i in range(width)]

            def store(pointer: _Pointer, packet: list[object]) -> None:
                assert pointer.offset % len(packet) == 0
                for i, value in enumerate(packet):
                    pointer.memory.write(pointer.offset + i, value)

            arch = SimpleNamespace(
                block_idx=lambda: (block, 0, 0),
                thread_idx=lambda index=index: index,
                alloc_smem=alloc,
                load=load,
                store=store,
            )
            identity = SimpleNamespace(
                Int32=int,
                Uint32=int,
                BFloat16=lambda value: value,
                Uint16=SimpleNamespace(mlir_type=None),
                range_constexpr=range,
            )
            space.update(
                cutlass=identity,
                cute=SimpleNamespace(arch=arch),
                ir=SimpleNamespace(
                    VectorType=SimpleNamespace(get=lambda shape, kind: shape[0])
                ),
                out=SimpleNamespace(
                    iterator=_Pointer(out),
                    layout=SimpleNamespace(stride=strides),
                ),
            )
            exec(source, space)

    spaces: list[dict[str, Any]] = [{} for _ in range(math.prod(threads))]
    first, barrier, flush = code.partition("cute.arch.sync_threads()\n")
    run(first, spaces)
    if barrier:
        run(flush, spaces)
    return out.cells, list(stores.values())


def _most_words_per_bank(stores: list[list[int]]) -> int:
    """The most distinct words a warp instruction sends to one of the 32
    banks of shared memory."""
    return max(
        max(Counter(word % 32 for word in set(words)).values()) for words in stores
    )


# A layout change's block: rows of ``{cols}`` bf16 elements stored down the
# columns.  ``{packet}`` rows per thread and trip of the token lane, the packet
# threads on thread x, heads on thread y, tokens on thread z and as lanes;
# each element holds its own offset.
_COLUMNS = """
    pid_h = cutlass.Int32(cute.arch.block_idx()[0]) % {head_blocks}
    pid_b = cutlass.Int32(cute.arch.block_idx()[0]) // {head_blocks}
    tile_h = pid_h * {heads}
    indices_1 = tile_h + cutlass.Int32(cute.arch.thread_idx()[1])
    lane_base_2 = cutlass.Int32(cute.arch.thread_idx()[0]) * {packet}
    for lane_3 in range({lanes}):
        indices_3 = cutlass.Int32(cute.arch.thread_idx()[2]) + cutlass.Int32(lane_3) * {token_threads}
        mask_3 = indices_3 < {cols}
        for vec_lane_2 in cutlass.range_constexpr({packet}):
            indices_2 = lane_base_2 + cutlass.Int32(vec_lane_2)
            value = cutlass.Int32(pid_b) * {batch} + cutlass.Int32(indices_1) * {head} + indices_2 * {cols} + indices_3
            if mask_3:
                (out.iterator + cutlass.Int32(pid_b) * cutlass.Int32(out.layout.stride[0]) + cutlass.Int32(indices_1) * cutlass.Int32(out.layout.stride[1]) + cutlass.Int32(indices_2) * cutlass.Int32(out.layout.stride[2]) + cutlass.Int32(indices_3) * cutlass.Int32(out.layout.stride[3])).store(cutlass.BFloat16(value))
"""


def _columns(
    *,
    packet: int,
    packet_threads: int,
    heads: int,
    token_threads: int,
    cols: int = 56,
    all_heads: int = 16,
    **overrides: Any,
) -> tuple[bool, str, str, tuple[int, int, int], tuple[int, ...]]:
    """``stage_cta_stores`` over ``_COLUMNS`` for ``[2, all_heads, rows,
    cols]`` with ``rows = packet * packet_threads`` and a token tile of the
    smallest power of two that holds ``cols``: whether it staged, the body
    before and after, the launch's threads and the strides."""
    rows = packet * packet_threads
    tile = 1 << (cols - 1).bit_length()
    strides = (all_heads * rows * cols, rows * cols, cols, 1)
    source = textwrap.dedent(
        _COLUMNS.format(
            head_blocks=all_heads // heads,
            heads=heads,
            packet=packet,
            lanes=tile // token_threads,
            token_threads=token_threads,
            cols=cols,
            batch=strides[0],
            head=strides[1],
        )
    )
    threads = (packet_threads, heads, token_threads)
    staged, code = _stage(
        source,
        tensors={"out": torch.empty(2, all_heads, rows, cols, dtype=torch.bfloat16)},
        proven_disjoint_tensor_pairs=set(),
        proven_tensor_stride_values={
            ("out", dim): stride for dim, stride in enumerate(strides)
        },
        constexpr_values={},
        thread_block_dims=threads,
        block_grid_dims=(2 * all_heads // heads, 1, 1),
        **overrides,
    )
    return staged, source, code, threads, strides


def test_stores_a_warp_sends_to_one_bank_get_gaps() -> None:
    # Rows of 56 bf16 (28 words): the two packet threads' rows are 16 apart,
    # 448 words, and the two heads' 32 apart, so the four of them store into
    # one bank with each of their 64 stores.
    staged, source, code, threads, strides = _columns(
        packet=16, packet_threads=2, heads=2, token_threads=16
    )
    assert staged
    direct, _ = _run_block(source, threads, 3, strides)
    # A gap of one packet (8 elements) after every 16 rows (896 elements,
    # 112 packets): 3584 elements and three gaps.
    assert "alloc_smem(cutlass.BFloat16, 3608, alignment=16)" in code
    # ``(offset - lo) // 896`` of a store is its packet thread plus twice
    # its head: no division in the store.
    assert (
        "- _cta_stage_base_1) + cutlass.Int32(1 * cutlass.Int32("
        "cute.arch.thread_idx()[0]) + 2 * cutlass.Int32(cute.arch.thread_idx()[1]))"
        " * 8).store(" in code
    )
    assert code.count(").store(") == 1
    # The flush reads packet p of the span behind the gaps before it.
    assert code.count("cute.arch.load(_cta_stage_0 + ") == 7
    for first in range(0, 448, 64):
        assert (
            f"(_cta_stage_thread_2 + {first} + cutlass.Int32(cutlass.Uint32("
            f"_cta_stage_thread_2 + {first}) // cutlass.Uint32(112)) * 1) * 8"
        ) in code
    # The same elements with the same values, and now one word per bank.
    result, stores = _run_block(code, threads, 3, strides)
    assert result == direct and len(direct) == 2 * 32 * 56
    assert _most_words_per_bank(stores) == 1
    # Without the gaps the four rows of threads share every bank.
    held, _, plain, _, _ = _columns(
        packet=16,
        packet_threads=2,
        heads=2,
        token_threads=16,
        # The span fits, three more packets do not.
        smem_budget=3584 * 2 + 32,
    )
    assert held and "alloc_smem(cutlass.BFloat16, 3584, alignment=16)" in plain
    assert "// cutlass.Uint32(" not in plain
    result, stores = _run_block(plain, threads, 3, strides)
    assert result == direct
    assert _most_words_per_bank(stores) == 4


@pytest.mark.parametrize(
    ("layout", "image", "most"),
    [
        # 16-byte packets: four packet threads and two heads, eight rows of
        # threads a warp, each its own gap.
        ({"packet": 8, "packet_threads": 4, "heads": 2, "token_threads": 16}, 3640, 1),
        # Four heads: 16 rows of threads a warp on 8 gaps of 4 banks, two to
        # a bank where all 16 were.
        ({"packet": 8, "packet_threads": 4, "heads": 4, "token_threads": 16}, 7288, 2),
        # One head and a thread per token: the tokens of a warp cover 8
        # words, so one packet's gap leaves halves of two rows together and
        # two packets' does not.
        ({"packet": 16, "packet_threads": 2, "heads": 1, "token_threads": 64}, 1808, 1),
        # Rows of 64 elements (128 bytes): every row on one bank, 16 rows of
        # threads a warp, two to a bank behind the gaps.
        (
            {
                "packet": 4,
                "packet_threads": 8,
                "heads": 2,
                "token_threads": 16,
                "cols": 64,
            },
            4216,
            2,
        ),
    ],
)
def test_gapped_images_hold_the_blocks_elements(
    layout: dict[str, int], image: int, most: int
) -> None:
    staged, source, code, threads, strides = _columns(**layout)
    assert staged
    assert f"alloc_smem(cutlass.BFloat16, {image}, alignment=16)" in code
    for block in (0, 5):
        direct, _ = _run_block(source, threads, block, strides)
        result, stores = _run_block(code, threads, block, strides)
        assert result == direct
        assert _most_words_per_bank(stores) == most


def test_an_image_whose_stores_share_no_bank_keeps_its_layout() -> None:
    # The tokens on thread x: a warp's stores are 32 consecutive elements.
    source = textwrap.dedent(
        """
        base = cutlass.Int32(cute.arch.block_idx()[0]) * 8
        row = base + cutlass.Int32(cute.arch.thread_idx()[1])
        col = cutlass.Int32(cute.arch.thread_idx()[0])
        if col < 56:
            (out.iterator + row * cutlass.Int32(out.layout.stride[0]) + col * cutlass.Int32(out.layout.stride[1])).store(cutlass.BFloat16(row * 56 + col))
        """
    )
    staged, code = _stage(
        source,
        tensors={"out": torch.empty(64, 56, dtype=torch.bfloat16)},
        proven_disjoint_tensor_pairs=set(),
        proven_tensor_stride_values={("out", 0): 56, ("out", 1): 1},
        constexpr_values={},
        thread_block_dims=(64, 8, 1),
        block_grid_dims=(8, 1, 1),
    )
    assert staged
    assert "alloc_smem(cutlass.BFloat16, 448, alignment=16)" in code
    assert "(_cta_stage_thread_2 + 0) * 8" in code
    direct, _ = _run_block(source, (64, 8, 1), 2, (56, 1))
    result, stores = _run_block(code, (64, 8, 1), 2, (56, 1))
    assert result == direct
    assert _most_words_per_bank(stores) == 1


# Two packet threads whose lanes interleave: thread t's lane l holds rows
# ``(2 l + t) * 8`` to ``+ 7`` of the block's ``16 * lanes`` rows of 56 bf16.
_INTERLEAVED = """
    base = cutlass.Int32(cute.arch.block_idx()[0]) * {rows}
    col = cutlass.Int32(cute.arch.thread_idx()[1])
    for lane_2 in range({lanes}):
        {lane}
        for vec_lane_2 in cutlass.range_constexpr(8):
            row = base + (cutlass.Int32(lane_2) * 2 + {thread}) * 8 + cutlass.Int32(vec_lane_2)
            if col < 56:
                (out.iterator + row * cutlass.Int32(out.layout.stride[0]) + col * cutlass.Int32(out.layout.stride[1])).store(cutlass.BFloat16(row * 56 + col))
"""
_THREAD_X = "cutlass.Int32(cute.arch.thread_idx()[0])"


def _interleaved(
    lane: str = "pass", thread: str = _THREAD_X, lanes: int = 2, **overrides: Any
) -> tuple[str, str]:
    """``stage_cta_stores`` over ``_INTERLEAVED`` on a 2 x 64 thread block:
    the body before and after."""
    source = textwrap.dedent(
        _INTERLEAVED.format(lane=lane, thread=thread, lanes=lanes, rows=16 * lanes)
    )
    staged, code = _stage(
        source,
        tensors={"out": torch.empty(64 * lanes, 56, dtype=torch.bfloat16)},
        proven_disjoint_tensor_pairs=set(),
        proven_tensor_stride_values={("out", 0): 56, ("out", 1): 1},
        constexpr_values={},
        thread_block_dims=(2, 64, 1),
        block_grid_dims=(4, 1, 1),
        **overrides,
    )
    assert staged
    return source, code


def test_the_gaps_follow_a_loop_variable() -> None:
    # Rows 8 apart share a bank: the two threads' rows of one lane.  The
    # group of a store is its thread plus twice its lane; the 16 columns of
    # a warp cover 8 words, so the gap is two packets.
    source, code = _interleaved()
    assert "alloc_smem(cutlass.BFloat16, 1840, alignment=16)" in code
    assert (
        f"+ cutlass.Int32(1 * {_THREAD_X} + 2 * cutlass.Int32(lane_2)) * 16).store("
        in code
    )
    assert "// cutlass.Uint32(56)) * 2) * 8" in code
    direct, _ = _run_block(source, (2, 64, 1), 3, (56, 1))
    result, stores = _run_block(code, (2, 64, 1), 3, (56, 1))
    assert result == direct and len(direct) == 32 * 56
    assert _most_words_per_bank(stores) == 1


# Each keeps the output's layout for the image, and its values.
@pytest.mark.parametrize(
    "case",
    [
        "no spelling",
        "rebound",
        "rebound in two trips",
        "rebound per thread",
        "rebound per block",
        "budget",
        "too many",
    ],
)
def test_the_gaps_fail_closed(case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    arguments: dict[str, Any] = {}
    lanes = 2
    if case == "no spelling":
        # The threads swap their rows in the second lane: the group of a
        # store is no integer combination of thread index and lane.
        arguments["thread"] = f"({_THREAD_X} + cutlass.Int32(lane_2)) % 2"
    elif case == "rebound":
        # The lane's variable assigned again before the store (the lanes
        # run backwards): its name no longer holds the trip.
        arguments["lane"] = "lane_2 = 1 - lane_2"
    elif case == "rebound in two trips":
        # Three lanes, the last two swapped: the variable holds its trip in
        # the first only, so no execution may count on it.
        lanes = 3
        arguments["lane"] = "if lane_2 > 0:\n            lane_2 = 3 - lane_2"
    elif case == "rebound per thread":
        # The variable assigned a value per thread (the same integers): no
        # loop value any more, and no comparison of it with one.
        arguments["lane"] = f"lane_2 = lane_2 + 0 * {_THREAD_X}"
    elif case == "rebound per block":
        # The variable holds its trip plus the block's first row, which the
        # thread's term takes off again: the same rows, but the name is the
        # trip in the first block only.
        arguments["lane"] = "lane_2 = lane_2 + base"
        arguments["thread"] = f"{_THREAD_X} - 2 * base"
    elif case == "budget":
        # The span fits; three gaps of even one packet (48 bytes) do not.
        arguments["smem_budget"] = 1792 * 2 + 32
    else:
        monkeypatch.setattr(staged_stores, "_MAX_SPREAD_CELLS", 16 * 128 - 1)
    source, code = _interleaved(lanes=lanes, **arguments)
    elements = 16 * lanes * 56
    assert f"alloc_smem(cutlass.BFloat16, {elements}, alignment=16)" in code
    assert "// cutlass.Uint32(" not in code
    direct, _ = _run_block(source, (2, 64, 1), 1, (56, 1))
    result, stores = _run_block(code, (2, 64, 1), 1, (56, 1))
    assert result == direct and len(direct) == elements
    assert _most_words_per_bank(stores) == 2


def test_no_gaps_where_none_lowers_the_conflicts() -> None:
    # Rows of 9 bf16 (18 bytes), eight rows per thread: the eight threads of
    # thread x are 36 words apart, four banks, and the four rows of threads
    # behind them 288 words, on the same banks.  A gap of 4, 8 or 16 banks
    # behind each row of threads moves it onto banks its neighbours along
    # thread x hold: four words to a bank whatever the gap, so none is
    # taken, though each has a spelling (the thread's index on axis 1).
    source = textwrap.dedent(
        """
        base = cutlass.Int32(cute.arch.block_idx()[0]) * 256
        row = base + cutlass.Int32(cute.arch.thread_idx()[1]) * 64 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
        for lane_0 in cutlass.range_constexpr(8):
            for lane_1 in cutlass.range_constexpr(9):
                (out.iterator + (row + lane_0) * cutlass.Int32(out.layout.stride[0]) + lane_1 * cutlass.Int32(out.layout.stride[1])).store(cutlass.BFloat16((row + lane_0) * 9 + lane_1))
        """
    )
    staged, code = _stage(
        source,
        tensors={"out": torch.empty(512, 9, dtype=torch.bfloat16)},
        proven_disjoint_tensor_pairs=set(),
        proven_tensor_stride_values={("out", 0): 9, ("out", 1): 1},
        constexpr_values={},
        thread_block_dims=(8, 4, 1),
        block_grid_dims=(2, 1, 1),
    )
    assert staged
    assert "alloc_smem(cutlass.BFloat16, 2304, alignment=16)" in code
    assert "// cutlass.Uint32(" not in code
    direct, _ = _run_block(source, (8, 4, 1), 1, (9, 1))
    result, stores = _run_block(code, (8, 4, 1), 1, (9, 1))
    assert result == direct and len(direct) == 2304
    assert _most_words_per_bank(stores) == 4


def test_fp32_images_get_gaps_of_four_element_packets() -> None:
    # Rows of 28 fp32 (28 words), eight rows per thread on four threads of
    # thread x: 224 words apart, all on one bank.  The eight columns of a
    # warp cover eight words, so the gap is two packets.
    source = textwrap.dedent(
        """
        base = cutlass.Int32(cute.arch.block_idx()[0]) * 32
        col = cutlass.Int32(cute.arch.thread_idx()[1])
        for lane_0 in cutlass.range_constexpr(8):
            row = base + cutlass.Int32(cute.arch.thread_idx()[0]) * 8 + lane_0
            if col < 28:
                (out.iterator + row * cutlass.Int32(out.layout.stride[0]) + col * cutlass.Int32(out.layout.stride[1])).store(cutlass.Float32(row * 28 + col))
        """
    )
    staged, code = _stage(
        source,
        tensors={"out": torch.empty(64, 28, dtype=torch.float32)},
        proven_disjoint_tensor_pairs=set(),
        proven_tensor_stride_values={("out", 0): 28, ("out", 1): 1},
        constexpr_values={},
        thread_block_dims=(4, 32, 1),
        block_grid_dims=(2, 1, 1),
        dtype_str=lambda dtype: "cutlass.Float32",
    )
    assert staged
    # 896 elements and a gap of two packets (8 elements) after every 8 rows.
    assert "alloc_smem(cutlass.Float32, 920, alignment=16)" in code
    assert f"+ cutlass.Int32(1 * {_THREAD_X}) * 8).store(" in code
    assert "// cutlass.Uint32(56)) * 2) * 4" in code


def test_two_rows_of_wide_stores_take_a_gap_of_four_packets() -> None:
    # Rows of 28 fp32 (28 words), two threads of eight rows each on thread x
    # and 16 columns a warp: 16 words of columns, which only a gap of four
    # packets (16 banks) moves clear of the other thread's.
    source = textwrap.dedent(
        """
        base = cutlass.Int32(cute.arch.block_idx()[0]) * 16
        col = cutlass.Int32(cute.arch.thread_idx()[1])
        for lane_0 in cutlass.range_constexpr(8):
            row = base + cutlass.Int32(cute.arch.thread_idx()[0]) * 8 + lane_0
            if col < 28:
                (out.iterator + row * cutlass.Int32(out.layout.stride[0]) + col * cutlass.Int32(out.layout.stride[1])).store(cutlass.Float32(row * 28 + col))
        """
    )
    staged, code = _stage(
        source,
        tensors={"out": torch.empty(64, 28, dtype=torch.float32)},
        proven_disjoint_tensor_pairs=set(),
        proven_tensor_stride_values={("out", 0): 28, ("out", 1): 1},
        constexpr_values={},
        thread_block_dims=(2, 32, 1),
        block_grid_dims=(4, 1, 1),
        dtype_str=lambda dtype: "cutlass.Float32",
    )
    assert staged
    assert "alloc_smem(cutlass.Float32, 464, alignment=16)" in code
    assert f"+ cutlass.Int32(1 * {_THREAD_X}) * 16).store(" in code
    assert "// cutlass.Uint32(56)) * 4) * 4" in code


# ---------------------------------------------------------------------------
# The search surface and the seeds
# ---------------------------------------------------------------------------


@helion.kernel(backend="cute", static_shapes=True)
def _transposed_copy(x: torch.Tensor) -> torch.Tensor:
    rows, columns = x.shape
    out = torch.empty([columns, rows], dtype=x.dtype, device=x.device)
    for tile_c, tile_r in hl.tile([columns, rows]):
        out[tile_c, tile_r] = x[tile_r, tile_c].T
    return out


def _spec(kernel: Kernel[Any], args: tuple[object, ...], **settings: object) -> Any:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        return _bound(kernel, args, **settings).config_spec


def test_the_knobs_are_offered_on_the_kernels_structure() -> None:
    specs = [
        _spec(sliding_windows, (_windows(*shape), window, pad))
        for shape, window, pad in (
            ((2, 8, 16), 3, 1),
            ((32, 512, 384), 9, 4),
            # Extents no register tile fits.
            ((3, 7, 5), 3, 1),
        )
    ]
    for spec in specs:
        assert spec.cute_lane_gather_store_sites
        fields = spec._flat_fields()
        assert "cute_staged_store" in fields
        assert fields["cute_vloop_sink"].search_choices == (False, True)
        assert fields["cute_lane_unroll"].search_choices == (1, 2, 4, 8, 16)
    # The search space does not follow the extents.
    assert len({repr(spec.structural_fingerprint()) for spec in specs}) == 1


@pytest.mark.parametrize(
    ("kernel", "args", "settings"),
    [
        # No flattened gather stored along another tile.
        (_transposed_copy, (torch.empty(64, 48, dtype=torch.bfloat16),), {}),
        # Dynamic shapes: no static launch grid, so the proof never holds.
        (sliding_windows, (_windows(), 3, 1), {"static_shapes": False}),
        # Element types without a 16-byte packet: nothing to flush or load.
        (sliding_windows, (torch.empty(2, 8, 16, dtype=torch.float64), 3, 1), {}),
        (sliding_windows, (torch.empty(2, 8, 16, dtype=torch.uint8), 3, 1), {}),
    ],
    ids=["no_gather", "dynamic_shapes", "fp64", "uint8"],
)
def test_the_knobs_are_not_offered_where_they_cannot_apply(
    kernel: Kernel[Any], args: tuple[object, ...], settings: dict[str, object]
) -> None:
    spec = _spec(kernel, args, **settings)
    assert not spec.cute_lane_gather_store_sites
    fields = spec._flat_fields()
    assert "cute_staged_store" not in fields
    # Nor are the packet loads, which are slower without the staged store.
    assert fields["cute_vloop_sink"].search_choices == (False,)
    # The lane unroll follows the gather itself, a guarded-lane site at
    # every shape and dtype: its element loads can be issued first.
    assert fields["cute_lane_unroll"].search_choices == (
        (1,) if kernel is _transposed_copy else (1, 2, 4, 8, 16)
    )
    default = spec.default_config().config
    with pytest.raises(exc.InvalidConfig, match="cute_staged_store requires"):
        spec.normalize(default | {"cute_staged_store": True})
    # The knob-off spelling of a config tuned elsewhere is dropped.
    explicit = default | {"cute_staged_store": False}
    spec.normalize(explicit)
    assert "cute_staged_store" not in explicit


def test_the_register_tile_is_seeded_only_with_the_staged_store() -> None:
    spec = _spec(sliding_windows, (_windows(32, 512, 384), 9, 4))
    seeds = [seed.config for seed in spec.compiler_seed_configs]
    tiles = [seed for seed in seeds if seed.get("cute_vloop_sink")]
    assert [(seed["block_sizes"], seed["num_threads"]) for seed in tiles] == [
        ([512, 16], [64, 1]),
        ([1024, 16], [128, 1]),
    ]
    for seed in tiles:
        assert seed["cute_vector_widths"] == [8, 1]
        assert seed["cute_lane_unroll"] == 16
        assert seed["cute_proven_bounds"] is True
        # Packet loads with scattered scalar stores are the slowest layout
        # of this kernel: never planted without the staged store.
        assert seed["cute_staged_store"] is True
    # The seed renders what it promises: 9 packet loads kept, every store
    # staged, no test of a partial tile.
    code = _code(sliding_windows, (_windows(32, 512, 384), 9, 4), tiles[0])
    assert code.count("_cute_load_v16b_if(flat.iterator") == 16
    assert _direct_stores(code) == 0
    assert "_cta_stage_full" not in code


@helion.kernel(backend="cute", static_shapes=True)
def _windows_cast_into(
    flat: torch.Tensor, out: torch.Tensor, channels: int
) -> torch.Tensor:
    """Unmasked windows of ``flat`` converted to ``out``'s element type."""
    channels = hl.specialize(channels)
    n, window = out.shape
    for tile_n, tile_k in hl.tile([n, window]):
        offset = tile_n.index[:, None] + channels * tile_k.index[None, :]
        out[tile_n, tile_k] = flat[offset].to(out.dtype)
    return out


@pytest.mark.parametrize(
    ("gathered", "stored", "offered"),
    [
        (torch.int16, torch.bfloat16, True),
        # Packet loads have no one-byte form, the staged store no 8-byte one.
        (torch.int8, torch.bfloat16, False),
        (torch.bfloat16, torch.float64, False),
    ],
    ids=["int16_to_bf16", "int8_to_bf16", "bf16_to_fp64"],
)
def test_the_knobs_need_packets_of_both_element_types(
    gathered: torch.dtype, stored: torch.dtype, offered: bool
) -> None:
    args = (torch.empty(1024, dtype=gathered), torch.empty(256, 3, dtype=stored), 16)
    spec = _spec(_windows_cast_into, args)
    assert spec.cute_lane_gather_store_sites is offered
    assert ("cute_staged_store" in spec._flat_fields()) is offered


def _register_tiles(spec: Any) -> list[dict[str, object]]:
    return [
        dict(seed.config)
        for seed in spec.compiler_seed_configs
        if seed.config.get("cute_vloop_sink") or seed.config.get("cute_staged_store")
    ]


@pytest.mark.parametrize(
    ("dtype", "vec"),
    [(torch.float16, 8), (torch.float32, 4), (torch.int16, 8), (torch.int32, 4)],
)
def test_a_register_tile_seed_stages_and_loads_packets(
    dtype: torch.dtype, vec: int
) -> None:
    """Each element type with a 16-byte packet (bf16 is rendered above): the
    seeds are planted, and what they promise is what renders."""
    args = (torch.empty(4, 32, 32, dtype=dtype), 3, 1)
    tiles = _register_tiles(_spec(sliding_windows, args))
    assert [(seed["block_sizes"], seed["num_threads"]) for seed in tiles] == [
        ([vec * 64, 4], [64, 1]),
        ([vec * 128, 4], [128, 1]),
    ]
    assert all(seed["cute_staged_store"] is True for seed in tiles)
    code = _code(sliding_windows, args, tiles[0])
    assert code.count("_cute_load_v16b_if(flat.iterator") == 4
    assert _direct_stores(code) == 0
    assert code.count("- _cta_stage_base)).store(") == 3


@pytest.mark.usefixtures("seeds_by_structure")
@pytest.mark.parametrize(
    ("dtype", "vec"), [(torch.float32, 4), (torch.bfloat16, 8)], ids=["fp32", "bf16"]
)
def test_a_register_tile_seed_of_a_two_slot_window_stages_too(
    dtype: torch.dtype, vec: int
) -> None:
    """Two slots are also the two components of an output element, which a
    tile covering them stores as one packet per thread, with an element load
    per lane and slot (``test_cute_component_packets.py``).  The seed's
    ``cute_vloop_sink`` keeps the slots for the sink, so it renders what it
    promises here as well: a packet load per slot into the staged image."""
    args = (torch.empty(3, 40, 16, dtype=dtype), 2, 1)
    tiles = _register_tiles(_spec(sliding_windows, args))
    assert [(seed["block_sizes"], seed["num_threads"]) for seed in tiles] == [
        ([vec * 64, 2], [64, 1]),
        ([vec * 128, 2], [128, 1]),
    ]
    code = _code(sliding_windows, args, tiles[0])
    assert code.count("_cute_load_v16b_if(flat.iterator") == 2
    assert ".load()" not in code
    assert "_tile_store_vals" not in code
    assert code.count("- _cta_stage_base)).store(") == 2
    assert code.count("cute.arch.sync_threads()") == 1


@pytest.mark.usefixtures("seeds_by_structure")
@pytest.mark.parametrize(
    ("args", "settings"),
    [
        # Dynamic extents, too few elements for a 64-thread tile, and a
        # sequence width the packets cannot follow (12 channels).
        ((_windows(32, 512, 384), 9, 4), {"static_shapes": False}),
        ((_windows(2, 8, 16), 3, 1), {}),
        ((_windows(32, 512, 12), 9, 4), {}),
        # One-byte elements, which neither the packet loads nor the staged
        # store take, and a one-slot window, whose stores are contiguous
        # along the gathered tile already.
        ((torch.empty(32, 512, 384, dtype=torch.uint8), 9, 4), {}),
        ((torch.empty(32, 512, 384, dtype=torch.bool), 9, 4), {}),
        ((_windows(32, 512, 384), 1, 0), {}),
        # An output of 2**31 + 16 elements: the staged store's proof holds
        # every index to 32 bits.
        ((_windows(1, 14913081, 16), 9, 4), {}),
    ],
    ids=[
        "dynamic_shapes",
        "small_extent",
        "row_not_a_multiple",
        "uint8",
        "bool",
        "one_slot_window",
        "output_past_32_bits",
    ],
)
def test_no_register_tile_is_seeded_where_its_packets_are_unproved(
    args: tuple[object, ...], settings: dict[str, object]
) -> None:
    assert not _register_tiles(_spec(sliding_windows, args, **settings))


# Unmasked windows of 4096 flat bf16 elements, three slots 1024 elements
# apart, into ``[1024, 3]``: a kernel both register tiles fit.
_FLAT = 4096
_OUT = (1024, 3)
_CHANNELS = 1024


@helion.kernel(backend="cute", static_shapes=True)
def _windows_and_row_into(
    flat: torch.Tensor, out: torch.Tensor, row: torch.Tensor, channels: int
) -> torch.Tensor:
    """``_windows_cast_into`` plus a copy of ``flat``'s first elements: a
    second tensor written by a store along the gathered tile alone."""
    channels = hl.specialize(channels)
    n, window = out.shape
    for tile_n, tile_k in hl.tile([n, window]):
        offset = tile_n.index[:, None] + channels * tile_k.index[None, :]
        out[tile_n, tile_k] = flat[offset]
        row[tile_n] = flat[tile_n]
    return out


def test_no_register_tile_is_seeded_for_a_kernel_with_a_second_output() -> None:
    """The staged store declines this kernel, whose second output is stored in
    packets already, and the register tile without it is the layout's slowest
    form: the seed asks for one output, although only one store is along the
    gather's lane tile."""
    flat = torch.empty(_FLAT, dtype=torch.bfloat16)
    out = torch.empty(_OUT, dtype=torch.bfloat16)
    row = torch.empty(_OUT[0], dtype=torch.bfloat16)
    spec = _spec(_windows_and_row_into, (flat, out, row, _CHANNELS))
    assert spec.cute_lane_gather_store_sites
    assert not _register_tiles(spec)
    assert len(_register_tiles(_spec(_windows_cast_into, (flat, out, _CHANNELS)))) == 2


@helion.kernel(backend="cute", static_shapes=True)
def _sum_of_two_windows_into(
    first: torch.Tensor, second: torch.Tensor, out: torch.Tensor, channels: int
) -> torch.Tensor:
    """The sum of the unmasked windows of two flat tensors: two gathers
    along the lane tile."""
    channels = hl.specialize(channels)
    n, window = out.shape
    for tile_n, tile_k in hl.tile([n, window]):
        offset = tile_n.index[:, None] + channels * tile_k.index[None, :]
        out[tile_n, tile_k] = first[offset] + second[offset]
    return out


def test_the_register_tile_needs_the_packets_of_every_gather() -> None:
    """The seed proves each gather's packets, not the first one's alone: a
    second gathered tensor whose base is 6 bytes into its storage, or whose
    elements are not the output's size, has no such packets, so the kernel
    gets no register tile."""
    first = torch.empty(_FLAT, dtype=torch.bfloat16)
    buffer = torch.empty(_FLAT + 16, dtype=torch.bfloat16)
    out = torch.empty(_OUT, dtype=torch.bfloat16)
    aligned = (first, buffer[8 : 8 + _FLAT], out, _CHANNELS)
    tiles = _register_tiles(_spec(_sum_of_two_windows_into, aligned))
    assert [seed["num_threads"] for seed in tiles] == [[64, 1], [128, 1]]
    code = _code(_sum_of_two_windows_into, aligned, tiles[0])
    assert "_cta_stage" in code
    assert ".load()" not in code
    unaligned = (first, buffer[3 : 3 + _FLAT], out, _CHANNELS)
    assert not _register_tiles(_spec(_sum_of_two_windows_into, unaligned))
    wider = (first, torch.empty(_FLAT, dtype=torch.int32), out, _CHANNELS)
    assert not _register_tiles(_spec(_sum_of_two_windows_into, wider))


def test_the_register_tile_needs_every_tensor_below_the_index_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The proof's index limit holds for each tensor: with it lowered to the
    gathered tensor's 4096 elements, above the output's 3072, the seed is
    gone (the 2**31-element output is a case above)."""
    flat = torch.empty(_FLAT, dtype=torch.bfloat16)
    args = (flat, torch.empty(_OUT, dtype=torch.bfloat16), _CHANNELS)
    assert len(_register_tiles(_spec(_windows_cast_into, args))) == 2
    monkeypatch.setattr(heuristics, "INDEX_LIMIT", _FLAT)
    assert not _register_tiles(_spec(_windows_cast_into, args))


def test_the_register_tile_is_seeded_within_the_shared_memory_budget() -> None:
    # 32 slots of bf16 are 64 bytes per element of the gathered tile: 512
    # elements (64 threads) fill 32 KiB of the 48 KiB budget, 1024 would not
    # fit.
    spec = _spec(sliding_windows, (_windows(32, 512, 384), 32, 16))
    assert [
        (seed["block_sizes"], seed["num_threads"]) for seed in _register_tiles(spec)
    ] == [([512, 32], [64, 1])]


@pytest.mark.parametrize(
    ("out_offset", "overlaps", "seeded"),
    [
        # The caller's output 16 bytes into its buffer, 6 bytes in (no packet
        # may start a tile there), and over the input's first elements (not
        # proven apart from the loads, so the stores cannot wait).
        (8, False, True),
        (3, False, False),
        (8, True, False),
    ],
    ids=["aligned", "unaligned", "input_elements"],
)
def test_an_output_argument_is_seeded_where_it_stages(
    out_offset: int, overlaps: bool, seeded: bool
) -> None:
    elements, window = 1024, 9
    buffer = torch.empty(elements * (window + 1) + 16, dtype=torch.bfloat16)
    flat = (
        buffer[elements * window : elements * (window + 1)]
        if overlaps
        else torch.empty(elements, dtype=torch.bfloat16)
    )
    out = buffer[out_offset : out_offset + elements * window].view(elements, window)
    args = (flat, out, 4, 16, 4)
    tiles = _register_tiles(_spec(sliding_windows_into, args))
    assert [(seed["block_sizes"], seed["num_threads"]) for seed in tiles] == (
        [([512, 16], [64, 1]), ([1024, 16], [128, 1])] if seeded else []
    )
    if seeded:
        code = _code(sliding_windows_into, args, tiles[0])
        assert code.count("_cute_load_v16b_if(flat.iterator") == 16
        assert _direct_stores(code) == 0


@pytest.mark.parametrize(
    "case",
    [
        "a hole in the span",
        "an element stored twice",
        "half a packet",
        "past the budget",
        "a span off a packet",
        "blocks half a packet apart",
        "an index past 32 bits",
        "a last span past 32 bits",
    ],
)
def test_the_layout_premises_decide_alone(case: str) -> None:
    """``span_layout``, which the proof and the seed of the batched layout
    change both ask: 16 bf16 elements of one span, in three blocks 16
    elements apart, pass; one premise broken at a time does not."""
    elements = np.arange(16)
    origins = [np.arange(3) * 16]
    passing = {"itemsize": 2, "smem_budget": 32}
    assert staged_stores.span_layout(elements, origins, [0, 47], **passing) == (0, 16)
    twice = np.arange(16)
    twice[1] = 0
    broken: dict[str, tuple[Any, Any, list[int], dict[str, int]]] = {
        "a hole in the span": (2 * elements, origins, [0, 47], passing),
        "an element stored twice": (twice, origins, [0, 47], passing),
        "half a packet": (np.arange(12), origins, [0, 47], passing),
        "past the budget": (
            elements,
            origins,
            [0, 47],
            {"itemsize": 2, "smem_budget": 31},
        ),
        "a span off a packet": (elements + 4, origins, [0, 47], passing),
        "blocks half a packet apart": (elements, [np.arange(3) * 4], [0, 47], passing),
        "an index past 32 bits": (elements, origins, [0, 2**31], passing),
        "a last span past 32 bits": (
            elements,
            [np.asarray([0, 2**31 - 16])],
            [0, 47],
            passing,
        ),
    }
    spans, starts, indexes, sizes = broken[case]
    assert staged_stores.span_layout(spans, starts, indexes, **sizes) is None
