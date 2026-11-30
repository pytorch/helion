"""The seed for rows masked along their contiguous axis
(``heuristics/cute_masked_row_packets.py``): the wide-row seed's CTA with
16-byte packets and one tile across the row, where it is planted and what it
renders."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics import cute_masked_row_packets
from helion._compiler.cute.autotune.heuristics.cute_masked_row_packets import (
    CuteMaskedRowPacketsHeuristic,
)
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, pytest.mark.cpu_render]


def _cat(first: torch.Tensor, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    # cat([first, x + bias], 1): every load is masked to its part of the row.
    rows, split = first.shape
    channels = split + x.size(1)
    out = torch.empty([rows, channels], dtype=first.dtype, device=first.device)
    for tile_r, tile_c in hl.tile([rows, channels]):
        c = tile_c.index
        head = c < split
        tail = c >= split
        cx = c - split
        passed = hl.load(first, [tile_r, tile_c], extra_mask=head[None, :])
        y = hl.load(x, [tile_r, cx], extra_mask=tail[None, :]).to(torch.float32)
        y = y + hl.load(bias, [cx], extra_mask=tail).to(torch.float32)
        merged = torch.where(head[None, :], passed.to(torch.float32), y)
        out[tile_r, tile_c] = merged.to(out.dtype)
    return out


def _cat_into(
    first: torch.Tensor, x: torch.Tensor, bias: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # ``_cat`` stored into an argument.
    rows, split = first.shape
    channels = split + x.size(1)
    for tile_r, tile_c in hl.tile([rows, channels]):
        c = tile_c.index
        head = c < split
        tail = c >= split
        cx = c - split
        passed = hl.load(first, [tile_r, tile_c], extra_mask=head[None, :])
        y = hl.load(x, [tile_r, cx], extra_mask=tail[None, :]).to(torch.float32)
        y = y + hl.load(bias, [cx], extra_mask=tail).to(torch.float32)
        merged = torch.where(head[None, :], passed.to(torch.float32), y)
        out[tile_r, tile_c] = merged.to(out.dtype)
    return out


def _cat_capped(
    first: torch.Tensor, x: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    # ``_cat`` with the row's block registered at a largest size of 32.
    rows, split = first.shape
    channels = split + x.size(1)
    out = torch.empty([rows, channels], dtype=first.dtype, device=first.device)
    block_r = hl.register_block_size(rows)
    block_c = hl.register_block_size(32)
    for tile_r, tile_c in hl.tile([rows, channels], block_size=[block_r, block_c]):
        c = tile_c.index
        head = c < split
        tail = c >= split
        cx = c - split
        passed = hl.load(first, [tile_r, tile_c], extra_mask=head[None, :])
        y = hl.load(x, [tile_r, cx], extra_mask=tail[None, :]).to(torch.float32)
        y = y + hl.load(bias, [cx], extra_mask=tail).to(torch.float32)
        merged = torch.where(head[None, :], passed.to(torch.float32), y)
        out[tile_r, tile_c] = merged.to(out.dtype)
    return out


def _cat_plain_bias(
    first: torch.Tensor, x: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    # ``_cat`` with a bias over the whole row, loaded without a mask.
    rows, split = first.shape
    channels = split + x.size(1)
    out = torch.empty([rows, channels], dtype=first.dtype, device=first.device)
    for tile_r, tile_c in hl.tile([rows, channels]):
        c = tile_c.index
        head = c < split
        tail = c >= split
        passed = hl.load(first, [tile_r, tile_c], extra_mask=head[None, :])
        y = hl.load(x, [tile_r, c - split], extra_mask=tail[None, :])
        merged = torch.where(head[None, :], passed, y).to(torch.float32)
        out[tile_r, tile_c] = (merged + bias[tile_c].to(torch.float32)).to(out.dtype)
    return out


def _cat_transposed(
    first: torch.Tensor, x: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # ``_cat`` stored as it is and transposed: the stores have no one layout.
    rows, split = first.shape
    channels = split + x.size(1)
    out = torch.empty([rows, channels], dtype=first.dtype, device=first.device)
    out_t = torch.empty([channels, rows], dtype=first.dtype, device=first.device)
    for tile_r, tile_c in hl.tile([rows, channels]):
        c = tile_c.index
        head = c < split
        tail = c >= split
        cx = c - split
        passed = hl.load(first, [tile_r, tile_c], extra_mask=head[None, :])
        y = hl.load(x, [tile_r, cx], extra_mask=tail[None, :]).to(torch.float32)
        y = y + hl.load(bias, [cx], extra_mask=tail).to(torch.float32)
        merged = torch.where(head[None, :], passed.to(torch.float32), y).to(out.dtype)
        out[tile_r, tile_c] = merged
        out_t[tile_c, tile_r] = merged.permute(1, 0)
    return out, out_t


def _cat3(a: torch.Tensor, b: torch.Tensor, c3: torch.Tensor) -> torch.Tensor:
    # cat([a, b, c3], 1): the middle part's mask is the ``&`` of two bounds.
    rows, end_a = a.shape
    end_b = end_a + b.size(1)
    out = torch.empty([rows, end_b + c3.size(1)], dtype=a.dtype, device=a.device)
    for tile_r, tile_c in hl.tile(out.shape):
        c = tile_c.index
        in_a = c < end_a
        in_b = (c >= end_a) & (c < end_b)
        in_c = c >= end_b
        va = hl.load(a, [tile_r, tile_c], extra_mask=in_a[None, :])
        vb = hl.load(b, [tile_r, c - end_a], extra_mask=in_b[None, :])
        vc = hl.load(c3, [tile_r, c - end_b], extra_mask=in_c[None, :])
        out[tile_r, tile_c] = torch.where(
            in_a[None, :], va, torch.where(in_b[None, :], vb, vc)
        )
    return out


def _cat_every_other(first: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # cat([first, x[:, ::2]], 1): the second part gathers along the row.
    rows, split = first.shape
    out = torch.empty([rows, split + x.size(1) // 2], dtype=x.dtype, device=x.device)
    for tile_r, tile_c in hl.tile(out.shape):
        c = tile_c.index
        head = c < split
        tail = c >= split
        passed = hl.load(first, [tile_r, tile_c], extra_mask=head[None, :])
        y = hl.load(x, [tile_r, (c - split) * 2], extra_mask=tail[None, :])
        out[tile_r, tile_c] = torch.where(head[None, :], passed, y)
    return out


def _cat_reversed_rows(first: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # cat([first, x.flip(0)], 1): the second part's row is a computed
    # coordinate, not the other tile.
    rows, split = first.shape
    out = torch.empty([rows, split + x.size(1)], dtype=x.dtype, device=x.device)
    for tile_r, tile_c in hl.tile(out.shape):
        c = tile_c.index
        head = c < split
        tail = c >= split
        passed = hl.load(first, [tile_r, tile_c], extra_mask=head[None, :])
        y = hl.load(x, [rows - 1 - tile_r.index, c - split], extra_mask=tail[None, :])
        out[tile_r, tile_c] = torch.where(head[None, :], passed, y)
    return out


def _kept_rows(x: torch.Tensor) -> torch.Tensor:
    # A mask of one value per row, a bound on the other tile's index: it
    # keeps or drops whole rows and is no part of a row.
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile(x.shape):
        keep = tile_r.index < 96
        kept = hl.load(x, [tile_r, tile_c], extra_mask=keep[:, None])
        out[tile_r, tile_c] = kept * 2
    return out


def _first_tile_only(first: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # The loads of a concatenation of 24 + 24 columns under a test of a
    # tile's begin: a graph of their own, whose lanes load one by one.
    out = torch.zeros_like(first)
    for tile_r, tile_c in hl.tile(out.shape):
        if tile_r.begin == 0:
            c = tile_c.index
            head = c < 24
            tail = c >= 24
            passed = hl.load(first, [tile_r, tile_c], extra_mask=head[None, :])
            y = hl.load(x, [tile_r, c - 24], extra_mask=tail[None, :])
            out[tile_r, tile_c] = torch.where(head[None, :], passed, y)
    return out


def _wide_tile_only(first: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # ``_first_tile_only`` under a test of a block size, which codegen folds
    # away: a graph of its own where the lanes still load as packets.
    out = torch.zeros_like(first)
    for tile_r, tile_c in hl.tile(out.shape):
        if tile_c.block_size > 8:
            c = tile_c.index
            head = c < 24
            tail = c >= 24
            passed = hl.load(first, [tile_r, tile_c], extra_mask=head[None, :])
            y = hl.load(x, [tile_r, c - 24], extra_mask=tail[None, :])
            out[tile_r, tile_c] = torch.where(head[None, :], passed, y)
    return out


def _part_of_20(first: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # ``first`` below column 20 and ``x`` from it on, both 48 wide: column
    # 20 is inside a packet of 8.
    out = torch.empty_like(first)
    for tile_r, tile_c in hl.tile(out.shape):
        c = tile_c.index
        head = c < 20
        tail = c >= 20
        passed = hl.load(first, [tile_r, tile_c], extra_mask=head[None, :])
        y = hl.load(x, [tile_r, tile_c], extra_mask=tail[None, :])
        out[tile_r, tile_c] = torch.where(head[None, :], passed, y)
    return out


def _cat_at(first: torch.Tensor, x: torch.Tensor, split: int) -> torch.Tensor:
    # ``first`` below column ``split``, then ``x`` from its column 0 on: the
    # split is a kernel argument, a symbol where the others have 24.
    out = torch.empty_like(first)
    for tile_r, tile_c in hl.tile(out.shape):
        c = tile_c.index
        head = c < split
        tail = c >= split
        passed = hl.load(first, [tile_r, tile_c], extra_mask=head[None, :])
        y = hl.load(x, [tile_r, c - split], extra_mask=tail[None, :])
        out[tile_r, tile_c] = torch.where(head[None, :], passed, y)
    return out


def _shifted_by_20(first: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # ``first`` below column 24, then ``x`` from its column 4 on: the row's
    # packets begin 4 elements into the packets of ``x``.
    out = torch.empty_like(first)
    for tile_r, tile_c in hl.tile(out.shape):
        c = tile_c.index
        head = c < 24
        tail = c >= 24
        passed = hl.load(first, [tile_r, tile_c], extra_mask=head[None, :])
        y = hl.load(x, [tile_r, c - 20], extra_mask=tail[None, :])
        out[tile_r, tile_c] = torch.where(head[None, :], passed, y)
    return out


def _shifted_by_1_and_23(first: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # ``first`` below column 24, then ``x`` from its column 0 on, as the
    # kernels that get the seed, with the shift of 24 spelled as 1 and 23.
    out = torch.empty_like(first)
    for tile_r, tile_c in hl.tile(out.shape):
        c = tile_c.index
        head = c < 24
        tail = c >= 24
        passed = hl.load(first, [tile_r, tile_c], extra_mask=head[None, :])
        y = hl.load(x, [tile_r, (c - 1) - 23], extra_mask=tail[None, :])
        out[tile_r, tile_c] = torch.where(head[None, :], passed, y)
    return out


def _stored_then_loaded(x: torch.Tensor, scratch: torch.Tensor) -> torch.Tensor:
    # The columns below 24 doubled into ``scratch`` and loaded back from it:
    # the second load follows a store, into its own tensor.
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile(out.shape):
        head = tile_c.index < 24
        doubled = hl.load(x, [tile_r, tile_c], extra_mask=head[None, :]) * 2
        scratch[tile_r, tile_c] = doubled
        out[tile_r, tile_c] = hl.load(
            scratch, [tile_r, tile_c], extra_mask=head[None, :]
        )
    return out


def _printed_between_loads(first: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # ``first`` below column 24 and ``x`` from it on, as the kernels that get
    # the seed, with a print of the first part ahead of the second load.
    rows, split = first.shape
    out = torch.empty([rows, split + x.size(1)], dtype=x.dtype, device=x.device)
    for tile_r, tile_c in hl.tile(out.shape):
        c = tile_c.index
        head = c < split
        tail = c >= split
        passed = hl.load(first, [tile_r, tile_c], extra_mask=head[None, :])
        hl.device_print("head", passed)
        y = hl.load(x, [tile_r, c - split], extra_mask=tail[None, :])
        out[tile_r, tile_c] = torch.where(head[None, :], passed, y)
    return out


def _gelu_between_loads(first: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # The exact GELU of ``first`` below column 24 and ``x`` from it on: the
    # second load follows the GELU.
    rows, split = first.shape
    out = torch.empty([rows, split + x.size(1)], dtype=x.dtype, device=x.device)
    for tile_r, tile_c in hl.tile(out.shape):
        c = tile_c.index
        head = c < split
        tail = c >= split
        passed = hl.load(first, [tile_r, tile_c], extra_mask=head[None, :])
        active = torch.nn.functional.gelu(passed.to(torch.float32))
        y = hl.load(x, [tile_r, c - split], extra_mask=tail[None, :])
        merged = torch.where(head[None, :], active, y.to(torch.float32))
        out[tile_r, tile_c] = merged.to(out.dtype)
    return out


def _gelu_behind_loads(first: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # ``_gelu_between_loads`` with the GELU behind both loads.
    rows, split = first.shape
    out = torch.empty([rows, split + x.size(1)], dtype=x.dtype, device=x.device)
    for tile_r, tile_c in hl.tile(out.shape):
        c = tile_c.index
        head = c < split
        tail = c >= split
        passed = hl.load(first, [tile_r, tile_c], extra_mask=head[None, :])
        y = hl.load(x, [tile_r, c - split], extra_mask=tail[None, :])
        active = torch.nn.functional.gelu(passed.to(torch.float32))
        merged = torch.where(head[None, :], active, y.to(torch.float32))
        out[tile_r, tile_c] = merged.to(out.dtype)
    return out


def _cat_plus_nothing(
    first: torch.Tensor, x: torch.Tensor, nothing: torch.Tensor
) -> torch.Tensor:
    # cat([first, x], 1) plus an operand without elements, which a valid
    # program loads under a mask that is never on.
    rows, split = first.shape
    channels = split + x.size(1)
    out = torch.empty([rows, channels], dtype=x.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([rows, channels]):
        c = tile_c.index
        head = c < split
        tail = c >= split
        never = c >= channels
        passed = hl.load(first, [tile_r, tile_c], extra_mask=head[None, :])
        y = hl.load(x, [tile_r, c - split], extra_mask=tail[None, :])
        extra = hl.load(nothing, [tile_c], extra_mask=never)
        out[tile_r, tile_c] = torch.where(head[None, :], passed, y) + extra
    return out


def _cat_view_of_bias(
    first: torch.Tensor, x: torch.Tensor, biases: torch.Tensor
) -> torch.Tensor:
    # ``_cat`` with a bias that the kernel's host code slices out of an
    # argument: a tensor that is no input of the kernel.
    rows, split = first.shape
    channels = split + x.size(1)
    bias = biases[: x.size(1)]
    out = torch.empty([rows, channels], dtype=first.dtype, device=first.device)
    for tile_r, tile_c in hl.tile([rows, channels]):
        c = tile_c.index
        head = c < split
        tail = c >= split
        cx = c - split
        passed = hl.load(first, [tile_r, tile_c], extra_mask=head[None, :])
        y = hl.load(x, [tile_r, cx], extra_mask=tail[None, :]).to(torch.float32)
        y = y + hl.load(bias, [cx], extra_mask=tail).to(torch.float32)
        merged = torch.where(head[None, :], passed.to(torch.float32), y)
        out[tile_r, tile_c] = merged.to(out.dtype)
    return out


_BOUND: dict[object, Any] = {}


def _bind(
    fn: Any,
    *shapes: tuple[int, ...] | int,
    dtypes: tuple[torch.dtype, ...] = (),
    static: bool = True,
) -> Any:
    """``fn`` bound once per module on tensors of ``shapes``: bf16 ones, or
    of ``dtypes``.  An integer among the shapes is passed as it is."""
    key = (fn, shapes, dtypes, static)
    if key not in _BOUND:
        kernel = helion.kernel(
            fn, backend="cute", static_shapes=static, autotune_effort="none"
        )
        arguments = tuple(
            shape if isinstance(shape, int) else torch.empty(shape, dtype=dtype)
            for shape, dtype in zip(
                shapes, dtypes or (torch.bfloat16,) * len(shapes), strict=True
            )
        )
        _BOUND[key] = cpu_bind(kernel, arguments)
    return _BOUND[key]


def _cat_shapes(split: int = 24, tail: int = 24) -> tuple[tuple[int, ...], ...]:
    """The arguments of ``_cat`` for parts of ``split`` and ``tail`` columns."""
    return (512, split), (512, tail), (tail,)


def _cat_bound(split: int = 24, tail: int = 24) -> Any:
    return _bind(_cat, *_cat_shapes(split, tail))


def _masked_row_seeds(bound: Any) -> list[dict[str, object]]:
    """The seeds of this family: the kernels of this module get no other
    seed under ``cute_uniform_lane_compares``."""
    return [
        seed.config
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("cute_uniform_lane_compares") is True
    ]


def _wide_row_seed(bound: Any) -> dict[str, object]:
    """The wide-row seed of ``CutePointwiseVecHeuristic``: the first seed
    with a CTAs-per-SM minimum of one."""
    return next(
        seed.config
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("cute_min_blocks_per_mp") == 1
    )


def test_a_concatenation_gets_the_wide_row_cta_with_16_byte_packets() -> None:
    """24 + 24 bf16 channels: the wide-row seed takes 32 of the 48 as two
    32-byte packets per row, on two lane threads.  This seed keeps its rows
    and lane threads, covers the row with one tile of 64 and loads 16-byte
    packets; it is the kernel's last seed and the one a search times first."""
    bound = _cat_bound()
    spec = bound.config_spec
    wide = _wide_row_seed(bound)
    assert wide["block_sizes"] == [128, 32]
    assert wide["num_threads"] == [128, 2]
    assert wide["cute_vector_widths"] == [1, 16]
    (seed,) = _masked_row_seeds(bound)
    assert seed == wide | {
        "block_sizes": [128, 64],
        "cute_vector_widths": [1, 8],
        "cute_guarded_lanes": True,
        "cute_uniform_lane_compares": True,
        "cute_proven_bounds": True,
    }
    assert spec.compiler_seed_configs[-1].config == seed
    assert [lead.config for lead in spec.autotuner_lead_seeds] == [seed]
    assert CuteMaskedRowPacketsHeuristic.name in spec.autotuner_heuristics
    # The seed is a config of the search space as it stands, and a search
    # finds it among the compiler's seeds as it transfers them.
    config = helion.Config.from_dict(seed)
    assert spec.normalized_config(config) == config
    generation = spec.create_config_generation()
    transferred = generation.transfer_seed(config)
    assert transferred is not None
    assert transferred[1] in [
        searched for _flat, searched in generation.seed_flat_config_pairs()
    ]
    # The kernel still runs untuned with its default, not with this seed.
    assert spec.default_config().config["cute_guarded_lanes"] is False


def test_the_seed_loads_every_part_in_predicated_packets() -> None:
    """The parts' bounds are multiples of the 16-byte packet and not of the
    32-byte one: the wide-row seed's lanes load one element at a time, this
    seed's one predicated packet per load, with no element loads left."""
    bound = _cat_bound()
    (seed,) = _masked_row_seeds(bound)
    code = bound.to_code(helion.Config.from_dict(seed))
    assert code.count("_cute_load_v16b_if(") == 3
    assert "cute.arch.load(" not in code
    assert "_BLOCK_SIZE_1 = 64" in code
    assert "block=(2, 128, 1)" in code
    wide = bound.to_code(helion.Config.from_dict(_wide_row_seed(bound)))
    assert "_cute_load_v" not in wide
    assert "cute.arch.load(" not in wide


def test_parts_of_whole_32_byte_packets_get_the_seed_too() -> None:
    """64 + 96 + 128 channels, eight lane threads of 32 rows: one tile of
    512 across the 288-wide row, eight 16-byte packets per lane thread.  The
    middle part's mask is the ``&`` of its two bounds."""
    bound = _bind(_cat3, (512, 64), (512, 96), (512, 128))
    (seed,) = _masked_row_seeds(bound)
    assert seed["block_sizes"] == [32, 512]
    assert seed["num_threads"] == [32, 8]
    assert seed["cute_vector_widths"] == [1, 8]
    assert seed["cute_min_blocks_per_mp"] == 1


def test_a_row_block_capped_below_the_row_takes_no_seed() -> None:
    """The seed's tile is the 48-wide row rounded up, 64 elements.  A block
    the kernel registers with a largest size of 32 does not take it, and
    normalization would leave a block above its largest as it is: no seed,
    where the wide-row seed, whose tile is rounded down, stays."""
    bound = _bind(_cat_capped, (512, 24), (512, 24), (24,))
    spec = bound.config_spec
    assert [block._fragment(spec).high for block in spec.block_sizes] == [512, 32]
    assert _masked_row_seeds(bound) == []
    assert spec.autotuner_lead_seeds == []
    assert _wide_row_seed(bound)["block_sizes"] == [128, 32]


def test_an_output_that_may_share_storage_with_an_input_takes_no_seed() -> None:
    """A lane thread's four packets are the lanes of one loop, and the
    lowering does not always keep a lane's store behind the loads of the
    lanes after it (``KNOWN_GAPS.md``,
    cute-lane-loop-runs-accesses-lane-by-lane).  An output argument
    proven apart from the inputs takes the seed; one whose columns 16 to
    39 are the second input, which the fourth to sixth packets of a row
    load and the third to fifth store, takes none, and would but for that;
    the wide-row seed stays."""
    apart = _bind(_cat_into, *_cat_shapes(), (512, 48))
    (seed,) = _masked_row_seeds(apart)
    assert seed["block_sizes"] == [128, 64]
    kernel = helion.kernel(
        _cat_into, backend="cute", static_shapes=True, autotune_effort="none"
    )
    first = torch.empty(512, 24, dtype=torch.bfloat16)
    bias = torch.empty(24, dtype=torch.bfloat16)
    out = torch.empty(512, 48, dtype=torch.bfloat16)
    shared = cpu_bind(kernel, (first, out[:, 16:40], bias, out))
    assert _masked_row_seeds(shared) == []
    assert shared.config_spec.autotuner_lead_seeds == []
    assert _wide_row_seed(shared)["block_sizes"] == [128, 32]
    with (
        shared.env,
        patch.object(cute_masked_row_packets, "lanes_may_reorder", return_value=False),
    ):
        (planted,) = cute_masked_row_packets.masked_row_packet_seed_configs(
            shared.env,
            shared.host_function.device_ir,
            shared.config_spec.compiler_seed_configs,
        )
    assert planted.config == seed


def test_a_view_made_in_the_host_code_gets_the_seed() -> None:
    """The bias is a slice that the kernel's host code takes of an argument.
    The packet proof looks such a tensor's provenance up in the host
    function, which the seed hooks do not have current: the kernel binds,
    and the seed loads the view in predicated packets as it does the
    arguments."""
    bound = _bind(_cat_view_of_bias, (512, 24), (512, 24), (48,))
    (seed,) = _masked_row_seeds(bound)
    code = bound.to_code(helion.Config.from_dict(seed))
    assert code.count("_cute_load_v16b_if(") == 3
    assert "cute.arch.load(" not in code


def test_loads_under_a_test_of_a_block_size_get_the_seed() -> None:
    """Codegen folds a test of a block size away, so the loads of its branch
    are packets as a root loop's are, and the ``if`` ahead of them is no
    statement that stops their packets."""
    bound = _bind(_wide_tile_only, (512, 48), (512, 48))
    (seed,) = _masked_row_seeds(bound)
    code = bound.to_code(helion.Config.from_dict(seed))
    assert code.count("_cute_load_v16b_if(") == 2
    assert "cute.arch.load(" not in code


def _has_wide_row_seed(bound: Any) -> bool:
    return any(
        seed.config.get("cute_min_blocks_per_mp") == 1
        for seed in bound.config_spec.compiler_seed_configs
    )


# One kernel for each condition of the gate that a kernel can fail alone: a
# list of kernels, not a product of axes.
@pytest.mark.parametrize(
    ("fn", "shapes", "wide"),
    [
        # A row of no whole 32-byte packets has no wide-row seed to follow.
        pytest.param(_cat, _cat_shapes(24, 16), False, id="row-of-40"),
        # A tile of 1024 is more than eight lane threads' eight packets.
        pytest.param(_cat, _cat_shapes(256, 288), True, id="row-of-544"),
        pytest.param(
            _cat_plain_bias, ((512, 24), (512, 24), (48,)), True, id="an-unmasked-load"
        ),
        pytest.param(_cat_transposed, _cat_shapes(), True, id="a-transposed-store"),
        pytest.param(
            _cat_every_other, ((512, 24), (512, 48)), True, id="a-gather-along-the-row"
        ),
        pytest.param(
            _cat_reversed_rows, ((512, 24), (512, 24)), True, id="a-computed-row"
        ),
        pytest.param(_kept_rows, ((512, 48),), True, id="a-mask-of-whole-rows"),
        pytest.param(
            _first_tile_only, ((512, 48), (512, 48)), True, id="loads-under-a-test"
        ),
        # The lowering loads no packet of a tensor above a store into it,
        # and none above a statement whose effect it does not know.
        pytest.param(
            _stored_then_loaded, ((512, 48), (512, 48)), True, id="a-load-after-a-store"
        ),
        pytest.param(
            _printed_between_loads,
            ((512, 24), (512, 24)),
            True,
            id="a-load-after-a-print",
        ),
    ],
)
def test_no_seed_outside_the_gate(
    fn: Any, shapes: tuple[tuple[int, ...], ...], wide: bool
) -> None:
    """Each kernel fails one condition of the gate and is offered the seed's
    knobs all the same; all but the first have the wide-row seed."""
    _assert_no_seed(_bind(fn, *shapes), wide)


def _assert_no_seed(bound: Any, wide: bool = True) -> None:
    spec = bound.config_spec
    assert "cute_guarded_lanes" in spec._flat_fields()
    assert "cute_uniform_lane_compares" in spec._flat_fields()
    assert _has_wide_row_seed(bound) is wide
    assert _masked_row_seeds(bound) == []
    assert spec.autotuner_lead_seeds == []
    assert CuteMaskedRowPacketsHeuristic.name not in spec.autotuner_heuristics


# One kernel for each way a load of a concatenation is no predicated
# 16-byte packet: a list of kernels, not a product of axes.
@pytest.mark.parametrize(
    ("fn", "shapes", "options"),
    [
        # Bounds, a shift and row strides of 20: none a multiple of 8.
        pytest.param(_cat, _cat_shapes(20, 28), {}, id="parts-of-20-and-28"),
        pytest.param(_part_of_20, ((512, 48), (512, 48)), {}, id="a-bound-of-20"),
        pytest.param(_shifted_by_20, ((512, 48), (512, 48)), {}, id="a-shift-of-20"),
        # A shift of 24 in two steps: the lowering asks a multiple of each.
        pytest.param(
            _shifted_by_1_and_23, ((512, 48), (512, 48)), {}, id="a-shift-of-1-and-23"
        ),
        # A bias of one element is broadcast along the row: an element load.
        pytest.param(
            _cat, ((512, 24), (512, 24), (1,)), {}, id="a-bias-of-one-element"
        ),
        # The lowering loads a tensor without elements one element at a time.
        pytest.param(
            _cat_plus_nothing,
            ((512, 24), (512, 24), (0,)),
            {},
            id="an-operand-without-elements",
        ),
        # A bound and a shift of 24 that the compiler knows as a symbol.
        pytest.param(
            _cat_at, ((512, 48), (512, 48), 24), {}, id="a-split-that-is-an-argument"
        ),
        # The extents and the bounds are symbols.
        pytest.param(_cat, _cat_shapes(), {"static": False}, id="dynamic-shapes"),
        # Masked fp16 packets load from an anchor and select every lane.
        pytest.param(_cat, _cat_shapes(), {"dtypes": (torch.float16,) * 3}, id="fp16"),
        # Eight bf16 lanes beside eight fp32 ones: a 32-byte packet.
        pytest.param(
            _cat,
            _cat_shapes(),
            {"dtypes": (torch.bfloat16, torch.bfloat16, torch.float32)},
            id="an-fp32-bias",
        ),
    ],
)
def test_no_seed_where_a_load_takes_no_predicated_16_byte_packets(
    fn: Any, shapes: tuple[tuple[int, ...] | int, ...], options: dict[str, Any]
) -> None:
    """Concatenations along the row, every load masked to its part, with the
    wide-row seed: what stops the seed is one load that the lowering would
    not take as predicated 16-byte packets."""
    _assert_no_seed(_bind(fn, *shapes, **options))


def _refused_seed_code(bound: Any) -> str:
    """What the seed's config renders for a kernel of a 48-wide bf16 row
    that gets no seed."""
    config = _wide_row_seed(bound) | {
        "block_sizes": [128, 64],
        "cute_vector_widths": [1, 8],
        "cute_guarded_lanes": True,
        "cute_uniform_lane_compares": True,
        "cute_proven_bounds": True,
    }
    return bound.to_code(helion.Config.from_dict(config))


def test_parts_of_20_and_28_would_load_one_element_at_a_time() -> None:
    """What the seed's config renders for the kernel that gets no seed: no
    packet load at all."""
    code = _refused_seed_code(_cat_bound(20, 28))
    assert "_cute_load_v" not in code
    assert "cute.arch.load(" not in code
    assert code.count(".load() if ") == 3


def test_no_seed_for_a_load_behind_an_exact_gelu() -> None:
    """The lowering emits the exact GELU as a call of a helper that it does
    not prove free of effects, and loads no packet above it: the seed's
    config would render the load behind the GELU one element at a time, so
    the kernel gets no seed.  With the GELU behind both loads it gets the
    seed, and both are packets."""
    bound = _bind(_gelu_between_loads, (512, 24), (512, 24))
    _assert_no_seed(bound)
    code = _refused_seed_code(bound)
    assert code.count("_cute_load_v16b_if(") == 1
    assert code.count(".load() if ") == 1
    behind = _bind(_gelu_behind_loads, (512, 24), (512, 24))
    (seed,) = _masked_row_seeds(behind)
    code = behind.to_code(helion.Config.from_dict(seed))
    assert code.count("_cute_load_v16b_if(") == 2
    assert ".load() if " not in code


def test_no_seed_for_a_part_stored_in_every_other_column() -> None:
    """``x`` is every other column of a wider buffer: its last dim has a
    stride of two elements, the lowering finds no lane dim in it and loads
    its part one element at a time.  The kernel is the concatenation of
    24 + 24 columns that gets the seed."""
    kernel = helion.kernel(
        _cat, backend="cute", static_shapes=True, autotune_effort="none"
    )
    first, wide, bias = (
        torch.empty(shape, dtype=torch.bfloat16) for shape in _cat_shapes(24, 48)
    )
    _assert_no_seed(cpu_bind(kernel, (first, wide[:, ::2], bias[:24])))
