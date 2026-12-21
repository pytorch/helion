"""CPU tests: the tile-vec family's wide tile on one warp with its tile mask
removed (``cute_tile_vec_unmasked``) is the last seed, and the compiler's
lead seed, of a row grid whose one device loop folds its tile online (a max,
then a sum that reads it under a select), where the rows alone fill the
device; which knob removes the mask follows from the loop's extent, and the
kernel compiles the seed whichever it is."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.tail_peel_kernels import online_softmax_stats
from helion._testing.tail_peel_kernels import padded_rows
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cpu_only

NAME = "cute_tile_vec_unmasked"
# A device of two SMs holds 64 one-warp CTAs: 64 rows fill it.
SMS = 2
ROWS = 64


def _bind(
    kernel: Kernel[object], *args: torch.Tensor, num_sm: int = SMS
) -> BoundKernel[object]:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        return cpu_bind(kernel, args, num_sm=num_sm)


@functools.cache
def _stats(vocab: int, pad: int) -> BoundKernel[object]:
    """``online_softmax_stats`` bound once per module to ``ROWS`` rows of
    ``vocab`` columns, padded to a multiple of ``pad``."""
    return _bind(online_softmax_stats, padded_rows(ROWS, vocab, "cpu", pad))


def _seeds(bound: BoundKernel[object]) -> list[helion.Config]:
    generation = bound.config_spec.create_config_generation()
    return [seed for _flat, seed in generation.seed_flat_config_pairs()]


def _lead(bound: BoundKernel[object]) -> dict[str, object]:
    """The one lead seed of ``bound``, as the values it sets: the last of
    the seeds a search takes, found there the way ``HeuristicSearch`` finds
    a lead seed."""
    spec = bound.config_spec
    assert spec.autotuner_heuristics[-1] == NAME
    (lead,) = spec.autotuner_lead_seeds
    generation = spec.create_config_generation()
    transferred = generation.transfer_seed(lead)
    assert transferred is not None
    assert transferred[0] == list(generation.seed_flat_config_pairs())[-1][0]
    return lead.config


def _tile_loops(bound: BoundKernel[object]) -> list[str]:
    """The device loops over the tile in the kernel that ``bound`` renders
    for its lead seed, each up to the next one or the kernel's end."""
    spec = bound.config_spec
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        code = bound.to_code(spec.normalized_config(spec.autotuner_lead_seeds[0]))
    kernel = code.split("\ndef _helion_", 1)[1].split("\ndef ", 1)[0]
    return kernel.split("for tile_offset_1 in range(")[1:]


# (columns, columns the rows are padded to a multiple of, the seed's vector
# width and the knob that removes its mask): two full 2048-column tiles and
#   7 more columns: no packet divides the row, so its last tile is split off;
#   8 more: a 16-byte packet divides it, a 32-byte one does not;
#   16 more: a 32-byte packet divides it;
#   none: the tile divides it and nothing is masked.
@pytest.mark.parametrize(
    ("vocab", "pad", "vec", "unmask"),
    [
        (4103, 8, 8, "cute_tail_peel"),
        (4104, 8, 8, "cute_uniform_lane_compares"),
        (4112, 16, 16, "cute_uniform_lane_compares"),
        (4096, 16, 16, None),
    ],
    ids=["odd", "16_byte_packets", "32_byte_packets", "whole_tiles"],
)
def test_the_extent_decides_what_removes_the_mask(
    vocab: int, pad: int, vec: int, unmask: str | None
) -> None:
    bound = _stats(vocab, pad)
    expected: dict[str, object] = {
        "block_sizes": [1, 2048],
        "num_threads": [0, 32],
        "cute_vector_widths": [1, vec],
        "cute_lane_layouts": ["blocked", "strided"],
        "cute_warp_fp32_redux": True,
    }
    if unmask is not None:
        expected[unmask] = True
    assert _lead(bound) == expected
    # The kernel compiles the seed, and one warp loads its complete tiles
    # in packets, no element of them under a mask of its own.
    loops = _tile_loops(bound)
    packet = f"ir.VectorType.get([{vec}], cutlass.Uint16.mlir_type)"
    element_mask = f"indices_1 < {vocab}"
    assert packet in loops[0]
    assert "threads_in_group=32" in loops[0]
    assert element_mask not in loops[0]
    # The two folds stay apart: no loop holds the lowering's fused pair,
    # in which a lane would meet its own max and not the tile's.
    assert not any("_pair_root" in loop for loop in loops)
    if unmask == "cute_tail_peel":
        # Two complete tiles, then the 7 columns left over under their mask.
        complete, partial = loops
        assert "cutlass.Int32(4096)" in complete.splitlines()[0]
        assert f"< {vocab}" not in complete
        assert element_mask in partial
    elif unmask == "cute_uniform_lane_compares":
        (loop,) = loops
        assert f"mask_1 = lane_base_1 < {vocab}" in loop
    else:
        (loop,) = loops
        assert "mask_1" not in loop


def test_the_seed_follows_the_existing_seeds_and_takes_no_peel_witness() -> None:
    seeded = _stats(4103, 8)
    # The same rows on a device of four SMs, whose 128 CTA slots they do
    # not fill: no seed, and the list is the seeded one's prefix.
    unseeded = _bind(online_softmax_stats, padded_rows(ROWS, 4103, "cpu"), num_sm=4)
    assert NAME not in unseeded.config_spec.autotuner_heuristics
    assert unseeded.config_spec.autotuner_lead_seeds == []
    before = [seed.config for seed in _seeds(unseeded)]
    after = [seed.config for seed in _seeds(seeded)]
    assert after[:-1] == before
    assert after[-1]["cute_tail_peel"] is True
    # The seed removes its mask itself, by the peel or (4104 columns) by
    # uniform compares, a covered knob that no carrier may hold: either way
    # the peel's witnesses stay the one-warp seeds they were.
    for bound in (seeded, unseeded, _stats(4104, 8)):
        # Fewer SMs seed the kernel: either binding is keyed on their count.
        assert "config_num_sm" in bound.env.compiler_fact_specialization_facts
        (group,) = [
            group
            for group in bound.config_spec.compiler_coverage_groups
            if group.key == "cute_tail_peel"
        ]
        assert [
            (witness.carrier.config["block_sizes"], witness.value)
            for witness in group.witnesses
        ] == [([1, 256], True), ([2, 256], True)]


@helion.kernel(backend="cute", static_shapes=False)
def _literal_stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A row's max and sum of ``exp(x - max)`` over literal extents (``ROWS``
    rows: a global's value is no static extent here), of a tensor whose
    sizes and strides the kernel does not fix."""
    row_max = torch.empty([64], dtype=torch.float32, device=x.device)
    row_sum = torch.empty([64], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(64):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(4103):
            v = x[tile_r, tile_c].to(torch.float32)
            block_max = torch.amax(v, dim=-1)
            delta = torch.where(
                block_max[:, None] == float("-inf"), 0.0, v - block_max[:, None]
            )
            block_sum = torch.sum(torch.exp(delta), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            scale = torch.exp(-torch.abs(run_max - block_max))
            run_scale = torch.where(run_max == new_max, 1.0, scale)
            block_scale = torch.where(block_max == new_max, 1.0, scale)
            run_sum = run_sum * run_scale + block_sum * block_scale
            run_max = new_max
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum


def test_a_kernel_of_dynamic_shapes_keys_on_the_sm_count() -> None:
    # The row stride is a symbol, a multiple of a packet only by the
    # binding's facts, which are registered after the heuristic's: the key
    # is decided on the kernel's structure, ahead of them.
    rows = padded_rows(ROWS, 4103, "cpu")
    unseeded = _bind(_literal_stats, rows, num_sm=4)
    assert NAME not in unseeded.config_spec.autotuner_heuristics
    assert "config_num_sm" in unseeded.env.compiler_fact_specialization_facts
    seeded = _bind(_literal_stats, rows)
    assert "config_num_sm" in seeded.env.compiler_fact_specialization_facts
    assert _lead(seeded)["cute_tail_peel"] is True


@helion.kernel(backend="cute", static_shapes=True)
def _stats_of_a_host_view(backing: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``online_softmax_stats`` over rows the kernel's host code slices out
    of its argument."""
    logits = backing[:, :4096]
    rows, vocab = logits.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=logits.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32)
            block_max = torch.amax(x, dim=-1)
            delta = torch.where(
                block_max[:, None] == float("-inf"), 0.0, x - block_max[:, None]
            )
            block_sum = torch.sum(torch.exp(delta), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            scale = torch.exp(-torch.abs(run_max - block_max))
            run_scale = torch.where(run_max == new_max, 1.0, scale)
            block_scale = torch.where(block_max == new_max, 1.0, scale)
            run_sum = run_sum * run_scale + block_sum * block_scale
            run_max = new_max
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum


def test_a_view_made_in_the_host_code_gets_the_seed() -> None:
    """The rows are a slice that the kernel's host code takes of its
    argument.  Whether their base is aligned is looked up in the host
    function, which the seed hooks do not have current: the kernel binds,
    and 4096 of the 4112 columns of 32-byte aligned rows get the seed of
    32-byte packets on whole tiles."""
    bound = _bind(_stats_of_a_host_view, torch.randn(ROWS, 4112, dtype=torch.bfloat16))
    lead = _lead(bound)
    assert lead["cute_vector_widths"] == [1, 16]
    assert "cute_tail_peel" not in lead
    assert "cute_uniform_lane_compares" not in lead


@helion.kernel(backend="cute", static_shapes=True)
def _stats_and_copy(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A row's max and sum of ``exp(x - max)``, from a device loop that also
    stores its tile."""
    rows, cols = x.shape
    row_sum = torch.empty([rows], dtype=torch.float32, device=x.device)
    copy = torch.empty_like(x)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            block_max = torch.amax(v, dim=-1)
            delta = torch.where(
                block_max[:, None] == float("-inf"), 0.0, v - block_max[:, None]
            )
            block_sum = torch.sum(torch.exp(delta), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            scale = torch.exp(-torch.abs(run_max - block_max))
            run_scale = torch.where(run_max == new_max, 1.0, scale)
            block_scale = torch.where(block_max == new_max, 1.0, scale)
            run_sum = run_sum * run_scale + block_sum * block_scale
            run_max = new_max
            copy[tile_r, tile_c] = x[tile_r, tile_c]
        row_sum[tile_r] = run_sum
    return row_sum, copy


@helion.kernel(backend="cute", static_shapes=True)
def _two_pass_softmax(x: torch.Tensor) -> torch.Tensor:
    """A row's max and sum, then a second device loop over the same row."""
    rows, vocab = x.shape
    out = torch.empty_like(x)
    block_v = hl.register_block_size(vocab)
    for tile_r in hl.tile(rows):
        row_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        row_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab, block_size=block_v):
            values = x[tile_r, tile_v].to(torch.float32)
            block_max = torch.amax(values, dim=1)
            delta = torch.where(
                block_max[:, None] == float("-inf"), 0.0, values - block_max[:, None]
            )
            block_sum = torch.sum(torch.exp(delta), dim=1)
            new_max = torch.maximum(row_max, block_max)
            scale = torch.exp(-torch.abs(row_max - block_max))
            row_scale = torch.where(row_max == new_max, 1.0, scale)
            block_scale = torch.where(block_max == new_max, 1.0, scale)
            row_sum = row_sum * row_scale + block_sum * block_scale
            row_max = new_max
        for tile_v in hl.tile(vocab, block_size=block_v):
            values = x[tile_r, tile_v].to(torch.float32)
            scaled = torch.exp(values - row_max[:, None]) / row_sum[:, None]
            out[tile_r, tile_v] = scaled.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _stats_and_carried_tile(x: torch.Tensor) -> torch.Tensor:
    """A row's max and sum of ``exp(x - max)``, beside the sum of its tiles,
    carried through the device loop tile-shaped and reduced behind it."""
    rows, cols = x.shape
    out = torch.empty([rows], dtype=torch.float32, device=x.device)
    block_c = hl.register_block_size(cols)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        folded = hl.zeros([tile_r, block_c], dtype=torch.float32)
        for tile_c in hl.tile(cols, block_size=block_c):
            v = x[tile_r, tile_c].to(torch.float32)
            block_max = torch.amax(v, dim=-1)
            delta = torch.where(
                block_max[:, None] == float("-inf"), 0.0, v - block_max[:, None]
            )
            block_sum = torch.sum(torch.exp(delta), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            scale = torch.exp(-torch.abs(run_max - block_max))
            run_scale = torch.where(run_max == new_max, 1.0, scale)
            block_scale = torch.where(block_max == new_max, 1.0, scale)
            run_sum = run_sum * run_scale + block_sum * block_scale
            run_max = new_max
            folded = folded + v
        out[tile_r] = run_sum + folded.sum(-1)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _keepdim_stats(x: torch.Tensor) -> torch.Tensor:
    """A row's max and sum of ``exp(x - max)``, reduced keeping the dim."""
    rows, cols = x.shape
    out = torch.empty([rows, 1], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r, 1], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r, 1], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            new_max = torch.maximum(run_max, torch.amax(v, dim=-1, keepdim=True))
            delta = torch.where(new_max == float("-inf"), 0.0, v - new_max)
            run_scale = torch.where(
                run_max == new_max, 1.0, torch.exp(run_max - new_max)
            )
            run_sum = run_sum * run_scale + torch.exp(delta).sum(-1, keepdim=True)
            run_max = new_max
        out[tile_r, :] = run_sum
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _max_beside_sum(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A row's max and its sum, neither reading the other."""
    rows, cols = x.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=x.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            run_max = torch.maximum(run_max, torch.amax(v, dim=-1))
            run_sum = run_sum + v.sum(-1)
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum


@helion.kernel(backend="cute", static_shapes=True)
def _min_stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A row's min and sum of ``exp(min - x)``: the online fold mirrored."""
    rows, cols = x.shape
    row_min = torch.empty([rows], dtype=torch.float32, device=x.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        run_min = hl.full([tile_r], float("inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            block_min = torch.amin(v, dim=-1)
            delta = torch.where(
                block_min[:, None] == float("inf"), 0.0, block_min[:, None] - v
            )
            block_sum = torch.sum(torch.exp(delta), dim=-1)
            new_min = torch.minimum(run_min, block_min)
            scale = torch.exp(-torch.abs(run_min - block_min))
            run_scale = torch.where(run_min == new_min, 1.0, scale)
            block_scale = torch.where(block_min == new_min, 1.0, scale)
            run_sum = run_sum * run_scale + block_sum * block_scale
            run_min = new_min
        row_min[tile_r] = run_min
        row_sum[tile_r] = run_sum
    return row_min, row_sum


@helion.kernel(backend="cute", static_shapes=True)
def _stats_past_first_column(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A row's max and sum of ``exp(x - max)`` from its second column on."""
    rows, cols = x.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=x.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(1, cols):
            v = x[tile_r, tile_c].to(torch.float32)
            block_max = torch.amax(v, dim=-1)
            delta = torch.where(
                block_max[:, None] == float("-inf"), 0.0, v - block_max[:, None]
            )
            block_sum = torch.sum(torch.exp(delta), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            scale = torch.exp(-torch.abs(run_max - block_max))
            run_scale = torch.where(run_max == new_max, 1.0, scale)
            block_scale = torch.where(block_max == new_max, 1.0, scale)
            run_sum = run_sum * run_scale + block_sum * block_scale
            run_max = new_max
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum


@helion.kernel(backend="cute", static_shapes=True)
def _stats_of_masked_loads(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A row's max and sum of ``exp(x - max)``, its last five columns left
    out by the load's ``extra_mask``."""
    rows, cols = x.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=x.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            keep = (tile_c.index < cols - 5)[None, :]
            v = hl.load(x, [tile_r, tile_c], extra_mask=keep).to(torch.float32)
            block_max = torch.amax(v, dim=-1)
            delta = torch.where(
                block_max[:, None] == float("-inf"), 0.0, v - block_max[:, None]
            )
            block_sum = torch.sum(torch.exp(delta), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            scale = torch.exp(-torch.abs(run_max - block_max))
            run_scale = torch.where(run_max == new_max, 1.0, scale)
            block_scale = torch.where(block_max == new_max, 1.0, scale)
            run_sum = run_sum * run_scale + block_sum * block_scale
            run_max = new_max
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum


@helion.kernel(backend="cute", static_shapes=True)
def _integer_max_stats(x: torch.Tensor) -> torch.Tensor:
    """A row's sum of distances to its tiles' truncated maxima."""
    rows, cols = x.shape
    out = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            top = torch.amax(v.to(torch.int32), dim=-1)
            run_sum = run_sum + torch.where(
                top[:, None] == 0, 0.0, v - top[:, None]
            ).sum(-1)
        out[tile_r] = run_sum
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _unguarded_stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A row's max and sum of ``exp(x - max)``, the difference read by the
    exponential itself: the online softmax step without its guard."""
    rows, cols = x.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=x.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            new_max = torch.maximum(run_max, torch.amax(v, dim=-1))
            run_sum = run_sum * torch.exp(run_max - new_max) + torch.exp(
                v - new_max[:, None]
            ).sum(-1)
            run_max = new_max
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum


@helion.kernel(backend="cute", static_shapes=True)
def _column_stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A row's max and sum of ``exp(column - max)``: the difference with the
    max is of the tile's index, which is no element of the row."""
    rows, cols = x.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=x.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            block_max = torch.amax(v, dim=-1)
            column = tile_c.index.to(torch.float32)[None, :]
            run_sum = run_sum + torch.exp(column - block_max[:, None]).sum(-1)
            run_max = torch.maximum(run_max, block_max)
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum


@helion.kernel(backend="cute", static_shapes=True)
def _squared_tile_sums(x: torch.Tensor) -> torch.Tensor:
    """A row's sum of squared tile sums: a loop of sums and no max."""
    rows, cols = x.shape
    out = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        acc = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            tile_sum = x[tile_r, tile_c].to(torch.float32).sum(-1)
            acc = acc + tile_sum * tile_sum
        out[tile_r] = acc
    return out


def _gated_out() -> list[object]:
    """One case per condition of the gate: the kernel or its rows are a
    seeded case but for the fact the case's comment names.  The third value
    says whether the binding is keyed on the SM count all the same: the
    kernel has the structure the seed takes, and what keeps the seed away
    is a fact of this device or of these rows; or, for the loop that stores
    its tile, the stored fold's family seeds it and keys it."""
    padded = padded_rows(ROWS, 4103, "cpu")
    whole = torch.randn(ROWS, 4096, dtype=torch.bfloat16)
    return [
        # 63 rows leave one of the device's 64 CTA slots idle.
        pytest.param(online_softmax_stats, padded[:63], True, id="too_few_rows"),
        # Unpadded rows of 4103 bf16 start 2-byte aligned: no packet to load.
        pytest.param(
            online_softmax_stats,
            torch.randn(ROWS, 4103, dtype=torch.bfloat16),
            True,
            id="unaligned_rows",
        ),
        # Padded rows viewed from their second element: every row starts
        # 2 bytes past a packet.
        pytest.param(
            online_softmax_stats,
            torch.randn(ROWS, 4112, dtype=torch.bfloat16)[:, 1:4104],
            True,
            id="unaligned_base",
        ),
        # The tile was measured on 16-bit float rows only.
        pytest.param(
            online_softmax_stats,
            torch.randn(ROWS, 4104, dtype=torch.float32)[:, :4103],
            False,
            id="fp32_rows",
        ),
        # One tile covers the row: the whole-row seeds' case.
        pytest.param(
            online_softmax_stats, padded_rows(ROWS, 2047, "cpu"), False, id="one_tile"
        ),
        # The cross-lane fold rejects a loop that stores its tile.  (The
        # stored fold's family seeds it, and keys it on the SM count.)
        pytest.param(_stats_and_copy, padded, True, id="loop_stores_its_tile"),
        # A row a second loop reads again is best held as one tile.
        pytest.param(_two_pass_softmax, whole, False, id="second_device_loop"),
        pytest.param(
            _stats_and_carried_tile, whole, False, id="tile_carried_past_the_loop"
        ),
        # The computed-fragment lowering owns the root: no lanes to load.
        pytest.param(_keepdim_stats, padded, False, id="reductions_keep_their_dim"),
        # Not the measured fold, which the lowering was seen to take.
        pytest.param(_max_beside_sum, padded, False, id="sum_reads_no_max"),
        # The lowering rejects a min on one warp.
        pytest.param(_min_stats, padded, False, id="min_for_the_max"),
        # Not the measured fold: sums alone, which the lowering renders.
        pytest.param(_squared_tile_sums, padded, False, id="sums_and_no_max"),
        # Aligned rows of 4104 read from their second column: every tile
        # starts 2 bytes past a packet, and the loop would stay masked.
        pytest.param(
            _stats_past_first_column,
            torch.randn(ROWS, 4104, dtype=torch.bfloat16),
            False,
            id="tile_starts_past_zero",
        ),
        # A load under a mask of its own keeps it: no packet to load.
        pytest.param(_stats_of_masked_loads, padded, False, id="load_has_extra_mask"),
        # Not the measured fold: an integer max, which the lowering renders.
        pytest.param(_integer_max_stats, padded, False, id="integer_max"),
        # The lowering fuses the max with a sum of exponentials of a plain
        # difference (here on whole tiles): each lane then exponentiates
        # against its own max, which is not what was measured, and a tile
        # of -inf sums to 0 where the program's sum is a NaN.
        pytest.param(_unguarded_stats, whole, False, id="difference_under_no_select"),
        # The same of a value along the tile that is no element of the row.
        pytest.param(_column_stats, padded, False, id="index_under_no_select"),
    ]


@pytest.mark.parametrize(("kernel", "rows", "keyed"), _gated_out())
def test_other_kernels_get_no_seed(
    kernel: Kernel[object], rows: torch.Tensor, keyed: bool
) -> None:
    bound = _bind(kernel, rows)
    spec = bound.config_spec
    assert NAME not in spec.autotuner_heuristics
    # The one lead seed here is another family's: the stored fold's, the
    # last seed of the loop that stores its tile.
    stored = "cute_tile_vec_stored" in spec.autotuner_heuristics
    assert stored == (kernel is _stats_and_copy)
    assert spec.autotuner_lead_seeds == (
        spec.compiler_seed_configs[-1:] if stored else []
    )
    facts = bound.env.compiler_fact_specialization_facts
    assert ("config_num_sm" in facts) == keyed
