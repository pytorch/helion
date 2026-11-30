"""The seed of ``CuteTileVecStoredHeuristic``: one warp per row on scalar
strided lanes for a row grid whose one device loop folds its tile online (a
max, then a sum that reads it) and stores the tile, appended behind the
kernel's other seeds as the compiler's pick, and no seed for the row loops
around it."""

from __future__ import annotations

import ast
import functools
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.autotuner_heuristics import compiler_seed_specialization_facts
from helion._compiler.cute.autotune import heuristics
from helion._compiler.cute.autotune.heuristics.cute_tile_vec_stored import (
    CuteTileVecStoredHeuristic,
)
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

cutlass = pytest.importorskip("cutlass")

NAME = CuteTileVecStoredHeuristic.name
# Rows that fill the modelled B200 at one warp per row (148 SMs of 32 CTAs).
ROWS = 4800


@pytest.fixture(autouse=True)
def cpu_only() -> Iterator[None]:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        yield


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_stats(
    logits: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The online softmax statistics of ``logits + bias``, which the loop
    also stores."""
    rows, vocab = logits.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=logits.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    biased = torch.empty([rows, vocab], dtype=logits.dtype, device=logits.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32) + bias[tile_v].to(
                torch.float32
            )
            block_max = torch.amax(x, dim=-1)
            block_sum = torch.sum(torch.exp(x - block_max[:, None]), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            run_sum = run_sum * torch.exp(run_max - new_max) + block_sum * torch.exp(
                block_max - new_max
            )
            run_max = new_max
            biased[tile_r, tile_v] = x.to(biased.dtype)
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum, biased


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_between(
    logits: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_stored_stats`` with the store between the two reductions."""
    rows, vocab = logits.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=logits.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    biased = torch.empty([rows, vocab], dtype=logits.dtype, device=logits.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32) + bias[tile_v].to(
                torch.float32
            )
            block_max = torch.amax(x, dim=-1)
            biased[tile_r, tile_v] = x.to(biased.dtype)
            block_sum = torch.sum(torch.exp(x - block_max[:, None]), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            run_sum = run_sum * torch.exp(run_max - new_max) + block_sum * torch.exp(
                block_max - new_max
            )
            run_max = new_max
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum, biased


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_stats_capped(
    logits: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_stored_stats`` with tiles of at most 512 elements."""
    rows, vocab = logits.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=logits.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    biased = torch.empty([rows, vocab], dtype=logits.dtype, device=logits.device)
    block = hl.register_block_size(512)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab, block_size=block):
            x = logits[tile_r, tile_v].to(torch.float32) + bias[tile_v].to(
                torch.float32
            )
            block_max = torch.amax(x, dim=-1)
            block_sum = torch.sum(torch.exp(x - block_max[:, None]), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            run_sum = run_sum * torch.exp(run_max - new_max) + block_sum * torch.exp(
                block_max - new_max
            )
            run_max = new_max
            biased[tile_r, tile_v] = x.to(biased.dtype)
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum, biased


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_stats_floored(
    logits: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_stored_stats`` with tiles of 2048 to 4096 elements."""
    rows, vocab = logits.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=logits.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    biased = torch.empty([rows, vocab], dtype=logits.dtype, device=logits.device)
    block = hl.register_block_size(2048, 4096)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab, block_size=block):
            x = logits[tile_r, tile_v].to(torch.float32) + bias[tile_v].to(
                torch.float32
            )
            block_max = torch.amax(x, dim=-1)
            block_sum = torch.sum(torch.exp(x - block_max[:, None]), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            run_sum = run_sum * torch.exp(run_max - new_max) + block_sum * torch.exp(
                block_max - new_max
            )
            run_max = new_max
            biased[tile_r, tile_v] = x.to(biased.dtype)
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum, biased


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_stats_into(
    logits: torch.Tensor, bias: torch.Tensor, out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_stored_stats`` storing into an argument, which a caller may bind
    to the rows it reads."""
    rows, vocab = logits.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=logits.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32) + bias[tile_v].to(
                torch.float32
            )
            block_max = torch.amax(x, dim=-1)
            block_sum = torch.sum(torch.exp(x - block_max[:, None]), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            run_sum = run_sum * torch.exp(run_max - new_max) + block_sum * torch.exp(
                block_max - new_max
            )
            run_max = new_max
            out[tile_r, tile_v] = x.to(out.dtype)
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_twice_into(
    logits: torch.Tensor, bias: torch.Tensor, out: torch.Tensor, negated: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_stored_stats_into`` storing the negated tile into a second
    argument, which a caller may bind to elements of the first."""
    rows, vocab = logits.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=logits.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32) + bias[tile_v].to(
                torch.float32
            )
            block_max = torch.amax(x, dim=-1)
            block_sum = torch.sum(torch.exp(x - block_max[:, None]), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            run_sum = run_sum * torch.exp(run_max - new_max) + block_sum * torch.exp(
                block_max - new_max
            )
            run_max = new_max
            out[tile_r, tile_v] = x.to(out.dtype)
            negated[tile_r, tile_v] = (-x).to(negated.dtype)
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stats(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The online softmax statistics alone: the loop stores nothing."""
    rows, vocab = logits.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=logits.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32)
            block_max = torch.amax(x, dim=-1)
            block_sum = torch.sum(torch.exp(x - block_max[:, None]), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            run_sum = run_sum * torch.exp(run_max - new_max) + block_sum * torch.exp(
                block_max - new_max
            )
            run_max = new_max
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_sum(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A row sum whose loop stores the doubled row: one reduction, no online
    fold."""
    rows, cols = x.shape
    total = torch.empty([rows], dtype=torch.float32, device=x.device)
    out = torch.empty([rows, cols], dtype=x.dtype, device=x.device)
    for tile_r in hl.tile(rows):
        acc = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32) * 2.0
            acc = acc + torch.sum(v, dim=-1)
            out[tile_r, tile_c] = v.to(out.dtype)
        total[tile_r] = acc
    return total, out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_max_and_sum(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A row's max and its sum, which does not read the max, beside the
    stored row: two reductions, no online fold."""
    rows, cols = x.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=x.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=x.device)
    out = torch.empty([rows, cols], dtype=x.dtype, device=x.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            run_max = torch.maximum(run_max, torch.amax(v, dim=-1))
            run_sum = run_sum + torch.sum(v, dim=-1)
            out[tile_r, tile_c] = v.to(out.dtype)
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum, out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_stats_of_three(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_stored_stats`` of three loads along the tile."""
    rows, vocab = a.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=a.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=a.device)
    out = torch.empty([rows, vocab], dtype=a.dtype, device=a.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab):
            x = (
                a[tile_r, tile_v].to(torch.float32)
                + b[tile_r, tile_v].to(torch.float32)
                + c[tile_v].to(torch.float32)
            )
            block_max = torch.amax(x, dim=-1)
            block_sum = torch.sum(torch.exp(x - block_max[:, None]), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            run_sum = run_sum * torch.exp(run_max - new_max) + block_sum * torch.exp(
                block_max - new_max
            )
            run_max = new_max
            out[tile_r, tile_v] = x.to(out.dtype)
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum, out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_pass_softmax(x: torch.Tensor) -> torch.Tensor:
    """The statistics in one device loop and the store in a second."""
    rows, cols = x.shape
    out = torch.empty_like(x)
    block = hl.register_block_size(cols)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols, block_size=block):
            v = x[tile_r, tile_c].to(torch.float32)
            block_max = torch.amax(v, dim=-1)
            block_sum = torch.sum(torch.exp(v - block_max[:, None]), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            run_sum = run_sum * torch.exp(run_max - new_max) + block_sum * torch.exp(
                block_max - new_max
            )
            run_max = new_max
        for tile_c in hl.tile(cols, block_size=block):
            v = x[tile_r, tile_c].to(torch.float32)
            out[tile_r, tile_c] = (
                torch.exp(v - run_max[:, None]) / run_sum[:, None]
            ).to(out.dtype)
    return out


@functools.cache
def _bound(
    kernel: helion.Kernel,
    rows: int = ROWS,
    cols: int = 3001,
    dtype: torch.dtype = torch.bfloat16,
    num_sm: int = 148,
    step: int = 1,
) -> BoundKernel:
    """``kernel`` bound on CPU, once per module, to rows of ``cols``
    elements (every ``step``-th element of rows ``step`` times as long) and
    then what it takes besides: a second such operand and a row, or a row."""
    row = torch.empty(rows, cols * step, dtype=dtype)[:, ::step]
    vector = torch.empty(cols, dtype=dtype)
    args: tuple[torch.Tensor, ...] = (row,)
    if kernel is _stored_stats_of_three:
        args = (row, torch.empty_like(row), vector)
    elif kernel in (
        _stored_stats,
        _stored_between,
        _stored_stats_capped,
        _stored_stats_floored,
    ):
        args = (row, vector)
    return cpu_bind(kernel, args, num_sm=num_sm)


def _check_seed(bound: BoundKernel) -> None:
    """``bound`` ends its seed list with the heuristic's seed, its one lead
    seed: a row per CTA on one warp, 32 scalar strided lanes per thread.
    Its binding is keyed on the SM count, as every seeded one is."""
    spec = bound.config_spec
    assert "config_num_sm" in bound.env.compiler_fact_specialization_facts
    row, tile = spec.block_sizes.valid_block_ids()
    seed = spec.compiler_seed_configs[-1]
    assert NAME in spec.autotuner_heuristics
    assert spec.autotuner_lead_seeds == [seed]
    assert spec.compiler_seed_configs.count(seed) == 1
    config = seed.config
    assert config["block_sizes"] == [1, 1024]
    assert spec.num_threads.config_get(config["num_threads"], tile) == 32
    assert spec.num_threads.config_get(config["num_threads"], row) == 0
    assert config["cute_vector_widths"] == [1, 1]
    assert spec.cute_lane_layouts.config_get(config["cute_lane_layouts"], tile) == (
        "strided"
    )


def _check_no_seed(bound: BoundKernel) -> None:
    spec = bound.config_spec
    with bound.env:
        assert not CuteTileVecStoredHeuristic.is_eligible(
            bound.env, bound.host_function.device_ir
        )
    assert NAME not in spec.autotuner_heuristics
    assert spec.autotuner_lead_seeds == []


def _device_function(bound: BoundKernel, config: helion.Config) -> ast.FunctionDef:
    code = bound.to_code(bound.config_spec.normalized_config(config))
    return next(
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )


def _lane_loops(function: ast.FunctionDef, prefix: str) -> list[ast.For]:
    return [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id.startswith(prefix)
    ]


@pytest.mark.parametrize(
    ("kernel", "cols", "dtype"),
    [
        # The measured loop: bf16 rows no tile divides.
        (_stored_stats, 3001, torch.bfloat16),
        # The store between the reductions.
        (_stored_between, 3001, torch.bfloat16),
        # On the mechanism alone: fp32 rows, here of one element more than a
        # tile, and rows the tile divides.
        (_stored_stats, 1025, torch.float32),
        (_stored_stats, 4096, torch.float16),
    ],
)
def test_a_stored_online_fold_gets_scalar_strided_lanes_on_one_warp(
    kernel: helion.Kernel, cols: int, dtype: torch.dtype
) -> None:
    _check_seed(_bound(kernel, cols=cols, dtype=dtype))


def test_the_seed_reduces_once_per_tile_and_stores_from_registers() -> None:
    """Three passes over a thread's 32 lanes (the max, the sum, the store)
    with each cross-thread reduction after its pass, the two loads of the
    first pass kept in registers for the other two."""
    bound = _bound(_stored_stats)
    function = _device_function(bound, bound.config_spec.autotuner_lead_seeds[0])
    lanes = _lane_loops(function, "lane_")
    assert [ast.unparse(loop.iter) for loop in lanes] == ["range(32)"] * 3
    bodies = [ast.unparse(loop) for loop in lanes]
    assert not any("warp_reduction" in body for body in bodies)
    source = ast.unparse(function)
    assert source.count("cute.arch.warp_reduction_") == 2
    # The lanes of a warp's threads are adjacent elements.
    assert "cute.arch.thread_idx()[0]) + cutlass.Int32(lane_1) * 32" in bodies[0]
    assert [body.count(".load()") for body in bodies] == [2, 0, 0]
    assert [body.count(".store(") for body in bodies] == [0, 0, 1]
    assert source.count("cute.make_rmem_tensor(32, cutlass.BFloat16)") == 2


# Two of the tile-vec family's seeds, both of 8-wide vector lanes: one warp
# on a tile of one packet per thread, and the wide tile, of four.
_ONE_WARP_VECTOR_SEED = helion.Config(
    block_sizes=[1, 256], num_threads=[0, 32], cute_vector_widths=[1, 8]
)
_WIDE_VECTOR_SEED = helion.Config(
    block_sizes=[1, 2048],
    num_threads=[0, 64],
    cute_vector_widths=[1, 8],
    cute_lane_layouts=["blocked", "strided"],
)


@pytest.mark.parametrize("kernel", [_stored_stats, _stored_between])
def test_vector_lanes_of_a_loop_that_stores_its_tile_are_refused(
    kernel: helion.Kernel,
) -> None:
    """What the seed is for.  The store of the tile, behind the two
    reductions (the measured loop) or between them, has to run in every
    lane of a packet, a vector lane loop whose reductions are hoisted has
    no place for it, and in a loop left as it is the sum would read each
    lane's max (NaN for a lane that holds nothing but ``-inf`` in a tile
    whose max is finite): the family's one-warp seed is refused, and so is
    its wide seed.  The heuristic's seed, of scalar lanes, compiles, with
    the store in a third pass behind both reductions."""
    bound = _bound(kernel)
    for config in (_ONE_WARP_VECTOR_SEED, _WIDE_VECTOR_SEED):
        with pytest.raises(exc.BackendUnsupported, match="feeds no reduction"):
            _device_function(bound, config)
    function = _device_function(bound, bound.config_spec.autotuner_lead_seeds[0])
    lanes = _lane_loops(function, "lane_")
    assert [ast.unparse(loop.iter) for loop in lanes] == ["range(32)"] * 3
    assert [ast.unparse(loop).count(".store(") for loop in lanes] == [0, 0, 1]
    assert ast.unparse(function).count("cute.arch.warp_reduction_") == 2


def test_the_seed_follows_every_other_seed_and_keeps_the_default() -> None:
    """The kernel's other seeds, in their order, and the config it runs with
    untuned are what they are without the heuristic."""
    args = (
        torch.empty(ROWS, 3001, dtype=torch.bfloat16),
        torch.empty(3001, dtype=torch.bfloat16),
    )
    with patch.object(heuristics, "stored_tile_warp_seeds", return_value=[]):
        control = cpu_bind(_stored_stats, args).config_spec
    spec = _bound(_stored_stats).config_spec
    assert NAME not in control.autotuner_heuristics
    assert control.autotuner_lead_seeds == []
    assert control.compiler_seed_configs
    assert spec.compiler_seed_configs[:-1] == control.compiler_seed_configs
    assert spec.compiler_default_config == control.compiler_default_config
    assert spec.default_config() == control.default_config()
    assert spec._flat_fields().keys() == control._flat_fields().keys()


def test_an_output_that_may_be_an_input_takes_no_seed() -> None:
    """The scalar-lane split runs the passes that load ahead of the pass
    that stores, and the lowering declines to move a store past a load it
    may alias.  The loop storing into an argument takes the seed, and the
    SM-count key with it, where that argument is proven apart from the
    tensors the kernel loads, and neither where it is the rows the loop
    reads: the seed's config is refused there."""
    logits = torch.empty(ROWS, 3001, dtype=torch.bfloat16)
    bias = torch.empty(3001, dtype=torch.bfloat16)
    apart = cpu_bind(_stored_stats_into, (logits, bias, torch.empty_like(logits)))
    _check_seed(apart)
    aliased = cpu_bind(_stored_stats_into, (logits, bias, logits))
    _check_no_seed(aliased)
    assert "config_num_sm" not in aliased.env.compiler_fact_specialization_facts
    with pytest.raises(exc.BackendUnsupported, match="potentially aliasing write"):
        _device_function(aliased, apart.config_spec.autotuner_lead_seeds[0])


def test_two_stores_that_may_overlap_take_no_seed() -> None:
    """The loop of two stores takes the seed, and the SM-count key with it,
    where its two outputs are proven apart, and neither where they are
    views of one buffer 32 elements apart.

    What the gate keeps the seed away from is a gap of the lowering
    (``KNOWN_GAPS.md``, cute-lane-loop-runs-accesses-lane-by-lane), which
    the last assertion pins: the seed's config compiles on that binding with
    both stores in one pass over the lanes, so a thread's next lane
    overwrites, by its first store, what its second store of this lane
    wrote, where the program finishes one store of a tile before it begins
    the next."""
    logits = torch.empty(ROWS, 3001, dtype=torch.bfloat16)
    bias = torch.empty(3001, dtype=torch.bfloat16)
    apart = cpu_bind(
        _stored_twice_into,
        (logits, bias, torch.empty_like(logits), torch.empty_like(logits)),
    )
    _check_seed(apart)
    buffer = torch.empty(ROWS, 3001 + 32, dtype=torch.bfloat16)
    overlapping = cpu_bind(
        _stored_twice_into, (logits, bias, buffer[:, :-32], buffer[:, 32:])
    )
    _check_no_seed(overlapping)
    assert "config_num_sm" not in overlapping.env.compiler_fact_specialization_facts
    function = _device_function(overlapping, apart.config_spec.autotuner_lead_seeds[0])
    stores = [
        ast.unparse(loop).count(".store(") for loop in _lane_loops(function, "lane_")
    ]
    assert stores == [0, 0, 2]


def test_rows_that_do_not_fill_the_device_take_no_seed_but_key_on_its_sms() -> None:
    """2048 rows leave CTA slots of 148 SMs idle at one warp per row and
    fill those of 64: the kernel takes the seed there, and binds again for
    it, its binding keyed on the SM count where the seed does not fire."""
    few = _bound(_stored_stats, rows=2048)
    _check_no_seed(few)
    assert "config_num_sm" in few.env.compiler_fact_specialization_facts
    _check_seed(_bound(_stored_stats, rows=2048, num_sm=64))
    assert CuteTileVecStoredHeuristic in heuristics.CUTE_SEED_FACT_HEURISTICS
    assert (
        compiler_seed_specialization_facts("cute", (NAME,))
        == CuteTileVecStoredHeuristic.CACHE_SPECIALIZATION_FACTS
    )


@pytest.mark.parametrize(
    ("kernel", "cols", "step"),
    [
        # A loop that stores nothing: its vector lanes fold.
        (_stats, 3001, 1),
        # One reduction, no online fold.
        (_stored_sum, 3001, 1),
        # A max and a sum that does not read it.
        (_stored_max_and_sum, 3001, 1),
        # Three loads along the tile: one more than the measured loop has.
        (_stored_stats_of_three, 3001, 1),
        # The store in a second device loop.
        (_two_pass_softmax, 3001, 1),
        # A row of one tile.
        (_stored_stats, 1024, 1),
        # Tiles capped below the seed's, and tiles of no less than twice it.
        (_stored_stats_capped, 3001, 1),
        (_stored_stats_floored, 3001, 1),
        # Rows whose elements are not adjacent along the tile.
        (_stored_stats, 3001, 2),
    ],
)
def test_other_row_loops_take_no_seed(
    kernel: helion.Kernel, cols: int, step: int
) -> None:
    bound = _bound(kernel, cols=cols, step=step)
    _check_no_seed(bound)
    # No SM count gives one of them the seed, so none keys its binding on it.
    # (Nine cases: one per condition of the gate, the tile's two bounds each.)
    assert "config_num_sm" not in bound.env.compiler_fact_specialization_facts
