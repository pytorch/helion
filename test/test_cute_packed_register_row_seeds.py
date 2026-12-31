from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute_launch_bounds import MIN_BLOCKS_KEY
from helion._compiler.cute.autotune.heuristics.cute_packed_register_row import MAX_TWINS
from helion._compiler.cute.autotune.heuristics.cute_packed_register_row import (
    PACKED_REGISTERS,
)
from helion._compiler.cute.autotune.heuristics.cute_packed_register_row import (
    CutePackedRegisterRowHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_packed_register_row import (
    packed_blocks,
)
from helion._compiler.cute.autotune.heuristics.cute_packed_register_row import (
    packed_register_row_seed_configs,
)
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import tcgen05_mma_support
from helion._testing.cute_codegen import without_packed_register_row_twins
from helion._testing.cute_sweep_kernels import rms_norm
from helion.autotuner.config_fragment import EnumFragment

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel


@pytest.fixture(autouse=True)
def cpu_only() -> Iterator[None]:
    initialized = torch.cuda.is_initialized()
    with (
        cpu_render_target(
            mma_support=tcgen05_mma_support(), reduction_smem_budget_bytes=232448
        ),
        forbid_native_compile() as native,
    ):
        yield
        assert all(mock.call_count == 0 for mock in native)
    assert torch.cuda.is_initialized() == initialized


def bind(rows: int, size: int, dtype: torch.dtype) -> BoundKernel:
    x = torch.empty((rows, size), dtype=dtype)
    weight = torch.empty(size, dtype=dtype)
    kernel = helion.kernel(rms_norm, backend="cute", static_shapes=True)
    return kernel._bind_isolated((x, weight, 1e-6))


def twins(
    rows: int, size: int, dtype: torch.dtype
) -> tuple[BoundKernel, list[helion.Config], list[helion.Config]]:
    """The kernel bound at that shape, its seeds without the twins, and the
    twins (the seeds behind those)."""
    with without_packed_register_row_twins():
        previous = bind(rows, size, dtype)
    bound = bind(rows, size, dtype)
    old = previous.config_spec.compiler_seed_configs
    seeds = bound.config_spec.compiler_seed_configs
    assert seeds[: len(old)] == old
    assert CutePackedRegisterRowHeuristic.name not in (
        previous.config_spec.autotuner_heuristics
    )
    with bound.env:
        assert bound.config_spec.default_config() == (
            previous.config_spec.default_config()
        )
    return bound, old, seeds[len(old) :]


def test_packed_blocks_cap_a_thread_where_a_register_per_value_leaves_fewer() -> None:
    """Five 256-thread and ten 128-thread CTAs fit an SM at 48 registers a
    thread, against four and eight at 64; 512- and 1024-thread CTAs gain no
    block."""
    assert PACKED_REGISTERS == 48
    assert {threads: packed_blocks(threads) for threads in (64, 128, 256)} == {
        64: 21,
        128: 10,
        256: 5,
    }
    assert packed_blocks(512) is None
    assert packed_blocks(1024) is None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_register_rows_of_16_bit_values_get_a_launch_bound_twin(
    dtype: torch.dtype,
) -> None:
    """The last register-row seed of a CTA size whose threads hold 33 to
    64 values (32 elements of the row and as many of the weight), once more
    with the block count that caps a thread at 48 registers, behind every
    other seed: at 8192 columns the 256-thread full-chunk row at five
    blocks per SM, at 4096 the 128-thread one at ten.  The other size's
    threads hold 128 values (they would spill) or 32 (they fit as they
    are)."""
    for size, sizes in ((8192, {256: 5}), (4096, {128: 10})):
        bound, old, added = twins(128, size, dtype)
        assert len(added) == len(sizes) <= MAX_TWINS
        assert (
            bound.config_spec.autotuner_heuristics[-1]
            == CutePackedRegisterRowHeuristic.name
        )
        for twin in added:
            threads = twin.config["num_threads"][-1]
            blocks = twin.config[MIN_BLOCKS_KEY]
            assert sizes[threads] == blocks
            # the last full-chunk register row of that CTA size among the
            # other seeds
            carrier = [
                seed
                for seed in old
                if seed.config.get("num_threads") == twin.config["num_threads"]
                and seed.config.get("reduction_loops") == [size]
                and "register_prefetch"
                in (seed.config.get("cute_reduction_reloads") or [])
            ][-1]
            assert twin.config == carrier.config | {MIN_BLOCKS_KEY: blocks}
            assert MIN_BLOCKS_KEY not in carrier.config
            # the twin renders the carrier's kernel under the launch bound
            code = bound.to_code(twin)
            assert f"._helion_cute_min_blocks_per_mp = {blocks}\n" in code
            assert "_helion_cute_min_blocks_per_mp" not in bound.to_code(carrier)


def test_other_rows_get_no_twin() -> None:
    """fp32 values take a register each (the bound would spill them), a
    row whose 256-thread seed holds 64 elements a thread would spill too
    (counted on the threads of the reduction's axis), one of 16 elements a
    thread fits as it is, and a search without the block count, or without
    the launch bound, is left alone."""
    assert twins(128, 2048, torch.bfloat16)[2] == []
    assert twins(128, 8192, torch.float32)[2] == []
    assert twins(128, 16384, torch.bfloat16)[2] == []
    bound, seeds, added = twins(128, 8192, torch.bfloat16)
    assert len(added) == 1
    assert bound.host_function is not None
    spec = bound.config_spec
    with bound.env:
        ir = bound.host_function.device_ir
        assert len(packed_register_row_seed_configs(bound.env, ir, seeds)) == 1
        fields = dict(spec._flat_fields())
        fields[MIN_BLOCKS_KEY] = EnumFragment(choices=(0, 1, 2, 3, 4, 6, 8, 10))
        with patch.object(spec, "_flat_fields", return_value=fields):
            assert packed_register_row_seed_configs(bound.env, ir, seeds) == []
        del fields[MIN_BLOCKS_KEY]
        with patch.object(spec, "_flat_fields", return_value=fields):
            assert packed_register_row_seed_configs(bound.env, ir, seeds) == []
        # a seed that names a launch bound is no carrier
        named = [
            helion.Config.from_dict(seed.config | {MIN_BLOCKS_KEY: 4}) for seed in seeds
        ]
        assert packed_register_row_seed_configs(bound.env, ir, named) == []
        # Threads of the row axis take rows, not elements: on two rows of
        # 128 threads a thread holds 64 elements of its row's chunk (128
        # values, which would spill), although the CTA has 256 threads.
        two_rows = [
            helion.Config.from_dict(seed.config | {"num_threads": [2, 128]})
            for seed in seeds
            if seed.config.get("num_threads") == [1, 256]
            and seed.config.get("reduction_loops") == [8192]
        ]
        assert two_rows
        assert packed_register_row_seed_configs(bound.env, ir, two_rows) == []
