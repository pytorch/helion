"""The feature vectors of the resident reduction seeds.

The seed lattice's 256- and 512-thread entries and the vector rows carry
8-wide feature vectors: 16 bytes of a 16-bit row, one async copy or vector
load.  A 32-bit row loads 16 bytes as 4 features, so its seeds repeat those
entries 4-wide, after the existing ones.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.autotune.heuristics import cute_resident_reductions
from helion._compiler.cute.autotune.heuristics.cute_resident_reductions import (
    CuteResidentReductionHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_resident_reductions import (
    _packet_vector,
)
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_resident_reductions import staged_tensors

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

_layer_norm_bwd = import_example("layer_norm").layer_norm_bwd.fn

# The shared memory an sm100 CTA can opt into, which the staged rows budget.
_SMEM_BYTES = 232448


@functools.cache
def _bind(columns: int, dtype: torch.dtype) -> BoundKernel:
    rows = 4096
    kernel = helion.kernel(
        _layer_norm_bwd,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[exc.TensorOperationInWrapper, exc.FastMathUnused],
    )
    args = (
        torch.empty(rows, columns, dtype=dtype),
        torch.empty(rows, columns, dtype=dtype),
        torch.empty(rows),
        torch.empty(rows),
        torch.empty(columns, dtype=dtype),
        True,
    )
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM_BYTES):
        return cpu_bind(kernel, args)


def _seeds(
    bound: BoundKernel, *, packets: bool = True
) -> list[tuple[tuple[int, int, int, int, str], helion.Config]]:
    """The seeds of the resident family's own list, each with its (coarse
    tile, feature threads, feature vector, row group, schedule); without
    ``packets``, as a kernel whose rows' element size is unknown is seeded.
    The reloading seeds, which follow these, are left out
    (test_cute_resident_row_widths.py has them)."""
    assert bound.host_function is not None
    device_ir = bound.host_function.device_ir
    spec = bound.config_spec
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM_BYTES), bound.env:
        plan = CuteResidentReductionHeuristic._plan(bound.env, device_ir)
        assert plan is not None
        with (
            patch.object(
                cute_resident_reductions,
                "_packet_vector",
                _packet_vector if packets else lambda device_ir, features: None,
            ),
            patch.object(
                cute_resident_reductions,
                "_feature_values",
                lambda device_ir, features: None,
            ),
        ):
            seeds = CuteResidentReductionHeuristic._seed_configs(
                bound.env, device_ir, with_vector_rows=True
            )
    assert seeds is not None

    def entry(values: dict[str, object], key: str, block: int) -> int:
        (value,) = (
            value
            for item, value in zip(getattr(spec, key), values[key], strict=True)
            if item.block_id == block
        )
        return value

    return [
        (
            (
                entry(seed.config, "block_sizes", plan.coarse_block),
                entry(seed.config, "num_threads", plan.reduction_block),
                entry(seed.config, "cute_vector_widths", plan.reduction_block),
                int(seed.config["cute_reduction_group_rows"]),
                str(seed.config["cute_reduction_schedule"]),
            ),
            seed,
        )
        for seed in seeds
    ]


def _layouts(
    bound: BoundKernel, *, packets: bool = True
) -> list[tuple[int, int, int, int, str]]:
    return [layout for layout, _seed in _seeds(bound, packets=packets)]


@pytest.mark.parametrize(
    ("dtype", "vector"), [(torch.float32, 4), (torch.bfloat16, 8), (torch.float16, 8)]
)
def test_a_packet_is_sixteen_bytes_of_the_rows(dtype: torch.dtype, vector: int) -> None:
    bound = _bind(4096, dtype)
    assert bound.host_function is not None
    assert _packet_vector(bound.host_function.device_ir, 4096) == vector


# The 4-wide twins of each width, in order: of 1024 and 2048 features the
# stage holds every group of the 8-wide entries; of 4096 it holds seven rows,
# so the four-row group of 512 threads is two; of 8192 three rows, so every
# staged twin is one row; of 16384 one row, which is no stage at all.
@pytest.mark.parametrize(
    ("columns", "twins"),
    [
        (1024, [(32, 128, 4, 4, "pipelined"), (32, 128, 4, 2, "pipelined")]),
        (2048, [(32, 256, 4, 2, "pipelined"), (32, 256, 4, 1, "resident")]),
        (
            4096,
            [
                (32, 256, 4, 2, "pipelined"),
                (32, 256, 4, 1, "resident"),
                (16, 512, 4, 2, "pipelined"),
                (32, 512, 4, 2, "pipelined"),
            ],
        ),
        (
            8192,
            [
                (32, 256, 4, 1, "pipelined"),
                (32, 256, 4, 1, "resident"),
                (16, 512, 4, 1, "pipelined"),
                (32, 512, 4, 1, "pipelined"),
            ],
        ),
        (16384, [(32, 256, 4, 1, "resident")]),
    ],
)
def test_a_32_bit_row_repeats_the_8_wide_seeds_4_wide(
    columns: int, twins: list[tuple[int, int, int, int, str]]
) -> None:
    bound = _bind(columns, torch.float32)
    old = _layouts(bound, packets=False)
    new = _layouts(bound)
    # The existing seeds keep their rank; their 8-wide entries follow 4-wide,
    # in order, unless the list already holds that layout.
    assert new[: len(old)] == old
    assert new[len(old) :] == twins
    assert all(
        (coarse, threads, 8, rows, schedule) in old
        or any(
            (coarse, threads, 8, group, schedule) in old
            for group in (2 * rows, 4 * rows)
        )
        for coarse, threads, _vector, rows, schedule in twins
    )


def test_a_staged_twin_fits_the_stage_its_8_wide_entry_does_not() -> None:
    # 8192 fp32 features: the shared memory holds seven rows, so a group of two
    # rows (four slots) stages one of the two inputs.  The seeds take one row, which
    # stages both.
    bound = _bind(8192, torch.float32)
    one_row = (32, 256, 4, 1, "pipelined")
    assert one_row not in _layouts(bound, packets=False)
    seeds = dict(_seeds(bound))
    assert (32, 256, 8, 2, "pipelined") not in seeds
    seed = seeds[one_row]
    two_rows = helion.Config.from_dict(
        dict(seed.config) | {"cute_reduction_group_rows": 2}
    )
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM_BYTES):
        assert staged_tensors(bound.to_code(seed)) == {"grad_out", "x"}
        assert staged_tensors(bound.to_code(two_rows)) == {"x"}
    # With the shared memory doubled (the plan's budget and the per-block
    # maximum), both fit.
    with cpu_render_target(
        smem_capacity_bytes=2 * _SMEM_BYTES,
        reduction_smem_budget_bytes=2 * _SMEM_BYTES,
    ):
        assert staged_tensors(bound.to_code(two_rows)) == {"grad_out", "x"}


def test_a_16_bit_row_keeps_its_seeds() -> None:
    bound = _bind(4096, torch.bfloat16)
    assert _layouts(bound) == _layouts(bound, packets=False)
