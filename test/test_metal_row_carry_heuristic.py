"""CPU tests for the Metal autotuner's one-row-step seed for row blocks that
sum their rows into carries (``row_carry_heuristic``);
``test/test_metal_row_carry_heuristic_mps.py`` runs the seeds on MPS."""

from __future__ import annotations

from unittest import mock

import pytest
import torch

import helion
from helion._compiler.metal.row_carry_heuristic import MetalRowCarryHeuristic
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.metal import heuristic_seeds
from helion._testing.metal import render_msl
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

_layer_norm = import_example("layer_norm")
_rms_norm = import_example("rms_norm")


@helion.kernel(backend="metal", static_shapes=True)
def row_block_sums(x: torch.Tensor) -> torch.Tensor:
    """Each program sums its block of rows into one partial row."""
    m_block = hl.register_block_size(x.size(0))
    n = hl.specialize(x.size(1))
    out = x.new_empty([(x.size(0) + m_block - 1) // m_block, n], dtype=torch.float32)
    for rows in hl.tile(x.size(0), block_size=m_block):
        acc = x.new_zeros(n, dtype=torch.float32)
        for row in hl.tile(rows.begin, rows.end):
            acc += x[row, :].to(torch.float32).sum(0)
        out[rows.id, :] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def capped_row_block_sums(x: torch.Tensor) -> torch.Tensor:
    """``row_block_sums`` with row blocks of at most 32 rows."""
    m_block = hl.register_block_size(32)
    n = hl.specialize(x.size(1))
    out = x.new_empty([(x.size(0) + m_block - 1) // m_block, n], dtype=torch.float32)
    for rows in hl.tile(x.size(0), block_size=m_block):
        acc = x.new_zeros(n, dtype=torch.float32)
        for row in hl.tile(rows.begin, rows.end):
            acc += x[row, :].to(torch.float32).sum(0)
        out[rows.id, :] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def all_rows_each_program(x: torch.Tensor) -> torch.Tensor:
    """The inner loop walks every row, not the program's own block."""
    m_block = hl.register_block_size(x.size(0))
    n = hl.specialize(x.size(1))
    out = x.new_empty([(x.size(0) + m_block - 1) // m_block, n], dtype=torch.float32)
    for rows in hl.tile(x.size(0), block_size=m_block):
        acc = x.new_zeros(n, dtype=torch.float32)
        for row in hl.tile(x.size(0)):
            acc += x[row, :].to(torch.float32).sum(0)
        out[rows.id, :] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def last_row_sums(x: torch.Tensor) -> torch.Tensor:
    """Each step overwrites the row it would carry: nothing accumulates."""
    m_block = hl.register_block_size(x.size(0))
    n = hl.specialize(x.size(1))
    out = x.new_empty([(x.size(0) + m_block - 1) // m_block, n], dtype=torch.float32)
    for rows in hl.tile(x.size(0), block_size=m_block):
        acc = x.new_zeros(n, dtype=torch.float32)
        for row in hl.tile(rows.begin, rows.end):
            acc = x[row, :].to(torch.float32).sum(0)
        out[rows.id, :] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def row_block_sums_and_peaks(
    x: torch.Tensor, flags: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``row_block_sums`` that also takes, in a branch, the maximum of the
    rows whose flag is set."""
    m_block = hl.register_block_size(x.size(0))
    n = hl.specialize(x.size(1))
    blocks = (x.size(0) + m_block - 1) // m_block
    out = x.new_empty([blocks, n], dtype=torch.float32)
    peaks = x.new_empty([blocks, n], dtype=torch.float32)
    for rows in hl.tile(x.size(0), block_size=m_block):
        acc = x.new_zeros(n, dtype=torch.float32)
        peak = hl.full([n], float("-inf"), dtype=torch.float32)
        for row in hl.tile(rows.begin, rows.end):
            acc += x[row, :].to(torch.float32).sum(0)
            if flags[row.begin] > 0:
                peak = torch.maximum(peak, x[row, :].to(torch.float32).amax(0))
        out[rows.id, :] = acc
        peaks[rows.id, :] = peak
    return out, peaks


@helion.kernel(backend="metal", static_shapes=True)
def row_block_maxima(x: torch.Tensor) -> torch.Tensor:
    """Each program takes the maximum of its block of rows: no sum."""
    m_block = hl.register_block_size(x.size(0))
    n = hl.specialize(x.size(1))
    out = x.new_empty([(x.size(0) + m_block - 1) // m_block, n], dtype=torch.float32)
    for rows in hl.tile(x.size(0), block_size=m_block):
        acc = hl.full([n], float("-inf"), dtype=torch.float32)
        for row in hl.tile(rows.begin, rows.end):
            acc = torch.maximum(acc, x[row, :].to(torch.float32).amax(0))
        out[rows.id, :] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def row_block_copies(x: torch.Tensor) -> torch.Tensor:
    """The inner loop walks the program's rows but sums nothing over them."""
    m_block = hl.register_block_size(x.size(0))
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0), block_size=m_block):
        for row in hl.tile(rows.begin, rows.end):
            out[row, :] = x[row, :] * 2
    return out


def _cores(count: int) -> mock._patch[mock.MagicMock]:
    return mock.patch(
        "helion._compiler.metal.grid_budget.gpu_cores", return_value=count
    )


def _metal(kernel: helion.Kernel, *, static_shapes: bool = True) -> helion.Kernel:
    return helion.kernel(
        kernel.fn,
        backend="metal",
        static_shapes=static_shapes,
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )


def _layer_norm_bwd(m: int, n: int) -> tuple[helion.Kernel, tuple[object, ...]]:
    args = (torch.empty(m, n), torch.empty(m, n), torch.empty(m), torch.empty(m))
    return _metal(_layer_norm.layer_norm_bwd), (*args, torch.empty(n), True)


def _rms_norm_bwd(m: int, n: int) -> tuple[helion.Kernel, tuple[object, ...]]:
    args = (torch.empty(m, n), torch.empty(m, n), torch.empty(n), torch.empty(m, 1))
    return _metal(_rms_norm.rms_norm_bwd), args


def _row_block_sums(m: int, n: int) -> tuple[helion.Kernel, tuple[object, ...]]:
    return row_block_sums, (torch.empty(m, n),)


def _capped_row_block_sums(m: int, n: int) -> tuple[helion.Kernel, tuple[object, ...]]:
    return capped_row_block_sums, (torch.empty(m, n),)


@pytest.mark.parametrize(
    "case, m, n, cores, rows, warps",
    [
        # One wave: ceil(4096 / 40) = 103 -> 128 rows, 32 programs.
        (_layer_norm_bwd, 4096, 9216, 40, 128, 32),
        # A GPU of 16 cores takes 256 rows a program.
        (_layer_norm_bwd, 4096, 9216, 16, 256, 32),
        (_rms_norm_bwd, 2048, 16384, 40, 64, 32),
        # A row of 96 columns (128 padded) needs 4 SIMD groups.
        (_row_block_sums, 100, 96, 40, 4, 4),
        # Row blocks capped at 32 rows take the cap: 128 programs.
        (_capped_row_block_sums, 4096, 1024, 40, 32, 32),
    ],
)
def test_seeds_one_row_steps(
    case: object, m: int, n: int, cores: int, rows: int, warps: int
) -> None:
    kernel, args = case(m, n)  # type: ignore[operator]
    with _cores(cores):
        bound = kernel.bind(args)
        (seed,) = heuristic_seeds(MetalRowCarryHeuristic, bound)
    spec = bound.config_spec
    assert MetalRowCarryHeuristic.name in spec.autotuner_heuristics
    assert seed in spec.compiler_seed_configs
    default = spec.default_config()
    assert seed.config == default.config | {
        "block_sizes": [rows, 1],
        "num_warps": warps,
    }
    # Search-only: the default stays the shared one.
    assert spec.compiler_default_config is None


def test_seed_folds_no_rows() -> None:
    """The seed adds each row straight into its carry on a full threadgroup;
    the default's 32-row step folds its rows with Neumaier error terms."""
    kernel, args = _layer_norm_bwd(4096, 9216)
    with _cores(40):
        bound = kernel.bind(args)
        (seed,) = heuristic_seeds(MetalRowCarryHeuristic, bound)
    msl = render_msl(kernel, args, seed)
    body = msl[msl.index("kernel void") :]
    assert "required_threads_per_threadgroup(1024, 1, 1)" in msl
    assert "_err" not in body
    default = render_msl(kernel, args, bound.config_spec.default_config())
    assert "grad_w_acc_err" in default[default.index("kernel void") :]


def test_seed_keys_the_binding_on_the_core_count() -> None:
    kernel, args = _layer_norm_bwd(4096, 9216)
    with _cores(40):
        bound = kernel.bind(args)
    facts = [x.fact for x in bound._compiler_seed_specialization_extractors]
    assert facts == ["device_num_sm"]


@pytest.mark.parametrize(
    "variation",
    ["all_rows", "overwrite", "branch", "maxima", "copies", "dynamic", "forward"],
)
def test_declines_other_kernels(variation: str) -> None:
    x = torch.empty(4096, 1024)
    if variation == "all_rows":
        kernel, args = all_rows_each_program, (x,)
    elif variation == "overwrite":
        kernel, args = last_row_sums, (x,)
    elif variation == "branch":
        kernel, args = row_block_sums_and_peaks, (x, torch.empty(4096))
    elif variation == "maxima":
        kernel, args = row_block_maxima, (x,)
    elif variation == "copies":
        kernel, args = row_block_copies, (x,)
    elif variation == "dynamic":
        kernel = _metal(row_block_sums, static_shapes=False)
        args = (x,)
    else:
        kernel = _metal(_layer_norm.layer_norm_fwd)
        args = (x, [1024], torch.empty(1024), torch.empty(1024), 1e-5)
    with _cores(40):
        bound = kernel.bind(args)
    assert MetalRowCarryHeuristic.name not in bound.config_spec.autotuner_heuristics
