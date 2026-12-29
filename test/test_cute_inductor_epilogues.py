"""CPU codegen of Inductor's pointwise GEMM epilogues as tcgen05 chains.

Each form of ``helion._testing.cute_inductor_epilogues`` (0-d constants, a
repeated operand, boolean masks, ``where`` selects) takes the tcgen05 pair
default and renders its chain step; ``test_cute_inductor_epilogues_gpu`` runs
the same forms against torch.
"""

from __future__ import annotations

import random
import re
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

from test.cute_population_contracts import checked_initial_population

import helion
from helion import exc
from helion._compiler.cute import cute_epilogue
from helion._compiler.cute.autotune.heuristics.cute_tcgen05_default import (
    CuteTcgen05DefaultTileHeuristic,
)
from helion._compiler.cute.tcgen05_config import surface
from helion._compiler.cute.tcgen05_constants import TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import cpu_codegen_target
from helion._testing.cute_inductor_epilogues import INDUCTOR_EPILOGUES
from helion._testing.cute_inductor_epilogues import InductorEpilogue
from helion._testing.cute_inductor_epilogues import inductor_epilogue_args
from helion._testing.cute_inductor_epilogues import masked_mm_into
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.effort_profile import get_effort_profile
from helion.autotuner.surrogate_pattern_search import LFBOTreeSearch
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel


CPU_DEVICE = "cpu"
LOOP = TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@pytest.fixture(autouse=True)
def _cpu_codegen() -> Iterator[None]:
    # B200's 148 SMs, which the pair defaults' wave counts are sized from
    with (
        cpu_codegen_target(),
        forbid_cuda_work(),
        patch(
            "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
            return_value=148,
        ),
    ):
        yield


# The transcendental forms over an exact-shape operand: the ring's depth.
_RING_PREFETCH = {"gelu_grad": 2, "gelu_tanh_grad": 1, "selu_grad": 1}


@pytest.mark.parametrize(
    "source, shape, axis",
    [
        ((16,), (16, 1), 0),
        ((16,), (1, -1), 1),
        ((16,), (4, 4), None),
        ((16,), (1, 4, 4), None),
        ((4, 4), (16, 1), None),
        ((1, 16), (16, 1), None),
    ],
)
def test_vector_broadcast_view(
    source: tuple[int, ...], shape: tuple[int, ...], axis: int | None
) -> None:
    """Only the singleton inserted into a vector can be ignored."""
    graph = torch.fx.Graph()
    vector = graph.placeholder("bias")
    vector.meta["val"] = torch.empty(source)
    for op in (torch.ops.aten.reshape.default, torch.ops.aten.view.default):
        view = graph.call_function(op, (vector, shape))
        for dim in (0, 1):
            base = cute_epilogue._mask_base_from_broadcast(view, data_axis=dim)
            assert base is (vector if dim == axis else None)


# One axis, one case per epilogue form.
@pytest.mark.parametrize(
    "epilogue", INDUCTOR_EPILOGUES, ids=[e.name for e in INDUCTOR_EPILOGUES]
)
def test_inductor_pointwise_epilogues_join_the_chain(
    epilogue: InductorEpilogue,
) -> None:
    """Inductor's pointwise epilogues are tcgen05 chains: a 0-d ``hl.full`` is
    the literal it holds (in either operand order), a repeated operand (the
    lowering's ``mul(y, y)`` for ``y * y``) is one leaf, a boolean mask
    converts to the exact 0/1 promotion, ``where(cond, 0, grad)`` selects
    between a literal and the carrier, and a step may read the carrier more
    than once (GELU, SELU and Hardswish backward). Each takes the pair default
    and renders its chain step, instead of raising ``BackendUnsupported`` on
    every config."""
    bound = epilogue.kernel._bind_isolated(
        inductor_epilogue_args(
            epilogue, 4096, 2048, 768, device=CPU_DEVICE, random=False
        )
    )
    config = bound.config_spec.default_config()
    code = bound.to_code(config)
    assert config.block_sizes[:2] == [256, 256]
    assert re.search(epilogue.step, code, re.MULTILINE), epilogue.step
    assert ("tcgen05_epi_group = " in code) is epilogue.multiple_epilogue_groups
    if epilogue.name in _RING_PREFETCH:
        # Its exact-shape operand two subtiles ahead under two transcendental
        # ops, one under one, on three groups at the short K loop's three AB
        # stages.
        assert config.config["tcgen05_epi_warp_groups"] == 3
        assert config.config["tcgen05_epi_subtile_n"] == 32
        assert (
            config.config["tcgen05_aux_prefetch_subtiles"]
            == _RING_PREFETCH[epilogue.name]
        )
        assert config.config["tcgen05_ab_stages"] == 3
    # one load per auxiliary tensor, however often the epilogue reads it (a
    # rank-0 scalar binds once per tile instead)
    loads = set(re.findall(r"\btcgen05_aux_loaded(?:_\d+)*\b", code))
    assert len(loads) == len([kind for kind in epilogue.aux if kind != "scalar"])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fp16_masked_fill_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    mask: torch.Tensor,
    out: torch.Tensor,
    fill: hl.constexpr,
) -> None:
    """``masked_fill(mask, fill)`` on an FP16 carrier."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        value = hl.full([], fill, dtype=torch.float32)
        out[rows, cols] = torch.where(
            mask[rows, cols], value, acc.to(torch.float16)
        ).to(out.dtype)


@pytest.mark.parametrize(
    ("fill", "select"),
    (
        (-1e4, "cute.where(tcgen05_aux_loaded_0, -10000.0, "),
        (-1e9, "cute.where(tcgen05_aux_loaded_0, float('-inf'), "),
    ),
    ids=("finite", "infinite"),
)
def test_where_literal_rounds_to_the_carrier_type(fill: float, select: str) -> None:
    """The select's literal is the value the carrier's type holds: -1e9
    selected against an FP16 carrier is ``-inf``, which the select spells
    ``float('-inf')`` (``repr`` would splice an undefined ``inf``)."""
    args = (
        torch.empty((4096, 768), dtype=torch.float16),
        torch.empty((768, 2048), dtype=torch.float16),
        torch.empty((4096, 2048), dtype=torch.bool),
        torch.empty((4096, 2048), dtype=torch.float16),
        fill,
    )
    bound = _fp16_masked_fill_mm._bind_isolated(args)
    assert select in bound.to_code(bound.config_spec.default_config())


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scalar_condition_mm(
    a: torch.Tensor, b: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> None:
    """``where(scale[()] > 0, 0, grad)``: a tile-uniform condition."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        zero = hl.full([], 0.0, dtype=torch.float32)
        out[rows, cols] = torch.where(scale[()] > zero, zero, acc).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_condition_mm(
    a: torch.Tensor, b: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> None:
    """``where(x <= 0, 0, grad)`` with ``x`` a per-row (column) broadcast."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        zero = hl.full([], 0.0, dtype=torch.float32)
        dead = x[rows, cols].to(torch.float32) <= zero
        out[rows, cols] = torch.where(dead, zero, acc).to(out.dtype)


@pytest.mark.parametrize("condition", ("scalar", "column"))
def test_where_needs_a_tensor_condition(condition: str) -> None:
    """``cute.where`` takes a tensor condition: a condition over tile-uniform
    scalars (``scale[()] > 0``) or a per-row value read once per thread (a
    column broadcast) renders as a scalar, so the chain refuses it."""
    a = torch.empty((4096, 768), dtype=torch.bfloat16)
    b = torch.empty((768, 2048), dtype=torch.bfloat16)
    out = torch.empty((4096, 2048), dtype=torch.bfloat16)
    if condition == "scalar":
        scale = torch.empty((), dtype=torch.float32)
        bound = _scalar_condition_mm._bind_isolated((a, b, scale, out))
    else:
        column = torch.empty((4096, 1), dtype=torch.bfloat16).expand(4096, 2048)
        bound = _column_condition_mm._bind_isolated((a, b, column, out))
    spec = bound.config_spec
    assert not spec.tcgen05.search_enabled
    for config in (spec.default_config(), spec.compiler_seed_configs[0]):
        assert "out.iterator" in bound.to_code(config)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _y_pow32_mm(
    a: torch.Tensor, b: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    """``grad * y**32`` as Inductor's repeated squaring."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        y2 = y[rows, cols].to(torch.float32)
        y2 = y2 * y2
        y2 = y2 * y2
        y2 = y2 * y2
        y2 = y2 * y2
        y2 = y2 * y2
        out[rows, cols] = (acc * y2).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sigmoid_grad_mm(
    a: torch.Tensor, b: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    """Sigmoid backward ``grad * y * (1 - y)``: one load reused indirectly."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        yv = y[rows, cols].to(torch.float32)
        one = hl.full([], 1.0, dtype=torch.float32)
        out[rows, cols] = (acc * (yv * (one - yv))).to(out.dtype)


@pytest.mark.parametrize(("kernel", "lines"), ((_y_pow32_mm, 6), (_sigmoid_grad_mm, 3)))
def test_repeated_operands_load_and_render_once(
    kernel: helion.Kernel, lines: int
) -> None:
    """Every use of an FX node within one expression is the same subtree: its
    input loads once and the renderer binds the subtree to one local, so
    repeated squaring stays linear (``y**32`` is five products) and the
    indirect reuse of ``y * (1 - y)`` loads ``y`` once."""
    args = (
        torch.empty((4096, 768), dtype=torch.bfloat16),
        torch.empty((768, 2048), dtype=torch.bfloat16),
        torch.empty((4096, 2048), dtype=torch.bfloat16),
        torch.empty((4096, 2048), dtype=torch.bfloat16),
    )
    bound = kernel._bind_isolated(args)
    code = bound.to_code(bound.config_spec.default_config())
    assert len(set(re.findall(r"\btcgen05_aux_loaded(?:_\d+)*\b", code))) == 1
    expr_lines = {
        line.strip()
        for line in code.splitlines()
        if re.match(r"\s*tcgen05_aux_(?:expr|product)(?:_\d+)* = ", line)
    }
    assert len(expr_lines) == lines, sorted(expr_lines)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bf16_constant_mm(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``(x @ w).to(bf16) * hl.full([], 0.1)``: a BF16 product of a 0-d
    constant."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        tenth = hl.full([], 0.1, dtype=torch.float32)
        out[rows, cols] = (acc.to(torch.bfloat16) * tenth).to(out.dtype)


def test_zero_dim_constant_rounds_to_a_16_bit_result_type() -> None:
    """Unlike a Python number, a 0-d tensor operand converts to the BF16
    result type first: the product scales by ``bf16(0.1) = 0.10009765625``
    (torch's ``bf16_x * fp32_0d``), not by ``0.1``."""
    bound = _bf16_constant_mm._bind_isolated(
        (
            torch.empty((4096, 768), dtype=torch.bfloat16),
            torch.empty((768, 2048), dtype=torch.bfloat16),
            torch.empty((4096, 2048), dtype=torch.bfloat16),
        )
    )
    code = bound.to_code(bound.config_spec.default_config())
    assert "* 0.10009765625" in code
    assert "* 0.1)" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bf16_integer_mm(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``(x @ w) * hl.full([], 257)`` with a BF16 constant, which holds 256."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = acc * hl.full([], 257, dtype=torch.bfloat16)


def test_zero_dim_constant_holds_its_16_bit_value() -> None:
    """The product is FP32, so nothing else rounds the constant. Folding the
    number as written multiplied by 257."""
    args = [torch.empty(512, 512, dtype=torch.bfloat16) for _ in range(2)]
    bound = _bf16_integer_mm._bind_isolated((*args, torch.empty(512, 512)))
    code = bound.to_code(bound.config_spec.default_config())
    assert "tcgen05_acc_pipeline" in code
    assert "* 256.0" in code and "* 257" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scalar_branches_mm(
    a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor, out: torch.Tensor
) -> None:
    """``acc * where(mask, 1.25, 0.0)``: a select between two numbers."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        keep = torch.where(mask[rows, cols], 1.25, 0.0)
        out[rows, cols] = (acc * keep).to(out.dtype)


def test_select_with_scalar_branches_broadcasts_via_cute_full() -> None:
    """``cute.where`` requires at least one tensor branch: a select between two
    numbers broadcasts the first literal via ``cute.full`` and fuses cleanly."""
    bound = _scalar_branches_mm._bind_isolated(
        (
            torch.empty((4096, 768), dtype=torch.bfloat16),
            torch.empty((768, 2048), dtype=torch.bfloat16),
            torch.empty((4096, 2048), dtype=torch.bool),
            torch.empty((4096, 2048), dtype=torch.bfloat16),
        )
    )
    code = bound.to_code(bound.config_spec.default_config())
    assert "cute.gemm(" in code
    assert "cute.full(" in code
    assert "cute.where(" in code


def test_select_condition_forms_ahead_of_the_accumulator_wait() -> None:
    """Under ``pre_acc_wait`` ReLU backward's ``x <= 0`` forms with the
    auxiliary loads, ahead of the accumulator wait, like the auxiliary side of
    ``acc + aux``."""
    (form,) = [e for e in INDUCTOR_EPILOGUES if e.name == "relu_grad"]
    bound = form.kernel._bind_isolated(
        inductor_epilogue_args(form, 4096, 2048, 768, device=CPU_DEVICE, random=False)
    )
    config = bound.config_spec.default_config()
    config.config["tcgen05_aux_load_placement"] = "pre_acc_wait"
    code = bound.to_code(config)
    compare = re.search(r"tcgen05_aux_expr(?:_\d+)* = \S+ <= 0\.0", code)
    assert compare is not None
    assert compare.start() < code.index("tcgen05_acc_pipeline.consumer_wait")


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_transposed_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale: torch.Tensor,
    raw: torch.Tensor,
    out: torch.Tensor,
    per_row: hl.constexpr,
) -> None:
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        raw[rows, cols] = acc.to(raw.dtype)
        if per_row:
            factor = scale[rows].to(torch.float32).reshape([rows, 1])
        else:
            factor = scale[cols].to(torch.float32).reshape([1, cols])
        out[rows, cols] = acc * factor


@pytest.mark.parametrize("per_row", [True, False])
def test_transposed_mm_reshapes_a_vector_scale(per_row: bool) -> None:
    """A singleton reshape broadcasts the scale and casts it once in the epilogue."""
    bound = _scaled_transposed_mm._bind_isolated(
        (
            torch.empty((256, 256), dtype=torch.bfloat16).t(),
            torch.empty((512, 256), dtype=torch.bfloat16).t(),
            torch.empty(256 if per_row else 512, dtype=torch.bfloat16),
            torch.empty((512, 256), dtype=torch.bfloat16).t(),
            torch.empty((512, 256), dtype=torch.float32).t(),
            per_row,
        )
    )
    code = bound.to_code(bound.config_spec.default_config())
    stride = (1, 0) if per_row else (0, 1)
    assert f"scale.iterator, cute.make_layout((256, 512), stride={stride})" in code
    assert "tcgen05_aux_loaded_0.to(cutlass.Float32)" in code
    assert "cutlass.Float32(load" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_mask_mm(
    a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor, out: torch.Tensor
) -> None:
    """``acc * mask`` with a per-row mask (``(m, 1)`` expanded over N)."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        keep = mask[rows, cols].to(torch.bool).to(torch.float32)
        out[rows, cols] = (acc * keep).to(out.dtype)


def test_per_row_mask_reads_its_byte_as_nonzero() -> None:
    """A per-row mask element reads as its byte storage, which torch reads as
    ``!= 0`` (a byte other than 0/1 is true)."""
    mask = torch.empty((4096, 1), dtype=torch.bool).expand(4096, 2048)
    bound = _row_mask_mm._bind_isolated(
        (
            torch.empty((4096, 768), dtype=torch.bfloat16),
            torch.empty((768, 2048), dtype=torch.bfloat16),
            mask,
            torch.empty((4096, 2048), dtype=torch.bfloat16),
        )
    )
    (seed,) = [
        seed
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("pid_type") != "flat"
    ][:1]
    code = bound.to_code(seed)
    assert re.search(
        r"tcgen05_aux_loaded(?:_\d+)* = "
        r"tcgen05_tTR_gAux_grouped(?:_\d+)*\[0, 0, 0, [^\]]*\] != 0$",
        code,
        re.MULTILINE,
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _vector_masks_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    out: torch.Tensor,
    fill: hl.constexpr,
) -> None:
    m, k = a.shape
    n = b.shape[1]
    for i, j in hl.tile((m, n)):
        acc = hl.zeros((i, j), dtype=torch.float32)
        for r in hl.tile(k):
            acc = torch.addmm(acc, a[i, r], b[r, j])
        row, col = rows[i][:, None], cols[j]
        if fill:
            v = torch.where(row == 1, 0.5, torch.where(col != 0, acc, -1.0))
        else:
            v = acc * row.to(torch.float32) * col.to(torch.float32)
        out[i, j] = v.to(out.dtype)


@pytest.mark.parametrize(
    ("dtype", "fill"),
    (
        (torch.bool, False),
        (torch.bool, True),
        (torch.uint8, False),
        (torch.int8, True),
        (torch.int32, False),
        (torch.int64, True),
    ),
)
def test_masks_of_rows_and_columns_stay_on_tcgen05(
    dtype: torch.dtype, fill: bool
) -> None:
    """A padding mask has one value per row, a vocabulary mask one per column,
    either boolean or of any integer type. A product reads the row's value once.
    A select needs a tensor, so the row's value fills a fragment."""
    bound = _vector_masks_mm._bind_isolated(
        (
            torch.empty((2048, 768), dtype=torch.bfloat16),
            torch.empty((768, 4096), dtype=torch.bfloat16),
            torch.empty(2048, dtype=dtype),
            torch.empty(4096, dtype=dtype),
            torch.empty((2048, 4096), dtype=torch.bfloat16),
            fill,
        )
    )
    code = bound.to_code(bound.config_spec.default_config())
    assert "tcgen05_acc_pipeline" in code
    row_scalar = re.search(
        r"tcgen05_(?:aux_loaded|colvec_scalar_full)(?:_\d+)* = "
        r"tcgen05_tTR_gAux_grouped(?:_\d+)*\[\(?0, 0, 0, ",
        code,
    )
    assert (row_scalar is None) == fill
    if dtype is torch.int64:
        assert ("== cutlass.Int64(1)" in code) == fill


def test_boolean_mask_on_tma_store_edge_tiles_reads_its_int8_storage() -> None:
    """The hybrid TMA-store epilogue copies an exact-shape operand of its SIMT
    edge tiles through a copy atom of the operand's type, and a Boolean atom
    is narrower than the mask's byte storage (``cute.copy`` refuses unequal
    widths): a mask copies element-wise into an Int8 fragment and is read as
    ``!= 0``."""
    (dropout,) = [e for e in INDUCTOR_EPILOGUES if e.name == "dropout"]
    bound = dropout.kernel._bind_isolated(
        inductor_epilogue_args(
            dropout, 3000, 2048, 256, device=CPU_DEVICE, random=False
        )
    )
    # a mask never stages through an aux ring, so it leaves the pair default
    assert bound.config_spec.default_config().block_sizes[:2] == [256, 256]
    # The persistent pair over the M edge (3000 rows): whole tiles through
    # TMA, the last row of tiles through the SIMT edge store.
    code = bound.to_code(
        helion.Config(
            block_sizes=[256, 256, 64],
            pid_type="persistent_interleaved",
            l2_groupings=[4],
            tcgen05_cluster_m=2,
            tcgen05_ab_stages=6,
            tcgen05_c_stages=2,
            tcgen05_acc_stages=2,
        )
    )
    assert "_edge_atom" not in code
    assert re.search(r"cute\.make_rmem_tensor\([^\n]*, cutlass\.Int8\)", code)
    assert re.search(r"= tcgen05_aux_rmem(?:_\d+)*\.load\(\) != 0$", code, re.MULTILINE)


def test_boolean_mask_of_whole_tiles_reads_its_int8_storage() -> None:
    """Threads that store whole tiles themselves read the mask in place, as the
    Int8 of its storage. CUTLASS wants a Boolean there: "cond must be Boolean type,
    but got Int8"."""
    args = (
        torch.empty((256, 1024), dtype=torch.bfloat16),
        torch.empty((1024, 128), dtype=torch.bfloat16),
        torch.empty((256, 128), dtype=torch.bool),
        torch.empty((256, 128), dtype=torch.bfloat16),
    )
    bound = masked_mm_into._bind_isolated(args)
    code = bound.to_code(
        helion.Config(
            block_sizes=[128, 64, 64],
            pid_type="flat",
            tcgen05_ab_stages=4,
            tcgen05_c_store_mode="direct",
        )
    )
    assert re.search(
        r"= tcgen05_tTR_gAux_subtile_0\.load\(\) != 0$", code, re.MULTILINE
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fp32_erf_mm(
    a: torch.Tensor, b: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> None:
    """``acc * erf(x)`` into an FP32 output: no aux hoist at FP32, so the
    L2 swizzle's coverage carriers come from the seeds."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = acc * torch.erf(x[rows, cols])


def test_flat_tile_keeps_one_epilogue_warp_group() -> None:
    """The small-grid default's flat 64x64 tile (split K) has no role-local
    epilogue, where codegen runs the epilogue warp groups: a second group is
    refused there, and a search sample drops it instead of failing to
    compile."""
    (form,) = [e for e in INDUCTOR_EPILOGUES if e.name == "gelu_grad"]
    bound = form.kernel._bind_isolated(
        inductor_epilogue_args(form, 64, 4096, 4096, device=CPU_DEVICE, random=False)
    )
    default = bound.config_spec.default_config()
    assert default.config["pid_type"] == "flat"
    sample = helion.Config(**{**default.config, "tcgen05_epi_warp_groups": 2})
    with pytest.raises(exc.InvalidConfig, match="persistent pid type"):
        bound.config_spec.normalize(helion.Config(**sample.config))
    bound.config_spec.normalize(sample, _fix_invalid=True)
    assert sample.config.get("tcgen05_epi_warp_groups", 1) == 1


def test_masked_ring_reads_one_ahead_on_two_groups() -> None:
    """Beside a mask the ring's operand reads one subtile ahead, and the
    chain's two exact-shape operands keep two groups at the deep AB ring
    (no short-K cap)."""
    (form,) = [e for e in INDUCTOR_EPILOGUES if e.name == "masked_gelu_grad"]
    bound = form.kernel._bind_isolated(
        inductor_epilogue_args(form, 8192, 4096, 1024, device=CPU_DEVICE, random=False)
    )
    default = bound.config_spec.default_config()
    assert default.block_sizes[:2] == [256, 256]
    assert default.config["tcgen05_epi_warp_groups"] == 2
    assert default.config["tcgen05_ab_stages"] > 3
    assert default.config["tcgen05_aux_prefetch_subtiles"] == 1


def test_two_masks_take_the_capped_three_group_ring() -> None:
    """Two masks over a short K loop take the ring's AB cap (four stages on
    the 256x128 pair) and its third group, where a lone mask keeps two groups
    at the deepest ring
    (``test_register_mask_epilogue_runs_two_groups_over_a_short_k_loop``)."""
    (form,) = [e for e in INDUCTOR_EPILOGUES if e.name == "two_mask"]
    bound = form.kernel._bind_isolated(
        inductor_epilogue_args(form, 8192, 2048, 512, device=CPU_DEVICE, random=False)
    )
    default = bound.config_spec.default_config()
    assert default.block_sizes[:2] == [256, 128]
    assert default.config["tcgen05_epi_warp_groups"] == 3
    assert default.config["tcgen05_ab_stages"] == 4
    assert default.config["tcgen05_aux_prefetch_subtiles"] == 1


def test_long_k_ring_keeps_the_deepest_ab_ring() -> None:
    """Over 64 k-blocks the ring keeps two groups and the AB stages their
    rings leave (the MMA wants them), not the short loop's three groups at
    three stages."""
    (form,) = [e for e in INDUCTOR_EPILOGUES if e.name == "gelu_grad"]
    bound = form.kernel._bind_isolated(
        inductor_epilogue_args(form, 4096, 2048, 4096, device=CPU_DEVICE, random=False)
    )
    default = bound.config_spec.default_config()
    assert default.block_sizes[:2] == [256, 256]
    assert default.config["tcgen05_epi_warp_groups"] == 2
    assert default.config["tcgen05_aux_prefetch_subtiles"] == 2
    assert default.config["tcgen05_ab_stages"] > 3


@pytest.mark.parametrize(
    ("k", "groups", "ab_stages"), ((1024, 2, 5), (4096, 1, 6)), ids=("short", "long")
)
def test_register_mask_epilogue_runs_two_groups_over_a_short_k_loop(
    k: int, groups: int, ab_stages: int
) -> None:
    """A boolean mask read on registers bounds the 256x256 pair by its
    epilogue over at most 16 k-blocks: two groups and the one-deep ring at
    the five AB stages the groups' rings leave (a mask leaves L1 alone, so
    the ring's AB cap stays off); a long K loop keeps one group's deeper
    ring."""
    (form,) = [e for e in INDUCTOR_EPILOGUES if e.name == "dropout"]
    bound = form.kernel._bind_isolated(
        inductor_epilogue_args(form, 8192, 4096, k, device=CPU_DEVICE, random=False)
    )
    default = bound.config_spec.default_config()
    assert default.block_sizes[:2] == [256, 256]
    assert default.config["tcgen05_epi_warp_groups"] == groups
    assert default.config["tcgen05_ab_stages"] == ab_stages
    if groups == 2:
        assert default.config["tcgen05_epi_subtile_n"] == 32
        assert default.config["tcgen05_aux_prefetch_subtiles"] == 1


# One-CTA multi-group defaults whose coverage carriers come from the aux-hoist
# witnesses (GELU backward, two geometries) or from the seeds (FP32 erf).
@pytest.mark.parametrize(
    ("kernel", "shape"),
    (
        ("gelu_grad", (6272, 4096, 1024)),
        ("gelu_grad", (25216, 768, 192)),
        ("fp32_erf", (6272, 4096, 1024)),
    ),
)
def test_multi_group_default_keeps_the_coverage_population(
    kernel: str, shape: tuple[int, int, int]
) -> None:
    """The default's epilogue warp groups stay out of the coverage
    carriers drawn from the seeds (``coverage_seed_carriers``): a carrier
    holds every group it does not declare at its legacy mode, or the
    population step refuses its witnesses (both aux-hoist witnesses and the
    swizzle's seed carriers were refused). The hoist stays off where one
    group does not admit it, and every declared witness reaches the initial
    population."""
    m, n, k = shape
    if kernel == "gelu_grad":
        (form,) = [e for e in INDUCTOR_EPILOGUES if e.name == "gelu_grad"]
        args = inductor_epilogue_args(form, m, n, k, device=CPU_DEVICE, random=False)
        bound = form.kernel._bind_isolated(args)
    else:
        args = (
            torch.empty((m, k), dtype=torch.bfloat16),
            torch.empty((k, n), dtype=torch.bfloat16),
            torch.empty((m, n), dtype=torch.float32),
            torch.empty((m, n), dtype=torch.float32),
        )
        bound = _fp32_erf_mm._bind_isolated(args)
    spec = bound.config_spec
    default = spec.default_config()
    # GELU backward's capped short-K ring runs a third group
    assert default.config["tcgen05_epi_warp_groups"] == (
        3 if kernel == "gelu_grad" else 2
    )
    if kernel == "gelu_grad" and shape == (6272, 4096, 1024):
        # The one-CTA AB envelope prices one group's C ring: beside several
        # groups' rings the 128x256 tile fits three 64-deep AB stages at most
        # (four need 262 KB of the 232 KB B200 cap beside two groups, which
        # NVVM refused), and over the 16 k-blocks the ring keeps two of them
        # (96 KiB), beside three groups.
        assert default.block_sizes[:2] == [128, 256]
        assert default.config["tcgen05_ab_stages"] == 2
        # The exact-shape operand reads two 32-column subtiles ahead.
        assert default.config["tcgen05_epi_subtile_n"] == 32
        assert default.config["tcgen05_aux_load_placement"] == "pre_acc_wait"
        assert default.config["tcgen05_aux_prefetch_subtiles"] == 2
        code = bound.to_code(default)
        assert (
            "tcgen05_ab_pipeline = cutlass.pipeline.PipelineTmaUmma.create("
            "num_stages=2," in code
        )
        assert "tcgen05_epi_group = " in code
        assert "tcgen05_aux_ring_0_2" in code
    groups = {group.key: group for group in spec.compiler_coverage_groups}
    assert "tcgen05_aux_fragment_hoist" not in groups
    assert all(
        witness.carrier.config.get("tcgen05_epi_warp_groups", 1) == 1
        for witness in groups["tcgen05_l2_swizzle_size"].witnesses
    )
    state = random.getstate()
    try:
        with bound.env:
            search = LFBOTreeSearch(
                bound,
                args,
                **LFBOTreeSearch.get_kwargs_from_profile(
                    get_effort_profile("full"), bound.settings
                ),
            )
            random.seed(2026091539)
            checked_initial_population(search)
    finally:
        random.setstate(state)


def _gelu_mm(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``gelu(acc)``: the exact erf form, no auxiliary operand."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = torch.nn.functional.gelu(acc)


def _bias_gelu_mm(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, bias: torch.Tensor
) -> None:
    """``gelu(acc + bias)``: the erf beside an auxiliary row."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = torch.nn.functional.gelu(acc + bias[cols])


def _silu_mm(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``silu(acc)``: a transcendental chain without an erf."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = torch.nn.functional.silu(acc)


def _tanh_mm(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``tanh(acc)``: one transcendental op, no auxiliary operand."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = torch.tanh(acc)


def _scalar_erf_mm(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, scale: torch.Tensor
) -> None:
    """``acc * erf(scale)``: the erf of a tile-uniform scalar, not of the
    accumulator."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = acc * torch.erf(scale[()])


def _gelu_row_sums_mm(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, part: torch.Tensor
) -> None:
    """``gelu(acc)`` beside the accumulator's row sums per N tile: a
    row-reduction sink of the epilogue (``tcgen05.row_reduction``)."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = torch.nn.functional.gelu(acc)
        part[rows, cols.id] = torch.sum(acc, dim=-1)


def _gelu_row_store_mm(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, pos: torch.Tensor
) -> None:
    """``gelu(acc)`` stored to the rows ``pos`` lists: a row-scatter sink of
    the epilogue (``tcgen05.row_scatter``), which has no output ring."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[pos[rows], cols] = torch.nn.functional.gelu(acc).to(out.dtype)


def _gelu_row_add_mm(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, pos: torch.Tensor
) -> None:
    """``gelu(acc)`` added into the rows ``pos`` lists by a relaxed atomic:
    the other row-scatter sink."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        hl.atomic_add(
            out, [pos[rows], cols], torch.nn.functional.gelu(acc).to(out.dtype)
        )


_ACTIVATION_KERNELS = {
    "gelu": helion.kernel(
        _gelu_mm, backend="cute", static_shapes=True, autotune_effort="none"
    ),
    "gelu_reserved_sms": helion.kernel(
        _gelu_mm,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        persistent_reserved_sms=32,
    ),
    "gelu_fast_math": helion.kernel(
        _gelu_mm,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        fast_math=True,
    ),
    "bias_gelu": helion.kernel(
        _bias_gelu_mm, backend="cute", static_shapes=True, autotune_effort="none"
    ),
    "silu": helion.kernel(
        _silu_mm,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[exc.FastMathUnused],
    ),
    "tanh": helion.kernel(
        _tanh_mm,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[exc.FastMathUnused],
    ),
    "scalar_erf": helion.kernel(
        _scalar_erf_mm,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[exc.FastMathUnused],
    ),
    "gelu_row_sums": helion.kernel(
        _gelu_row_sums_mm, backend="cute", static_shapes=True, autotune_effort="none"
    ),
    "gelu_row_store": helion.kernel(
        _gelu_row_store_mm, backend="cute", static_shapes=True, autotune_effort="none"
    ),
    "gelu_row_add": helion.kernel(
        _gelu_row_add_mm, backend="cute", static_shapes=True, autotune_effort="none"
    ),
}


def _bind_activation(kernel: str, m: int, n: int, k: int) -> BoundKernel[object]:
    args = [
        torch.empty((m, k), dtype=torch.bfloat16),
        torch.empty((k, n), dtype=torch.bfloat16),
        torch.empty((m, n), dtype=torch.bfloat16),
    ]
    if kernel == "bias_gelu":
        # An FP32 row, which no default stages: the direct entry of a 16-bit
        # row is promoted with the row staged ahead of the accumulator wait
        # (``_direct_entry_staged_row``, ``repair.promoted_row_epilogue``).
        args.append(torch.empty((n,), dtype=torch.float32))
    if kernel == "scalar_erf":
        args.append(torch.empty((), dtype=torch.float32))
    if kernel == "gelu_row_sums":
        # a column for every N tile of the narrowest (16-wide) tile
        args.append(torch.empty((m, -(-n // 16)), dtype=torch.float32))
    if kernel in ("gelu_row_store", "gelu_row_add"):
        # the row of the output each row of the product goes to
        args.append(torch.empty((m,), dtype=torch.int64))
    return _ACTIVATION_KERNELS[kernel]._bind_isolated(tuple(args))


def test_exposed_erf_epilogue_seeds_two_groups_beside_the_direct_entry() -> None:
    """A GELU GEMM of whole 256x256 tiles keeps the FFI direct-entry pair as
    its default, on one epilogue group; at the largest K extent (3072) and
    the most tiles per pair (two: 128 tiles on 74 pairs) the gate admits,
    the role-local pair on two groups is a seed the search times first: the
    twin of the deepest-ring pair seed, which the search's own
    normalization keeps on two groups and which renders the grouped
    epilogue. Its 128 pair tiles walk the 74 pairs in two rounds, so the
    seed list holds it on the even grid (``seeds.even_round_seed_configs``
    puts each such seed's twin in its place) and the lead, named by value,
    is that twin."""
    bound = _bind_activation("gelu", 2048, 4096, 3072)
    spec = bound.config_spec
    default = spec.default_config()
    assert default.config["tcgen05_tvm_ffi_launch"] is True
    assert default.config.get("tcgen05_epi_warp_groups", 1) == 1
    (lead,) = spec.autotuner_lead_seeds
    assert lead in spec.compiler_seed_configs
    assert "cute_tcgen05_default_tile" in spec.autotuner_heuristics
    assert lead.block_sizes == [256, 256, 64]
    assert lead.config["tcgen05_cluster_m"] == 2
    assert lead.config["tcgen05_epi_warp_groups"] == 2
    assert lead.config["tcgen05_persistent_grid_rounds"] == "even"
    # the seed as the heuristic names it, which left the list for its twin
    cap_grid = helion.Config(
        **{
            key: value
            for key, value in lead.config.items()
            if key != "tcgen05_persistent_grid_rounds"
        }
    )
    assert cap_grid not in spec.compiler_seed_configs
    one_group = {
        key: value
        for key, value in lead.config.items()
        if key != "tcgen05_epi_warp_groups"
    }
    assert helion.Config(**one_group) in spec.compiler_seed_configs
    # (the pair's own seeds: a dense aligned-N seed names the pair's blocks
    # for another tile, ``tcgen05_tile_n``, on a ring of its own)
    assert (
        max(
            seed.config["tcgen05_ab_stages"]
            for seed in spec.compiler_seed_configs
            if seed.block_sizes == [256, 256, 64]
            and not seed.config.get("tcgen05_tile_n")
        )
        == lead.config["tcgen05_ab_stages"]
    )
    transferred = ConfigGeneration(spec).transfer_seed(lead)
    assert transferred is not None
    searched = transferred[1].config
    assert searched["tcgen05_epi_warp_groups"] == 2
    assert searched["tcgen05_tvm_ffi_launch"] is False
    assert searched["tcgen05_layout_strategy"] == "default"
    code = bound.to_code(lead)
    assert "tcgen05_epi_group = tcgen05_warp_idx // cutlass.Int32(4)" in code
    assert "tcgen05_epi_active = tcgen05_warp_idx < cutlass.Int32(8)" in code
    # No seed beside a default that a heuristic promoted in the base direct
    # entry's place (here the seed's one-group twin). A GELU GEMM whose
    # direct entry the heuristic replaces fails this term alone
    # (``test_default_tile_runs_two_groups_without_an_auxiliary_operand``);
    # the others fail further terms: a small grid has no direct entry, and a
    # batched GEMM, whose direct entry is promoted to walk its batches
    # slowest, keeps no second group (the groups need a rank-2 matmul).
    exposed = CuteTcgen05DefaultTileHeuristic.exposed_epilogue_seed_configs
    assert exposed(bound.env) == [cap_grid]
    # Nor for facts without an output ring (a row-scatter sink, whose walk
    # runs one group). No kernel has them beside a direct entry today, and a
    # scatter kernel's facts record no erf either
    # (``test_row_scatter_sinks_keep_one_epilogue_group``), so this kernel's
    # facts are edited to show the term alone.
    state = spec._cute_tcgen05_config
    facts = state.pipeline_smem_facts
    assert facts is not None and not facts.no_output_ring
    state.pipeline_smem_facts = facts._replace(no_output_ring=True)
    assert exposed(bound.env) == []
    state.pipeline_smem_facts = facts
    assert exposed(bound.env) == [cap_grid]
    spec.compiler_default_config = helion.Config(**one_group)
    assert exposed(bound.env) == []


def test_an_exposed_erf_lead_over_a_streamed_operand_carries_its_policy() -> None:
    """A GELU GEMM one pair tile tall reads every panel of B once, so its
    seeds load B under ``evict_first``
    (``seeds.streamed_operand_seed_configs`` puts each seed's twin in its
    place). The lead is named by value: it is the twin of the two-group
    seed, not the plain seed that left the list."""
    spec = _bind_activation("gelu", 256, 32768, 3072).config_spec
    (lead,) = spec.autotuner_lead_seeds
    assert lead in spec.compiler_seed_configs
    assert lead.config["tcgen05_epi_warp_groups"] == 2
    assert lead.config["tcgen05_l2_policy_b"] == "evict_first"
    plain = {
        key: value for key, value in lead.config.items() if key != "tcgen05_l2_policy_b"
    }
    assert helion.Config(**plain) not in spec.compiler_seed_configs


# Each case fails one term of the gate that the kernel above (GELU,
# 2048x4096x3072) passes; the small grid fails two (it has no direct entry,
# and a promoted default).
@pytest.mark.parametrize(
    ("kernel", "shape"),
    (
        # K=3200, past the longest K loop measured, whichever K tile counts
        # it: 50 of the 64-deep k-blocks, 25 of the 128-deep ones
        ("gelu", (2048, 4096, 3200)),
        # 160 tiles on 74 pairs: three tiles per pair
        ("gelu", (4096, 2560, 3072)),
        # 128 tiles on the 58 pairs that 32 reserved SMs leave the
        # persistent launch: three tiles on twelve of them
        ("gelu_reserved_sms", (2048, 4096, 3072)),
        # fewer 128x128 tiles than SMs: the small-grid pair default
        ("gelu", (1024, 1024, 1024)),
        # the approximate erf
        ("gelu_fast_math", (2048, 4096, 3072)),
        # an auxiliary row beside the erf, in FP32: it keeps the direct
        # entry as it is, where a 16-bit row's is promoted with the row
        # staged, which fails the gate's first term as well
        ("bias_gelu", (2048, 4096, 3072)),
        # a transcendental chain without an erf
        ("silu", (2048, 4096, 3072)),
        # an erf that does not read the accumulator
        ("scalar_erf", (2048, 4096, 3072)),
    ),
    ids=(
        "long_k",
        "many_tiles",
        "reserved_sms",
        "small_grid",
        "fast_math",
        "bias",
        "silu",
        "scalar_erf",
    ),
)
def test_exposed_erf_epilogue_seed_needs_every_term_of_its_gate(
    kernel: str, shape: tuple[int, int, int]
) -> None:
    """Without one term of the gate no seed carries a second epilogue group
    and the search is given no lead seed."""
    spec = _bind_activation(kernel, *shape).config_spec
    facts = spec._cute_tcgen05_config.pipeline_smem_facts
    # (transcendental for the scalar erf as well, which
    # ``transcendental_op_count`` counts as an op of the chain: its case
    # fails the erf term alone, not the group search's)
    assert facts is not None and facts.epilogue_transcendental
    assert facts.epilogue_erf == (kernel not in ("silu", "scalar_erf"))
    assert facts.has_auxiliary_loads == (kernel == "bias_gelu")
    assert (spec.compiler_default_config is not None) == (shape == (1024, 1024, 1024))
    assert spec.autotuner_lead_seeds == []
    assert all(
        seed.config.get("tcgen05_epi_warp_groups", 1) == 1
        for seed in spec.compiler_seed_configs
    )


def test_exposed_erf_epilogue_seed_needs_the_sm_count() -> None:
    """The tiles per pair are counted against the device's SMs: without
    their count (a device ``get_num_sm`` does not know) a grid of two
    256x256 tiles, which keeps the direct entry, gets no seed."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=0,
    ):
        spec = _bind_activation("gelu", 256, 512, 3072).config_spec
    assert spec._cute_tcgen05_config.device_sm_count == 0
    assert spec.compiler_default_config is None
    assert spec.default_config().config["tcgen05_tvm_ffi_launch"] is True
    assert spec.autotuner_lead_seeds == []


# Each shape takes a tile of the heuristic's own in the base default's place:
# the 256x128 pair where the direct entry's 96 pair tiles are 1.3 waves of
# 74 pairs (over 48 k-blocks and over 128), the same pair on an N no
# 256-wide tile divides, and the one-CTA 128x256 tile over M = 197 * 128.
@pytest.mark.parametrize(
    ("kernel", "shape", "block_sizes"),
    (
        ("gelu", (8192, 768, 3072), [256, 128, 64]),
        ("tanh", (8192, 768, 8192), [256, 128, 64]),
        ("silu", (32768, 384, 192), [256, 128, 64]),
        ("gelu", (25216, 768, 192), [128, 256, 64]),
    ),
    ids=("pair_k_3072", "pair_k_8192", "pair_n_384", "one_cta"),
)
def test_default_tile_runs_two_groups_without_an_auxiliary_operand(
    kernel: str, shape: tuple[int, int, int], block_sizes: list[int]
) -> None:
    """A transcendental chain that reads no auxiliary operand runs the tile
    the heuristic takes on two epilogue warp groups, without the register
    ring: there is no operand to read ahead, and the ring's ``pre_acc_wait``
    is an ``InvalidConfig`` for such a kernel, which dropped the heuristic
    and left the base default (the direct-entry pair on one group over whole
    256x256 tiles, the flat 128x16x16 tile elsewhere)."""
    bound = _bind_activation(kernel, *shape)
    spec = bound.config_spec
    state = spec._cute_tcgen05_config
    facts = state.pipeline_smem_facts
    assert facts is not None and facts.epilogue_transcendental
    assert not state.aux_kernel_detected
    assert spec.compiler_default_config is not None
    assert "cute_tcgen05_default_tile" in spec.autotuner_heuristics
    default = spec.default_config()
    assert default.block_sizes == block_sizes
    assert default.config["tcgen05_cluster_m"] == (2 if block_sizes[0] == 256 else 1)
    assert default.config["tcgen05_epi_warp_groups"] == 2
    assert default.config.get("tcgen05_tvm_ffi_launch", False) is False
    # nothing of the ring
    assert default.config["tcgen05_epi_subtile_n"] is None
    assert "tcgen05_aux_load_placement" not in default.config
    assert "tcgen05_aux_prefetch_subtiles" not in default.config
    # The promoted tile has its second group: the two-group lead seed is for
    # the GELU GEMM that keeps the direct entry (8192x768x3072 is within
    # that seed's K and tile bounds, and got it while the heuristic was
    # dropped).
    assert spec.autotuner_lead_seeds == []
    assert (
        CuteTcgen05DefaultTileHeuristic.exposed_epilogue_seed_configs(bound.env) == []
    )
    assert "tcgen05_epi_group = " in bound.to_code(default)


# The shapes at which the GELU GEMM alone takes a second epilogue group: the
# heuristic's own pair in the direct entry's place and in the flat tile's,
# and the two-group lead seed beside the direct entry.
@pytest.mark.parametrize(
    ("shape", "pair_tile"),
    (
        ((8192, 768, 3072), [256, 128, 64]),
        ((32768, 384, 192), [256, 128, 64]),
        ((2048, 4096, 3072), [256, 256, 64]),
    ),
    ids=("pair_for_direct_entry", "pair_for_flat_tile", "lead_seed"),
)
def test_row_reduction_sinks_keep_one_epilogue_group(
    shape: tuple[int, int, int], pair_tile: list[int]
) -> None:
    """A row-reduction sink beside the GELU store walks the accumulator on
    one group of four epilogue warps, and normalization refuses a second
    group. Such a kernel gets neither the two-group default tile nor the
    two-group lead seed: it keeps the base default, which renders the sink's
    walk."""
    bound = _bind_activation("gelu_row_sums", *shape)
    spec = bound.config_spec
    state = spec._cute_tcgen05_config
    facts = state.pipeline_smem_facts
    assert facts is not None and facts.epilogue_erf
    assert facts.exchange_bytes  # the sink
    assert not state.aux_kernel_detected
    assert spec.compiler_default_config is None
    assert "cute_tcgen05_default_tile" not in spec.autotuner_heuristics
    assert spec.autotuner_lead_seeds == []
    assert (
        CuteTcgen05DefaultTileHeuristic.exposed_epilogue_seed_configs(bound.env) == []
    )
    assert all(
        seed.config.get("tcgen05_epi_warp_groups", 1) == 1
        for seed in spec.compiler_seed_configs
    )
    default = spec.default_config()
    assert default.config.get("tcgen05_epi_warp_groups", 1) == 1
    assert "tcgen05_red_tAcc = " in bound.to_code(default)
    # what the second group would be: a role-local pair seed of the tile on
    # two groups
    pair = next(
        seed
        for seed in spec.compiler_seed_configs
        if seed.block_sizes == pair_tile
        and seed.config.get("tcgen05_cluster_m") == 2
        and seed.config.get("tcgen05_tvm_ffi_launch") is False
    )
    two_groups = helion.Config(**{**pair.config, "tcgen05_epi_warp_groups": 2})
    with pytest.raises(exc.InvalidConfig, match="one group of four warps"):
        bound.to_code(two_groups)


@pytest.mark.parametrize(("m", "n"), [(8000, 768), (8192, 752)])
def test_row_reduction_edge_keeps_single_group_tile(m: int, n: int) -> None:
    """The edge store already uses a single group. Losing the tile
    heuristic here would revert the 256x256 pair to a flat 128x16 tile.
    """
    bound = _bind_activation("gelu_row_sums", m, n, 3072)
    spec = bound.config_spec
    assert spec.compiler_default_config is not None
    default = spec.default_config()
    assert default.block_sizes == [256, 256, 64]
    assert default.config.get("tcgen05_epi_warp_groups", 1) == 1
    assert "tcgen05_red_tAcc = " in bound.to_code(default)


# Each kind of row-scatter sink, at a shape where the GELU GEMM alone takes
# a second epilogue group: the heuristic's pair in the direct entry's place,
# and the two-group lead seed beside the direct entry.
@pytest.mark.parametrize(
    ("kernel", "shape", "pair_tile"),
    (
        ("gelu_row_store", (8192, 768, 3072), [256, 128, 64]),
        ("gelu_row_add", (2048, 4096, 3072), [256, 256, 64]),
    ),
    ids=("indexed_store", "atomic_add"),
)
def test_row_scatter_sinks_keep_one_epilogue_group(
    kernel: str, shape: tuple[int, int, int], pair_tile: list[int]
) -> None:
    """A GELU GEMM that scatters its rows from the epilogue (an indexed row
    store, a relaxed atomic add) stores from registers, with no output ring:
    code generation refuses a second epilogue group, which needs the
    TMA-store epilogue, and the search fixups keep it all the same. Such a
    kernel gets neither the two-group default tile nor the two-group lead
    seed: it keeps the base default, which renders the scatter's walk."""
    bound = _bind_activation(kernel, *shape)
    spec = bound.config_spec
    state = spec._cute_tcgen05_config
    facts = state.pipeline_smem_facts
    assert facts is not None and facts.epilogue_transcendental
    assert facts.no_output_ring  # the sink
    assert not facts.exchange_bytes
    assert not state.aux_kernel_detected
    assert spec.compiler_default_config is None
    assert "cute_tcgen05_default_tile" not in spec.autotuner_heuristics
    assert spec.autotuner_lead_seeds == []
    assert (
        CuteTcgen05DefaultTileHeuristic.exposed_epilogue_seed_configs(bound.env) == []
    )
    assert all(
        seed.config.get("tcgen05_epi_warp_groups", 1) == 1
        for seed in spec.compiler_seed_configs
    )
    default = spec.default_config()
    assert default.config.get("tcgen05_epi_warp_groups", 1) == 1
    assert "tcgen05_scat_roff" in bound.to_code(default)
    # what the second group would be: a persistent pair seed of the tile on
    # two groups, which the search fixups leave on two
    pair = next(
        seed
        for seed in spec.compiler_seed_configs
        if seed.block_sizes == pair_tile
        and seed.config.get("tcgen05_cluster_m") == 2
        and seed.config.get("tcgen05_cluster_n") == 1
        and seed.config.get("pid_type", "flat").startswith("persistent")
    )
    two_groups = {**pair.config, "tcgen05_epi_warp_groups": 2}
    repaired = dict(two_groups)
    spec.normalize(repaired, _fix_invalid=True)
    assert repaired["tcgen05_epi_warp_groups"] == 2
    with pytest.raises(exc.InvalidConfig, match="role-local TMA-store epilogue"):
        bound.to_code(helion.Config(**two_groups))


@pytest.mark.parametrize(
    ("kernel", "shape"),
    (
        ("gelu_row_store", (8192, 768, 3072)),
        ("gelu_row_add", (2048, 4096, 3072)),
    ),
    ids=("indexed_store", "atomic_add"),
)
def test_row_scatter_sinks_search_no_subtile_loop_form(
    kernel: str, shape: tuple[int, int, int]
) -> None:
    """A row-scatter sink stores from registers: its walk is not the
    per-subtile loop of the TMA-store epilogue, and every form of
    ``tcgen05_epi_subtile_loop`` renders one kernel. So the knob is off the
    search surface of such a kernel and none of its seeds carries the rolled
    loop's stamp, which the seeds of a GELU GEMM that stores its tile do not
    need either (the store lowering rolls an erf chain's loop by itself)."""
    bound = _bind_activation(kernel, *shape)
    spec = bound.config_spec
    state = spec._cute_tcgen05_config
    assert not surface.epilogue_subtile_loop_search_enabled(state)
    assert LOOP not in surface.optional_fragments(state, for_search=True)
    assert LOOP in surface.optional_fragments(state, for_search=False)
    assert all(LOOP not in seed.config for seed in spec.compiler_seed_configs)
    default = spec.default_config()
    code = bound.to_code(default)
    for form in ("rolled", "unrolled"):
        assert bound.to_code(helion.Config(**{**default.config, LOOP: form})) == code
    stored = _bind_activation("gelu", 2048, 4096, 3072).config_spec
    assert surface.epilogue_subtile_loop_search_enabled(stored._cute_tcgen05_config)
