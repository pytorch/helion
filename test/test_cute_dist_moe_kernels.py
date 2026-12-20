"""Dist-MoE's Helion kernels under pretuned_kernels/dist_moe/kernels bind on the CPU.

Each recorded kernel has the configuration and argument facts of one binding its
benchmark cells ran (test/data/cute_dist_moe_kernels.json, produced outside
this repository from the records of the cells' runs), rendered for the device
that binding ran on. Three cases whose bindings all hold 24,576 rows bind at
256 rows (their ``shrunk`` field says what changed).
"""

from __future__ import annotations

import ast
from dataclasses import replace
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import textwrap
from unittest.mock import patch

import numpy
import pytest
import torch

import helion
from helion._compiler.cute import launch_shape
from helion._compiler.cute import target_facts
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion.dist_moe.kernels.helion_blockscaled_activation import (
    _fill_situ_bf16_factors,
)
from helion.dist_moe.kernels.helion_blockscaled_activation import _fill_swiglu_bf16_gate
from helion.dist_moe.kernels.helion_routing_chunks import snapshot_chunks
from helion.language.constexpr import ConstExpr
from helion.runtime.kernel import Kernel
from helion.runtime.ref_mode import RefMode

pytestmark = pytest.mark.cpu_only

CASES = json.loads(
    (Path(__file__).parent / "data" / "cute_dist_moe_kernels.json").read_text()
)
PACKAGE = "helion.dist_moe.kernels"
PAGE = 4096


def _declared_kernel_code(
    kernel: Kernel, args: tuple[object, ...], *, fp_contraction: bool
) -> str:
    """Render a declared CuTe kernel even when the suite uses reference mode."""
    physical = Kernel(
        kernel.fn,
        configs=list(kernel.configs),
        settings=replace(
            kernel.settings, ref_mode=RefMode.OFF, fp_contraction=fp_contraction
        ),
    )
    with cpu_render_target(
        target_facts.GB300, fake_device_sm_count=target_facts.GB300.num_sm
    ):
        return physical._bind_isolated(args).to_code(physical.configs[0])


def test_single_rank_snapshot_separates_grid_and_lanes() -> None:
    # 8,192 top-2 tokens occupy 128 chunks, matching the reduction width.
    bases = torch.empty(1, dtype=torch.int64)
    placement = torch.empty(32_768, dtype=torch.int32)
    args = (bases, 8192, 2, 2, 128, placement)
    code = _declared_kernel_code(
        snapshot_chunks, args, fp_contraction=snapshot_chunks.settings.fp_contraction
    )
    ast.parse(code)
    assert "@cute.kernel" in code


def test_situ_table_rounds_the_squared_tanh_and_one_once() -> None:
    domain = torch.empty(65536, dtype=torch.bfloat16)
    gate = torch.empty(65536, dtype=torch.float32)
    args = (domain, gate, torch.empty_like(gate), 4.0, 25.0)
    code = _declared_kernel_code(_fill_situ_bf16_factors, args, fp_contraction=False)
    # Direct G8 W13 explicitly fuses 1 + tanh(x / 4)**2. An intermediate
    # product rounding gives gate -18 a different E4M3 payload and scale.
    tree = ast.parse(code)
    values = {
        ast.unparse(node.targets[0]): ast.unparse(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
    }
    [(tanh, denominator)] = [
        (ast.unparse(node.left), ast.unparse(node.right))
        for node in ast.walk(tree)
        if isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Div)
        and values.get(ast.unparse(node.left), "").startswith("cute.math.tanh(")
    ]
    factor = f"cutlass.Float32({tanh})"
    assert any(
        values[denominator]
        == f"cute.math.fma({factor}, {factor}, cutlass.Float32({name}))"
        for name, value in values.items()
        if value == "cutlass.Float32(1.0)"
    )


def test_checkout_kernel_import_uses_the_pretuned_source() -> None:
    current = importlib.import_module(f"{PACKAGE}.helion_grouped")
    previous = importlib.import_module(
        "benchmarks.cute.dist_moe.kernels.helion_grouped"
    )
    expected = (
        Path(__file__).parents[1]
        / "pretuned_kernels/dist_moe/kernels/helion_grouped.py"
    )
    assert previous is current
    assert current.__file__ is not None
    assert previous.__file__ is not None
    assert Path(current.__file__).resolve() == expected
    assert Path(previous.__file__).resolve() == expected


@pytest.mark.parametrize("clamped", [False, True])
def test_swiglu_gate_table_setup_renders_with_its_declared_config(
    clamped: bool,
) -> None:
    domain = torch.empty(65536, dtype=torch.bfloat16)
    table = torch.empty(65536, dtype=torch.float32)
    args = (domain, table, clamped, 1.625, 4.75)
    code = _declared_kernel_code(
        _fill_swiglu_bf16_gate,
        args,
        fp_contraction=_fill_swiglu_bf16_gate.settings.fp_contraction,
    )
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_launcher"
        for node in ast.walk(ast.parse(code))
    )


def _tensors(case: dict) -> list[torch.Tensor | None]:
    """The captured argument tensors on the CPU: dtype, shape, strides, storage
    offset, views sharing one storage, each storage's address modulo a page
    (bindings read alignment residues), and the inline values of small integer
    tensors (offsets and sizes a grouped kernel reads). The rest is zeros,
    allocated lazily (``numpy.zeros``): large storages touch no pages."""
    storages = []
    for row in case["storages"]:
        room = numpy.zeros(row["nbytes"] + PAGE, dtype=numpy.uint8)
        start = (row["residue"] - room.ctypes.data) % PAGE
        storages.append(
            torch.from_numpy(room[start : start + row["nbytes"]]).untyped_storage()
        )
    tensors: list[torch.Tensor | None] = []
    for row in case["tensors"]:
        if row is None:
            tensors.append(None)
            continue
        dtype = getattr(torch, row["dtype"])
        x = torch.empty(0, dtype=dtype).set_(
            storages[row["storage"]], row["offset"], row["shape"], row["strides"]
        )
        if "values" in row:
            x.copy_(torch.tensor(row["values"], dtype=dtype).reshape(row["shape"]))
        tensors.append(x)
    return tensors


def _value(node: dict, tensors: list[torch.Tensor | None]) -> object:
    kind = node["t"]
    if kind == "tensor":
        return tensors[node["id"]]
    if kind == "none":
        return None
    if kind in ("bool", "int"):
        return node["v"]
    if kind == "float":
        return float.fromhex(node["v"])
    if kind == "constexpr":
        return ConstExpr(_value(node["v"], tensors))
    raise AssertionError(f"argument kind {kind!r} is not in the case table")


def _render(case: dict) -> str:
    module = importlib.import_module(f"{PACKAGE}.{case['module']}")
    attr = getattr(module, case["kernel"])
    fn = attr.fn if isinstance(attr, Kernel) else attr
    # The tuning record includes the function text. Corrected routing sources
    # and their checked configs use rekeyed records.
    source = textwrap.dedent(inspect.getsource(fn))
    assert hashlib.sha256(source.encode()).hexdigest() == case["source_sha256"]
    config = helion.Config(**case["config"])
    # Every setting the tuning store's binding key holds, as the measured
    # kernel had it: none comes from this process's environment.
    settings = dict(case["settings"])
    settings["ref_mode"] = RefMode(settings["ref_mode"])
    kernel = helion.kernel(fn, config=config, **settings)
    tensors = _tensors(case)
    args = tuple(_value(node, tensors) for node in case["args"])
    facts = getattr(target_facts, case["device"])
    with (
        cpu_render_target(
            facts,
            mma_support=default_cute_mma_support(tcgen05_tf32=True),
            fake_device_sm_count=facts.num_sm,
            matmul_num_sm=facts.num_sm,
            reduction_smem_budget_bytes=facts.smem_capacity_bytes,
        ),
        patch(
            "helion.autotuner.config_spec.num_compute_units",
            return_value=facts.num_sm,
        ),
        patch("helion._compat._supports_tensor_descriptor", return_value=True),
    ):
        return kernel._bind_isolated(args).to_code(config)


# Binds that take more than about 20 s on a loaded host (load average 190
# to 220): 24 to 37 s for the derivative tiles, 14 to 24 s for the other two.
SLOW = {
    "helion_mxfp8_batched_training.gate_derivative_quant_tiles",
    "helion_mxfp8_batched_training.gate_quant_tiles",
    "helion_mxfp8_batched_training.gather_save_pairs",
}


def _marks(case: dict) -> list[pytest.MarkDecorator]:
    marks = []
    if case["id"] in SLOW:
        marks.append(pytest.mark.slow)
    return marks


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_kernel_source_is_the_measured_one(case: dict) -> None:
    """The tuning store keys each measured kernel by its function source hash."""
    module = importlib.import_module(f"{PACKAGE}.{case['module']}")
    attr = getattr(module, case["kernel"])
    fn = attr.fn if isinstance(attr, Kernel) else attr
    source = textwrap.dedent(inspect.getsource(fn))
    assert hashlib.sha256(source.encode()).hexdigest() == case["source_sha256"]


# One case per recorded kernel: each kernel is its own program, so none stands in
# for another; every case binds once. The largest total argument storage per
# case is _mxfp8_gathered_gated_rows's (0.39 GB), then _project_gated_mma's
# (0.19 GB): numpy.zeros allocates the large payload storages lazily and they
# stay untouched; only the small integer tensors are written.
@pytest.mark.parametrize(
    "case",
    [pytest.param(case, marks=_marks(case)) for case in CASES],
    ids=[case["id"] for case in CASES],
)
def test_kernel_binds_at_its_measured_config(case: dict) -> None:
    # The render runs under the suite's launch-shape mode (test/conftest.py
    # turns the strict check on unless the variable is set), and the test
    # leaves the environment alone.
    strict = os.environ.get("HELION_CUTE_LAUNCH_SHAPE_CHECK") == "1"
    source = _render(case)
    assert launch_shape.check_mode().strict == strict
    ast.parse(source)
    assert "@cute.kernel" in source
    for line in source.splitlines():
        if line.endswith(" as _source_module"):
            assert line == f"import {PACKAGE}.{case['module']} as _source_module"


def test_spread_step_stays_inside_int32() -> None:
    """``gather_peer_atoms`` forms ``block * step`` for blocks below ``count``;
    the step its host helper picks keeps that product an int32 and visits
    every row (odd, coprime with ``count``), and is the measured one for the
    row counts the cells ran."""
    spread_step = importlib.import_module(
        f"{PACKAGE}.helion_mxfp8_batched"
    )._spread_step
    assert [spread_step(count) for count in (512, 640, 2432)] == [317, 393, 1503]
    # 514 atoms: where ``| 1`` rounded the even cap 32,640 up to 32,641.
    for count in [514 * 128, *range(128, 2**20 + 1, 128)]:
        step = spread_step(count)
        assert step > 0 and step % 2 == 1, count
        assert math.gcd(step, count) == 1, count
        assert (count - 1) * step <= 2**31 - 1, count
