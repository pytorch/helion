"""pretuned_kernels/dist_moe: a call finds its stored binding, and every stored
binding binds on the CPU with its settings and config.

The tables hold 362 bindings of the 59 kernels (``_dist_moe_bindings.py``).  A
bind is rendered for the device its heuristic file is for: the GB300 for the
sm103 file, the entry's only one.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute import target_facts
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion._testing import import_path

pytestmark = pytest.mark.cpu_only

ROOT = Path(__file__).parents[1]
ENTRY = ROOT / "pretuned_kernels" / "dist_moe"
bindings = import_path(ENTRY / "_dist_moe_bindings.py")
entry = import_path(ENTRY / "dist_moe.py")
ROWS = tuple(bindings.bindings())
# The device model of each heuristic file's bindings.
FILES = {"sm103": "GB300"}
TABLES = {
    compute: import_path(ENTRY / f"_helion_aot_dist_moe_cuda_{compute}.py").TABLE
    for compute in FILES
}

# Kernels whose binds take more than about 10 s (13 to 33 s on a quiet host).
SLOW = {
    "helion_mxfp8_batched_training.gate_derivative_quant_tiles",
    "helion_mxfp8_batched_training.gate_quant_tiles",
    "helion_mxfp8_batched_training.gather_quant_pairs",
    "helion_mxfp8_batched_training.gather_save_pairs",
}


def _cases() -> list[object]:
    """Every binding of every file.  The pull-request tier binds one binding
    per kernel and file, the one with the least argument storage; the others
    and the kernels of ``SLOW`` run in the slow tier."""
    cases = []
    for compute, table in TABLES.items():
        first: dict[str, object] = {}
        for row in table.rows:
            if row.name not in first or row.nbytes < first[row.name].nbytes:
                first[row.name] = row
        for row in table.rows:
            quick = first[row.name] is row and row.name not in SLOW
            cases.append(
                pytest.param(
                    compute,
                    row,
                    marks=[] if quick else [pytest.mark.slow],
                    id=f"{compute}-{row.name}-{row.binding}",
                )
            )
    return cases


def test_the_tables_hold_the_benchmark_kernels() -> None:
    cases = json.loads((ROOT / "test/data/cute_dist_moe_kernels.json").read_text())
    assert {row.name for row in ROWS} == {case["id"] for case in cases}
    assert len({row.binding for row in ROWS}) == len(ROWS)
    assert TABLES["sm103"].rows == ROWS


def test_a_call_finds_its_binding_by_layout() -> None:
    table = TABLES["sm103"]
    for row in ROWS:
        arguments = bindings.Arguments(row, "cpu")
        assert table.find(row.name, *arguments.values) is row, row.binding
        if table.find(row.name, *arguments.values[:-1]) is not None:
            raise AssertionError(f"{row.binding}: found without its last argument")


def test_a_layout_the_tables_do_not_hold_finds_nothing() -> None:
    table = TABLES["sm103"]
    row = next(row for row in ROWS if row.name == "helion_grouped._project_mma")
    arguments = bindings.Arguments(row, "cpu")
    values = list(arguments.values)
    index = next(i for i, v in enumerate(values) if isinstance(v, torch.Tensor))
    assert table.find(row.name, *values) is row
    # The same tensor two bytes on: another alignment, and no start of a storage.
    tensor = values[index]
    room = torch.zeros(tensor.numel() * tensor.element_size() + 512, dtype=torch.uint8)
    values[index] = torch.empty(0, dtype=tensor.dtype).set_(
        room.untyped_storage(), 1, tensor.shape, tensor.stride()
    )
    assert table.find(row.name, *values) is None
    values[index] = tensor.to(torch.float64)
    assert table.find(row.name, *values) is None
    assert table.find("helion_grouped._project_mma_decode", *arguments.values) is None


def test_a_call_on_a_cpu_has_no_stored_binding() -> None:
    row = next(row for row in ROWS if row.name == "helion_grouped._project_mma")
    arguments = bindings.Arguments(row, "cpu")
    assert entry.heuristic(torch.device("cpu")) is None
    with pytest.raises(LookupError, match="no stored binding"):
        entry.pretuned(row.name)(*arguments.values)


def test_the_check_compares_bits_and_the_bytes_outside_the_fields() -> None:
    zero = torch.zeros(4, dtype=torch.bfloat16)
    entry._compare("zero", zero, zero.clone(), None)
    with pytest.raises(AssertionError, match="differ"):
        # Equal values, another sign bit.
        entry._compare("zero", zero, -zero, None)
    nan = torch.tensor([0x7FC0, 0x7FC1], dtype=torch.int16).view(torch.bfloat16)
    with pytest.raises(AssertionError, match="differ"):
        entry._compare("nan", nan[:1], nan[1:], None)
    # Two bytes that both read as True.
    flags = torch.tensor([1, 2], dtype=torch.uint8).view(torch.bool)
    with pytest.raises(AssertionError, match="differ"):
        entry._compare("flag", flags[:1], flags[1:], None)
    entry._compare("close", zero + 1.0, zero + 1.0078125, (2.0**-7, 0.0))
    memory = torch.zeros(64, dtype=torch.uint8)
    fields = [memory[8:24].view(torch.bfloat16), memory[40:48].view(torch.bfloat16)]
    assert entry._outside(memory, fields) == [(0, 8), (24, 40), (48, 64)]
    assert entry._outside(memory, [memory.view(torch.bfloat16)]) == []
    assert entry._inside(memory, fields[0])
    assert not entry._inside(memory, torch.zeros(2, dtype=torch.bfloat16))


# One case per stored binding and file (362 under the GB300 model): each
# binding is its own program and config, so none stands in for another.  55
# run on a pull request; see ``_cases``.
@pytest.mark.parametrize(("compute", "row"), _cases())
def test_a_stored_binding_binds_with_its_config(compute: str, row: object) -> None:
    arguments = bindings.Arguments(row, "cpu")
    kernel = bindings.kernel_of(row)
    config = helion.Config(**row.config)
    facts = getattr(target_facts, FILES[compute])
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
        source = kernel._bind_isolated(arguments.values).to_code(config)
    ast.parse(source)
    assert "@cute.kernel" in source


def _smallest(name: str) -> object:
    return min((row for row in ROWS if row.name == name), key=lambda row: row.nbytes)


# One case per kernel that has a reference (8): each reference is its own
# program.  The kernels themselves need a GPU; this runs what does not.
@pytest.mark.parametrize("name", sorted(entry.REFERENCES))
def test_a_reference_fills_and_runs_its_smallest_binding(name: str) -> None:
    """The reference's inputs are a function of the seed, its eager program
    runs on them, and it leaves its outputs finite and not all zero."""
    reference = entry.REFERENCES[name]
    row = _smallest(name)
    assert not row.has_pointers or reference.writes_pointers
    one, two = (bindings.Arguments(row, "cpu") for _ in range(2))
    for arguments in (one, two):
        reference.fill(arguments, entry.SEED)
    results = [reference.eager(arguments)() for arguments in (one, two)]
    outputs = []
    for arguments, result in zip((one, two), results, strict=True):
        named = {
            **{
                f"result{i}": t
                for i, t in enumerate(
                    entry._result_tensors(reference.written(arguments, result))
                )
            },
            **reference.views(arguments),
            **{
                n: v
                for n, v in zip(arguments.names, arguments.values, strict=True)
                if isinstance(v, torch.Tensor) and not arguments.holds_pointers(n)
            },
        }
        outputs.append(named)
    assert outputs[0].keys() == outputs[1].keys()
    for key, tensor in outputs[0].items():
        assert torch.equal(tensor, outputs[1][key]), (name, key)
    written = [
        t
        for key, t in outputs[0].items()
        if key in reference.tolerance or key.startswith("result")
    ]
    assert written, name
    for tensor in written:
        assert tensor.float().isfinite().all(), name
    assert any(bool(tensor.count_nonzero()) for tensor in written), name


def test_the_pointer_slots_of_built_arguments_are_zero() -> None:
    row = next(row for row in ROWS if row.has_pointers)
    arguments = bindings.Arguments(row, "cpu")
    name = next(n for n in arguments.names if arguments.holds_pointers(n))
    # The stored addresses are not kept: a slot is zero until a fill writes it.
    assert not arguments[name].count_nonzero()


def test_run_py_reads_the_entry_and_its_hardware() -> None:
    runner = import_path(ROOT / "pretuned_kernels" / "run.py")
    assert "dist_moe" in runner.KERNELS
    assert runner._supported_hardware("dist_moe") == {"gb300"}
