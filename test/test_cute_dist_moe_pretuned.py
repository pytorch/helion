"""pretuned_kernels/dist_moe: a call finds its stored binding, and every stored
binding binds on the CPU with its settings and config.

The tests load every binding from ``helion.dist_moe._bindings`` and render it
for the device named by its heuristic file.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import functools
import json
from pathlib import Path
import threading
from typing import TYPE_CHECKING
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute import target_facts
from helion._hardware import HardwareInfo
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion._testing import import_path
from helion._testing import skipIfRefEager
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.llm.configs import parse_response_configs
from helion.dist_moe import _bindings as presets
from helion.dist_moe import _grouped_default
from helion.dist_moe import grouped_bf16_gemm
from helion.dist_moe.formats import SWIGLU_CLAMP_ALPHA_DEFAULT
from helion.dist_moe.kernels import helion_blockscaled
from helion.dist_moe.kernels import helion_blockscaled_activation
from helion.dist_moe.kernels import helion_grouped
from helion.dist_moe.kernels import helion_mxfp8_batched_training as training
from helion.dist_moe.kernels import helion_routing_bf16
from helion.dist_moe.kernels import helion_routing_chunks
from helion.dist_moe.kernels import helion_swiglu
from helion.dist_moe.kernels import run_kernel
from helion.dist_moe.weighted_return import _weighted_return_pair
from helion.dist_moe.weighted_return import weighted_return_pair
from helion.language.constexpr import ConstExpr
from helion.runtime.ref_mode import RefMode

if TYPE_CHECKING:
    from pretuned_kernels.dist_moe._dist_moe_bindings import Arguments

pytestmark = pytest.mark.cpu_only

ROOT = Path(__file__).parents[1]
ENTRY = ROOT / "pretuned_kernels" / "dist_moe"
bindings = import_path(ENTRY / "_dist_moe_bindings.py")
entry = import_path(ENTRY / "dist_moe.py")
ROWS = tuple(presets.bindings())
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


PUBLISHERS = {"_quant_mx_route_words", "_quant_nv_routes_into_wire"}


def _render_group(row: presets.Binding) -> tuple[str, bool]:
    """Render one local and one peer layout of each publisher on PRs."""
    return row.name, row.kernel in PUBLISHERS and row.args[-1]["t"] == "tensor"


def _cases() -> list[object]:
    """Every binding of every file.  The pull-request tier binds one binding
    per kernel, publication mode and file, the one with the least storage; the others
    and the kernels of ``SLOW`` run in the slow tier."""
    cases = []
    for compute, table in TABLES.items():
        first: dict[tuple[str, bool], presets.Binding] = {}
        for row in table.rows:
            group = _render_group(row)
            if group not in first or row.nbytes < first[group].nbytes:
                first[group] = row
        for row in table.rows:
            quick = first[_render_group(row)] is row and row.name not in SLOW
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


def test_nonfinite_mxfp8_windows_use_reserved_scale() -> None:
    reference = import_path(ENTRY / "_dist_moe_ref_mxfp8.py")
    values = torch.ones((3, 32), dtype=torch.float32)
    values[0, 3] = float("nan")
    values[1, 9] = -float("inf")
    payload, scales = reference._encode(values)
    assert scales[:2].tolist() == [[255], [255]]
    assert payload[:2].float().isnan().all()
    assert scales[2].item() < 255 and payload[2].float().isfinite().all()


def test_canonical_mxfp8_projection_reference_preserves_expert_tails() -> None:
    name = "helion_mxfp8_batched._mxfp8_batched_rows"
    reference = entry.REFERENCES[name]
    row = _smallest(name)
    args = bindings.Arguments(row, "cpu")
    reference.fill(args, entry.SEED)
    assert not args["edges"].any()
    original = args["out"].clone()
    assert torch.equal(reference.eager(args)(), original)
    for operand in ("a", "w"):
        args[operand].fill_(1)
    for scale in ("sa", "sw"):
        args[scale].view(torch.uint8).fill_(127)
    args["w"][2].fill_(2)
    args["sa"][2].view(torch.uint8).fill_(128)
    args["edges"].copy_(torch.tensor([0, 0, 1, 3, 3]))

    out = args["out"]
    expected = out.clone()
    expected[1, :1] = args["a"].size(-1)
    expected[2, :2] = 4 * args["a"].size(-1)
    assert reference.eager(args)() is out
    assert torch.equal(out, expected)


@pytest.mark.parametrize("record_owners", [False, True])
def test_mxfp8_peer_projection_only_writes_owned_slots(record_owners: bool) -> None:
    name = "helion_mxfp8_batched._mxfp8_batched_peer_rows"
    row = _smallest(name)
    arguments = bindings.Arguments(row, "cpu")
    captured = arguments["owners"].clone()
    if not record_owners:
        tensors = list(row.tensors)
        index = row.args[6]["id"]
        owner = tensors[index]
        assert owner is not None and "values" in owner
        tensors[index] = {key: value for key, value in owner.items() if key != "values"}
        arguments = bindings.Arguments(replace(row, tensors=tuple(tensors)), "cpu")

    reference = entry.REFERENCES[name]
    reference.fill(arguments, entry.SEED)
    torch.testing.assert_close(arguments["owners"], captured)
    a, w, sa, sw = arguments.values[:4]
    a.fill_(1)
    for expert in range(w.size(0)):
        w[expert].fill_(expert + 1)
    sa.view(torch.uint8).fill_(127)
    sw.view(torch.uint8).fill_(127)

    owners, routes = arguments["owners"], arguments["routes"]
    expert, source_row = divmod(int(owners[1, 1]), a.size(1))
    a[expert, source_row].fill_(2)
    routes.view(-1)[int(owners[0, 0])] = 2 * owners.size(1)
    owners[1, 0] = -1
    dest0, dest1 = reference.eager(arguments)()
    assert (dest0[0] == 37).all() and (dest1[0] == -37).all()
    assert (dest0[1] == 2 * a.size(-1)).all()
    assert (dest1[1] == 4 * a.size(-1)).all()
    assert (dest1[2] == 3 * a.size(-1)).all()


def test_canonical_mxfp8_training_timings_use_the_captured_padded_counts() -> None:
    name = "helion_mxfp8_batched._mxfp8_batched_rows"
    reference = entry.REFERENCES[name]
    counts = {}
    for row in (r for r in ROWS if r.name == name):
        active = reference.timing_binding(row)
        assert active is not None and active.signature == row.signature
        edges = row.tensors[row.args[5]["id"]]
        assert edges is not None
        if any(edges["values"]):
            assert active is row
            continue
        timed = active.tensors[active.args[5]["id"]]
        assert timed is not None
        values = timed["values"]
        assert values == [i * values[1] for i in range(5)]
        counts[row.cell.split("/")[1]] = values[1]
    assert counts == {
        "smoke": 128,
        "decode": 128,
        "upstream": 128,
        "large-batch": 512,
        "ultra-prefill": 6144,
    }


def test_direct_mxfp8_clamp_preserves_nan_panels() -> None:
    name = "helion_mxfp8_batched._mxfp8_batched_gated_rows"
    row = next(row for row in ROWS if row.name == name and "swiglu_clamped" in row.cell)
    arguments = bindings.Arguments(row, "cpu")
    x = torch.tensor([1.0, float("nan")], dtype=torch.bfloat16)
    y = torch.tensor([float("nan"), 1.0], dtype=torch.bfloat16)
    got = entry.REFERENCES[name]._activate(x, y, arguments)
    assert got.isnan().all()


def _clamp_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    nan, inf = float("nan"), float("inf")
    x = torch.tensor([nan, 2, 7, inf, 2, 2, 2, 2, -inf])
    y = torch.tensor([1, nan, 1, 1, -7, 7, -inf, inf, 1])
    return x, y


def test_clamped_swiglu_backward_masks() -> None:
    reference = import_path(ENTRY / "_dist_moe_ref_gate.py")
    x, y = _clamp_inputs()
    nan = float("nan")
    # With alpha 16 the sigmoid rounds to one at both positive gate inputs.
    for backward in (reference.backward, helion_swiglu._gate_backward):
        dx, dy = backward(x, y, torch.ones_like(x), True, 16.0, 7.0, False, 4.0, 25.0)
        torch.testing.assert_close(
            dx, torch.tensor([nan, nan, 2, 0, -6, 8, -6, 8, nan]), equal_nan=True
        )
        torch.testing.assert_close(
            dy, torch.tensor([nan, 0, 7, 7, 2, 2, 0, 0, nan]), equal_nan=True
        )


def _bf16_encodings() -> torch.Tensor:
    return (
        torch.arange(65536, device=DEVICE, dtype=torch.int32)
        .to(torch.int16)
        .view(torch.bfloat16)
    )


@functools.cache
def _clamped_factors(options: tuple[object, ...]) -> torch.Tensor:
    table = torch.empty((65536, 2), device=DEVICE, dtype=torch.float32)
    training.fill_gate_factors(_bf16_encodings(), table, *options)
    return table.view(torch.int64).flatten()


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.parametrize("kernel", ["gate_quant_tiles", "gate_derivative_quant_tiles"])
@skipIfRefEager("checks the compiled MXFP8 training producers")
def test_mxfp8_clamped_training_panels(kernel: str) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires the recorded GB300 binding")
    row = next(
        r
        for r in ROWS
        if r.kernel == kernel
        and "/smoke/" in r.cell
        and r.cell.endswith("swiglu_clamped")
    )
    args = bindings.Arguments(row, DEVICE)
    ref = import_path(ENTRY / "_dist_moe_ref_mxfp8.py")
    x, y = (v.to(DEVICE) for v in _clamp_inputs())
    options = args.values[-8:-2]
    if kernel == "gate_quant_tiles":
        assert args["xy"] is None
        expected = ref._gate.forward(x, y, *options)[:, None]
    else:
        args["dz"].view(torch.bfloat16).fill_(1.0)
        expected = torch.stack(
            ref._gate.backward(x, y, torch.ones_like(x), *options), dim=1
        )
    # One gate/up pair per row, repeated across the saved BF16 panels.
    q = args["q"].view(torch.float8_e4m3fn)[: x.numel()]
    width = q.size(1) // expected.size(1)
    start = args["h1_bytes"].item() // 2
    pairs = args["arena"].view(torch.bfloat16)[start : start + 2 * x.numel() * width]
    pairs.view(x.numel(), 2, width).copy_(torch.stack((x, y), dim=1)[:, :, None])
    payload, scales = ref._encode(expected.repeat_interleave(width, dim=1))
    indices = ref._scale_indices(*scales.shape, scales.device)
    for launch, factors in (
        (presets.kernel_of(row), None),
        (getattr(training, kernel), _clamped_factors(options)),
    ):
        q.view(torch.uint8).fill_(1)
        args["atoms"].fill_(1)
        launch(*args.values[:-2], factors, None)
        torch.testing.assert_close(
            q.float(), payload.float(), rtol=0, atol=0, equal_nan=True
        )
        assert torch.equal(args["atoms"][indices], scales)


@pytest.mark.cuda
@pytest.mark.parametrize(
    "kernel",
    [
        "_mxfp8_batched_gated_rows",
        "_mxfp8_batched_gate_table_rows",
        "_mxfp8_gathered_gated_rows",
    ],
)
@skipIfRefEager("checks the compiled MXFP8 projection epilogue")
def test_clamped_mxfp8_nan_blocks(kernel: str) -> None:
    """A NaN in either W13 panel poisons only its 32-value scale group."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires the recorded GB300 binding")
    gathered = kernel == "_mxfp8_gathered_gated_rows"
    row = next(
        r
        for r in ROWS
        if r.kernel == kernel
        and (gathered or "/smoke/" in r.cell)
        and r.cell.endswith("swiglu_clamped")
    )
    args = bindings.Arguments(row, DEVICE)
    a, w, sa, sw = args.values[:4]
    # Select column zero of each W13 row. G8 interleaves eight gate and
    # eight up channels. Put a NaN in gate 0 and another in up 32.
    if gathered:
        # Every live row gathers the same E4M3 one-hot vector.
        peer = args["template"].view(torch.float8_e4m3fn)
        peer[:1].fill_(1.0)
        args["ptrs"].fill_(peer.data_ptr())
        args["edges"].copy_(torch.arange(a.size(0) + 1, device=DEVICE) * 128)
    else:
        a[..., 0].fill_(1.0)
    w[..., 0].fill_(1.0)
    w[:, 0, 0].fill_(float("nan"))
    w[:, 64, 0].fill_(2.0)
    w[:, 72, 0].fill_(float("nan"))
    sa.view(torch.uint8).fill_(127)
    sw.view(torch.uint8).fill_(127)
    if kernel == "_mxfp8_batched_gate_table_rows":
        helion_blockscaled_activation._fill_swiglu_bf16_gate(
            _bf16_encodings(),
            args["gate_table"],
            True,
            SWIGLU_CLAMP_ALPHA_DEFAULT,
            args["limit"],
        )
    output = presets.kernel_of(row)(*args.values)
    q, sf = output if gathered else args.values[4:6]
    q = q[:, :128]
    assert q[..., :64].float().isnan().all()
    ref = import_path(ENTRY / "_dist_moe_ref_mxfp8.py")
    ones = torch.ones(32, device=DEVICE)
    payload, scale = ref._encode(
        ref._gate.forward(
            ones,
            ones,
            True,
            SWIGLU_CLAMP_ALPHA_DEFAULT,
            args["limit"],
            False,
            4.0,
            25.0,
        )
    )
    assert (q[..., 64:].view(torch.uint8) == payload.view(torch.uint8)[0]).all()
    codes = sf[:, ref._scale_indices(128, q.size(-1) // 32, sf.device)]
    assert (codes[..., :2] == 255).all()
    assert (codes[..., 2:] == scale).all()


@pytest.mark.cuda
@pytest.mark.parametrize(
    "kernel", ["_quant_mx_route_words", "_quant_nv_routes_into_wire"]
)
def test_published_peer_routes_match_the_local_copy(kernel: str) -> None:
    """Check both ID copies, both counts and the packed rows against eager."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires the recorded GB300 binding")
    row = next(
        r
        for r in ROWS
        if r.kernel == kernel and "/smoke/" in r.cell and r.args[-1]["t"] == "tensor"
    )
    entry.check(row)


@pytest.mark.cuda
def test_mxfp8_gate_factor_leaves_inactive_experts_untouched() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires the recorded GB300 binding")
    name = "helion_mxfp8_batched._mxfp8_batched_gate_table_rows"
    row = next(row for row in ROWS if row.name == name and "/smoke/" in row.cell)
    tensors = list(row.tensors)
    index = row.args[6]["id"]
    edges = tensors[index]
    assert edges is not None and edges["values"] == [0, 128, 256, 384, 512]
    tensors[index] = {**edges, "values": [0, 128, 256, 256, 256]}
    # check() compares the complete allocations, including sentinel q and sf bytes.
    entry.check(replace(row, tensors=tuple(tensors)))


def test_a_call_finds_its_binding_by_layout() -> None:
    table = TABLES["sm103"]
    for row in ROWS:
        arguments = bindings.Arguments(row, "cpu")
        assert table.find(row.name, *arguments.values) is row, row.binding
        if table.find(row.name, *arguments.values[:-1]) is not None:
            raise AssertionError(f"{row.binding}: found without its last argument")


@pytest.mark.cuda
@skipIfRefEager("checks the compiled NVFP4 projection epilogue")
def test_nvfp4_clamped_w13_preserves_nan_panels() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires the recorded GB300 binding")
    row = next(
        r
        for r in ROWS
        if r.kernel == "_nvfp4_g8_batched_gate"
        and "/smoke/" in r.cell
        and r.cell.endswith("swiglu_clamped")
    )
    args = bindings.Arguments(row, DEVICE)
    a, w, sa, sw, out, row_scale, post = args.values[:7]
    # Packed E2M1 ones with unit scales saturate both panels at the limit.
    for tensor in (a, w):
        tensor.view(torch.uint8).fill_(0x22)
    for tensor in (sa, sw, row_scale, post):
        tensor.fill_(1.0)
    # Inject a NaN scale in gate column 0 and up column 1 of the G8 pair.
    for column in (0, 9):
        offset = helion_blockscaled._atom_offset(column, 0, a.size(2))
        sw[:, offset].fill_(float("nan"))
    presets.kernel_of(row)(*args.values)
    assert out[..., :2].isnan().all()
    assert (out[..., 2:] == 56.0).all()


def test_nvfp4_w13_clamp_coefficients_select_the_measured_preset() -> None:
    table = TABLES["sm103"]
    ordinary = next(row for row in ROWS if row.binding == "7fdf5a49f8fd22d2111d96e1")
    arguments = bindings.Arguments(ordinary, "cpu").values
    assert tuple(arguments[-2:]) == (None, None)
    assert table.find(ordinary.name, *arguments) is ordinary
    clamped = table.find(ordinary.name, *arguments[:-2], 1.702, 7.0)
    assert clamped is not None and clamped.binding == "312007738f1e9e8ceaa22985"
    assert table.find(ordinary.name, *arguments[:-2], 1.702, 5.0) is None


def _check_compact_peer_pointers(previous: str, count: int) -> None:
    original = next(row for row in ROWS if row.binding == previous)
    arguments = bindings.Arguments(original, "cpu")
    values = list(arguments.values)
    index = arguments.names.index("ptrs")
    values[index] = arguments["ptrs"][:count]
    table = TABLES["sm103"]
    selected = table.find(original.name, *values)
    assert selected is not None and selected is not original
    assert selected.config["cute_pdl"] is True
    assert selected.config["cute_pdl_release"] == "entry"
    assert not original.config.get("cute_pdl")
    values[index] = values[index][:-1]
    assert table.find(original.name, *values) is None


def test_bf16_peer_words_use_one_pointer_per_received_row() -> None:
    _check_compact_peer_pointers("370494e4d37007e83f9909e4", 16)


@pytest.mark.parametrize(
    "previous",
    [
        "88bf7490c7886615ebf032bd",  # gather_save_pairs
        "08e7ce5f0227d833ce1cf5ae",  # ordinary and clamped SwiGLU
        "3472970ddb51720970184ff3",
        "5af64f687ba559b2ceccff92",
        "9771fcfc406217d09ecf750c",
        "8d95f7a1541dc13f1fe94e31",  # SiTU
        "4b3c53607c2a66e1db0b6bd8",
    ],
)
def test_mxfp8_compact_peer_pointers(previous: str) -> None:
    # Four 128-row atoms, including padding.
    _check_compact_peer_pointers(previous, 512)


def test_clamped_bf16_training_uses_its_preset_with_compact_gather_pointers() -> None:
    original = next(row for row in ROWS if row.binding == "ed3d04dd256779b0ef5762c4")
    arguments = bindings.Arguments(original, "cpu")
    values = list(arguments.values)
    # The public router allocates one int64 pointer per received row.
    compact = arguments["ptrs"][: arguments["capacity"]]
    values[2] = torch.from_numpy(compact.numpy())

    selected = TABLES["sm103"].find(original.name, *values)
    assert selected is not None
    assert selected.binding == "1236754cde810a20144334cd"
    assert selected.config == original.config
    assert selected.settings == original.settings


@pytest.mark.parametrize(
    ("previous", "compact"),
    [
        ("796a9595b70df50677e34378", "d39df73ebb3f1fb58e4f735d"),
        ("019faa549d4cd26949e7352e", "4a45a54d28c8bc3ef705ae68"),
    ],
    ids=["swiglu", "clamped"],
)
def test_bf16_inference_uses_the_live_gather_layout(
    previous: str, compact: str
) -> None:
    original = next(row for row in ROWS if row.binding == previous)
    arguments = bindings.Arguments(original, "cpu")
    values = list(arguments.values)
    values[2] = torch.from_numpy(arguments["ptrs"][: arguments["capacity"]].numpy())
    table = TABLES["sm103"]
    # Give a separate storage the same size, stride and address residue
    # as the view below so that only the alias distinguishes them.
    offsets = arguments["offsets"]
    residue = offsets.data_ptr() % bindings._RESIDUE
    values[5] = bindings._room(8, residue, torch.device("cpu")).view(torch.int64)
    assert table.find(original.name, *values) is None
    # With saved activations disabled the offset argument is a view of
    # the first expert offset, whereas the original used separate storage.
    values[5] = offsets[:1]
    selected = table.find(original.name, *values)
    assert selected is not None and selected.binding == compact


@pytest.mark.parametrize("tcgen05", [True, False])
def test_grouped_tma_operand_policies_survive_search_repair(tcgen05: bool) -> None:
    row = next(row for row in ROWS if row.binding == "9f58bf5c828071ed182b4f47")
    arguments = bindings.Arguments(row, "cpu")
    target = target_facts.GB300
    with (
        cpu_render_target(
            target,
            mma_support=default_cute_mma_support(
                supported_impls=("universal", "warp", "tcgen05")
                if tcgen05
                else ("universal", "warp"),
                tcgen05_f16bf16=tcgen05,
                tcgen05_f8=tcgen05,
            ),
            fake_device_sm_count=target.num_sm,
            matmul_num_sm=target.num_sm,
            reduction_smem_budget_bytes=target.smem_capacity_bytes,
        ),
        patch(
            "helion.autotuner.config_spec.num_compute_units", return_value=target.num_sm
        ),
        patch("helion._compat._supports_tensor_descriptor", return_value=True),
    ):
        bound = presets.kernel_of(row)._bind_isolated(arguments.values)
        gen = ConfigGeneration(bound.config_spec)
        key = "load_eviction_policies"
        if not tcgen05:
            # The SIMT surface still searches every load, including the two
            # offset reads, despite this kernel's grouped semantic proof.
            policies = ["first", "last", "last", "first"]
            plain = helion.Config(
                block_sizes=[64, 128, 32], load_eviction_policies=policies
            )
            selected = gen.unflatten(gen.flatten(plain))
            assert selected[key] == policies
            assert gen.unflatten(gen.flatten(selected))[key] == policies
            return
        field = next(
            dim for dim in bound.config_spec.iter_search_dimensions() if dim.name == key
        )
        assert field.values is not None and len(field.values) == 9
        # This kernel loads two offsets first, followed by its input and weight.
        assert all(
            isinstance(choice, list) and not any(choice[:-2]) for choice in field.values
        )
        assert ["", "", "", "streaming"] in field.values
        plain = helion.Config(**{k: v for k, v in row.config.items() if k != key})
        default = gen.unflatten(gen.flatten(plain))
        assert not default.get(key)
        choice = ["", "", "l2_last", "streaming"]
        # An LLM may choose the default or an advertised policy vector.
        replies = parse_response_configs(
            json.dumps(
                {
                    "configs": [
                        {key: choice},
                        {key: []},
                        {key: 7},
                        {key: ["not a policy"]},
                    ]
                }
            ),
            config_spec=bound.config_spec,
            default_config_dict=plain.config,
            log=Mock(),
        )
        admitted = [
            bound.config_spec.search_proposal(proposal)[0] for proposal in replies
        ]
        assert [proposal.get(key) for proposal in admitted] == [
            choice,
            default.get(key),
        ]
        assert gen.flatten(admitted[1]) == gen.flatten(default)
        selected = gen.unflatten(
            gen.flatten(helion.Config(**(plain.config | {key: choice})))
        )
        assert selected[key] == choice
        assert selected == gen.unflatten(gen.flatten(selected))
        # User overrides may still name equivalent supported policies on all
        # sites, including slots that the search itself leaves untouched.
        aliases = ["", "", "l1_l2_last", "nc_l2_first"]
        for pinned in (aliases, [""] * len(aliases)):
            override = ConfigGeneration(bound.config_spec, overrides={key: pinned})
            assert override.unflatten(override.flatten(plain))[key] == pinned
        source = bound.to_code(selected)
        assert "_cute_tma_l2_evict_first()" in source
        assert "_cute_tma_l2_evict_last()" in source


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


def test_separate_storage_wrappers_do_not_hide_overlapping_bytes() -> None:
    row = next(row for row in ROWS if row.binding == "071fbfec265e07f574b183ca")
    a, weight, offsets, out = bindings.Arguments(row, "cpu").values
    backing = torch.empty(a.nbytes + out.nbytes + 512, dtype=torch.uint8)
    start = -backing.data_ptr() % 256

    def window(offset: int, like: torch.Tensor, extra_bytes: int = 0) -> torch.Tensor:
        data = backing[offset : offset + like.nbytes + extra_bytes].numpy()
        return torch.from_numpy(data).view(like.dtype)[: like.numel()].view_as(like)

    lhs = window(start, a)
    separate = window(start + a.nbytes, out)
    table = TABLES["sm103"]
    assert table.find(row.name, lhs, weight, offsets, separate) is row
    overlap = window(start + 256, out)
    assert table.find(row.name, lhs, weight, offsets, overlap) is None
    # The elements are disjoint, but the first backing allocation extends
    # into the output storage. CuTe cannot use the disjoint-storage preset.
    assert (
        table.find(row.name, window(start, a, 256), weight, offsets, separate) is None
    )


def test_unsupported_preset_arguments_are_misses() -> None:
    row = next(row for row in ROWS if row.name == "helion_grouped._project_mma")
    a, weight, offsets, out = bindings.Arguments(row, "cpu").values
    table = TABLES["sm103"]
    assert table.find(row.name, a, ConstExpr(weight), offsets, out) is None
    assert table.find(row.name, a, weight, offsets.to("meta"), out) is None
    assert table.find(row.name, torch._neg_view(a), weight, offsets, out) is None
    assert table.find("unknown.kernel", a, ()) is None
    cow = a.clone()._lazy_clone()
    assert torch._C._is_cow_tensor(cow)
    assert table.find(row.name, cow, weight, offsets, out) is None
    assert torch._C._is_cow_tensor(cow)

    def check_wrapped(counts: torch.Tensor) -> torch.Tensor:
        assert table.find("helion_transport.expert_offsets", counts, None) is None
        return counts

    counts = torch.arange(8, dtype=torch.int32).view(2, 4)
    torch.testing.assert_close(torch.vmap(check_wrapped)(counts), counts)


@pytest.mark.parametrize("kernel", sorted(PUBLISHERS))
def test_original_publisher_arguments_keep_their_preset(kernel: str) -> None:
    """The benchmark entry also accepts calls without the two peer destinations."""
    row = next(r for r in ROWS if r.kernel == kernel and r.args[-1]["t"] == "none")
    args = bindings.Arguments(row, "cpu").values
    launch = Mock()
    with (
        patch.object(
            presets,
            "heuristic",
            return_value=Mock(binding_dist_moe=TABLES["sm103"].find),
        ),
        patch.object(presets, "kernel_of", return_value=launch) as select,
    ):
        entry.pretuned(row.name)(*args[:-2])
    select.assert_called_once_with(row)
    launch.assert_called_once_with(*args)


def test_a_call_on_a_cpu_has_no_stored_binding() -> None:
    row = next(row for row in ROWS if row.name == "helion_grouped._project_mma")
    arguments = bindings.Arguments(row, "cpu")
    assert entry.heuristic(torch.device("cpu")) is None
    assert (
        presets.find_pretuned_kernel(row.name, arguments.values, presets.TABLES.parent)
        is None
    )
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


# Each binding has its own program. The PR tier covers both publication modes.
@pytest.mark.parametrize(("compute", "row"), _cases())
def test_a_stored_binding_binds_with_its_config(compute: str, row: object) -> None:
    arguments = bindings.Arguments(row, "cpu")
    kernel = presets.kernel_of(row)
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
        bound = kernel._bind_isolated(arguments.values)
        source = bound.to_code(config)
        nvfp4 = row.kernel in (
            "_requant_g8_peer_prefix",
            "_nvfp4_batched_peer_rows",
        ) and row.cell.split("/")[1] in ("smoke", "upstream")
        if nvfp4:
            assert TABLES[compute].find(row.name, *arguments.values) is row
            assert not config.get("cute_pdl_spread")
            if row.kernel == "_requant_g8_peer_prefix":
                assert config["cute_pdl_release"] == "entry"
                assert source.index("griddepcontrol_wait") < source.index(
                    "griddepcontrol_launch_dependents"
                )
            else:
                (plan,) = wrapper_plans(source)
                assert plan["pdl"] is True
        if nvfp4 or (
            row.module
            in (
                "helion_swiglu",
                "helion_transport",
                "helion_bf16_peer_words",
                "helion_routing_checked",
            )
            and config.get("cute_pdl")
        ):
            search = bound.config_spec.create_config_generation(
                overrides=row.settings["autotune_config_overrides"]
            )
            pair = search.transfer_seed(config)
            assert pair is not None and pair[1].config["cute_pdl"] is True
            assert bound.to_code(pair[1]) == source
        elif (
            row.kernel
            in (
                "_mxfp8_batched_gate_table_rows",
                "_mxfp8_batched_table_rows",
                "_mxfp8_batched_rows",
                "_mxfp8_batched_peer_rows",
            )
            and "/decode/" in row.cell
            and "/inference/" in row.cell
        ):
            (plan,) = wrapper_plans(source)
            assert plan["pdl"] is True and plan["stages"] == 5
            if row.kernel == "_mxfp8_batched_peer_rows":
                assert plan["idle_exit"] is True and plan["row_scale_per_tile"] is True
            else:
                assert plan["bn"] == 192 and plan["retain_rhs"] == 2
                # A seed names options that the stored config leaves at their
                # defaults, so both are compared as the search holds them.
                search = bound.config_spec.create_config_generation(
                    overrides=row.settings["autotune_config_overrides"]
                )
                pair = search.transfer_seed(config)
                assert pair is not None and bound.to_code(pair[1]) == source
                assert pair[1] in [seed for _, seed in search.seed_flat_config_pairs()]
                if row.kernel != "_mxfp8_batched_rows":
                    assert plan["epilogue_teams"] == 3 and plan["idle_exit"] is True
    ast.parse(source)
    assert "@cute.kernel" in source


def test_run_kernel_uses_the_matching_function_and_falls_back() -> None:
    """Keyword arguments are normalized, and only the same function can replace the caller's kernel."""
    # This test exercises compiled selection even in an interpreter test lane.
    kernel = helion.kernel(
        helion_grouped._project_mma.fn,
        backend="cute",
        static_shapes=True,
        config=helion_grouped._project_mma.configs[0],
        ref_mode=RefMode.OFF,
    )
    configured = presets.kernel_of(_smallest("helion_grouped._project_mma"))
    other = helion_grouped._project_gated_mma
    operands = (object(), object(), object(), object())
    result = object()
    for found, expected in ((configured, configured), (None, kernel), (other, kernel)):
        with (
            patch.object(presets, "find_pretuned_kernel", return_value=found) as find,
            patch.object(
                type(kernel), "__call__", autospec=True, return_value=result
            ) as launch,
        ):
            assert run_kernel(kernel, *operands[:3], out=operands[3]) is result
        find.assert_called_once_with(
            "helion_grouped._project_mma", operands, presets.TABLES.parent
        )
        launch.assert_called_once_with(expected, *operands)


def test_grouped_schedule_is_probed_once_per_live_binding() -> None:
    """Revisiting a live shape keeps its decision, including after other shapes or a simultaneous first call."""
    kernel = Mock()
    kernel.settings.ref_mode = RefMode.OFF
    bound = Mock(kernel=kernel, _first_compile_lock=threading.Lock())
    probe_started = threading.Event()
    second_started = threading.Event()

    def render(config: object) -> str:
        if bound._first_compile_lock.acquire(blocking=False):
            bound._first_compile_lock.release()
            pytest.fail("render did not hold the first-compile lock")
        probe_started.set()
        assert second_started.wait(timeout=10)
        return ""

    def concurrent_call() -> object:
        assert probe_started.wait(timeout=10)
        second_started.set()
        return _grouped_default(bound)

    bound.to_code.side_effect = render
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_grouped_default, bound)
        second = pool.submit(concurrent_call)
        assert first.result(timeout=20) is second.result(timeout=20)
    # Keep 65 distinct bindings alive, past the old cache's 64-decision limit.
    others = [
        Mock(kernel=kernel, _first_compile_lock=threading.Lock()) for _ in range(65)
    ]
    for other in others:
        _grouped_default(other)
    _grouped_default(bound)
    bound.to_code.assert_called_once()
    kernel.settings.ref_mode = RefMode.EAGER
    eager_bound = Mock(kernel=kernel)
    assert _grouped_default(eager_bound) is kernel
    eager_bound.to_code.assert_not_called()


def test_grouped_bf16_gemm_checks_worklist_codegen_at_int64_index_width() -> None:
    """An int32 offset array can refuse the worklist only once its int64-index body is lowered."""
    kernel = helion.kernel(
        helion_grouped._project_mma.fn,
        backend="cute",
        static_shapes=True,
        index_dtype=torch.int64,
        ref_mode=RefMode.OFF,
        config=helion.Config(block_sizes=[16, 16, 16]),
    )
    operands = (
        torch.empty((256, 128), dtype=torch.bfloat16),
        torch.empty((4, 128, 128), dtype=torch.bfloat16),
        torch.tensor([0, 64, 128, 192, 256], dtype=torch.int32),
        torch.empty((256, 128), dtype=torch.bfloat16),
    )
    facts = target_facts.GB300
    with cpu_render_target(
        facts,
        mma_support=default_cute_mma_support(tcgen05_tf32=True),
        fake_device_sm_count=facts.num_sm,
    ):
        bound = kernel.bind(operands)
        assert _grouped_default(bound) is kernel
        assert bound.to_code(kernel.configs[0])


@pytest.mark.parametrize("target", ["B200", "GB300"])
def test_weighted_return_renders_for_blackwell(target: str) -> None:
    """Both Blackwell targets render the masked packed reduction with singleton strides."""
    columns = 1026
    rows = torch.empty((2, columns), dtype=torch.bfloat16).as_strided(
        (1, 2, columns), (1, columns, 1)
    )
    out = torch.empty((columns, 1), dtype=torch.bfloat16).T
    args = (rows, torch.ones((1, 2)), torch.ones((1, 2), dtype=torch.int64), out)
    kernel = helion.kernel(
        _weighted_return_pair.fn,
        backend="cute",
        static_shapes=True,
        fast_math=False,
        ref_mode=RefMode.OFF,
        config=_weighted_return_pair.configs[0],
    )
    facts = getattr(target_facts, target)
    with cpu_render_target(facts, fake_device_sm_count=facts.num_sm):
        code = kernel._bind_isolated(args).to_code(kernel.configs[0])
    assert "mul.rn.f32x2" in code
    assert "fma.rn.f32x2" in code


def test_weighted_return_rejects_incompatible_output_and_scores() -> None:
    """Reject inconsistent tensor contracts before selecting a device program."""
    rows = torch.empty((1, 2, 128), dtype=torch.bfloat16)
    scores = torch.empty((1, 2))
    ids = torch.empty((1, 2), dtype=torch.int64)
    with pytest.raises(ValueError, match="output must match"):
        weighted_return_pair(
            rows, scores, ids, torch.empty((1, 126), dtype=torch.bfloat16)
        )
    out = torch.empty((1, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="scores and expert IDs"):
        weighted_return_pair(rows, scores[:, :1], ids, out)
    with pytest.raises(TypeError, match="bfloat16"):
        weighted_return_pair(rows.half(), scores, ids, out)


@pytest.mark.cuda
@skipIfRefEager("inline_asm_elementwise has no ref-mode implementation")
def test_weighted_return_preserves_paired_rounding_masks_and_output_guards() -> None:
    """Cancellation distinguishes which FP32 product is fused in each BF16 column."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("the packed FP32 instructions require a Blackwell data-center GPU")
    device = torch.device("cuda")
    values = torch.tensor([1.375, -1.375, 1.15625, -1.15625], dtype=torch.bfloat16)
    columns = 1026
    pattern = values.repeat((columns + 3) // 4)[:columns].clone()
    pattern[-2:] = torch.tensor([11.125, -4.375], dtype=torch.bfloat16)
    left = pattern.repeat(4, 1)
    rows = torch.stack((left, -left), dim=1)
    ids = torch.tensor([[0, 1], [-1, 1], [0, -1], [-1, -1]], dtype=torch.int64)
    scores = torch.tensor([[0.1, 0.1], [0.0, 0.25], [0.75, 0.0], [0.0, 0.0]])
    rows.masked_fill_((ids < 0).unsqueeze(-1), float("nan"))
    scores.masked_fill_(ids < 0, float("nan"))

    # Widening these small operands to FP64 gives their exact products.
    # Round one product to FP32 and add the opposite exact product before BF16.
    valid = ids >= 0
    products = (
        torch.where(valid[..., None], rows.double(), 0.0)
        * torch.where(valid, scores.double(), 0.0)[..., None]
    )
    first, second = products.unbind(dim=1)
    even = (first.float().double() + second).float().bfloat16()
    odd = (first + second.float().double()).float().bfloat16()
    assert torch.any(even[0] != odd[0])
    reference = torch.where(torch.arange(left.size(1)) % 2 == 0, even, odd)
    backing = torch.full(
        (reference.numel() + 256,), 37, device=device, dtype=torch.bfloat16
    )
    out = backing[128:-128].view_as(reference)
    weighted_return_pair(
        rows.to(device),
        scores.to(device),
        ids.to(device),
        out,
    )
    torch.testing.assert_close(
        out.cpu().view(torch.int16), reference.view(torch.int16), rtol=0, atol=0
    )
    assert torch.all(backing[:128] == 37)
    assert torch.all(backing[-128:] == 37)

    # A unit token dimension may have stride one even when its buffer is contiguous.
    single = rows[:1].to(device).as_strided((1, 2, columns), (1, columns, 1))
    single_out = torch.empty((columns, 1), device=device, dtype=torch.bfloat16).T
    weighted_return_pair(
        single,
        scores[:1].to(device),
        ids[:1].to(device),
        single_out,
    )
    torch.testing.assert_close(
        single_out.cpu().view(torch.int16),
        reference[:1].view(torch.int16),
        rtol=0,
        atol=0,
    )


@pytest.mark.cuda
def test_grouped_bf16_gemm_writes_only_live_rows() -> None:
    """Both forward and transposed weights respect expert boundaries and output ownership."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the grouped CuTe kernel requires a Blackwell data-center GPU")
    device = torch.device("cuda")
    rows = ((torch.arange(16 * 256, device=device).view(16, 256) % 7) - 3).to(
        torch.bfloat16
    )
    permutation = torch.eye(256, dtype=rows.dtype, device=device).roll(1, dims=0)
    weights = torch.stack((permutation, permutation * 2, permutation * 3))
    offsets = torch.tensor([0, 4, 4, 12], dtype=torch.int32, device=device)
    for operand in (weights, weights.transpose(1, 2)):
        expected = torch.full_like(rows, -55)
        expected[:4] = rows[:4] @ operand[0].T
        expected[4:12] = rows[4:12] @ operand[2].T
        out = torch.full_like(rows, -55)
        assert grouped_bf16_gemm(rows, operand, offsets, out=out) is out
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


def _smallest(name: str) -> object:
    return min((row for row in ROWS if row.name == name), key=lambda row: row.nbytes)


def test_nvfp4_reference_rounds_ties_and_skips_empty_atoms() -> None:
    name = "helion_nvfp4_g8._requant_g8_peer_prefix"
    ref = entry.REFERENCES[name]
    args = bindings.Arguments(_smallest(name), "cpu")
    ref.fill(args, entry.SEED)
    args["atom_rows"].fill_(-1)
    args["atom_rows"][0] = 128
    # A peak of six gives matching row and block scales of 448.
    data = args.regions["data_at"].view(torch.bfloat16).view(*args["q"].shape[:2], 16)
    data.zero_()
    values = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0])
    data[128, 0] = torch.cat((values, -values))
    # Only the first group is contaminated. The second still encodes
    # signed zero with the smallest positive block scale.
    data[129, 0, 0] = -float("nan")
    data[129, 1, 1] = -1
    ref.eager(args)()
    packet = args["q"][128, 0].view(torch.uint8)
    assert packet.tolist() == [0x20, 0x42, 0x64, 0x76, 0xA8, 0xCA, 0xEC, 0xFE]
    assert args["inv"][128] == 1 / 448
    scales = args["sf"].view(-1, data.size(1) // 4, 32, 4, 4)
    assert scales[1, 0, 0, 0, 0] == 0x7E
    assert torch.isposinf(args["inv"][129])
    assert scales[1, 0, 1, 0, :2].tolist() == [0x7F, 0x01]
    assert (args["q"][129, 0].view(torch.uint8) == 0x77).all()
    assert args["q"][129, 1].view(torch.uint8)[0] == 0x80
    for untouched in (args["q"][:128], scales[0], args["inv"][:128]):
        assert (untouched.view(torch.uint8) == 0xA5).all()


def test_nvfp4_reference_scales_and_places_a_signed_row() -> None:
    name = "helion_nvfp4_g8._nvfp4_batched_peer_rows"
    ref = entry.REFERENCES[name]
    args = bindings.Arguments(_smallest(name), "cpu")
    ref.fill(args, entry.SEED)
    args["a"].view(torch.uint8).fill_(0x32)  # 1 and 1.5
    args["w"].view(torch.uint8).fill_(0x64)  # 2 and 4
    args["sa"].fill_(-1)
    args["sw"].fill_(2)
    args["row_scale"].fill_(0.25)
    args["post"].fill_(0.5)
    slots = args["dest0"].size(0)
    args["routes"].fill_(-1)[0, 0] = slots + 3
    args["owners"].fill_(-1)[1, 3] = 0
    first, second = ref.eager(args)()
    assert (first == 37).all() and (second[3] == -256).all()
    assert (second != -37).any(1).nonzero().flatten().tolist() == [3]


# One case per kernel that has a reference: each reference is its own
# program.  The kernels themselves need a GPU; this runs what does not.
@pytest.mark.parametrize("name", sorted(entry.REFERENCES))
def test_a_reference_fills_and_runs_its_smallest_binding(name: str) -> None:
    """Check seeded repeatability, finite outputs and at least one nonzero value.

    For caller-owned fields in ``reference.tolerance``, a nonzero value must
    differ from its initial contents. Exact in-place programs returning
    None must change at least one output field in the seeded case.
    """
    reference = entry.REFERENCES[name]
    row = _smallest(name)
    assert not row.has_pointers or reference.writes_pointers
    one, two = (bindings.Arguments(row, "cpu") for _ in range(2))
    for arguments in (one, two):
        # The smallest gather has 24,576 rows. Keep a live prefix and
        # an empty expert without running a full prefill on CPU.
        for offsets in reference.pointer_fields.values():
            arguments[offsets].copy_(torch.tensor([0, 2, 2, 5, 8]))
        reference.fill(arguments, entry.SEED)

    def fields(arguments: Arguments) -> dict[str, torch.Tensor]:
        return reference.views(arguments) | {
            n: v
            for n, v in zip(arguments.names, arguments.values, strict=True)
            if isinstance(v, torch.Tensor) and not arguments.holds_pointers(n)
        }

    initial_outputs = {
        field: tensor.clone()
        for field, tensor in fields(one).items()
        if field in reference.tolerance
    }
    first = reference.eager(one)()
    if first is None and not initial_outputs:
        # Exact in-place kernels can return None. The second seeded
        # input still has the initial contents of each output field.
        initial = fields(two)
        initial_outputs = {
            key: initial[key].clone()
            for key, tensor in fields(one).items()
            if not torch.equal(entry._bits(tensor), entry._bits(initial[key]))
        }
    results = [first, reference.eager(two)()]
    outputs = []
    for arguments, result in zip((one, two), results, strict=True):
        named = {
            **{
                f"result{i}": t
                for i, t in enumerate(
                    entry._result_tensors(reference.written(arguments, result))
                )
            },
            **fields(arguments),
        }
        outputs.append(named)
    assert outputs[0].keys() == outputs[1].keys()
    for key, tensor in outputs[0].items():
        # PyTorch cannot compare a packed E2M1 tensor directly.
        assert torch.equal(entry._bits(tensor), entry._bits(outputs[1][key])), (
            name,
            key,
        )
    written = [
        t
        for key, t in outputs[0].items()
        if key in initial_outputs or key.startswith("result")
    ]
    assert written, name
    for tensor in written:
        assert tensor.float().isfinite().all(), name
    if initial_outputs:
        for field, rows in reference.written_rows(one).items():
            if field in initial_outputs:
                entry._compare(
                    f"{name}: {field} unowned",
                    outputs[0][field][~rows],
                    initial_outputs[field][~rows],
                    None,
                )
        assert any(
            bool(
                (
                    (entry._bits(outputs[0][field]) != entry._bits(initial))
                    & (outputs[0][field].float() != 0)
                ).any()
            )
            for field, initial in initial_outputs.items()
        ), name
    else:
        assert any(bool(tensor.float().count_nonzero()) for tensor in written), name


@pytest.mark.parametrize("kernel", ["_gate_quant_atoms", "_gate_table_atoms"])
def test_mxfp8_gate_reference_writes_only_scheduled_rows(kernel: str) -> None:
    name = f"helion_mxfp8_batched.{kernel}"
    ref = entry.REFERENCES[name]
    arguments = bindings.Arguments(_smallest(name), "cpu")
    ref.fill(arguments, entry.SEED)
    arguments["atom_rows"].copy_(torch.tensor([128, -1, 0, -1]))
    arguments["ptrs"].zero_()
    arguments["ptrs"][[1, 128, 258]] = 1
    ref.eager(arguments)()
    # The second atom is empty, the third writes back to the first slab.
    q, sf = arguments["q"], arguments["sf"]
    written = (q.view(torch.uint8) != 42).flatten(1).any(1)
    assert written.nonzero().flatten().tolist() == [2, 129]
    # Four adjacent groups of a row share a four-byte scale packet.
    expected = torch.zeros_like(sf, dtype=torch.bool).view(4, -1, 32, 4, 4)
    expected[0, :, 2, 0] = True
    expected[1, :, 1, 0] = True
    assert torch.equal(sf != 165, expected.flatten())


def test_mxfp8_gate_timing_uses_the_balanced_route_counts() -> None:
    checked = 0
    for row in ROWS:
        if row.kernel not in ("_gate_quant_atoms", "_gate_table_atoms"):
            continue
        timed = entry.REFERENCES[row.name].timing_binding(row)
        assert timed is not None
        arguments = bindings.Arguments(timed, "cpu")
        entry.REFERENCES[row.name].fill(arguments, entry.SEED)
        pointers = arguments["ptrs"]
        count = {"decode": 16, "smoke": 32, "upstream": 256}[row.cell.split("/")[1]]
        assert torch.count_nonzero(pointers) == count
        assert (pointers[:512].view(4, 128).sum(1) == count // 4).all()
        assert not pointers[512:].any()
        checked += 1
    assert checked == 13


def test_gathered_w13_reference_checks_addresses_and_clamp_bounds() -> None:
    row = next(row for row in ROWS if row.binding == "019faa549d4cd26949e7352e")
    args = bindings.Arguments(row, "cpu")
    assert args.holds_pointers("ptrs")
    args["offsets"].copy_(torch.tensor([0, 2, 2, 5, 8]))
    reference = entry.REFERENCES[row.name]
    reference.fill(args, entry.SEED)
    source, index = args.extra["source"], args.extra["index"]
    assert args["ptrs"][:8].tolist() == [source[i].data_ptr() for i in index.tolist()]
    assert not args["ptrs"][8:].any()
    output = reference.eager(args)()
    assert torch.equal(args["dense"][:8], source[index])
    assert (args["dense"][8:] == 37).all()
    # With gate and up clamped to 7 and ±7, BF16 rounds to 7 × (±7 + 1).
    assert output[index.tolist().index(0), :2].tolist() == [56.0, -42.0]


@pytest.mark.parametrize("target", ["unowned argument", "unowned result", "routed row"])
def test_placed_reference_checks_the_rows_owned_by_the_caller(target: str) -> None:
    name = "helion_grouped._project_placed"
    binding = _smallest(name)
    ran = bindings.Arguments(binding, "cpu")
    expected = bindings.Arguments(binding, "cpu")
    reference = entry.REFERENCES[name]

    def program(*_args: object) -> tuple[torch.Tensor, torch.Tensor]:
        dest, peer = reference.eager(ran)()
        if target == "unowned result":
            dest = dest.clone()
        untouched = (dest == 37).all(dim=1)
        if target == "routed row":
            row = (~untouched).nonzero()[0, 0]
            value = dest[row, 0]
            dest[row, 0] = torch.nextafter(value, torch.full_like(value, torch.inf))
        else:
            dest[untouched.nonzero()[0, 0], 0] = 37.25
        return dest, peer

    with (
        patch.object(entry._bindings, "Arguments", side_effect=[ran, expected]),
        patch.object(entry, "find_pretuned_kernel", return_value=program),
        patch.object(entry, "kernel_of", return_value=program),
    ):
        if target == "routed row":
            entry.check(binding, "cpu")
        else:
            field = "dest0" if target == "unowned argument" else "result0"
            with pytest.raises(
                AssertionError, match=f"{field}: an unowned row changed"
            ):
                entry.check(binding, "cpu")


def test_mxfp8_gate_reference_writes_only_live_payload_and_scales() -> None:
    name = "helion_mxfp8_batched._mxfp8_batched_gated_rows"
    arguments = bindings.Arguments(_smallest(name), "cpu")
    reference = entry.REFERENCES[name]
    reference.fill(arguments, entry.SEED)
    # One live row for the first expert and none for the other experts.
    arguments["edges"][0] = 0
    arguments["edges"][1:] = 1
    q = arguments["q"].view(torch.uint8)
    sf = arguments["sf"]
    before_q, before_sf = q.clone(), sf.clone()
    reference.eager(arguments)()

    changed = q != before_q
    assert changed[0, 0].any()
    changed[0, 0] = False
    assert not changed.any()
    # Row zero occupies the first four bytes of each 512-byte scale tile.
    groups = torch.arange(q.size(-1) // 32)
    indices = (groups // 4) * 512 + groups % 4
    changed = sf != before_sf
    assert changed[0, indices].any()
    changed[0, indices] = False
    assert not changed.any()


def test_mxfp8_reference_rounds_small_scale_ratios_upward() -> None:
    reference = import_path(ENTRY / "_dist_moe_ref_mxfp8.py")
    tiny = torch.finfo(torch.float32).tiny
    peaks = torch.tensor([0.0, 224.0, 384.0, 448.0], dtype=torch.float32) * tiny
    payload, scales = reference._encode(peaks[:, None].expand(-1, 32))
    assert scales.flatten().tolist() == [0, 0, 1, 1]
    assert payload[:, 0].float().tolist() == [0.0, 448.0, 384.0, 448.0]


def test_the_pointer_slots_of_built_arguments_are_zero() -> None:
    row = next(row for row in ROWS if row.has_pointers)
    arguments = bindings.Arguments(row, "cpu")
    name = next(n for n in arguments.names if arguments.holds_pointers(n))
    # The stored addresses are not kept: a slot is zero until a fill writes it.
    assert not arguments[name].count_nonzero()


def test_checkout_heuristics_are_discovered_by_architecture(tmp_path: Path) -> None:
    path = tmp_path / "_helion_aot_dist_moe_cuda_sm100.py"
    path.write_text("MARKER = 123\n")
    hardware = HardwareInfo("cuda", "NVIDIA B200", "13.0", "sm100")
    with patch.object(presets, "get_hardware_info", return_value=hardware):
        module = presets.heuristic(torch.device("cuda:0"), tmp_path)
        assert module is not None and module.MARKER == 123


def test_run_py_reads_the_entry_and_its_hardware() -> None:
    runner = import_path(ROOT / "pretuned_kernels" / "run.py")
    assert "dist_moe" in runner.KERNELS
    assert runner._supported_hardware("dist_moe") == {"gb300"}


@pytest.mark.cuda
@skipIfRefEager("inline_asm_elementwise has no ref-mode implementation")
def test_partial_last_word_in_bf16_and_padded_expert_routes() -> None:
    """Counts and pointers include the final expert in the second counter word."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    tokens, topk, experts, rank = 64, 2, 9, 1
    slots = tokens * topk
    ids = torch.arange(2 * slots).view(2, slots) % (2 * experts)
    ids[:, ::11] = -1
    # Leave one local expert empty and give its rows to the last expert.
    ids[ids == 2 * experts - 3] = 2 * experts - 1
    dispatch = torch.arange(2 * tokens, dtype=torch.int64, device=DEVICE).view(
        2, tokens
    )
    combine = torch.empty((2, slots), dtype=torch.int64, device=DEVICE)
    routing = torch.empty((2, 16 + 2 * slots), dtype=torch.uint8, device=DEVICE)
    routing[:, :4].view(torch.int32).fill_(tokens)
    routing[:, 16:].view(torch.int16).copy_(ids)

    def pointers(storage: torch.Tensor) -> torch.Tensor:
        return torch.tensor([row.data_ptr() for row in storage], device=storage.device)

    counts = torch.stack(
        [torch.bincount(source[source >= 0], minlength=2 * experts) for source in ids]
    ).to(device=DEVICE, dtype=torch.int32)
    totals = counts.sum(0).view(2, experts)

    def empty(n: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(n, dtype=dtype, device=DEVICE)

    for padded in (False, True):
        sizes = ((totals + 127) // 128) * 128 if padded else totals
        limit = 128 * experts if padded else ids.numel()
        forward = torch.full((limit,), -7, dtype=torch.int64, device=DEVICE)
        scatter = torch.full_like(forward, -7)
        if padded:
            observed, offsets, recv, ok = (
                helion_routing_chunks.place_chunks_with_layout(
                    ids.to(device=DEVICE, dtype=torch.int16),
                    counts,
                    torch.ones(2, dtype=torch.bool, device=DEVICE),
                    pointers(dispatch),
                    pointers(combine),
                    forward,
                    scatter,
                    rank,
                    topk,
                    8,
                    8,
                    limit,
                    128,
                )
            )
        else:
            observed = empty(experts, torch.int32)
            offsets = empty(experts + 1, torch.int64)
            recv, ok = empty(2, torch.int32), empty(1, torch.bool)
            helion_routing_bf16.bf16_peer_offsets_checked(
                pointers(routing),
                pointers(dispatch),
                pointers(combine),
                observed,
                recv,
                forward,
                scatter,
                offsets,
                ok,
                rank,
                tokens,
                topk,
                8,
                16,
                limit,
                ids.numel(),
            )
        assert ok.item()
        assert observed.tolist() == sizes[rank].tolist()
        assert offsets.tolist() == [0, *sizes[rank].cumsum(0).tolist()]
        assert recv.tolist() == sizes.sum(1).tolist()
        expected_fwd, expected_scatter = [], []
        for expert, extent in enumerate(sizes[rank].tolist()):
            owned = (ids == rank * experts + expert).nonzero().tolist()
            expected_fwd.extend(
                dispatch[src].data_ptr() + slot // topk * 8 for src, slot in owned
            )
            expected_scatter.extend(
                combine[src].data_ptr() + slot * 8 for src, slot in owned
            )
            expected_fwd.extend([0] * (extent - len(owned)))
            expected_scatter.extend([0] * (extent - len(owned)))
        assert forward.tolist() == expected_fwd + [-7] * (limit - len(expected_fwd))
        assert scatter.tolist() == expected_scatter + [-7] * (
            limit - len(expected_scatter)
        )
