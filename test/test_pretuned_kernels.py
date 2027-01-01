"""Correctness and perf tests for kernels under ``pretuned_kernels/``.

Correctness runs on every CUDA / ROCm runner; perf gating runs only on
the hardware where each kernel's checked-in heuristics apply.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import importlib.util
import inspect
import itertools
import json
import math
import os
import random
import runpy
import subprocess
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING
import unittest
from unittest.mock import MagicMock
from unittest.mock import patch

import pytest
import torch
from torch._dynamo import config as dynamo_config
from torch._environment import is_fbcode
from torch._functorch import config as functorch_config
from torch._inductor import config as inductor_config
from torch._subclasses.fake_tensor import FakeTensorMode
import torch.distributed as dist
import torch.nn.functional as F
from torch.testing._internal.distributed.fake_pg import FakeStore

import helion
from helion._compat import GLUON_REQUIREMENT
from helion._compat import supports_gluon
from helion._compat import supports_torch_compile_template_lowering
from helion._compiler.cute import cooperative_grid_ptx
from helion._hardware import HardwareInfo
from helion._hardware import get_hardware_info
from helion._testing import DEVICE
from helion._testing import PRETUNED_KERNELS_DIR
from helion._testing import TestCase
from helion._testing import import_example
from helion._testing import import_path
from helion._testing import is_cuda
from helion._testing import is_rocm
from helion._testing import onlyBackends
from helion._testing import patch_cute_mma_support
from helion._testing import skipIfCute
from helion._testing import skipIfNotTriton
from helion._testing import skipIfRefEager
from helion._testing import skipIfSharedMemoryLessThan
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessGluon
from helion._testing import slowIfBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


def _under_xdist() -> bool:
    return os.environ.get("PYTEST_XDIST_WORKER") is not None


def _current_compute_capability() -> str | None:
    try:
        return get_hardware_info().compute_capability
    except RuntimeError:
        return None


def _require_table_gpu(test: unittest.TestCase, *supported: str) -> str:
    """Select device tests independently of the table lookup under test."""
    if not is_cuda():
        test.skipTest("The entries for examples' kernels need a CUDA GPU.")
    compute = get_hardware_info(
        torch.device("cuda", torch.cuda.current_device())
    ).compute_capability
    if compute not in supported:
        test.skipTest(f"This table is tested on {' or '.join(supported)}.")
    return compute


def _skip_unless_tcgen05(test: unittest.TestCase) -> None:
    """Skip a test that compiles tcgen05 code for the GPU of its tensors
    elsewhere than on an SM100-family GPU (B200, GB300): an SM120 GPU
    (RTX 50xx) has no tcgen05, and the config spec it binds for refuses the
    tcgen05 knobs."""
    if not is_cuda() or torch.cuda.get_device_capability()[0] != 10:
        test.skipTest("needs tcgen05 (an SM100-family GPU)")


def _pretuned_kernel_directory(name: str) -> Path:
    megakernel = PRETUNED_KERNELS_DIR / "megakernels" / name
    if megakernel.is_dir():
        return megakernel
    family = sorted((PRETUNED_KERNELS_DIR / "megakernels").glob(f"*/{name}.py"))
    return family[0].parent if family else PRETUNED_KERNELS_DIR / name


def _require_four_sm100_gpus() -> None:
    """Skip distributed TP4 pretuned-kernel checks without four local SM100-family
    GPUs (B200 or GB300)."""
    if not is_cuda() or torch.cuda.device_count() < 4:
        pytest.skip("distributed TP4 pretuned kernels require four SM100 GPUs")
    if any(torch.cuda.get_device_capability(device)[0] != 10 for device in range(4)):
        pytest.skip("distributed TP4 pretuned kernels require four SM100 GPUs")


def _import_pretuned_kernel_module(name, file_path=None):
    # Flat private module name (no dotted parent package, which Helion's
    # global-scope resolution would try to import) avoids clashing with
    # ``examples/<name>.py``.
    module_name = f"_helion_pretuned_kernels_test_{name}"
    if module_name not in sys.modules:
        if file_path is None:
            file_path = _pretuned_kernel_directory(name) / f"{name}.py"
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        # Register before exec so Helion can resolve kernels that reference
        # module-level globals (global_scope_origin does sys.modules[__name__]).
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return sys.modules[module_name]


def _import_muse_spark_module(name: str):
    """One of the Muse Spark verify megakernels under ``megakernels/muse_spark/``."""
    path = PRETUNED_KERNELS_DIR / "megakernels" / "muse_spark" / f"{name}.py"
    return _import_pretuned_kernel_module(f"muse_spark_{name}", path)


def _import_pretuned_heuristic(name: str, compute: str = "sm100"):
    module_name = f"_helion_pretuned_heuristic_test_{name}_{compute}"
    if module_name not in sys.modules:
        file_path = (
            _pretuned_kernel_directory(name) / f"_helion_aot_{name}_cuda_{compute}.py"
        )
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return sys.modules[module_name]


def _import_pretuned_runner():
    """A fresh ``pretuned_kernels/run.py`` module, so a test can patch it freely."""
    spec = importlib.util.spec_from_file_location(
        "_pretuned_runner", PRETUNED_KERNELS_DIR / "run.py"
    )
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


@pytest.mark.parametrize(
    "name",
    (
        "kda_decode",
        "qwen3_decode_layer",
        "gemma4_a4b_moe",
        "gpt_oss_moe",
        "deepseek_v3_moe_nvfp4",
    ),
)
def test_megakernel_aot_key_is_fixed_shape(name: str) -> None:
    heuristic = _import_pretuned_heuristic(name)
    signatures = heuristic._TENSOR_SIGNATURES
    meta_device = torch.device("meta")
    args = [
        torch.empty(shape, dtype=dtype, device=meta_device)
        for shape, dtype in signatures
    ] + list(heuristic._STATIC_ARGS)
    key = getattr(heuristic, f"key_{name}")
    assert key(*args) == 0

    for index, (shape, dtype) in enumerate(signatures):
        for replacement in (
            torch.empty((*shape, 1), dtype=dtype, device=meta_device),
            torch.empty(shape, dtype=torch.float64, device=meta_device),
        ):
            changed = list(args)
            changed[index] = replacement
            with pytest.raises(ValueError):
                key(*changed)

    for index, value in enumerate(heuristic._STATIC_ARGS, start=len(signatures)):
        changed = list(args)
        changed[index] = value + 1
        with pytest.raises(ValueError):
            key(*changed)


@pytest.mark.parametrize(
    ("physical_order", "expected_stride"),
    [
        ((0, 1, 2, 3), (256, 128, 8, 1)),  # BHNC
        ((0, 2, 1, 3), (256, 8, 16, 1)),  # BNHC
        ((1, 0, 2, 3), (128, 384, 8, 1)),  # HBNC
    ],
)
def test_qwen3_cache_layout_and_reset(
    physical_order: tuple[int, ...], expected_stride: tuple[int, ...]
) -> None:
    module = _import_pretuned_kernel_module("qwen3_decode_layer")
    canonical = torch.arange(3 * 16 * 2 * 8, device=DEVICE).reshape(3, 16, 2, 8)
    cache = module._make_vllm_cache(canonical.clone(), physical_order)
    assert cache.stride() == expected_stride
    torch.testing.assert_close(cache, canonical.permute(0, 2, 1, 3))

    residual = torch.randn(1, 8, device=DEVICE)
    initial_residual = residual.clone()
    tensors = {
        "kv_cache": cache,
        "slot_mapping": torch.tensor([21], device=DEVICE),
        "residual": residual,
    }
    reset = module._make_reset(tensors, vllm_layout=True)
    for _ in range(2):
        module._cache_slot(tensors, vllm_layout=True).fill_(-1)
        residual.zero_()
        assert (cache[1, :, 5] == -1).all()
        reset()
        torch.testing.assert_close(cache, canonical.permute(0, 2, 1, 3))
        torch.testing.assert_close(residual, initial_residual)


def test_qwen3_decode_layer_has_explicit_runtime_metadata_contract() -> None:
    module = _import_pretuned_kernel_module("qwen3_decode_layer")
    heuristic = _import_pretuned_heuristic("qwen3_decode_layer")
    kernel = module.qwen3_decode_layer
    assert not kernel.settings.static_shapes
    assert not kernel.settings.triton_do_not_specialize

    parameters = tuple(inspect.signature(kernel.fn).parameters)
    tensor_parameters = parameters[: len(heuristic._TENSOR_SIGNATURES)]
    assert tensor_parameters[-1] == "context_lens"
    assert len(module.CONTEXT_LENGTHS) == 3
    assert all(length & (length - 1) for length in module.CONTEXT_LENGTHS)
    assert max(module.CONTEXT_LENGTHS) <= module.CONTEXT


@pytest.mark.cpu_only
def test_runner_registers_flash_mla_cute() -> None:
    from pretuned_kernels.megakernels.flash_mla import flash_mla as mla

    runner = _import_pretuned_runner()
    name = "flash_mla_cute"
    assert {"flash_mla", name} <= set(runner.KERNELS)
    assert runner._supported_hardware(name) == {"b200", "gb300"}
    assert "skipped" in runner.run_kernel(name, "h100")
    metrics = {
        "helion_wins": 1,
        "total": 1,
        "geomean": 1.25,
        "best_speedup": 1.25,
        "baselines": {
            name: {"wins": 1, "total": 1, "geomean": speedup, "best_speedup": speedup}
            for name, speedup in (
                ("helion_triton", 1.25),
                ("flashinfer_mla_auto", 1.5),
            )
        },
    }
    with patch.object(mla, "main", return_value=metrics) as compare:
        assert runner.run_kernel(name, "b200") == {
            "kernel": name,
            "pretuned_hardware": ["b200", "gb300"],
            "cudagraph": True,
            **metrics,
        }
        compare.assert_called_once_with(verbose=True, include_cute=True)
        compare.reset_mock()
        runpy.run_module(
            "pretuned_kernels.megakernels.flash_mla.flash_mla_cute", run_name="__main__"
        )
        compare.assert_called_once_with(verbose=True, include_cute=True)


@pytest.mark.cpu_only
def test_qwen3_30b_a3b_moe_missing_vllm_skips_on_rocm() -> None:
    module = _import_pretuned_kernel_module("qwen3_30b_a3b_moe")
    with (
        patch.object(module, "_require_pretuned_hardware", lambda: None),
        patch.object(module, "has_vllm", lambda: False),
        patch.object(torch.version, "hip", "7.18"),
    ):
        result = module.main(verbose=False)
    assert "skipped" in result
    assert "vLLM" in result["skipped"]


@pytest.mark.cpu_only
def test_qwen3_30b_a3b_moe_missing_vllm_errors_off_rocm() -> None:
    module = _import_pretuned_kernel_module("qwen3_30b_a3b_moe")
    with (
        patch.object(module, "_require_pretuned_hardware", lambda: None),
        patch.object(module, "has_vllm", lambda: False),
        patch.object(torch.version, "hip", None),
        pytest.raises(RuntimeError, match="vLLM is required"),
    ):
        module.main(verbose=False)


@pytest.mark.cpu_only
@pytest.mark.slow
@onlyBackends(["cute"])
def test_flash_mla_fresh_b200_import_defers_conflicting_gb300_policy() -> None:
    # Exercise both registry import paths in a genuinely fresh interpreter.
    script = """
from unittest.mock import patch
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from helion.runtime.structural_policy import StructuralPolicyError
from pretuned_kernels import run

triton_entry = run._import_kernel_module("flash_mla")
b200 = run._import_kernel_module("flash_mla_cute").mla
assert triton_entry.flash_mla.settings.backend == "triton"
assert b200.flash_mla_cute.settings.backend == "cute"
assert "flash_mla_cute_gb300" in dir(b200)
with FakeTensorMode(), patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)), patch.object(b200, "_cute_grid_available", return_value=True):
    device = torch.device("cuda", 0)
    q = torch.empty((1, 1, 16, 576), dtype=torch.bfloat16, device=device)
    kv = torch.empty((16, 1, 64, 576), dtype=q.dtype, device=device)
    table = torch.empty((1, 1024), dtype=torch.int32, device=device)
    lens = torch.empty((1,), dtype=table.dtype, device=device)
    args = (q, kv, table, lens, b200.MLA_SCALE)
    assert b200._cute_key(*args) == 1
    with pytest.raises(ValueError, match="requires SM103"):
        b200._cute_key_gb300(*args)
assert b200._gb300_preset.cache_info().currsize == 0
with pytest.raises(StructuralPolicyError, match="conflicts with cute_region_fission"):
    from pretuned_kernels.megakernels.flash_mla.flash_mla import flash_mla_cute_gb300
"""
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=PRETUNED_KERNELS_DIR.parent,
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "HELION_BACKEND": "triton",
            "HELION_CUTE_REGION_FISSION": "0",
        },
        check=True,
    )


@pytest.mark.cpu_only
@onlyBackends(["cute"])
def test_flash_mla_gb300_sweep_compiles_its_recorded_controls() -> None:
    module = _import_pretuned_kernel_module("flash_mla")
    seen = []

    def bind(kernel: helion.Kernel, args: tuple) -> SimpleNamespace:
        backend = kernel.settings.backend
        declared = (
            module._GB300_CUTE_CONFIG
            if backend == "cute"
            else module._GB300_TRITON_CONFIG
        )

        def compile_config(config: object):
            assert config == declared
            seen.append((int(args[0]), backend))
            return lambda value: value

        return SimpleNamespace(compile_config=compile_config)

    def sweep(contexts: tuple, make_calls, **kwargs) -> dict:
        assert contexts == (1024, 4096)
        assert kwargs["pre_captured_cudagraph"]
        for context in contexts:
            selected, baselines, _ = make_calls(context)
            assert [label for label, _ in baselines] == [
                "helion_triton_gb300",
                "flashinfer_mla_auto",
            ]
            selected()
            for _, base in baselines:
                base()
        return {}

    fake_bench = SimpleNamespace(
        run_sweep=sweep,
        capture_cuda_graph=lambda call: (SimpleNamespace(replay=call), call()),
    )
    cute_settings = module.flash_mla_cute_gb300.settings
    with (
        patch.dict(sys.modules, {"pretuned_kernels._bench": fake_bench}),
        patch.dict(os.environ, {"HELION_FORCE_AUTOTUNE": "1"}),
        patch.object(cute_settings, "force_autotune", True),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)),
        patch.object(module, "_cute_grid_available", return_value=True),
        patch.object(module, "has_flashinfer", return_value=True),
        patch.object(
            module, "_make_inputs", side_effect=lambda n, seed: torch.tensor(float(n))
        ),
        patch.object(module, "_kernel_args", side_effect=lambda t: (t,)),
        patch.object(module, "_make_flashinfer_call", side_effect=lambda t: lambda: t),
        patch.object(module, "reference", side_effect=lambda t: t),
        patch.object(helion.Kernel, "bind", bind),
        patch.object(
            helion.Kernel, "__call__", side_effect=AssertionError("implicit dispatch")
        ),
    ):
        assert module.main(verbose=False, include_cute=True) == {}
    assert seen == [
        (n, backend) for n in (1024, 4096) for backend in ("triton", "cute")
    ]


@pytest.mark.cpu_only
@onlyBackends(["cute"])
def test_rms_norm_fwd_cute_matches_the_measured_inputs() -> None:
    name = "rms_norm_fwd_cute"
    entry = _import_pretuned_kernel_module(name)
    assert entry.rms_norm_fwd_cute.fn is import_example("rms_norm").rms_norm_fwd.fn
    runner = _import_pretuned_runner()
    assert name in runner.KERNELS and runner._supported_hardware(name) == {"gb300"}
    select = _import_pretuned_heuristic(name, "sm103").autotune_rms_norm_fwd_cute

    def tensor(shape: tuple[int, ...], offset: int = 0) -> SimpleNamespace:
        return SimpleNamespace(
            shape=shape,
            device=torch.device("cuda"),
            dtype=torch.bfloat16,
            is_contiguous=lambda: True,
            data_ptr=lambda: 4096 + offset,
        )

    for shape in entry.SHAPES:
        x = tensor(shape)
        weight = tensor((shape[1],))
        selected = select(x, weight)
        assert selected is not None
        assert select(x, weight, 1e-6) == selected
    x = tensor((16384, 3072))
    weight = tensor((3072,))
    assert select(tensor((128, 3072)), weight, 1e-6) is None
    assert select(x, tensor((3072,), 2), 1e-6) is None
    assert select(x, tensor((1, 3072)), 1e-6) is None
    weight.dtype = torch.float32
    assert select(x, weight, 1e-6) is None


@pytest.mark.cpu_only
@onlyBackends(["cute"])
def test_shared_expert_gate_table() -> None:
    name = "shared_expert_gate_cute"
    entry = _import_pretuned_kernel_module(name)
    runner = _import_pretuned_runner()
    assert name in runner.KERNELS and runner._supported_hardware(name) == {"gb300"}
    table = _import_pretuned_heuristic(name, "sm103")
    select = table.autotune_shared_expert_gate_cute
    select_grad = table.autotune_shared_expert_gate_grad_cute

    def tensor(width: int) -> SimpleNamespace:
        shape = (entry.TOKENS, width)
        return SimpleNamespace(
            dtype=torch.bfloat16,
            is_cuda=True,
            shape=shape,
            device=torch.device("cuda:0"),
            ndim=2,
            size=shape.__getitem__,
            is_contiguous=lambda: True,
            data_ptr=lambda: 4096,
        )

    gate = tensor(1)
    with patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)):
        for width in entry.WIDTHS:
            assert select(gate, tensor(width))
            lanes = entry.lanes(width)
            assert select_grad(gate, tensor(width), tensor(width), lanes)
            assert select_grad(gate, tensor(width), tensor(width), 2 * lanes) is None
            assert select_grad(gate, tensor(width), tensor(513), lanes) is None
            another = 2560 if width == 2048 else 2048
            assert select_grad(gate, tensor(width), tensor(another), lanes) is None
        assert select(gate, tensor(513)) is None
        assert select(tensor(2), tensor(2048)) is None
        for change in (
            {"dtype": torch.float16},
            {"device": torch.device("cuda:1")},
            {"data_ptr": lambda: 4112},
            {"is_contiguous": lambda: False},
        ):
            other = SimpleNamespace(**(vars(tensor(2048)) | change))
            assert select(gate, other) is None
            assert select_grad(gate, other, tensor(2048), 32) is None
            assert select_grad(gate, tensor(2048), other, 32) is None
    with patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)):
        assert select(gate, tensor(2048)) is None
        assert select_grad(gate, tensor(2048), tensor(2048), 32) is None


@pytest.mark.cpu_only
@onlyBackends(["cute"])
def test_pointwise_tables() -> None:
    name = "pointwise_cute"
    runner = _import_pretuned_runner()
    assert name in runner.KERNELS and runner._supported_hardware(name) == {"gb300"}
    entry = _import_pretuned_kernel_module(name)
    table = _import_pretuned_heuristic(name, "sm103")
    with patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)):
        for dtype, length in entry.LENGTHS.items():
            x = SimpleNamespace(
                is_cuda=True,
                device=torch.device("cuda:0"),
                shape=(length,),
                dtype=dtype,
                is_contiguous=lambda: True,
                data_ptr=lambda: 4096,
            )
            for op, (kernel, _) in entry.OPERATIONS.items():
                select = getattr(table, f"autotune_{op}")
                others = [x] * (len(inspect.signature(kernel.fn).parameters) - 1)
                if op == "where":
                    assert select(x, x, x) is None  # the mask is not boolean
                    others[0] = SimpleNamespace(**(vars(x) | {"dtype": torch.bool}))
                assert select(*others, x)
                for change in (
                    {"shape": (length // 2,)},
                    {"dtype": torch.float16},
                    {"is_contiguous": lambda: False},
                    {"data_ptr": lambda: 4112},
                ):
                    # Each argument is checked, the mask of ``where`` too.
                    for i, arg in enumerate((*others, x)):
                        args = [*others, x]
                        args[i] = SimpleNamespace(**(vars(arg) | change))
                        assert select(*args) is None
    with patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)):
        assert table.autotune_threshold(x) is None


@pytest.mark.cpu_only
@onlyBackends(["cute"])
def test_route_mask_tables() -> None:
    name = "mask_padded_routes_cute"
    entry = _import_pretuned_kernel_module(name)
    runner = _import_pretuned_runner()
    assert name in runner.KERNELS and runner._supported_hardware(name) == {"gb300"}
    table = _import_pretuned_heuristic(name, "sm103")
    forward = table.autotune_mask_padded_routes_cute
    backward = table.autotune_mask_route_grad_cute

    def sample(*shape: int, dtype: torch.dtype) -> SimpleNamespace:
        return SimpleNamespace(
            dtype=dtype,
            device=torch.device("cuda:0"),
            is_cuda=True,
            shape=shape,
            ndim=len(shape),
            size=shape.__getitem__,
            data_ptr=lambda: 4096,
            is_contiguous=lambda: True,
        )

    mask = sample(entry.TOKENS, dtype=torch.bool)
    with patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)):
        for width in (*entry.ROUTES, 7):
            ids = sample(entry.TOKENS, width, dtype=torch.int64)
            scores = sample(entry.TOKENS, width, dtype=torch.float32)
            assert bool(forward(ids, scores, mask)) == (width in entry.ROUTES)
            assert bool(backward(scores, mask)) == (width in entry.ROUTES)
        ids = sample(entry.TOKENS, 8, dtype=torch.int64)
        scores = sample(entry.TOKENS, 8, dtype=torch.float32)
        for change in (
            {"dtype": torch.bfloat16},
            {"is_contiguous": lambda: False},
            {"data_ptr": lambda: 4112},
        ):
            other = SimpleNamespace(**(vars(scores) | change))
            assert forward(ids, other, mask) is None
            assert backward(other, mask) is None
        assert forward(sample(entry.TOKENS, 6, dtype=torch.int64), scores, mask) is None
        bad_ids = SimpleNamespace(**(vars(ids) | {"data_ptr": lambda: 4112}))
        assert forward(bad_ids, scores, mask) is None
        short = sample(4096, 8, dtype=torch.float32)
        assert backward(short, sample(4096, dtype=torch.bool)) is None
        bad_mask = SimpleNamespace(**(vars(mask) | {"data_ptr": lambda: 4112}))
        assert forward(ids, scores, bad_mask) is None
        assert backward(scores, bad_mask) is None
    with patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)):
        assert forward(ids, scores, mask) is None
        assert backward(scores, mask) is None


_ROW_REDUCTIONS = {
    "row_amax_cute": ((16384, 3072), torch.float32),
    "vector_norm_cute": ((8192, 4096), torch.float32),
    "l2_normalize_cute": ((262144, 128), torch.bfloat16),
    "logsumexp_cute": ((8192, 4096), torch.float32),
}


@pytest.mark.cpu_only
@onlyBackends(["cute"])
@pytest.mark.parametrize("name", _ROW_REDUCTIONS)
def test_row_reduction_table(name: str) -> None:
    runner = _import_pretuned_runner()
    assert name in runner.KERNELS
    assert runner._supported_hardware(name) == {"gb300"}
    module = _import_pretuned_kernel_module(name)
    table = _import_pretuned_heuristic(name, "sm103")
    select = getattr(table, f"autotune_{name}")
    shape, dtype = _ROW_REDUCTIONS[name]
    eps = (1e-6,) if name == "l2_normalize_cute" else ()
    x = SimpleNamespace(
        shape=shape,
        dtype=dtype,
        device=torch.device("cuda:0"),
        is_cuda=True,
        data_ptr=lambda: 64,
        is_contiguous=lambda: True,
    )
    assert getattr(module, name).settings.backend == "cute"
    with patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)):
        assert select(x, *eps)
        for change in (
            {"shape": (1, shape[1])},
            {"dtype": torch.float16},
            {"is_contiguous": lambda: False},
            {"data_ptr": lambda: 66},
        ):
            other = SimpleNamespace(**(vars(x) | change))
            assert select(other, *eps) is None
    with patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)):
        assert select(x, *eps) is None


@pytest.mark.cpu_only
@onlyBackends(["cute"])
def test_sum_cute_selects_only_measured_inputs() -> None:
    module = _import_pretuned_kernel_module("sum_cute")
    heuristic = _import_pretuned_heuristic("sum_cute", "sm103")
    runner = _import_pretuned_runner()
    assert module.sum_cute.fn is import_example("sum").sum_kernel.fn
    assert "sum_cute" in runner.KERNELS
    assert "gb300" in runner._supported_hardware("sum_cute")
    select = heuristic.autotune_sum_cute

    def sample(
        shape: tuple[int, int],
        *,
        dtype: torch.dtype = torch.float32,
        offset: int = 0,
        contiguous: bool = True,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            shape=shape,
            dtype=dtype,
            is_contiguous=lambda: contiguous,
            data_ptr=lambda: 4096 + offset,
        )

    for shape in module.SHAPES:
        assert select(sample(shape)) is not None
    shape = module.SHAPES[0]
    assert select(sample(shape, dtype=torch.float16)) is None
    assert select(sample(shape, contiguous=False)) is None
    assert select(sample(shape, offset=4)) is None
    assert select(sample((8192, 4096), offset=16)) is None
    assert select(sample((1, shape[1]))) is None


def _gb300_tensor(
    shape: tuple[int, ...],
    columns: bool = False,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> SimpleNamespace:
    return SimpleNamespace(
        device=torch.device("cuda"),
        is_cuda=True,
        dtype=dtype,
        ndim=len(shape),
        shape=shape,
        size=lambda dim: shape[dim],
        data_ptr=lambda: 4096,
        is_contiguous=lambda: not columns,
        mT=SimpleNamespace(is_contiguous=lambda: columns),
    )


_NORM_FORWARDS = ("group_norm_cute", "instance_norm_cute", "weight_norm_cute")


@pytest.mark.cpu_only
@onlyBackends(["cute"])
@pytest.mark.parametrize("name", _NORM_FORWARDS)
def test_normalization_table(name: str) -> None:
    runner = _import_pretuned_runner()
    assert runner.KERNELS.count(name) == 1
    assert runner._supported_hardware(name) == {"gb300"}
    table = _import_pretuned_heuristic(name, "sm103")
    module = _import_pretuned_kernel_module(name)
    select = getattr(table, f"autotune_{name}")
    dtype = torch.bfloat16 if name == "instance_norm_cute" else torch.float32
    x = _gb300_tensor(module.SHAPE, dtype=dtype)
    channels = x.shape[0] if name == "weight_norm_cute" else x.shape[1]
    scale = _gb300_tensor((channels,), dtype=dtype)
    if name == "group_norm_cute":
        extra = (_gb300_tensor(scale.shape, dtype=dtype), 128, 1e-6)
    elif name == "instance_norm_cute":
        extra = (_gb300_tensor(scale.shape, dtype=dtype), 1e-5)
    else:
        extra = ()
    with patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)):
        assert select(x, scale, *extra) == table._CONFIG
        assert select(scale, x, *extra) is None
        if name == "group_norm_cute":
            assert select(x, scale, scale, 64, 1e-6) is None
        scale.data_ptr = lambda: 4112
        assert select(x, scale, *extra) is None
    with patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)):
        assert select(x, _gb300_tensor((channels,), dtype=dtype), *extra) is None


@pytest.mark.cpu_only
@onlyBackends(["cute"])
@pytest.mark.parametrize("name", ["addmv_cute", "chunk_bmm_cute"])
def test_addmv_and_chunk_bmm_presets(name: str) -> None:
    runner = _import_pretuned_runner()
    assert runner.KERNELS.count(name) == 1
    assert runner._supported_hardware(name) == {"gb300"}
    table = _import_pretuned_heuristic(name, "sm103")
    module = _import_pretuned_kernel_module(name)
    with patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)):
        if name == "addmv_cute":
            select = table.autotune_addmv_cute
            for m, k in module.SHAPES:
                bias, a, v = (
                    _gb300_tensor(s, dtype=torch.float32) for s in ((m,), (m, k), (k,))
                )
                assert select(bias, a, v) == table._CONFIGS[m, k]
                assert select(bias, a, a) is None
                v.data_ptr = lambda: 4112
                assert select(bias, a, v) is None
        else:
            assert module._product.fn is import_example("bmm").bmm.fn
            product = table.autotune_chunk_bmm_cute
            mask = table.autotune_zero_between_segments
            for batch, tokens, width, k in module.SHAPES:
                size = batch * tokens // width
                a = _gb300_tensor((size, width, k))
                b = _gb300_tensor((size, k, width), columns=True)
                assert product(a, b) == table._PRODUCT[size, width]
                assert product(a, _gb300_tensor(b.shape)) is None
                values = _gb300_tensor((size, width, width))
                ids = _gb300_tensor((size, width), dtype=torch.int32)
                assert mask(values, ids) == table._MASK[size, width]
                assert mask(values, a) is None
                ids.data_ptr = lambda: 4112
                assert mask(values, ids) is None


@pytest.mark.cpu_only
@onlyBackends(["cute"])
@pytest.mark.parametrize("name", ["addmm_cute", "baddbmm_cute"])
def test_residual_matrix_presets_match_measured_layouts(name: str) -> None:
    runner = _import_pretuned_runner()
    assert runner.KERNELS.count(name) == 1
    assert runner._supported_hardware(name) == {"gb300"}
    table = _import_pretuned_heuristic(name, "sm103")
    sample = _gb300_tensor

    with patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)):
        if name == "addmm_cute":
            select = table.autotune_addmm_kernel
            x = sample((4096, 4096))
            column = sample(x.shape, True)
            assert select(column, column, column) == table._CONFIGS["NN"]
            assert select(x, x, column) == table._CONFIGS["NT"]
            assert select(x, x, x) is None
            args = (x, x, column)
        else:
            select = table.autotune_baddbmm_cute
            for size in (1024, 2048):
                x = sample((16, size, size))
                assert select(x, x, x) == table._CONFIGS[size]
                assert select(x, x, sample(x.shape, True)) is None
            args = (x, x, x)
        assert select(sample((3,)), *args[1:]) is None
        x.data_ptr = lambda: 4098
        assert select(*args) is None


@pytest.mark.cpu_only
@onlyBackends(["cute"])
@pytest.mark.parametrize("name", ["bmm_cute", "matmul_cute"])
def test_matrix_presets_select_only_the_measured_layouts(name: str) -> None:
    module = _import_pretuned_kernel_module(name)
    example = name.removesuffix("_cute")
    assert getattr(module, name).fn is getattr(import_example(example), example).fn
    runner = _import_pretuned_runner()
    assert runner.KERNELS.count(name) == 1 and runner._supported_hardware(name) == {
        "gb300"
    }
    table = _import_pretuned_heuristic(name, "sm103")
    select = getattr(table, f"autotune_{name}")
    assert set(module.CASES) == set(table._CONFIGS)
    for shape, layout in module.CASES:
        *batch, m, n, k = shape
        a = torch.empty(*batch, m, k, dtype=torch.bfloat16)
        rhs = (k, n) if layout == "NN" else (n, k)
        weight = torch.empty(*batch, *rhs, dtype=a.dtype)
        b = weight if layout == "NN" else weight.mT
        assert select(a, b) == table._CONFIGS[shape, layout]
        strided = torch.empty(*batch, k, 2 * n, dtype=a.dtype)[..., ::2]
        assert select(a, strided) is None
        assert select(a[..., :-1, :], b) is None
        assert select(a, b[..., :-1, :]) is None
        if not batch:
            assert select(a, b, lambda acc, tile: acc + 1) is None
    misaligned = torch.empty(a.numel() + 1, dtype=a.dtype)[1:].view_as(a)
    assert select(misaligned, b) is None
    assert (
        select(a, torch.empty_strided(b.shape, b.stride(), dtype=torch.float16)) is None
    )


@pytest.mark.cpu_only
@onlyBackends(["cute"])
def test_matmul_preset_uses_the_example_beside_the_table(tmp_path: Path) -> None:
    # A copied example has its own identity epilogue, even when the package
    # installation also contains a copy of matmul.py.
    example = tmp_path / "examples/matmul.py"
    table = (
        tmp_path / "pretuned_kernels/matmul_cute/_helion_aot_matmul_cute_cuda_sm103.py"
    )
    for file in (example, table):
        file.parent.mkdir(parents=True)
        file.write_bytes(
            (PRETUNED_KERNELS_DIR.parent / file.relative_to(tmp_path)).read_bytes()
        )
    with patch.dict(sys.modules):
        for file in (example, table):
            sys.modules.pop(f"{import_path.__module__}.{file.stem}", None)
        default = import_path(example).matmul.signature.parameters["epilogue"].default
        a = torch.empty(4096, 4096, dtype=torch.bfloat16)
        assert import_path(table).autotune_matmul_cute(a, a, default) is not None


def _norm_bwd_arguments(
    name: str,
    shape: tuple[int, int],
    dtype: torch.dtype = torch.float32,
    strided: int | None = None,
) -> tuple[object, ...]:
    """What a norm backward heuristic reads of a call's arguments: the shape,
    dtype and layout of each tensor (layer norm: grad_out, x, mean, rstd,
    weight and the bias-gradient flag; RMS norm: grad_out, x, weight, rsqrt).
    The tensor at position ``strided`` is not contiguous."""
    m, n = shape
    layer = name == "layer_norm_bwd_cute"
    extents = (
        [(m, n), (m, n), (m,), (m,), (n,)] if layer else [(m, n), (m, n), (n,), (m, 1)]
    )
    tensors = [
        SimpleNamespace(
            shape=torch.Size(extent),
            dtype=dtype,
            is_contiguous=lambda contiguous=position != strided: contiguous,
        )
        for position, extent in enumerate(extents)
    ]
    return (*tensors, True) if layer else tuple(tensors)


@pytest.mark.cpu_only
@onlyBackends(["cute"])
@pytest.mark.parametrize("name", ["layer_norm_bwd_cute", "rms_norm_bwd_cute"])
def test_norm_bwd_cute_is_its_examples_kernel_with_a_config_per_input(
    name: str,
) -> None:
    module = _import_pretuned_kernel_module(name)
    heuristic = _import_pretuned_heuristic(name)
    runner = _import_pretuned_runner()
    kernel = getattr(module, name)
    # One definition: the example's function, for the CuTe backend, under the
    # structural policy that the configs were searched in.
    example = import_example(name.removesuffix("_bwd_cute"))
    assert kernel.fn is getattr(example, name.removesuffix("_cute")).fn
    assert kernel.settings.backend == "cute"
    assert kernel.cute_structural_policy == module._example_kernel.SEARCH_POLICY
    # A kernel per input shape, which the table is keyed on and which the
    # configs that sum in the kernel need, whatever the environment says.
    assert kernel.settings.static_shapes is True
    with patch.dict(os.environ, {"HELION_STATIC_SHAPES": "0"}):
        dynamic = helion.kernel(getattr(example, name.removesuffix("_cute")).fn)
        assert dynamic.settings.static_shapes is False
        rebuilt = module._example_kernel.pretuned_cute_kernel(dynamic, module.__file__)
        assert rebuilt.settings.static_shapes is True
    assert name in runner.KERNELS
    assert runner._supported_hardware(name) == {"b200"}
    # A config for each of the benchmark's inputs, which main() sweeps.
    keys = getattr(heuristic, f"_KEYS_{name}")
    configs = getattr(heuristic, f"_CONFIGS_{name}")
    select = getattr(heuristic, f"autotune_{name}")
    assert keys == module.SHAPES and len(configs) == len(keys)
    for index, shape in enumerate(keys):
        assert select(*_norm_bwd_arguments(name, shape)) is configs[index]
    # ... and for no other input: another shape, another dtype, no bias
    # gradient.
    m, n = keys[0]
    assert select(*_norm_bwd_arguments(name, (m, n + 1))) is None
    assert select(*_norm_bwd_arguments(name, (m + 1, n))) is None
    assert select(*_norm_bwd_arguments(name, (m, n), torch.float16)) is None
    count = 5 if name == "layer_norm_bwd_cute" else 4
    if name == "layer_norm_bwd_cute":
        tensors = _norm_bwd_arguments(name, (m, n))[:count]
        assert select(*tensors) is configs[0]
        assert select(*tensors, False) is None
        assert select(*tensors, True, None) is configs[0]
        assert select(*tensors, True, torch.float16) is None
    # ... nor for another layout of a tuned shape: a kernel is compiled for
    # its tensors' strides, and a config of the table need not compile for a
    # transposed ``x`` (the store of its gradient has no unit stride).
    for position in range(count):
        assert select(*_norm_bwd_arguments(name, (m, n), strided=position)) is None
    # (The same with tensors: ``x`` as the transpose of an (N, M) tensor.)
    arguments = _norm_bwd_arguments(name, (m, n))
    tensors = [torch.empty(argument.shape) for argument in arguments[:count]]
    assert select(*tensors, *arguments[count:]) is configs[0]
    tensors[1] = torch.empty(n, m).T
    assert tensors[1].shape == (m, n)
    assert select(*tensors, *arguments[count:]) is None


_GATHER_GEMV_DTYPES = (torch.int8, torch.int64, torch.bfloat16)


def _gather_gemv_arguments(
    size: int,
    *,
    matrices: int = 8,
    gathered: int = 2,
    dtypes: tuple[torch.dtype, ...] = _GATHER_GEMV_DTYPES,
    strided: int | None = None,
    shifted: int | None = None,
) -> tuple[object, ...]:
    """What the gather_gemv heuristic reads of a call's arguments ``(w, idx,
    x)``: the shape, dtype, layout and address of each tensor.  The tensor at
    position ``strided`` is not contiguous, and the data of the one at
    position ``shifted`` starts two bytes past a 16-byte boundary."""
    extents = [(matrices, size, size), (gathered,), (size,)]
    return tuple(
        SimpleNamespace(
            shape=torch.Size(extent),
            dtype=dtype,
            is_contiguous=lambda contiguous=position != strided: contiguous,
            data_ptr=lambda address=4096 + 2 * (position == shifted): address,
        )
        for position, (extent, dtype) in enumerate(zip(extents, dtypes, strict=True))
    )


@pytest.mark.cpu_only
@onlyBackends(["cute"])
@pytest.mark.parametrize("compute", ["sm100", "sm103"])
def test_gather_gemv_cute_is_its_examples_kernel_with_a_config_per_input(
    compute: str,
) -> None:
    name = "gather_gemv_cute"
    module = _import_pretuned_kernel_module(name)
    heuristic = _import_pretuned_heuristic(name, compute)
    runner = _import_pretuned_runner()
    kernel = module.gather_gemv_cute
    # One definition: the example's function, for the CuTe backend, under the
    # structural policy that the configs were searched in, bound per shape.
    assert kernel.fn is import_example("gather_gemv").gather_gemv.fn
    assert kernel.settings.backend == "cute"
    assert kernel.cute_structural_policy == module._example_kernel.SEARCH_POLICY
    assert kernel.settings.static_shapes is True
    assert name in runner.KERNELS
    assert runner._supported_hardware(name) == {"b200", "gb300"}
    # A config for each of the benchmark's inputs, which main() sweeps.
    keys = heuristic._KEYS_gather_gemv_cute
    configs = heuristic._CONFIGS_gather_gemv_cute
    select = heuristic.autotune_gather_gemv_cute
    assert keys == module.SHAPES and len(configs) == len(keys)
    assert (heuristic._MATRICES, heuristic._GATHERED) == (
        module.MATRICES,
        module.GATHERED,
    )
    for index, size in enumerate(keys):
        assert select(*_gather_gemv_arguments(size)) is configs[index]
    # ... and for no other input: another size, another count of matrices
    # (eight of S = 16384 have 2**31 elements, which takes 64-bit indices) or
    # of gathered ones, another dtype of any tensor, a tensor that is not
    # contiguous, weights or a vector whose data starts off a 16-byte
    # boundary (the ring loads 16-byte packets of both; the indices' address
    # does not count).
    size = keys[0]
    assert select(*_gather_gemv_arguments(size + 256)) is None
    assert select(*_gather_gemv_arguments(size, matrices=4)) is None
    assert select(*_gather_gemv_arguments(size, gathered=3)) is None
    for position, other in enumerate((torch.bfloat16, torch.int32, torch.float16)):
        dtypes = (
            *_GATHER_GEMV_DTYPES[:position],
            other,
            *_GATHER_GEMV_DTYPES[position + 1 :],
        )
        assert select(*_gather_gemv_arguments(size, dtypes=dtypes)) is None
    for position in range(3):
        assert select(*_gather_gemv_arguments(size, strided=position)) is None
    for position, expected in enumerate((None, configs[0], None)):
        assert select(*_gather_gemv_arguments(size, shifted=position)) is expected
    # (The same with tensors: the vector as every other element of a longer
    # one.)
    w, idx, x = (
        torch.empty(argument.shape, dtype=argument.dtype)
        for argument in _gather_gemv_arguments(size)
    )
    assert select(w, idx, x) is configs[0]
    strided = torch.empty(2 * size, dtype=torch.bfloat16)[::2]
    assert strided.shape == x.shape
    assert select(w, idx, strided) is None
    # (... and as the elements of a longer one after its first: contiguous,
    # two bytes off the boundary.)
    shifted = torch.empty(size + 1, dtype=torch.bfloat16)[1:]
    assert shifted.shape == x.shape and shifted.is_contiguous()
    assert x.data_ptr() % 16 == 0 and shifted.data_ptr() % 16 == 2
    assert select(w, idx, shifted) is None
    # The baseline on the Triton backend has a config for each input too,
    # on each of the two GPUs.
    assert list(module._TRITON_CONFIGS) == keys
    assert list(module._TRITON_CONFIGS_GB300) == keys


@pytest.mark.cpu_only
@onlyBackends(["cute"])
def test_gather_gemv_cute_triton_configs_follow_the_gpu() -> None:
    """The Triton baseline takes the GB300 table on an sm103 GPU and the
    B200 table elsewhere: with the wrong table it would still compute the
    right result, timed at another GPU's configs."""
    module = _import_pretuned_kernel_module("gather_gemv_cute")
    with patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)):
        assert module._triton_configs() is module._TRITON_CONFIGS_GB300
    with patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)):
        assert module._triton_configs() is module._TRITON_CONFIGS


def _nvfp4_gemv_cute_cpu_arguments(variant: str, n: int, k: int) -> tuple[object, ...]:
    """CPU tensors of a W4A4 (``fp4in``) or W4A16 (``bf16in``) call of the
    pretuned kernels for an ``(N, K)`` projection: binding reads only their
    shapes, strides and dtypes.  The scales are flat in the swizzled layout
    (rows to 128, groups to 4)."""
    k_bytes = k // 2
    groups = k_bytes // 8
    padded_groups = -(-groups // 4) * 4
    weight = torch.empty(n, k_bytes, dtype=torch.uint8)
    weight_scale = torch.empty(
        -(-n // 128) * 128 * padded_groups, dtype=torch.float8_e4m3fn
    )
    out = torch.empty(n, dtype=torch.bfloat16)
    if variant == "fp4in":
        x = torch.empty(k_bytes, dtype=torch.uint8)
        x_scale = torch.empty(128 * padded_groups, dtype=torch.float8_e4m3fn)
        return (weight, x, weight_scale, x_scale, out, 1.0)
    return (
        weight,
        torch.empty(groups, 16, dtype=torch.bfloat16),
        weight_scale,
        out,
        1.0,
    )


@pytest.mark.cpu_only
@onlyBackends(["cute"])
@pytest.mark.parametrize("variant", ["fp4in", "bf16in"])
@pytest.mark.parametrize(("rows", "shape"), [(2, (4096, 14336)), (4, (28672, 4096))])
def test_nvfp4_gemv_cute_kernels_render_their_pretuned_configs(
    variant: str, rows: int, shape: tuple[int, int]
) -> None:
    """Each pretuned W4A4 and W4A16 kernel (two and four rows a program) binds
    for a B200 and renders its CuTe source under the checked-in config of a
    benchmark shape: a compiler change that refuses one of them fails here,
    on a pull request, rather than in the pretuned nightly."""
    name = "nvfp4_gemv_cute"
    module = _import_pretuned_kernel_module(name)
    heuristic = _import_pretuned_heuristic(name)
    assert shape in module.SHAPES
    kernel_name = f"nvfp4_gemv_{variant}_rows{rows}_kernel"
    args = _nvfp4_gemv_cute_cpu_arguments(variant, *shape)
    config = helion.Config(**getattr(heuristic, f"autotune_{kernel_name}")(*args))
    # A B200 warp-specializes, which the configs' ``range_warp_specializes``
    # entries take for granted; a CPU device does not.
    with patch("helion.language.loops._supports_warp_specialize", return_value=True):
        bound = cpu_bind(getattr(module, kernel_name), args)
        assert "@cute.kernel" in bound.to_code(config)


_INT4_INT8_ENTRIES = {"int4_int8_gemm_cute": False, "int4_int8_gate_up_cute": True}


def _int4_int8_cpu_arguments(
    shape: tuple[int, int, int, int], gated: bool
) -> tuple[torch.Tensor, ...]:
    """CPU operands of an int4 x int8 entry at ``(M, N or F, K, gs)``."""
    m, n, k, group_size = shape
    rows = 2 * n if gated else n
    groups = k // group_size
    return (
        torch.empty(m, k, dtype=torch.int8),
        torch.empty(m, dtype=torch.float16),
        torch.empty(m, groups, dtype=torch.int32),
        torch.empty(rows, k // 2, dtype=torch.uint8),
        torch.empty(rows, groups, dtype=torch.float16),
        torch.empty(rows, groups, dtype=torch.float16),
    )


@pytest.mark.cpu_only
@onlyBackends(["cute"])
@pytest.mark.parametrize("name", sorted(_INT4_INT8_ENTRIES))
def test_int4_int8_tables_hold_normalized_sm120_configs(name: str) -> None:
    """The int4 x int8 entries are registered for sm120, their tables have a
    config for each shape of the benchmark sweep, and the modelled RTX 5090
    normalizes each config unchanged: the gs = 256 ones select the
    register-MMA program.  Each smaller group size has one entry, the binding's
    default config at the listed shape: the register-MMA program at gs = 128,
    whose sub-group loop is one trip, and the default lowering at gs = 32 and
    64.  An unseen shape takes the nearest entry of its group size."""
    pytest.importorskip("cutlass")
    from helion._testing.cute_sm120 import sm120_render_target

    gated = _INT4_INT8_ENTRIES[name]
    module = _import_pretuned_kernel_module(name)
    heuristic = _import_pretuned_heuristic(name, "sm120")
    runner = _import_pretuned_runner()
    assert name in runner.KERNELS
    assert runner._supported_hardware(name) == {"sm120"}
    keys = getattr(heuristic, f"_KEYS_{name}")
    configs = getattr(heuristic, f"_CONFIGS_{name}")
    select = getattr(heuristic, f"autotune_{name}")
    tuned = [key for key in keys if key[3] == 256]
    assert sorted(tuned) == sorted(module.SHAPES) and len(configs) == len(keys)
    assert sorted(key[3] for key in keys if key[3] != 256) == [32, 64, 128]
    kernel = getattr(module, name)
    with sm120_render_target():
        for key, config in zip(keys, configs, strict=True):
            args = _int4_int8_cpu_arguments(key, gated)
            assert select(*args) is config
            bound = kernel._bind_isolated(args)
            with bound.env:
                normalized = bound.config_spec.normalized_config(
                    helion.Config(**config)
                )
                default = bound.config_spec.default_config()
            assert dict(normalized.config) == config, key
            if key[3] != 256 or key[0] == 1024:
                # The untuned entries: each group size below 256, and M = 1024.
                assert normalized == default, key
            assert (config.get("cute_mma_dag") == "warp") == (key[3] >= 128), key
    m, n, k, _group_size = tuned[0]
    for group_size in (256, 32):
        nearest = _int4_int8_cpu_arguments((m + 128, n, k + 256, group_size), gated)
        index = keys.index(
            min(
                (key for key in keys if key[3] == group_size),
                key=lambda key: (
                    abs(math.log(key[0] / (m + 128)))
                    + abs(math.log(key[1] / n))
                    + abs(math.log(key[2] / (k + 256)))
                ),
            )
        )
        assert select(*nearest) is configs[index]


@pytest.mark.cpu_only
@onlyBackends(["cute"])
@pytest.mark.parametrize("name", sorted(_INT4_INT8_ENTRIES))
def test_int4_int8_m_range_tables_hold_normalized_sm120_configs(name: str) -> None:
    """The int4 x int8 entries' dynamic-M tables (sm120 configs) have
    ascending ranges of M, in one of ``m_range_sweep.EDGE_SETS``, for each
    weight of the benchmark sweep, the last one
    open, and the modelled sm120 target normalizes each config, on a binding
    whose M is a runtime size, with the config's knobs kept (the register-MMA
    program).  An unseen or empty weight takes the ranges of the nearest
    listed one, and a group size without entries Helion's default config."""
    pytest.importorskip("cutlass")
    from helion._testing.cute_sm120 import sm120_render_target

    gated = _INT4_INT8_ENTRIES[name]
    module = _import_pretuned_kernel_module(name)
    linear = _import_pretuned_kernel_module("int4_int8_gemm_cute")
    sweep = _import_pretuned_kernel_module(
        "int4_int8_m_range_sweep",
        _pretuned_kernel_directory("int4_int8_gemm_cute") / "m_range_sweep.py",
    )
    table = linear.m_range_table(name, "sm120")
    assert sorted(table) == sorted({(n, k, gs) for _, n, k, gs in module.SHAPES})
    fn = getattr(module, name).fn
    with sm120_render_target():
        for (n, k, group_size), ranges in table.items():
            assert tuple(last for last, _ in ranges) in sweep.EDGE_SETS
            first = 5
            for last, config in ranges:
                m = first if last is None else last
                assert linear.select_m_range(table, m, n, k, group_size) is config
                args = _int4_int8_cpu_arguments((m, n, k, group_size), gated)
                kernel = linear.dynamic_kernel(fn, json.dumps(config, sort_keys=True))
                bound = kernel._bind_isolated(args)
                with bound.env:
                    normalized = bound.config_spec.normalized_config(
                        helion.Config(**config)
                    ).config
                assert {key: normalized[key] for key in config} == config, (n, k, m)
                first = m + 1
    n, k, group_size = min(table)
    assert linear.select_m_range(
        table, 300, n + 64, k + 256, group_size
    ) is linear.select_m_range(table, 300, n, k, group_size)
    assert linear.select_m_range(table, 5, 0, k, group_size) is not None
    assert linear.select_m_range(table, 300, n, k, 32) is None
    # An empty activation gives an empty output before any binding or device
    # query (a binding made at M = 0 would not take the register-MMA program).
    empty = _int4_int8_cpu_arguments((0, n, k, group_size), gated)
    out = getattr(module, f"{name}_dynamic")(*empty)
    assert out.shape == (0, n) and out.dtype == torch.bfloat16


@pytest.mark.cpu_only
@onlyBackends(["cute"])
def test_int4_int8_m_range_sweep_picks_and_renders_the_tables(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``m_range_sweep.py`` ranks a range's configs by their worst regret over
    the deciding GPUs and the range's M, then their geometric mean regret,
    never a config without a time at an attempted M; keeps an incumbent unless
    a config's worst regret is more than 2% smaller, its geometric mean no
    larger, and it is at most 5% slower at every M (then the best-ranked such
    config replaces it); takes the finer range layout where that lowers the
    worst or the geometric-mean regret at M >= 128 by more than 5%; merges a
    GPU's sweeps; refuses incomplete or mixed-timer sweeps; and reproduces the
    checked-in tables from the checked-in sweeps, picked on the RTX 5090 with
    the RTX 5080's sweep as a reference that does not decide."""
    sweep = _import_pretuned_kernel_module(
        "int4_int8_m_range_sweep",
        _pretuned_kernel_directory("int4_int8_gemm_cute") / "m_range_sweep.py",
    )
    a, b, c = list(sweep.CANDIDATES)[:3]

    def gpu(times: dict, ms: tuple[int, ...] = (5, 16)):
        return sweep.Measurement(set(ms), times)

    # The worst regret first: a is the best at M = 5 but 1.5x off at 16.
    one = gpu({a: {5: 1.0, 16: 1.5}, b: {5: 2.0, 16: 1.0}, c: {5: 1.1, 16: 1.1}})
    assert sweep.pick_config([one], (5, 16)) == c
    assert sweep.scores([one], c, (5, 16)) == pytest.approx((1.1, 1.1))
    # Over two GPUs: a is the best on one, b on the other, c close to both.
    gpu0 = gpu({a: {5: 1.0, 16: 1.0}, b: {5: 2.0, 16: 2.0}, c: {5: 1.1, 16: 1.1}})
    gpu1 = gpu({a: {5: 2.0, 16: 2.0}, b: {5: 1.0, 16: 1.0}, c: {5: 1.1, 16: 1.1}})
    assert sweep.pick_config([gpu0, gpu1], (5, 16)) == c
    # A tie on the worst regret goes to the geometric mean.
    tie = gpu({a: {5: 1.2, 16: 1.0}, b: {5: 1.2, 16: 1.2}, c: {5: 1.0, 16: 1.5}})
    assert sweep.pick_config([tie], (5, 16)) == a
    # An incumbent stays where a config improves on its worst regret by 2% or
    # less, or is slower than it at an M by more than 5%; otherwise the pick
    # replaces it.
    close = gpu({a: {5: 1.0, 16: 1.0}, b: {5: 1.015, 16: 1.015}})
    assert sweep.pick_config([close], (5, 16), incumbent=b) == b
    slower = gpu({a: {5: 1.0, 16: 1.2}, b: {5: 1.3, 16: 1.0}})
    assert sweep.pick_config([slower], (5, 16)) == a
    assert sweep.pick_config([slower], (5, 16), incumbent=b) == b
    better = gpu({a: {5: 1.0, 16: 1.0}, b: {5: 1.1, 16: 1.02}})
    assert sweep.pick_config([better], (5, 16), incumbent=b) == a
    assert (
        sweep.pick_config([gpu({a: {5: 1.0, 16: 1.0}, b: {5: 1.0}})], (5, 16), b) == a
    )
    # ... or where the config's geometric mean regret is larger: a's worst is
    # 1.04 against b's 1.077, but its geometric mean 1.027 against 1.025.
    ms3 = (5, 16, 32)
    flatter = gpu({a: dict.fromkeys(ms3, 1.04), b: {5: 1.0, 16: 1.0, 32: 1.12}}, ms3)
    assert sweep.pick_config([flatter], ms3) == a
    assert sweep.pick_config([flatter], ms3, incumbent=b) == b
    # The best-ranked config that clears all three replaces the incumbent: a
    # ranks first but is 6% slower than c at M = 16, so b replaces c.
    ranked = gpu({a: {5: 1.0, 16: 1.06}, b: {5: 1.07, 16: 1.03}, c: {5: 1.3, 16: 1.0}})
    assert sweep.pick_config([ranked], (5, 16)) == a
    assert sweep.pick_config([ranked], (5, 16), incumbent=c) == b
    # A config without a time at an M (it failed there) is not picked; where
    # none has a time at every attempted M, none is.
    with pytest.raises(ValueError, match="no candidate has a time"):
        sweep.pick_config([gpu({a: {5: 1.0}, b: {16: 1.0}})], (5, 16))
    with pytest.raises(ValueError, match="no candidate has a time"):
        sweep.pick_config([gpu({a: {5: 1.0}}, (5, 16))], (5, 16, 32))
    # A sweep that attempted none of the range's M does not vote.
    assert sweep.pick_config([gpu1, gpu({a: {300: 1.0}}, (300,))], (5, 16)) == b
    with pytest.raises(ValueError, match="no sweep measured"):
        sweep.pick_config([gpu0], (300,))

    # The finer layout where it lowers the worst regret at M >= 128 by more
    # than 5%: b is the best only at M = 257 and 300 (a range of its own in
    # seven ranges), by 1.5x, or by 1.03x.
    for gain, ranges in ((1.5, 7), (1.03, 4)):
        times = {
            a: {m: gain if m in (257, 300) else 1.0 for m in sweep.MS},
            b: {m: 1.0 if m in (257, 300) else 1.5 for m in sweep.MS},
        }
        chosen = sweep.choose_ranges([gpu(times, sweep.MS)])
        assert [last for last, _ in chosen] == list(
            next(edges for edges in sweep.EDGE_SETS if len(edges) == ranges)
        )
        assert sweep.config_at(chosen, 300) == (b if ranges == 7 else a)
    # ... or its geometric-mean regret there: c alone runs M = 301 at 1.0, so
    # a's 1.6 there is the worst in either layout, but seven ranges give 257
    # and 300 (1.55 on a) to b.
    times = {
        a: {m: {257: 1.55, 300: 1.55, 301: 1.6}.get(m, 1.0) for m in sweep.MS},
        b: {m: 1.0 if m in (257, 300) else 2.0 for m in sweep.MS},
        c: {m: 1.0 if m == 301 else 3.0 for m in sweep.MS},
    }
    chosen = sweep.choose_ranges([gpu(times, sweep.MS)])
    assert len(chosen) == 7 and sweep.config_at(chosen, 300) == b
    assert sweep.config_at(chosen, 301) == a
    # The 5% limit holds against the config the incumbent table dispatches at
    # each M: with b at 65-128 and a elsewhere in seven ranges, neither a (2x at
    # M = 96) nor b (2x at 192) can take over 65-256 alone, so the four-range
    # layout is skipped and the incumbent's stays.
    times = {
        a: {m: 2.0 if m == 96 else 1.0 for m in sweep.MS},
        b: {m: 2.0 if m == 192 else 1.0 for m in sweep.MS},
    }
    held = [(last, b if last == 128 else a) for last in sweep.EDGE_SETS[1]]
    assert (
        sweep.pick_config(
            [gpu(times, sweep.MS)],
            (65, 96, 128, 129, 192, 256),
            {m: (b if m <= 128 else a) for m in (65, 96, 128, 129, 192, 256)},
        )
        is None
    )
    assert sweep.choose_ranges([gpu(times, sweep.MS)], held) == held
    # ... and where no candidate is timed at all M of a coarse range (b only at
    # 65-128, as a plan for the seven ranges would time it), that layout is
    # skipped too.
    times = {
        a: {m: 1.0 for m in sweep.MS if m not in (65, 96, 128)},
        b: dict.fromkeys((65, 96, 128), 1.0),
    }
    assert sweep.choose_ranges([gpu(times, sweep.MS)], held) == held
    # Where the incumbent has no time at an M, the 5% limit holds at the M
    # where it has one: a is 2x b at M = 5.
    gap = gpu({a: {5: 1.0, 16: 1.0}, b: {5: 0.5}})
    assert sweep.pick_config([gap], (5, 16), incumbent=b) is None

    def sweep_file(name: str, device: str, ms, records: dict, **extra) -> str:
        data = {"device": device, "gs": 256, "ms": list(ms), "variants": records}
        (tmp_path / name).write_text(json.dumps({**data, **extra}))
        return str(tmp_path / name)

    def record(entry: str, n: int, k: int, times: dict) -> dict:
        gated = entry == "int4_int8_gate_up_cute"
        return {"n": n, "k": k, "gated": gated, "dynamic": times}

    # Two sweeps of one GPU: the second attempts M = 5 again, where a fails.
    o = ("int4_int8_gemm_cute", 6656, 4096)
    first = sweep_file(
        "first.json",
        "GPU",
        [5, 16],
        {"o": record(*o, {a: {5: 1.0, 16: 1.0}, b: {5: 2.0}})},
    )
    second = sweep_file("second.json", "GPU", [5], {"o": record(*o, {b: {5: 2.0}})})
    devices, timer, weights = sweep.load_sweeps([first, second])
    merged = weights[(*o, 256)]["GPU"]
    assert devices == ["GPU"] and timer == "do_bench" and merged.ms == {5, 16}
    assert merged.times == {a: {16: 1.0}, b: {5: 2.0}}
    graphs = sweep_file("graphs.json", "GPU", [5], {}, timer="cudagraph")
    with pytest.raises(ValueError, match="mix timers"):
        sweep.load_sweeps([first, graphs])
    # A planned sweep attempted only the M its plan listed for a weight.
    planned = sweep_file(
        "planned.json",
        "GPU",
        sweep.MS,
        {"o": {**record(*o, {b: {16: 3.0}}), "ms": [16]}},
        planned=True,
    )
    merged = sweep.load_sweeps([first, planned])[2][(*o, 256)]["GPU"]
    assert merged.planned == {16}
    assert merged.times == {a: {5: 1.0}, b: {5: 2.0, 16: 3.0}}
    # A later unplanned sweep of that M is no longer the plan's.
    again = sweep_file("again.json", "GPU", [16], {"o": record(*o, {a: {16: 1.0}})})
    assert (
        sweep.load_sweeps([first, planned, again])[2][(*o, 256)]["GPU"].planned == set()
    )
    # pick --write refuses (before writing anything) sweeps that leave a
    # benchmark weight out, or an M of MS unattempted on one of the GPUs.
    timed = {a: dict.fromkeys(sweep.MS, 1.0)}
    alone = sweep_file("alone.json", "GPU", sweep.MS, {"o": record(*o, timed)})
    with pytest.raises(SystemExit, match="not writing the tables"):
        sweep.pick([alone], write=True)
    weight_list = [
        (entry, n, k)
        for entry in _INT4_INT8_ENTRIES
        for n, k, _ in sweep.benchmark_weights(entry)
    ]
    full = sweep_file(
        "full.json", "GPU0", sweep.MS, {f"{w}": record(*w, timed) for w in weight_list}
    )
    short_m = sweep.MS[:-1]
    short = sweep_file(
        "short.json",
        "GPU1",
        short_m,
        {f"{w}": record(*w, {a: dict.fromkeys(short_m, 1.0)}) for w in weight_list},
    )
    with pytest.raises(SystemExit, match="not writing the tables"):
        sweep.pick([full, short], write=True)
    # So does a reference GPU that left an M out; without --write, pick
    # returns None and writes nothing.
    tables = {name: sweep._table_path(name).read_text() for name in _INT4_INT8_ENTRIES}
    with pytest.raises(SystemExit, match="not writing the tables"):
        sweep.pick([full], write=True, reference=[short])
    assert sweep.pick([full, short], write=False) is None
    # A deciding GPU that attempted only M = 5 and 16 does not vote on the other
    # ranges; a weight swept only there still reports its first range.
    low = sweep_file(
        "low.json",
        "GPU1",
        [5, 16],
        {f"{w}": record(*w, {a: {5: 1.0, 16: 1.0}}) for w in weight_list},
    )
    assert sweep.pick([full, low], write=False) is None
    capsys.readouterr()
    assert sweep.pick([low], write=False) is None
    report = capsys.readouterr().out
    assert f"int4_int8_gemm_cute (6656, 4096, 256) M <= 64: {a}" in report
    assert "int4_int8_gemm_cute (6656, 4096, 256) M <= 256: not picked" in report
    assert {name: sweep._table_path(name).read_text() for name in tables} == tables

    # The checked-in tables, from the checked-in sweeps: picked on the RTX
    # 5090, with the RTX 5080 for reference.  The reference changes only the
    # comments, and the RTX 5090's sweep split in two (as it was measured)
    # gives the same tables.
    rtx5090, rtx5080 = (
        str(sweep.SWEEPS / f"{name}.json") for name in ("rtx5090", "rtx5080")
    )
    assert sweep.pick([rtx5090], write=False, reference=[rtx5080]) == tables
    alone_picks = sweep.pick([rtx5090], write=False)
    assert alone_picks is not None
    for name, source in alone_picks.items():
        assert source != tables[name]
        alone_path = tmp_path / f"_m_ranges_{name}_alone.py"
        alone_path.write_text(source)
        alone_module = _import_pretuned_kernel_module(f"alone_{name}", alone_path)
        module = _import_pretuned_kernel_module(
            f"m_ranges_{name}", sweep._table_path(name)
        )
        assert alone_module.M_RANGES == module.M_RANGES
    data = json.loads((sweep.SWEEPS / "rtx5090.json").read_text())
    names = list(data["variants"])
    parts = []
    for index, chosen in enumerate((names[:3], names[3:])):
        parts.append(tmp_path / f"rtx5090_{index}.json")
        variants = {name: data["variants"][name] for name in chosen}
        parts[-1].write_text(json.dumps({**data, "variants": variants}))
    split_picks = sweep.pick([str(p) for p in parts], write=False, reference=[rtx5080])
    assert split_picks == tables
    # The checked-in sweeps end in a newline (as sweep writes them).
    for name in ("rtx5090", "rtx5080"):
        assert (sweep.SWEEPS / f"{name}.json").read_text().endswith("}\n")
    # The planned note is per entry: a planned re-measure of one linear weight
    # at M = 128 over the RTX 5080's full sweep marks only the linear's table,
    # "at some M".
    full5080 = json.loads((sweep.SWEEPS / "rtx5080.json").read_text())
    qkv = next(name for name, rec in full5080["variants"].items() if rec["n"] == 8704)
    rec = full5080["variants"][qkv]
    remeasure = tmp_path / "rtx5080_plan.json"
    remeasure.write_text(
        json.dumps(
            {
                **full5080,
                "planned": True,
                "variants": {
                    qkv: {
                        **rec,
                        "ms": [128],
                        "dynamic": {
                            c: {"128": per["128"]}
                            for c, per in rec["dynamic"].items()
                            if "128" in per
                        },
                    }
                },
            }
        )
    )
    notes = sweep.pick([rtx5080, str(remeasure)], write=False)
    assert notes is not None
    gemm_doc, gate_doc = (
        " ".join(notes[name].split())
        for name in ("int4_int8_gemm_cute", "int4_int8_gate_up_cute")
    )
    assert "RTX 5080: at some M, only the candidates a plan listed" in gemm_doc
    assert "plan" not in gate_doc
    assert "RTX 5090: only the candidates a plan listed" in " ".join(
        tables["int4_int8_gemm_cute"].split()
    )


@pytest.mark.cpu_only
@onlyBackends(["cute"])
def test_bf16_kv_prefill_attention_t_range_sweep_keeps_and_renders_the_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``t_range_sweep.py`` ranks a range's candidates on one GPU by their worst
    regret, then their geometric mean regret, never a config without a time at
    one of the range's points or whose output failed on another GPU, and keeps
    the checked-in config unless its worst regret is more than ``MARGIN`` times
    a candidate's whose geometric mean regret is no larger and which is at most
    ``POINT_LIMIT`` slower at every point (the best-ranked such candidate
    replaces it); a later sweep of a GPU replaces its earlier results only for
    the candidates and points it measured; ``pick --write`` refuses (writing
    nothing) sweeps that leave a candidate unmeasured at a point of a range on
    a GPU, or that lack the GPU that picks; the reference GPU's regrets render
    however its sweep files interleave with the picking GPU's; and the
    checked-in table is what ``pick`` renders from the checked-in sweeps, byte
    for byte."""
    directory = _pretuned_kernel_directory("bf16_kv_prefill_attention_cute")
    sweep = _import_pretuned_kernel_module(
        "bf16_kv_t_range_sweep", directory / "t_range_sweep.py"
    )
    a, b, c, d = list(sweep.CANDIDATES)[:4]
    points = [(256, 0), (256, 4096)]

    def gpu(times: dict, at: list = points) -> object:
        return sweep.Measurement(
            {name: set(at) for name in times},
            {
                name: dict(zip(at, values, strict=True))
                for name, values in times.items()
            },
        )

    # Ranked by the worst regret (a 1.25, b and c 1.2), then by the geometric
    # mean (c's 1.095 below b's 1.140, though b comes first in CANDIDATES).
    ranking = gpu({a: (1.0, 1.5), b: (1.2, 1.3), c: (1.2, 1.2)})
    assert sweep.scores(ranking.times, a, points) == pytest.approx((1.25, 1.25**0.5))
    assert sweep.pick_config(ranking, points) == c
    # The checked-in config d stays within the margin ...
    close = gpu({a: (1.0, 1.0), d: (1.015, 1.015)})
    assert sweep.pick_config(close, points, d) == d
    far = gpu({a: (1.0, 1.0), d: (1.03, 1.03)})
    assert sweep.pick_config(far, points, d) == a
    # (a candidate whose output failed on another GPU is not picked, and does
    # not stay)
    assert sweep.pick_config(far, points, d, excluded={a}) == d
    assert sweep.pick_config(far, points, a, excluded={a}) == d
    # ... where the better config's geometric mean regret is larger (a's worst
    # regret is 2.8% smaller than d's, its geometric mean 0.4% larger) ...
    points3 = [*points, (320, 0)]
    skewed = gpu({a: (1.0, 1.04, 1.04), d: (1.07, 1.0, 1.0)}, points3)
    assert sweep.pick_config(skewed, points3) == a
    assert sweep.pick_config(skewed, points3, d) == d
    # ... and where it is more than POINT_LIMIT slower at one point; the
    # best-ranked candidate that clears all three replaces it.
    uneven = gpu({a: (0.9, 1.06), d: (1.0, 1.0)})
    assert sweep.pick_config(uneven, points, d) == d
    uneven = gpu({a: (0.9, 1.06), b: (0.97, 1.0), d: (1.0, 1.0)})
    assert sweep.pick_config(uneven, points) == a
    assert sweep.pick_config(uneven, points, d) == b
    # A config without a time at one point (its output failed there) is not
    # picked, and does not stay; where none has a time at every point, none is.
    del ranking.times[c][points[1]]
    assert sweep.scores(ranking.times, c, points) == (math.inf, math.inf)
    assert sweep.failed(ranking, points) == {c}
    assert sweep.pick_config(ranking, points) == a
    assert sweep.pick_config(ranking, points, c) == a
    split = sweep.Measurement(
        {a: set(points), b: set(points)}, {a: {points[0]: 1.0}, b: {points[1]: 1.0}}
    )
    with pytest.raises(ValueError, match="no candidate has a time"):
        sweep.pick_config(split, points)
    with pytest.raises(ValueError, match="no sweep measured"):
        sweep.pick_config(far, [(4096, 0)])

    every_knobs = list(sweep.CANDIDATES.values())

    def sweep_file(
        name: str, device: str, times: dict, knobs: list = every_knobs[:2]
    ) -> str:
        data = {"device": device, "candidates": knobs, "times": times}
        (tmp_path / name).write_text(json.dumps(data))
        return str(tmp_path / name)

    # Two sweeps of one GPU: the second measures (256, 0) again, where a fails.
    first = sweep_file(
        "first.json",
        "GPU",
        {"global|256|0|0": 1.0, "global|256|8192|0": 1.0, "global|256|0|1": 2.0},
    )
    second = sweep_file(
        "second.json", "GPU", {"global|256|0|0": None, "global|256|0|1": 2.0}
    )
    devices, kinds = sweep.load_sweeps([first, second])
    merged = kinds["global"]["GPU"]
    assert devices == ["GPU"] and merged.points == {(256, 0), (256, 8192)}
    assert merged.times == {a: {(256, 8192): 1.0}, b: {(256, 0): 2.0}}
    # A third sweep re-measures only b at (256, 8192): a keeps its time there.
    third = sweep_file("third.json", "GPU", {"global|256|8192|1": 3.0})
    _, kinds = sweep.load_sweeps([first, second, third])
    assert kinds["global"]["GPU"].times == {
        a: {(256, 8192): 1.0},
        b: {(256, 0): 2.0, (256, 8192): 3.0},
    }

    def every(kind: str, ts: tuple[int, ...], count: int) -> dict:
        return {
            f"{kind}|{t}|{h}|{index}": 1.0 + index
            for t, h in sweep.range_points(kind, ts)
            for index in range(count)
        }

    all_ts = tuple(t for _, ts in sweep.RANGES for t in ts)
    n = len(every_knobs)
    full = sweep_file(
        "full.json",
        "GPU0",
        {**every("sliding", all_ts, n), **every("global", all_ts, n)},
        every_knobs,
    )
    # One GPU missing the last range of the global layer; one that measured a
    # single candidate everywhere.
    short = sweep_file(
        "short.json",
        "GPU1",
        {**every("sliding", all_ts, n), **every("global", sweep.RANGES[0][1], n)},
        every_knobs,
    )
    subset = sweep_file(
        "subset.json",
        "GPU1",
        {**every("sliding", all_ts, 1), **every("global", all_ts, 1)},
        every_knobs,
    )
    table = sweep.TABLE.read_text()
    # (write into a scratch copy of the table, should the refusal fail)
    monkeypatch.setattr(sweep, "TABLE", tmp_path / "t_ranges.py")
    sweep.TABLE.write_text(table)
    for files in ([full, short], [full, subset]):
        with pytest.raises(SystemExit, match="not writing the table"):
            sweep.pick(files, write=True, gpu="GPU0")
        assert sweep.pick(files, write=False, gpu="GPU0") is None
    # without a sweep of the GPU that picks
    with pytest.raises(SystemExit, match="not writing the table"):
        sweep.pick([full], write=True, gpu="GPU1")
    assert sweep.TABLE.read_text() == table
    assert sweep.pick([full], write=False, gpu="GPU0") is not None
    # The fastest candidate on the picking GPU failed its check at one point on
    # the reference GPU: the next one is picked.
    reference = json.loads((tmp_path / "full.json").read_text())
    reference["device"] = "GPU1"
    reference["times"]["global|1024|0|0"] = None
    (tmp_path / "reference.json").write_text(json.dumps(reference))
    source = sweep.pick(
        [full, str(tmp_path / "reference.json")], write=False, gpu="GPU0"
    )
    first, second = list(sweep.CANDIDATES)[:2]
    assert f"- global T > 1023: {second}," in source
    assert f"- global T <= 1023: {first}," in source

    checked_in = [
        directory / "t_range_sweeps" / f"{name}.json" for name in ("rtx5080", "rtx5090")
    ]
    sweeps = [str(path) for path in checked_in]
    assert sweep.pick(sweeps, write=False) == table
    # The RTX 5080's sweep split by layer kind around the RTX 5090's.
    rtx5080 = json.loads(checked_in[0].read_text())
    parts = []
    for kind in ("sliding", "global"):
        times = {k: v for k, v in rtx5080["times"].items() if k.startswith(kind)}
        parts.append(tmp_path / f"rtx5080_{kind}.json")
        parts[-1].write_text(json.dumps({**rtx5080, "times": times}))
    assert sweep.pick([str(parts[0]), sweeps[1], str(parts[1])], write=False) == table


@pytest.mark.cpu_only
@onlyBackends(["cute"])
def test_bf16_kv_prefill_attention_t_range_table_holds_normalized_sm120_configs() -> (
    None
):
    """The BF16-KV attention entry's runtime-length table (picked on an RTX 5090) has two ascending ranges of T for
    each layer kind, the last one open, and the modelled sm120 target normalizes each config, on a binding whose T
    is a runtime size, with the attention plan's five knobs kept.  An unseen pool takes the ranges of the nearest
    listed one of its layer kind, and an empty query gives an empty output before any binding or device query."""
    pytest.importorskip("cutlass")
    from helion._testing.cute_sm120 import sm120_render_target

    module = _import_pretuned_kernel_module("bf16_kv_prefill_attention_cute")
    table = module.t_range_table("sm120")
    assert sorted(table) == [(False, 131072, 2), (True, 6143, 2)]

    def arguments(lq: int, window: int, rows: int, columns: int) -> tuple[object, ...]:
        return (
            torch.empty(32, lq, 128, dtype=torch.bfloat16),
            torch.empty(rows, columns, 2, 128, dtype=torch.bfloat16),
            torch.empty(rows, columns, 2, 128, dtype=torch.bfloat16),
            torch.zeros(2, 4, dtype=torch.int32),
            window,
            1.0 / math.sqrt(128),
        )

    with sm120_render_target():
        for (sliding, rows, hkv), ranges in table.items():
            assert [last for last, _ in ranges] == [1023, None]
            for last, config in ranges:
                t = 1024 if last is None else last
                assert (
                    module.pick_range(
                        module.nearest_t_ranges(table, sliding, rows, hkv), t
                    )
                    is config
                )
                kernel = module.dynamic_kernel(json.dumps(config, sort_keys=True))
                args = arguments(t, 2048 if sliding else 0, rows, 2 if sliding else 1)
                bound = kernel._bind_isolated(args)
                assert bound.config_spec.cute_bf16_kv_attention_available
                with bound.env:
                    normalized = bound.config_spec.normalized_config(
                        helion.Config(**config)
                    ).config
                # the plan's knobs kept (the block sizes only size the lowering it displaces)
                knobs = {
                    k: v
                    for k, v in config.items()
                    if k.startswith("cute_bf16_kv_attn_")
                }
                assert {key: normalized[key] for key in knobs} == knobs, (sliding, t)
                assert len(knobs) == 5
    assert module.nearest_t_ranges(table, True, 3071, 2) is table[(True, 6143, 2)]
    assert module.nearest_t_ranges(table, False, 16384, 2) is table[(False, 131072, 2)]
    empty = arguments(0, 2048, 6143, 2)
    out = module.bf16_kv_prefill_attention_cute_dynamic(*empty)
    assert out.shape == (32, 0, 128) and out.dtype == torch.bfloat16


@pytest.mark.cpu_only
@onlyBackends(["cute"])
def test_bf16_kv_prefill_attention_table_holds_normalized_sm120_configs() -> None:
    """The BF16-KV attention entry is registered for sm120, its table has a
    config for each layer kind of the benchmark sweep, the modelled RTX 5090
    normalizes each config unchanged (the attention plan's knobs stay), and an
    unseen shape takes the tuned config of its layer kind."""
    pytest.importorskip("cutlass")
    from helion._testing.cute_sm120 import sm120_render_target

    name = "bf16_kv_prefill_attention_cute"
    module = _import_pretuned_kernel_module(name)
    heuristic = _import_pretuned_heuristic(name, "sm120")
    runner = _import_pretuned_runner()
    assert name in runner.KERNELS
    assert runner._supported_hardware(name) == {"sm120"}
    keys = getattr(heuristic, f"_KEYS_{name}")
    configs = getattr(heuristic, f"_CONFIGS_{name}")
    select = getattr(heuristic, f"autotune_{name}")

    def arguments(lq: int, window: int, rows: int) -> tuple[object, ...]:
        return (
            torch.empty(32, lq, 128, dtype=torch.bfloat16),
            torch.empty(rows, 2, 2, 128, dtype=torch.bfloat16),
            torch.empty(rows, 2, 2, 128, dtype=torch.bfloat16),
            torch.zeros(2, 4, dtype=torch.int32),
            window,
            1.0 / math.sqrt(128),
        )

    swept = {(window > 0, lq, rows, 2) for _, lq, _, window, rows in module.SHAPES}
    assert set(keys) == swept and len(configs) == len(keys)
    kernel = getattr(module, name)
    with sm120_render_target():
        for (sliding, lq, rows, _), config in zip(keys, configs, strict=True):
            args = arguments(lq, 2048 if sliding else 0, rows)
            assert select(*args) == config
            bound = kernel._bind_isolated(args)
            with bound.env:
                normalized = bound.config_spec.normalized_config(
                    helion.Config(**config)
                )
            assert dict(normalized.config) == config, (sliding, lq, rows)
    assert (
        select(*arguments(2048, 1024, 3071))
        == configs[keys.index((True, 4096, 6143, 2))]
    )
    assert (
        select(*arguments(1024, 0, 8192))
        == configs[keys.index((False, 4096, 16384, 2))]
    )


@pytest.mark.cpu_only
def test_int4_int8_inputs_keep_offsets_finite() -> None:
    """The int4 x int8 entries' weight quantizer keeps a nearly constant group's
    fp16 offset finite (a span of 1e-4 at 1.0 would make the plain span / 15
    scale an fp16 subnormal and the offset overflow) and reconstructs it within
    a step; weights past its fp16 domain raise."""
    module = _import_pretuned_kernel_module("int4_int8_gemm_cute")
    w = torch.ones(1, 256)
    w[0, 0] = 1.0001
    codes, scale, offset = module.quantize_weight(w, 256)
    assert torch.isfinite(scale).all() and torch.isfinite(offset).all()
    restored = (
        codes.float().view(1, 1, 256) + offset.float()[..., None]
    ) * scale.float()[..., None]
    torch.testing.assert_close(
        restored.view(1, 256), w, atol=float(scale.float().max()), rtol=0
    )
    # A constant group inside the domain: scale 512, offset 2048, zero codes.
    constant = torch.full((1, 256), 2.0**20)
    codes, scale, offset = module.quantize_weight(constant, 256)
    assert (codes == 0).all() and float(scale) == 512.0 and float(offset) == 2048.0
    # max |w| / 2048 = 131072 is past fp16's 65504 (the scale would be inf).
    large = torch.full((1, 256), 2.0**28)
    large[0, 0] += 32
    with pytest.raises(ValueError, match="fp16 domain"):
        module.quantize_weight(large, 256)
    # A span past 15 * 65504 (the scale would be inf as well).
    wide = torch.linspace(-6e5, 6e5, 256).view(1, 256)
    with pytest.raises(ValueError, match="fp16 domain"):
        module.quantize_weight(wide, 256)

    def at_bounds(bound: float) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.full((1, 256), 2048 * bound),  # max |w|
            torch.linspace(0, 15 * bound, 256).view(1, 256),  # span
        )

    # At either bound the scale and offset are finite; one past it raises,
    # although fp16 would round that scale down to 65504 rather than to inf.
    for edge in at_bounds(65504.0):
        _, scale, offset = module.quantize_weight(edge, 256)
        assert torch.isfinite(scale).all() and torch.isfinite(offset).all()
    for past in at_bounds(65505.0):
        with pytest.raises(ValueError, match="fp16 domain"):
            module.quantize_weight(past, 256)
    with pytest.raises(ValueError, match="fp16 domain"):
        module.quantize_weight(torch.full((1, 256), float("nan")), 256)
    # The activation quantizer's fp16 scale: finite at max |x| = 127 * 65504,
    # a ValueError one past it and for NaN.
    _, a_scale = module.quantize_activation(torch.full((1, 256), 127 * 65504.0))
    assert torch.isfinite(a_scale).all()
    for bad in (127 * 65505.0, float("nan")):
        with pytest.raises(ValueError, match="fp16 domain"):
            module.quantize_activation(torch.full((1, 256), bad))


@pytest.mark.cpu_only
@onlyBackends(["cute"])
def test_an_examples_pretuned_kernel_selects_its_config_or_searches() -> None:
    name = "rms_norm_bwd_cute"
    helper = _import_pretuned_kernel_module(name)._example_kernel
    entry = PRETUNED_KERNELS_DIR / name / f"{name}.py"
    tuned = {"block_sizes": [16, 1]}
    search = MagicMock()
    search.return_value.autotune.return_value = "searched"
    # The kernel's tensors are on the machine's second GPU.
    second = torch.device("cuda", 1)
    bound = SimpleNamespace(
        env=SimpleNamespace(device=second), compile_config=MagicMock()
    )

    def select(*args: object) -> dict[str, object] | None:
        return tuned if args == ("tuned",) else None

    def autotuner(*args: object, **options: object) -> object:
        return helper._TunedOrSearched(entry, bound, args, options)

    with (
        patch.object(helper, "default_autotuner_fn", search),
        patch.object(helper, "log") as log,
    ):
        with patch.object(helper, "tuned_configs", return_value=select) as found:
            # The heuristic's config, which the kernel compiles with, without
            # a search.
            assert autotuner("tuned").autotune() == helion.Config.from_dict(tuned)
            found.assert_called_once_with(entry, second)
            bound.compile_config.assert_called_once_with(helion.Config.from_dict(tuned))
            search.assert_not_called()
            log.warning.assert_not_called()
            # A config that the backend declines for this binding (tensors of
            # the same shapes whose data starts off a 16-byte boundary, a GPU
            # with less shared memory): the search, which skips such a
            # candidate, and a line that says why a pretuned kernel searches.
            # Any other error of the compile is the caller's.
            for declined in (
                helion.exc.BackendUnsupported("cute", "no proved lowering"),
                helion.exc.InvalidConfig("not a config of this kernel"),
            ):
                bound.compile_config.side_effect = declined
                assert autotuner("tuned").autotune() == "searched"
                search.assert_called_once_with(bound, ("tuned",))
                search.reset_mock()
                log.warning.assert_called_once()
                assert log.warning.call_args.args[1:] == (
                    name,
                    type(declined).__name__,
                    declined,
                )
                log.reset_mock()
            bound.compile_config.side_effect = RuntimeError("a compiler bug")
            with pytest.raises(RuntimeError, match="a compiler bug"):
                autotuner("tuned").autotune()
            search.assert_not_called()
            bound.compile_config.side_effect = None
            bound.compile_config.reset_mock()
            # No config for the arguments: the example's search, with the
            # options that the caller gave.
            assert autotuner("other", budget=1).autotune() == "searched"
            search.assert_called_once_with(bound, ("other",), budget=1)
            search.return_value.autotune.assert_called_once_with(skip_cache=False)
            # A search that the caller forces.
            search.reset_mock()
            found.reset_mock()
            assert autotuner("tuned").autotune(skip_cache=True) == "searched"
            search.return_value.autotune.assert_called_once_with(skip_cache=True)
            found.assert_not_called()
            bound.compile_config.assert_not_called()
        # No heuristic file for the kernel's GPU.
        search.reset_mock()
        with patch.object(helper, "tuned_configs", return_value=None):
            assert autotuner("tuned").autotune() == "searched"
        search.assert_called_once_with(bound, ("tuned",))
    # The entry's file is looked up for the GPU that holds the kernel's
    # tensors, not for the machine's first one: here an H100 comes first and a
    # B200 second. A table holds configs measured on one kind of GPU, so no
    # other kind takes it: not the GPUs of later capabilities that come third
    # and fourth, which an AOT kernel's lookup gives the B200's file.
    hardware = {
        0: ("NVIDIA H100", "sm90"),
        1: ("NVIDIA B200", "sm100"),
        2: ("NVIDIA B300", "sm103"),
        3: ("NVIDIA RTX 5090", "sm120"),
    }

    def hardware_of(device: torch.device) -> HardwareInfo:
        gpu, compute = hardware[device.index]
        return HardwareInfo("cuda", gpu, "13.2", compute)

    heuristic = entry.with_name(f"_helion_aot_{name}_cuda_sm100.py")
    with patch.object(helper, "get_hardware_info", hardware_of):
        assert helper.heuristic_file(entry, second) == heuristic
        for ordinal, aot_falls_back in ((0, False), (2, True), (3, True)):
            other = torch.device("cuda", ordinal)
            compatible = hardware_of(other).get_compatible_compute_ids()
            assert ("sm100" in compatible) is aot_falls_back
            assert helper.heuristic_file(entry, other) is None
            assert helper.tuned_configs(entry, other) is None
        loaded = helper.tuned_configs(entry, second)
    arguments = _norm_bwd_arguments(name, (2048, 1024))
    assert loaded.__name__ == f"autotune_{name}"
    assert loaded(*arguments)["cute_host_paired_sum"] == "epilogue"


@pytest.mark.cpu_only
def test_run_sweep_reports_the_median_of_its_rounds() -> None:
    bench = _import_pretuned_kernel_module("_bench", PRETUNED_KERNELS_DIR / "_bench.py")
    # Milliseconds per call and round: one slow reading of each call.
    readings = {
        "helion0": [1.0, 9.0, 1.0],
        "base0": [2.0, 2.0, 8.0],
        "helion1": [7.0, 4.0, 4.0],
        "base1": [2.0, 6.0, 2.0],
    }
    ran: list[str] = []
    timed: list[str] = []

    def call(name: str) -> object:
        def run() -> None:
            ran.append(name)

        run.name = name  # type: ignore[attr-defined]
        return run

    def make_calls(shape: int) -> tuple:
        return call(f"helion{shape}"), [("base", call(f"base{shape}"))], str(shape)

    def reading(fn: object, use_cudagraph: bool, warmup: int, rep: int) -> float:
        timed.append(fn.name)  # type: ignore[attr-defined]
        return readings[fn.name][timed.count(fn.name) - 1]  # type: ignore[attr-defined]

    with patch.object(bench, "_bench", reading):
        metrics = bench.run_sweep(
            [0, 1],
            make_calls,
            use_cudagraph=False,
            rounds=3,
            verbose=False,
            shape_header="shape",
        )
    # Every call ran once before the first reading (its compile), and each
    # round times every shape, the implementations in a balanced order.
    assert ran == ["helion0", "base0", "helion1", "base1"]
    assert timed == [
        *("helion0", "base0", "helion1", "base1"),
        *("base0", "helion0", "base1", "helion1"),
        *("base0", "helion0", "base1", "helion1"),
    ]
    # The medians: 1 against 2 ms, and 4 against 2 ms.
    assert metrics["helion_wins"] == 1 and metrics["total"] == 2
    assert metrics["best_speedup"] == 2.0
    assert metrics["baselines"]["base"]["geomean"] == 1.0
    for options in ({"rounds": 0}, {"rounds": 2, "pre_captured_cudagraph": True}):
        with pytest.raises(ValueError, match="rounds"):
            bench.run_sweep(
                [0],
                make_calls,
                use_cudagraph=False,
                verbose=False,
                shape_header="shape",
                **options,
            )


@pytest.mark.cpu_only
def test_backward_call_clears_the_leaves_gradients_in_the_call() -> None:
    bench = _import_pretuned_kernel_module("_bench", PRETUNED_KERNELS_DIR / "_bench.py")
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    weight = torch.tensor([2.0, 2.0, 2.0], requires_grad=True)
    forwards = []

    def forward(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        forwards.append(None)
        return x * weight

    # As TritonBench's backward function: the forward runs once, and each call
    # drops the gradients of the leaves before it runs backward, so none
    # accumulates over the repetitions that a timer makes.
    call = bench.backward_call(forward, (x, weight), torch.ones(3))
    assert len(forwards) == 1 and x.grad is None and weight.grad is None
    call()
    first = x.grad
    assert first is not None
    for _ in range(2):
        call()
        assert x.grad is not None and x.grad is not first
        torch.testing.assert_close(x.grad, weight.detach())
        torch.testing.assert_close(weight.grad, x.detach())
    assert len(forwards) == 1


@pytest.mark.cpu_only
def test_runner_supported_hardware_parses_cuda_and_rocm_heuristics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = _import_pretuned_runner()
    monkeypatch.setattr(runner, "_kernel_directory", lambda _name: tmp_path)

    for suffix in (
        "cuda_sm90",
        "cuda_sm100",
        "cuda_sm103",
        "cuda_sm121",
        "rocm_gfx950",
        "rocm_gfx942",
    ):
        (tmp_path / f"_helion_aot_softmax_{suffix}.py").touch()
    (tmp_path / "_helion_aot_softmax_unrelated.py").touch()
    # A legacy ROCm name with target features loads only on a GPU with exactly
    # those features, so it does not count as pretuned for the arch.
    (tmp_path / "_helion_aot_softmax_rocm_gfx90a:sramecc+:xnack-.py").touch()
    # A sibling kernel sharing the name as a prefix keeps its own heuristics.
    (tmp_path / "_helion_aot_softmax_bf16_cuda_sm89.py").touch()
    (tmp_path / "_helion_aot_softmax_bf16_rocm_gfx90a.py").touch()
    # Structural-policy files are not plain heuristics.
    for policy in ("cuda_sm89", "rocm_gfx1100", "rocm_gfx1100:xnack-"):
        (tmp_path / f"_helion_aot_softmax_{policy}__policy_abc.py").touch()
    assert runner._supported_hardware("softmax") == {
        "h100",
        "b200",
        "gb300",
        "sm121",
        "mi350x",
        "gfx942",
    }


def test_runner_compute_capability_uses_rocm_base_arch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _import_pretuned_runner()

    def hardware(device_kind: str, compute_capability: str) -> None:
        info = HardwareInfo(device_kind, compute_capability, "0", compute_capability)
        monkeypatch.setattr(runner, "get_hardware_info", lambda: info)

    # torch reports gfx950 as capability (9, 5), which must not become "sm95";
    # a report with target features gives the same arch.
    for compute_capability in ("gfx950", "gfx950:sramecc+:xnack-"):
        hardware("rocm", compute_capability)
        assert runner._compute_capability() == "gfx950"
    hardware("cuda", "sm90")
    assert runner._compute_capability() == "sm90"


def test_kda_decode_uses_existing_tuning_surface() -> None:
    module = _import_pretuned_kernel_module("kda_decode")
    heuristic = _import_pretuned_heuristic("kda_decode")
    standalone = importlib.import_module(
        "pretuned_kernels.megakernels.kda_decode._standalone"
    )

    runner = _import_pretuned_runner()
    assert "kda_decode" in runner.KERNELS
    assert runner._supported_hardware("kda_decode") == {"b200"}

    kernel = module.kda_decode
    assert not kernel.settings.static_shapes
    assert not kernel.settings.triton_do_not_specialize
    assert kernel.settings.persistent_reserved_sms == 88
    assert set(heuristic.CONFIGS) == {
        (batch, heads) for batch in (1, 2, 4, 8, 16) for heads in (12, 6)
    }
    assert heuristic.CONFIGS[16, 12]["block_sizes"] == [
        2,
        8,
        16,
        16,
        1,
        64,
        128,
        32,
        4,
        16,
        16,
        256,
        256,
        128,
        256,
    ]
    assert all(config["maxnreg"] == 240 for config in heuristic.CONFIGS.values())
    for config in heuristic.CONFIGS.values():
        assert len(config["block_sizes"]) == 15
        assert config["cross_loop_pipeline"] == "dynamic"
        assert config["num_sm_multiplier"] == 1
        assert config["num_warps"] in (1, 2)

    expected_roots = (
        "wide",
        "bfa",
        "decay",
        "conv",
        "recurrence",
        "rms",
        "output",
    )
    assert tuple(standalone._BLOCK_INDICES) == expected_roots
    for batch in module.SUPPORTED_BATCHES:
        for heads in module.SUPPORTED_HEADS:
            megakernel_blocks = heuristic.CONFIGS[batch, heads]["block_sizes"]
            for root in expected_roots:
                standalone_config = standalone._root_config(batch, heads, root)
                megakernel_root_blocks = [
                    megakernel_blocks[index]
                    for index in standalone._BLOCK_INDICES[root]
                ]
                expected_blocks = standalone._ROOT_BLOCK_OVERRIDES[batch].get(
                    root, megakernel_root_blocks
                )
                assert standalone_config["block_sizes"] == expected_blocks
                assert standalone_config["pid_type"] == "flat"

    meta_device = torch.device("meta")
    for expected, (signatures, static_args, _batch, _heads) in enumerate(
        heuristic._SUPPORTED
    ):
        args = [
            torch.empty(shape, dtype=dtype, device=meta_device)
            for shape, dtype in signatures
        ] + list(static_args)
        assert heuristic.key_kda_decode(*args) == expected

    assert module.SUPPORTED_BATCHES == (1, 2, 4, 8, 16)
    assert module.SUPPORTED_HEADS == (12, 6)
    assert {(batch, heads) for _, batch, heads, _seed in module.BENCHMARK_CASES} == {
        (batch, 12) for batch in module.SUPPORTED_BATCHES
    }
    assert {(batch, heads) for batch, heads, _seed in module.CORRECTNESS_CASES} == {
        (1, 12),
        (2, 12),
        (4, 12),
        (8, 12),
        (16, 12),
        (1, 6),
        (2, 6),
        (4, 6),
        (8, 6),
        (16, 6),
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize("expected", [(2,), (0, 1, 2)])
def test_flash_mla_reference_masks_each_query(expected: tuple[int, ...]) -> None:
    module = _import_pretuned_kernel_module("flash_mla")
    # Zero queries give uniform attention. Across the reversed physical pages,
    # the last three causal prefixes average to 0/63, 64/64, and 130/65.
    heads = module.NUM_HEADS
    q = torch.zeros(1, len(expected), heads, module.QK_DIM, dtype=torch.bfloat16)
    kv = torch.zeros(2, 1, module.CACHE_BLOCK_SIZE, module.QK_DIM, dtype=q.dtype)
    kv[1, 0, -1] = 64
    kv[0, 0, 0] = 66
    out = module.reference(
        {
            "query": q,
            "kv_cache": kv,
            "block_tables": torch.tensor([[1, 0]], dtype=torch.int32),
            "seq_lens": torch.tensor([65], dtype=torch.int32),
        }
    )
    want = torch.tensor(expected, dtype=q.dtype).view(1, -1, 1, 1)
    torch.testing.assert_close(
        out, want.expand(1, len(expected), heads, module.KV_LORA_RANK), atol=0, rtol=0
    )


def test_flash_mla_key_keeps_context_and_pool_runtime() -> None:
    module = _import_pretuned_kernel_module("flash_mla")
    heuristic = _import_pretuned_heuristic("flash_mla")

    assert not module.flash_mla.settings.static_shapes
    assert heuristic.CONFIG["cross_loop_pipeline"] == "dynamic"
    assert heuristic.CONFIG["pid_type"] == "persistent_blocked"
    meta = torch.device("meta")

    def args(
        heads: int = module.NUM_HEADS,
        dtype: torch.dtype = torch.bfloat16,
        page: int = module.CACHE_BLOCK_SIZE,
        pool_blocks: int = module.BLOCK_TABLE_CAPACITY,
        scale: float = module.MLA_SCALE,
    ) -> tuple[object, ...]:
        return (
            torch.empty(
                (1, module.QUERY_TOKENS, heads, module.QK_DIM), dtype=dtype, device=meta
            ),
            torch.empty(
                (pool_blocks, 1, page, module.QK_DIM), dtype=dtype, device=meta
            ),
            torch.empty(
                (1, module.BLOCK_TABLE_CAPACITY), dtype=torch.int32, device=meta
            ),
            torch.empty((1,), dtype=torch.int32, device=meta),
            scale,
        )

    key = heuristic.key_flash_mla
    assert key(*args(pool_blocks=16)) == key(*args()) == 0
    for changed in (
        args(heads=8),
        args(dtype=torch.float16),
        args(page=32),
        args(scale=1.0),
    ):
        with pytest.raises(ValueError):
            key(*changed)


@pytest.mark.cpu_only
@onlyBackends(["cute"])
@pytest.mark.parametrize("cpp", [False, True])
@pytest.mark.parametrize(
    ("capability", "key_name", "kernel_name", "compute"),
    [
        ((10, 0), "_cute_key", "flash_mla_cute", "sm100"),
        ((10, 3), "_cute_key_gb300", "flash_mla_cute_gb300", "sm103"),
    ],
)
def test_flash_mla_key_infers_metadata_without_a_fake_pointer(
    cpp: bool,
    capability: tuple[int, int],
    key_name: str,
    kernel_name: str,
    compute: str,
) -> None:
    # Exercise the preset key itself; the separate compiler-wide C++ fake
    # issue is documented in KNOWN_GAPS.md (cpp-fake-mode-tile-provenance).
    module = _import_pretuned_kernel_module("flash_mla")
    supports_cpp = hasattr(dynamo_config, "use_cpp_fake_tensor")
    if cpp and not supports_cpp:
        pytest.skip("this PyTorch does not offer C++ fake tensors")
    with (
        dynamo_config.patch(use_cpp_fake_tensor=cpp) if supports_cpp else nullcontext(),
        functorch_config.patch(fake_tensor_allow_unsafe_data_ptr_access=False),
        FakeTensorMode(),
        patch.object(torch.cuda, "get_device_capability", return_value=capability),
        patch.object(
            cooperative_grid_ptx, "grid_sync_asm", return_value="ret;"
        ) as leaf,
    ):
        cuda = torch.device("cuda", 0)
        q = torch.empty((1, 1, 16, 576), dtype=torch.bfloat16, device=cuda)
        kv = torch.empty((16, 1, 64, 576), dtype=q.dtype, device=cuda)
        table = torch.empty((1, 1024), dtype=torch.int32, device=cuda)
        seq = torch.empty((1,), dtype=table.dtype, device=cuda)
        key = getattr(module, key_name)
        preset_kernel = getattr(module, kernel_name)
        fake_args = (q, kv, table, seq, module.MLA_SCALE)
        assert key(*fake_args) == 1
        preset = _import_pretuned_heuristic("flash_mla_cute", compute)
        assert preset.key_flash_mla_cute(*fake_args) == 1
        config = preset.autotune_flash_mla_cute(*fake_args)
        assert config == dict(preset_kernel.configs[0])
        if compute == "sm103":
            assert preset_kernel.cute_structural_policy == preset.CONFIG.policy
            assert preset.CONFIG.config.config == config
            assert config["block_sizes"] == [16, 1, 256, 2, 32]
            assert config["cute_gathered_page_direct_store"] is True
            assert config["cute_parallel_split_merge"] is True
            config["block_sizes"][0] = -1
            assert (
                preset.autotune_flash_mla_cute(*fake_args)
                == preset.CONFIG.config.config
            )
        # Fake tensors exercise the actual automatic index transition without
        # allocating a multi-gigabyte KV pool on device.
        limit = torch.iinfo(torch.int32).max // (64 * 576)
        for pages in (limit, limit + 1):
            pool = kv.new_empty((pages, 1, 64, 576))
            if pages == limit:
                assert key(q, pool, table, seq, module.MLA_SCALE) == 1
            else:
                with pytest.raises(ValueError, match="int32 indexing"):
                    key(q, pool, table, seq, module.MLA_SCALE)
        with (
            patch.object(preset_kernel.settings, "index_dtype", torch.int64),
            pytest.raises(ValueError, match="int32 indexing"),
        ):
            key(*fake_args)
        with pytest.raises(ValueError, match="single-query"):
            key(q[..., :512], kv, table, seq, module.MLA_SCALE)
        inputs = (q, kv, table, seq)
        for i, arg in enumerate(inputs):
            args = [*inputs]
            args[i] = torch._neg_view(arg)
            with pytest.raises(ValueError, match="resolved negative views"):
                key(*args, module.MLA_SCALE)
        leaf.return_value = None
        with pytest.raises(RuntimeError, match="cooperative-groups"):
            key(q, kv, table, seq, module.MLA_SCALE)


@pytest.mark.cpu_only
@onlyBackends(["cute"])
def test_flash_mla_checks_the_grid_operation_on_first_use() -> None:
    module = _import_pretuned_kernel_module("flash_mla")
    toolkit = cooperative_grid_ptx._Toolkit(cooperative_grid_ptx, (), frozenset({100}))
    with (
        patch.object(cooperative_grid_ptx, "_toolkit", return_value=toolkit),
        patch.object(
            cooperative_grid_ptx, "_compile_grid_sync", return_value=None
        ) as compile_leaf,
    ):
        assert cooperative_grid_ptx.grid_toolkit_installed((10, 0))
        assert not module._cute_grid_available()
        assert not module._cute_grid_available()
        compile_leaf.assert_called_once_with(toolkit, 100)
    with patch.object(
        cooperative_grid_ptx,
        "grid_sync_asm",
        side_effect=cooperative_grid_ptx.GridCompilerUnavailable("NVRTC unavailable"),
    ):
        assert not module._cute_grid_available()


@skipIfRefEager("tile dependencies are built only in compiled mode")
@skipIfNotTriton("the TP4 megakernels are pinned to backend='triton'")
def test_deepseek_v3_tp_megakernels_compile() -> None:
    if _current_compute_capability() != "sm100":
        pytest.skip("the TP4 megakernels are pretuned for SM100")
    moe = _import_pretuned_kernel_module("deepseek_v3_moe_nvfp4_tp")
    attention = _import_pretuned_kernel_module("deepseek_v3_attention_nvfp4_tp")
    from pretuned_kernels.megakernels.deepseek_v3_attention_nvfp4_tp import _common
    from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4_tp import _setup as source

    dist.init_process_group(backend="fake", store=FakeStore(), rank=0, world_size=4)
    try:
        group = dist.group.WORLD.group_name
        shape = source.Shape(intermediate=2048 // 4)
        bf16 = {"device": DEVICE, "dtype": torch.bfloat16}
        moe_args = (
            *source._kernel_args(source._allocate(shape), shape),
            moe.W13_SPLIT_K,
            torch.zeros(moe.COUNTER_SHAPE, device=DEVICE, dtype=torch.int32),
            torch.zeros((1, shape.hidden), **bf16),
            torch.ones((shape.hidden,), **bf16),
            torch.zeros((shape.top_k, shape.hidden), **bf16),
            torch.zeros((1, shape.hidden), **bf16),
            group,
        )
        n, k = _common.OUTPUT_FEATURES, _common.LOCAL_K
        attention_args = (
            torch.zeros((n, k // 2), device=DEVICE, dtype=torch.uint8),
            torch.zeros((k // 2,), device=DEVICE, dtype=torch.uint8),
            torch.zeros((n * (k // 16),), device=DEVICE, dtype=torch.int8),
            torch.zeros((128 * (k // 16),), device=DEVICE, dtype=torch.int8),
            1.0,
            torch.zeros((1, n), **bf16),
            torch.zeros((1, n), **bf16),
            torch.zeros((n,), **bf16),
            group,
        )
        for kernel, args in (
            (moe.deepseek_v3_moe_nvfp4_tp, moe_args),
            (attention.deepseek_v3_attention_nvfp4_tp, attention_args),
        ):
            kernel.bind(args).to_triton_code(kernel.configs[0])
    finally:
        dist.destroy_process_group()


def muse_experts_of(ids, out, distinct_table, expert_of) -> torch.Tensor:
    for j in hl.tile(out.size(0), block_size=1):
        words, counts, before, _ = distinct_table(ids[:])
        out[j] = expert_of(words, counts, before, j.begin)
    return out


@skipIfRefEager("expert_of runs inside a compiled kernel")
@skipIfNotTriton("the test kernel runs in the triton lane")
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_muse_spark_expert_of(index_dtype: torch.dtype) -> None:
    from pretuned_kernels.megakernels.muse_spark import _moe

    kernel = helion.kernel(
        muse_experts_of,
        config=helion.Config(block_sizes=[]),
        index_dtype=index_dtype,
        static_shapes=True,
    )
    # Experts in every bitmap word, the top bit of the last one included. The
    # 128 ids (a power of two) load unmasked: a masked slot would read expert 0.
    ids = torch.tensor(
        [3, 31, 32, 40, 63, 64, 100, 128, 160, 200, 224, 250, 255] * 9 + [5] * 11,
        device=DEVICE,
        dtype=torch.int32,
    )
    expected = torch.unique(ids)
    out = kernel(ids, torch.zeros_like(expected), _moe.distinct_table, _moe.expert_of)
    torch.testing.assert_close(out, expected)


@skipIfRefEager("tile dependencies are built only in compiled mode")
@skipIfNotTriton("the EP4 MoE megakernel is pinned to backend='triton'")
def test_muse_spark_moe_ep4_compiles() -> None:
    if _current_compute_capability() != "sm100":
        pytest.skip("the EP4 MoE megakernel is pretuned for SM100")
    moe = _import_muse_spark_module("moe_ep4")
    from pretuned_kernels.megakernels.muse_spark._common import ExpertInputs

    dist.init_process_group(backend="fake", store=FakeStore(), rank=0, world_size=4)
    try:
        group = dist.group.WORLD
        tokens = moe.TOKENS
        u8 = {"device": DEVICE, "dtype": torch.uint8}
        bf16 = {"device": DEVICE, "dtype": torch.bfloat16}
        e4m3 = torch.float8_e4m3fn
        experts, inter, hidden = moe.LOCAL_EXPERTS, moe.INTERMEDIATE, moe.HIDDEN
        weights = moe.moe_ep4_weights(
            moe.RankWeights(
                w13=torch.zeros((experts, 2 * inter, hidden // 2), **u8),
                w13_scale=torch.zeros((experts, 2 * inter, hidden // 16), **u8).view(
                    e4m3
                ),
                w2=torch.zeros((experts, hidden, inter // 2), **u8),
                w2_scale=torch.zeros((experts, hidden, inter // 16), **u8).view(e4m3),
            )
        )
        inputs = ExpertInputs.zeros(tokens, DEVICE)
        local_routes = moe.LocalRoutes.zeros(tokens, DEVICE)
        slots = tokens * moe.TOPK
        alphas = torch.ones((experts,), device=DEVICE, dtype=torch.float32)
        args = (
            weights.w13,
            weights.w2,
            weights.s13,
            weights.s2,
            inputs.fp4,
            inputs.scales,
            inputs.per_token_scale,
            inputs.packed,
            inputs.packed.view(-1),
            alphas,
            alphas,
            alphas,
            torch.zeros((slots, moe.MOE_TOKENS, inter // 2), **u8),
            torch.zeros((slots, moe.MOE_TOKENS, inter // 16), **u8),
            torch.zeros((slots, hidden), **bf16),
            local_routes.route_idx.view(-1),
            local_routes.route_w.view(-1),
            torch.ones((hidden,), **bf16),
            torch.zeros(
                (slots, hidden // moe.TILE_M), device=DEVICE, dtype=torch.float32
            ),
            torch.zeros((tokens, hidden), **bf16),
            torch.zeros((tokens, hidden), **bf16),
            group.group_name,
            0,
            moe.NORM_EPS,
        )
        kernel = moe.muse_spark_moe_ep4
        kernel.bind(args).to_triton_code(kernel.configs[0])
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
@skipIfRefEager("Pretuned kernels use AOT; ref-eager bypasses heuristic logic.")
@pytest.mark.parametrize(
    "name", ["deepseek_v3_moe_nvfp4_tp", "deepseek_v3_attention_nvfp4_tp"]
)
def test_deepseek_v3_tp_megakernels_run_on_four_ranks(name: str) -> None:
    # main() checks every rank's output against the matched references.
    if not importlib.util.find_spec("vllm"):
        pytest.skip(f"{name}'s references need vLLM")
    _run_on_four_ranks(name)


def _run_on_four_ranks(
    name: str, *args: str, directory: Path | None = None, needs: Sequence[str] = ()
) -> None:
    """Run the module's __main__ on four ranks (torchrun), with ``args``; skip
    unless the modules it imports (``needs``) import."""
    _require_four_sm100_gpus()
    if _under_xdist():
        pytest.skip("four-rank runs need every local GPU")
    for module in needs:
        try:
            importlib.import_module(module)
        except ImportError:
            pytest.skip(f"the check imports {module}")
    directory = directory or _pretuned_kernel_directory(name)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=4",
            str(directory / f"{name}.py"),
            *args,
        ],
        env={
            **os.environ,
            "PYTHONPATH": str(PRETUNED_KERNELS_DIR.parent),
            "NVSHMEM_DISABLE_CUDA_VMM": "1",
        },
        check=True,
    )


@pytest.mark.slow
@skipIfRefEager("Pretuned kernels use AOT; ref-eager bypasses heuristic logic.")
@skipIfNotTriton("the gluon tests run in the triton lane")
@skipUnlessGluon()
@pytest.mark.timeout(1800)
def test_deepseek_v3_tp_verify_megakernel_checks_on_four_ranks() -> None:
    # correctness_check() compares every rank with the single-GPU verify kernel.
    _run_on_four_ranks("deepseek_v3_moe_nvfp4_tp_verify")


@pytest.mark.slow
@skipIfRefEager("Pretuned kernels use AOT; ref-eager bypasses heuristic logic.")
@skipIfNotTriton("the Muse Spark megakernels are pinned to Triton and Gluon")
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("name", ["layer", "lm_head", "moe_ep4"])
def test_muse_spark_megakernels_check_on_four_ranks(name: str) -> None:
    if name in ("layer", "lm_head") and not supports_gluon():
        pytest.skip(f"the gluon backend needs {GLUON_REQUIREMENT}")
    if name != "lm_head" and not importlib.util.find_spec("flashinfer"):
        pytest.skip("the check lays its expert weights out with FlashInfer")
    # --check runs only the FP64 checks, so sglang is not needed.
    _run_on_four_ranks(
        name, "--check", directory=PRETUNED_KERNELS_DIR / "megakernels" / "muse_spark"
    )


@pytest.mark.slow
@skipIfRefEager("Pretuned kernels use AOT; ref-eager bypasses heuristic logic.")
@skipIfNotTriton("the gluon tests run in the triton lane")
@skipUnlessGluon()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "name",
    [
        "qwen3_5_moe_tp4",
        "qwen3_5_gdn_mixer_tp4",
        "qwen3_5_attn_mixer_tp4",
        "qwen3_5_layer_tp4",
    ],
)
def test_qwen3_5_megakernels_check_on_four_ranks(name: str) -> None:
    # The MoE checks against a torch reference and the merged layer against the
    # standalone kernels; the mixers check every stage against SGLang's kernels
    # (module paths of its 2026-10-20 operator regroup), the attention also
    # against FlashInfer's.
    ops = "sglang.kernels.ops."
    quant = ops + "quantization.fp8_kernel"
    needs = {
        "qwen3_5_gdn_mixer_tp4": [
            ops + "mamba.causal_conv1d_triton",
            ops + "attention.linear.gdn_replayssm_spec_decode",
            ops + "attention.fla.layernorm_gated",
            quant,
        ],
        "qwen3_5_attn_mixer_tp4": [
            "sglang.srt.layers.rotary_embedding",
            "sglang.srt.layers.quantization.utils",
            ops + "attention.fused_qk_rmsnorm_rope_gate",
            ops + "kvcache.fused_fp8_qkv_kv_cache",
            ops + "elementwise.elementwise",
            "flashinfer",
            quant,
        ],
    }
    _run_on_four_ranks(name, "--check", needs=needs.get(name, ()))


@pytest.mark.slow
@skipIfRefEager("Pretuned kernels use AOT; ref-eager bypasses heuristic logic.")
@skipIfNotTriton("the gluon tests run in the triton lane")
@skipUnlessGluon()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "name",
    [
        "glm5_3_moe_tp4",
        "glm5_3_attn_front_tp4",
        "glm5_3_attn_out_tp4",
        "glm5_3_indexer_tp4",
        "glm5_3_draft_eh_tp4",
        "glm5_3_lm_head_tp4",
    ],
)
def test_glm5_3_megakernels_check_on_four_ranks(name: str) -> None:
    # Each check compares every rank with its torch reference (FP64 for the LM
    # head) at every served window, and a second launch bitwise.
    _run_on_four_ranks(
        name, "--check", directory=PRETUNED_KERNELS_DIR / "megakernels" / "glm5_3_tp4"
    )


@pytest.mark.slow
@skipIfRefEager("Pretuned kernels use AOT; ref-eager bypasses heuristic logic.")
@skipIfNotTriton("the gluon tests run in the triton lane")
@skipUnlessGluon()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "name",
    [
        "kda_tp4",
        "mla_frontidx_tp4",
        "mla_out_tp4",
        "moe_tp4",
        "dense_tp4",
        "mla_front_tp4",
        "mtp_eh_tp4",
        "mtp_attn_out_tp4",
        "mtp_moe_tp4",
        "mtp_lm_head_tp4",
    ],
)
def test_glm5_3_flash_megakernels_check_on_four_ranks(name: str) -> None:
    # Each check compares every rank with its torch reference on synthetic
    # weights (FP64 for the LM head; the mHC tails all-reduce rank-dependent
    # partials) and repeats a launch for the same bits.
    _run_on_four_ranks(
        name,
        "--check",
        directory=PRETUNED_KERNELS_DIR / "megakernels" / "glm5_3_flash_tp4",
    )


MISTRAL5_FLASH_MKS = (
    "m5f_gdp_tp4",
    "m5f_attn_front_tp4",
    "m5f_attn_out_tp4",
    "m5f_moe_tail_tp4",
    "m5f_sgdp_routed_tp4",
    "m5f_sattn_dense_tp4",
    "m5f_attn_front_routed_tp4",
    "m5f_attn_out_experts_tp4",
)


@pytest.mark.slow
@skipIfRefEager("Pretuned kernels use AOT; ref-eager bypasses heuristic logic.")
@skipIfNotTriton("the gluon tests run in the triton lane")
@skipUnlessGluon()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("name", MISTRAL5_FLASH_MKS)
def test_mistral5_flash_megakernels_check_on_one_gpu(name: str) -> None:
    # Each check compares the MK with its torch reference at 1/2/4/8 requests
    # (the routed MKs also with FlashInfer's experts when it is importable).
    # SIM_WORLD=4: one rank runs rank 0's shard of the TP4 layer.
    if not is_cuda() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("needs an SM100-family GPU (B200 or GB300)")
    directory = PRETUNED_KERNELS_DIR / "megakernels" / "mistral5_flash_tp4"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=1",
            str(directory / f"{name}.py"),
            "--check",
        ],
        env={
            **os.environ,
            "PYTHONPATH": str(PRETUNED_KERNELS_DIR.parent),
            "NVSHMEM_DISABLE_CUDA_VMM": "1",
            "SIM_WORLD": "4",
        },
        check=True,
    )


@pytest.mark.slow
@skipIfRefEager("Pretuned kernels use AOT; ref-eager bypasses heuristic logic.")
@skipIfNotTriton("the gluon tests run in the triton lane")
@skipUnlessGluon()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("name", MISTRAL5_FLASH_MKS)
def test_mistral5_flash_megakernels_check_on_four_ranks(name: str) -> None:
    # The same checks on four ranks (every rank's shard, the all-reduces).
    _run_on_four_ranks(
        name,
        "--check",
        directory=PRETUNED_KERNELS_DIR / "megakernels" / "mistral5_flash_tp4",
    )


@pytest.mark.slow
@skipIfRefEager("Pretuned kernels use AOT; ref-eager bypasses heuristic logic.")
@skipIfNotTriton("the gluon tests run in the triton lane")
@skipUnlessGluon()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "name",
    [
        "glm5_4_attn_front_tp4",
        "glm5_4_attn_out_tp4",
        "glm5_4_indexer_tp4",
        "glm5_4_dense_tp4",
        "glm5_4_draft_tp4",
        "glm5_4_draft_moe_tp4",
        "glm5_4_embed_tp4",
        "glm5_4_lm_head_tp4",
    ],
)
def test_glm5_4_megakernels_check_on_four_ranks(name: str) -> None:
    # GLM-5.4 (GlmLoop) on GLM-5.3's kernels: the Hadamard index keys and
    # queries, and a later loop cycle's dual bank (cycle 0's top-k picks with
    # the layer's own window in one softmax). Each check compares every rank
    # with its torch reference up to 256K keys, and a second launch bitwise.
    # The dense layers' MLP, the step's embedding and the MTP draft's MKs (eh +
    # LM head, MoE) check against their torch references at the verify / draft
    # windows; the verify's vocab-shard LM head against Flash's gathered logits.
    _run_on_four_ranks(
        name, "--check", directory=PRETUNED_KERNELS_DIR / "megakernels" / "glm5_4_tp4"
    )


MISTRAL5_FLASH_MKS = (
    "m5f_gdp_tp4",
    "m5f_attn_front_tp4",
    "m5f_attn_out_tp4",
    "m5f_moe_tail_tp4",
    "m5f_sgdp_routed_tp4",
    "m5f_sattn_dense_tp4",
    "m5f_attn_front_routed_tp4",
    "m5f_attn_out_experts_tp4",
)


@pytest.mark.slow
@skipIfRefEager("Pretuned kernels use AOT; ref-eager bypasses heuristic logic.")
@skipIfNotTriton("the gluon tests run in the triton lane")
@skipUnlessGluon()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("name", MISTRAL5_FLASH_MKS)
def test_mistral5_flash_megakernels_check_on_one_gpu(name: str) -> None:
    # Each check compares the MK with its torch reference at 1/2/4/8 requests
    # (the routed MKs also with FlashInfer's experts when it is importable).
    # SIM_WORLD=4: one rank runs rank 0's shard of the TP4 layer.
    if not is_cuda() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("needs an SM100-family GPU (B200 or GB300)")
    directory = PRETUNED_KERNELS_DIR / "megakernels" / "mistral5_flash_tp4"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=1",
            str(directory / f"{name}.py"),
            "--check",
        ],
        env={
            **os.environ,
            "PYTHONPATH": str(PRETUNED_KERNELS_DIR.parent),
            "NVSHMEM_DISABLE_CUDA_VMM": "1",
            "SIM_WORLD": "4",
        },
        check=True,
    )


@pytest.mark.slow
@skipIfRefEager("Pretuned kernels use AOT; ref-eager bypasses heuristic logic.")
@skipIfNotTriton("the gluon tests run in the triton lane")
@skipUnlessGluon()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("name", MISTRAL5_FLASH_MKS)
def test_mistral5_flash_megakernels_check_on_four_ranks(name: str) -> None:
    # The same checks on four ranks (every rank's shard, the all-reduces).
    _run_on_four_ranks(
        name,
        "--check",
        directory=PRETUNED_KERNELS_DIR / "megakernels" / "mistral5_flash_tp4",
    )


@pytest.mark.slow
@skipIfRefEager("Pretuned kernels use AOT; ref-eager bypasses heuristic logic.")
@skipIfNotTriton("the gluon tests run in the triton lane")
@skipUnlessGluon()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "name",
    [
        "hc_tp1",
        "ple_tp1",
        "ple_prep_tp1",
        "ple_commit_tp1",
        "embed_tp1",
        "gdn_tp1",
        "commit_tp1",
        "qsa_tp1",
        "qsa_decode_tp1",
        "moe_tp1",
        "mtp_tp1",
        "draft_tp1",
    ],
)
def test_qwen3_8_megakernels_check(name: str) -> None:
    # Each check compares its kernels with a torch reference, or with SGLang's
    # own ops (bitwise for the integer and state copies), on synthetic weights
    # and state at the served windows.
    ops = "sglang.kernels.ops."
    needs = {
        "ple_commit_tp1": [ops + "mamba.mamba_state_scatter_triton"],
        "gdn_tp1": [
            ops + "attention.fla.layernorm_gated",
            ops + "attention.linear.gdn_replayssm_spec_decode",
            ops + "mamba.causal_conv1d_triton",
        ],
        "commit_tp1": [ops + "attention.linear.gdn_replayssm_spec_decode"],
        "draft_tp1": [
            ops + "speculative.topk1",
            "sglang.srt.layers.attention.qsa.kernel",
        ],
    }
    if not is_cuda() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the Qwen3.8 megakernels need an SM100-family GPU")
    for module in needs.get(name, ()):
        try:
            importlib.import_module(module)
        except ImportError:
            pytest.skip(f"the check imports {module}")
    if name == "commit_tp1":
        from pretuned_kernels.megakernels.qwen3_8_tp1 import commit_tp1

        if (gap := commit_tp1.reference_gap()) is not None:
            pytest.skip(gap)
    directory = PRETUNED_KERNELS_DIR / "megakernels" / "qwen3_8_tp1"
    path = [str(PRETUNED_KERNELS_DIR.parent), os.environ.get("PYTHONPATH", "")]
    subprocess.run(
        [sys.executable, str(directory / f"{name}.py"), "--check"],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, path))},
        check=True,
    )


@skipIfNotTriton("the gluon tests run in the triton lane")
@skipUnlessGluon()
@pytest.mark.timeout(900)
def test_megakernels_topk_check() -> None:
    # _topk's exact top-k (register rows, candidate lists of shuffled blocks,
    # streamed rows) against a sort-based reference on random, tied, mostly-zero
    # and signed scores.
    if not is_cuda() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the megakernel helpers are checked on an SM100-family GPU")
    path = [str(PRETUNED_KERNELS_DIR.parent), os.environ.get("PYTHONPATH", "")]
    subprocess.run(
        [sys.executable, str(PRETUNED_KERNELS_DIR / "megakernels" / "_topk.py")],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, path))},
        check=True,
    )


def test_pre_captured_graph_sweep_passes_resets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pretuned_kernels import _bench

    batches: list[tuple[str, ...]] = []
    reset_batches: list[tuple[object, ...] | None] = []

    def timer(functions, rep, resets=None):
        values = tuple(function() for function in functions)
        batches.append(values)
        reset_batches.append(None if resets is None else tuple(resets))
        assert rep == 7
        return [1.0 if value == "helion" else 2.0 for value in values]

    def helion_reset() -> None:
        pass

    def baseline_reset() -> None:
        pass

    monkeypatch.setattr(_bench, "bench_pre_captured_cudagraphs", timer)
    monkeypatch.setattr(_bench, "thermal_warmup", lambda _duration_ms: None)

    metrics = _bench.run_sweep(
        [None],
        lambda _shape: (
            lambda: "helion",
            [("baseline", lambda: "baseline")],
            "shape",
        ),
        use_cudagraph=False,
        pre_captured_cudagraph=True,
        make_resets=lambda _shape: (helion_reset, baseline_reset),
        shape_header="shape",
        rep=7,
        verbose=False,
    )

    assert batches == [("helion", "baseline")]
    assert reset_batches == [(helion_reset, baseline_reset)]
    assert metrics["geomean"] == 2.0


def _run_pretuned_kernel_main_and_parse_summary(name):
    # main(verbose=False) returns the metrics dict directly (helion vs the best
    # available baseline) without printing the per-shape table.
    module = _import_pretuned_kernel_module(name)
    metrics = module.main(verbose=False)
    return {
        "helion_wins": int(metrics["helion_wins"]),
        "total": int(metrics["total"]),
        "geomean": float(metrics["geomean"]),
        "best_speedup": float(metrics["best_speedup"]),
        "baselines": metrics.get("baselines", {}),
    }


_CORRECTNESS_SHAPES = {
    "vector_add": [2**20],
    "softmax": [(4096, 1024)],
    "layer_norm": [(4096, 1024)],
    "rms_norm": [(2048, 4096)],
    "cross_entropy": [(4096, 32000)],
    "rope_fwd": [(2048, 2048)],
    "rope_bwd": [(2048, 2048)],
}

_KERNEL_MODULE_NAMES = {
    "rope_fwd": "rope",
    "rope_bwd": "rope",
}


def _make_vector_add_inputs(shape):
    n = shape
    x = torch.randn(n, device=DEVICE, dtype=torch.float32)
    y = torch.randn(n, device=DEVICE, dtype=torch.float32)
    return (x, y), lambda: x + y


def _make_softmax_inputs(shape):
    m, n = shape
    x = torch.randn(m, n, device=DEVICE, dtype=torch.float16)
    return (x,), lambda: F.softmax(x, dim=1)


def _make_layer_norm_inputs(shape):
    m, n = shape
    x = torch.randn(m, n, device=DEVICE, dtype=torch.float16)
    w = torch.randn(n, device=DEVICE, dtype=torch.float16)
    b = torch.randn(n, device=DEVICE, dtype=torch.float16)
    return (x, w, b), lambda: F.layer_norm(x, [n], w, b, eps=1e-5)


def _make_rms_norm_inputs(shape):
    m, n = shape
    x = torch.randn(m, n, device=DEVICE, dtype=torch.bfloat16)
    w = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
    return (x, w), lambda: F.rms_norm(x, [n], w, eps=1e-5)


def _make_cross_entropy_inputs(shape):
    tokens, vocab = shape
    logits = torch.randn(tokens, vocab, device=DEVICE, dtype=torch.bfloat16)
    labels = torch.randint(0, vocab, (tokens,), device=DEVICE, dtype=torch.int64)
    return (logits, labels), lambda: F.cross_entropy(logits, labels)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half_dim = x.shape[-1] // 2
    return torch.cat((-x[..., half_dim:], x[..., :half_dim]), dim=-1)


def _rope_fwd_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


def _rope_bwd_reference(
    grad_q_out: torch.Tensor,
    grad_k_out: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    def grad_ref(grad_out: torch.Tensor) -> torch.Tensor:
        half_dim = grad_out.shape[-1] // 2
        grad_first_out = grad_out[..., :half_dim]
        grad_second_out = grad_out[..., half_dim:]
        cos_first = cos[:, None, :, :half_dim]
        cos_second = cos[:, None, :, half_dim:]
        sin_first = sin[:, None, :, :half_dim]
        sin_second = sin[:, None, :, half_dim:]
        grad_first = grad_first_out * cos_first + grad_second_out * sin_second
        grad_second = grad_second_out * cos_second - grad_first_out * sin_first
        return torch.cat((grad_first, grad_second), dim=-1)

    return grad_ref(grad_q_out), grad_ref(grad_k_out)


def _make_rope_fwd_inputs(shape):
    hidden_size, seq_length = shape
    q_heads = 32
    k_heads = 8
    head_dim = hidden_size // q_heads
    q = torch.randn(
        [1, q_heads, seq_length, head_dim],
        device=DEVICE,
        dtype=torch.bfloat16,
    )
    k = torch.randn(
        [1, k_heads, seq_length, head_dim],
        device=DEVICE,
        dtype=torch.bfloat16,
    )
    angles = torch.randn(
        [1, seq_length, head_dim],
        device=DEVICE,
        dtype=torch.bfloat16,
    )
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    return (q, k, cos, sin), lambda: _rope_fwd_reference(q, k, cos, sin)


def _make_rope_bwd_inputs(shape):
    hidden_size, seq_length = shape
    q_heads = 32
    k_heads = 8
    head_dim = hidden_size // q_heads
    grad_q_out = torch.randn(
        [1, q_heads, seq_length, head_dim],
        device=DEVICE,
        dtype=torch.bfloat16,
    )
    grad_k_out = torch.randn(
        [1, k_heads, seq_length, head_dim],
        device=DEVICE,
        dtype=torch.bfloat16,
    )
    angles = torch.randn(
        [1, seq_length, head_dim],
        device=DEVICE,
        dtype=torch.bfloat16,
    )
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    return (grad_q_out, grad_k_out, cos, sin), lambda: _rope_bwd_reference(
        grad_q_out, grad_k_out, cos, sin
    )


_INPUT_BUILDERS = {
    "vector_add": _make_vector_add_inputs,
    "softmax": _make_softmax_inputs,
    "layer_norm": _make_layer_norm_inputs,
    "rms_norm": _make_rms_norm_inputs,
    "cross_entropy": _make_cross_entropy_inputs,
    "rope_fwd": _make_rope_fwd_inputs,
    "rope_bwd": _make_rope_bwd_inputs,
}

# (atol, rtol) per kernel. Norm/softmax need looser tolerances than
# vector_add because reductions accumulate fp32 and round back to fp16/bf16.
_TOLERANCES = {
    "vector_add": (1e-5, 1e-5),
    "softmax": (1e-3, 1e-3),
    "layer_norm": (1e-2, 1e-2),
    "rms_norm": (1e-2, 1e-2),
    "cross_entropy": (1e-2, 1e-2),
    "rope_fwd": (2e-2, 1e-2),
    "rope_bwd": (2e-2, 1e-2),
}


@dataclass(frozen=True)
class ExpectedPerf:
    helion_wins: int
    total: int
    geomean: float
    wins_slack: int | None


# helion-vs-best-baseline targets. Every kernel's baselines now include
# ``torch_compile`` (torch.compile of the torch reference), which competes to be
# the fastest baseline -- so these numbers are helion vs the best of {torch,
# torch_compile} (the perf test env has no vLLM). ``wins_slack`` lets that many
# near-noise-band shapes flip without failing; ``None`` disables the wins gate
# for kernels with several expected near-parity shapes.
#
# sm90 sampled on H100. sm100 perf gating is deferred until a B200 nightly
# recalibrates it against the torch_compile baseline (the perf test skips
# compute capabilities absent from this map -- so sm100 runs correctness only
# for now).
_EXPECTED_PERF: dict[str, dict[str, ExpectedPerf]] = {
    "vector_add": {
        "sm90": ExpectedPerf(
            helion_wins=5,
            total=10,
            geomean=0.97,
            wins_slack=None,
        ),
    },
    "softmax": {
        "sm90": ExpectedPerf(
            helion_wins=99,
            total=100,
            geomean=1.50,
            wins_slack=7,
        ),
    },
    "layer_norm": {
        "sm90": ExpectedPerf(
            helion_wins=37,
            total=38,
            geomean=1.29,
            wins_slack=2,
        ),
    },
    "rms_norm": {
        "sm90": ExpectedPerf(
            helion_wins=28,
            total=30,
            geomean=1.18,
            wins_slack=5,
        ),
    },
    "cross_entropy": {
        "sm90": ExpectedPerf(
            helion_wins=21,
            total=21,
            geomean=1.68,
            wins_slack=1,
        ),
    },
    "rope": {
        "sm90": ExpectedPerf(
            helion_wins=6,
            total=7,
            geomean=1.45,
            wins_slack=1,
        ),
    },
    # CUDA-graph-timed kernels (scaled_mm + the vLLM-ported ops below). These use
    # tritonbench's L2-cache-clearing cudagraph timer, so numbers reflect cold-L2
    # (realistic) latency -- lower than a cache-warm timer, since torch.compile's
    # fused kernels win more of the memory-bound shapes when L2 is cleared.
    "scaled_mm": {
        # Small decode GEMMs; helion vs the best of {torch._scaled_mm}. Portable
        # across H100 SKUs/torch versions (cudagraph removes host launch overhead).
        "sm90": ExpectedPerf(
            helion_wins=23,
            total=24,
            geomean=1.14,
            wins_slack=4,
        ),
    },
    # vLLM-ported kernels (vllm/kernels/helion/ops): each benchmarks its fused
    # Helion kernel under CUDA graphs against a torch-native reference and its
    # torch.compile (best of the two). sm90 measured on H100 with L2 clearing;
    # sm100 gating is added once a B200 nightly has calibrated it (the perf test
    # skips compute capabilities absent from this map).
    "silu_mul_fp8": {
        # Bandwidth-bound. Re-tuned on H100 with Helion's autotuner under
        # cudagraph timing (see the kernel's heuristic header); helion now wins
        # the majority of shapes vs the best of {torch, torch.compile}.
        "sm90": ExpectedPerf(helion_wins=22, total=36, geomean=1.15, wins_slack=8),
    },
    "dynamic_per_token_scaled_fp8_quant": {
        "sm90": ExpectedPerf(helion_wins=18, total=24, geomean=1.22, wins_slack=5),
    },
    "per_token_group_fp8_quant": {
        "sm90": ExpectedPerf(helion_wins=22, total=24, geomean=2.45, wins_slack=4),
    },
    "rms_norm_dynamic_per_token_quant": {
        "sm90": ExpectedPerf(helion_wins=35, total=36, geomean=1.34, wins_slack=4),
    },
    "rms_norm_per_block_quant": {
        "sm90": ExpectedPerf(helion_wins=24, total=24, geomean=3.30, wins_slack=2),
    },
    "silu_and_mul_per_block_quant": {
        "sm90": ExpectedPerf(helion_wins=24, total=24, geomean=2.68, wins_slack=2),
    },
    "fused_qk_norm_rope": {
        "sm90": ExpectedPerf(helion_wins=21, total=21, geomean=7.2, wins_slack=2),
    },
    # These are fixed-capacity B200 gates. The KDA perf sweep gates the five
    # tuned TP8/H12 envelopes; TP16/H6 remains in the correctness matrix.
    "kda_decode": {
        "sm100": ExpectedPerf(helion_wins=3, total=5, geomean=1.05, wins_slack=1),
    },
    "qwen3_decode_layer": {
        "sm100": ExpectedPerf(helion_wins=3, total=3, geomean=1.00, wins_slack=3),
    },
    "qwen3_decode_layer_bf16": {
        "sm100": ExpectedPerf(helion_wins=2, total=2, geomean=1.03, wins_slack=2),
    },
    "llama32_1b_decode_layer_bf16": {
        "sm100": ExpectedPerf(helion_wins=2, total=2, geomean=1.17, wins_slack=1),
    },
    # Against vLLM's compiled RMSNorm + MoE block (its residual add is fused
    # into the next layer, so it is not part of vLLM's call).
    "qwen3_30b_a3b_moe": {
        "sm100": ExpectedPerf(helion_wins=1, total=1, geomean=1.12, wins_slack=1),
    },
    "gemma4_a4b_moe": {
        "sm100": ExpectedPerf(helion_wins=1, total=1, geomean=1.00, wins_slack=1),
    },
    "gpt_oss_moe": {
        "sm100": ExpectedPerf(helion_wins=3, total=3, geomean=1.00, wins_slack=3),
    },
    # Context 1024 against FlashInfer's TRT-LLM-gen MLA called as vLLM's decode
    # graph calls it (max_seq_len = max_model_len): a tie under main()'s timer.
    "flash_mla": {
        "sm100": ExpectedPerf(helion_wins=0, total=1, geomean=1.00, wins_slack=0),
    },
    "deepseek_v3_moe_nvfp4": {
        "sm100": ExpectedPerf(helion_wins=3, total=3, geomean=1.00, wins_slack=3),
    },
}

# Megakernels expose a matched separate-Helion graph in addition to production
# vLLM. Keep the historical production-vLLM gate above, while independently
# guarding against large regressions from each matched boundary.
_MATCHED_STANDALONE_GEOMEAN_FLOOR = {
    # Source-matched seven-launch PDL measured at 1.345x on GB200; retain a
    # conservative but real megakernel advantage after timing noise.
    "kda_decode": 1.15,
    "qwen3_decode_layer": 0.80,
    "gemma4_a4b_moe": 0.80,
    "gpt_oss_moe": 0.80,
    # Dynamic ticket assignment has shown substantial capture/predecessor
    # sensitivity. Keep this as a catastrophic-regression guard, not a claim
    # that one particular launch ordering is stable.
    "deepseek_v3_moe_nvfp4": 0.80,
}

# The common expected-value/noise-band check gives the other SM100
# megakernels a 0.90x production floor. DeepSeek NVFP4 has a wider observed
# distribution, so gate it explicitly and conservatively.
_PRODUCTION_GEOMEAN_FLOOR = {
    "deepseek_v3_moe_nvfp4": 0.80,
}

# Geomean must stay within this fraction below expected. Catches regressions
# only; speedups going up is fine.
_GEOMEAN_NOISE_BAND = 0.10


# The SM100 megakernels pass backend="triton" to their decorator, so a cute run
# would repeat the Triton run.
_PINNED_TO_TRITON = "megakernel is pinned to backend='triton'"
# The spec-decode verify megakernels pass backend="gluon"; the gluon tests run in
# the triton lane.
_PINNED_TO_GLUON = "megakernel is pinned to backend='gluon'"
# The speculative-decoding windows the verify megakernels are pretuned for.
_VERIFY_TOKENS = (8, 16)


@onlyBackends(["triton", "cute"])
@skipIfRefEager("Pretuned kernels use AOT; ref-eager bypasses heuristic logic.")
class TestPretunedKernelsCorrectness(TestCase):
    """Numerical correctness vs. PyTorch eager."""

    def _run_correctness(self, name: str) -> None:
        if not is_cuda():
            self.skipTest("Pretuned kernels require CUDA / ROCm.")
        module = _import_pretuned_kernel_module(_KERNEL_MODULE_NAMES.get(name, name))
        kernel = getattr(module, name)
        builder = _INPUT_BUILDERS[name]
        atol, rtol = _TOLERANCES[name]
        for shape in _CORRECTNESS_SHAPES[name]:
            with self.subTest(shape=shape):
                args, ref_fn = builder(shape)
                actual = kernel(*args)
                expected = ref_fn()
                torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

    def test_vector_add(self):
        self._run_correctness("vector_add")

    def test_softmax(self):
        self._run_correctness("softmax")

    def test_layer_norm(self):
        self._run_correctness("layer_norm")

    def test_rms_norm(self):
        self._run_correctness("rms_norm")

    def test_cross_entropy(self):
        self._run_correctness("cross_entropy")

    def test_rope_fwd(self):
        self._run_correctness("rope_fwd")

    def test_rope_bwd(self):
        self._run_correctness("rope_bwd")

    @skipIfSharedMemoryLessThan(
        147456,
        reason="pretuned sm90 scaled_mm config exceeds device shared memory limit",
    )
    def test_scaled_mm(self):
        if not is_cuda():
            self.skipTest("Pretuned kernels require CUDA / ROCm.")
        if torch.cuda.get_device_capability() < (8, 9):
            self.skipTest("scaled_mm requires FP8 support (SM89+).")
        module = _import_pretuned_kernel_module("scaled_mm")
        kernel = module.scaled_mm
        fp8_dtype = torch.float8_e4m3fn
        for M, K, N in [(16, 4096, 4096), (64, 2048, 2048)]:
            with self.subTest(shape=(M, K, N)):
                scale = 1.0 / math.sqrt(K)
                a = (scale * (0.5 + torch.rand(M, K, device=DEVICE))).to(fp8_dtype)
                b = (scale * (0.5 + torch.rand(N, K, device=DEVICE))).to(fp8_dtype).t()
                c = torch.empty((M, N), dtype=torch.bfloat16, device=DEVICE)
                scale_a = torch.rand((1, 1), device=DEVICE) + 0.5
                scale_b = torch.rand((1, 1), device=DEVICE) + 0.5
                bias = torch.rand(N, dtype=torch.bfloat16, device=DEVICE) - 0.5
                kernel(c, a, b, scale_a, scale_b, bias)
                # Reference dequantizes to fp32, matching the kernel's bias-after-cast.
                ref = ((a.float() @ b.float()) * scale_a * scale_b).to(
                    torch.bfloat16
                ) + bias
                torch.testing.assert_close(c, ref, atol=1e-1, rtol=1e-1)

    def _run_vllm_ported_correctness(self, name: str, needs_fp8: bool = True) -> None:
        # vLLM-ported kernels self-verify via the module's correctness_check(),
        # which runs the kernel and its torch-native reference on one shape.
        if not is_cuda():
            self.skipTest("Pretuned kernels require CUDA / ROCm.")
        if needs_fp8 and torch.cuda.get_device_capability() < (8, 9):
            self.skipTest(f"{name} requires FP8 support (SM89+).")
        module = _import_pretuned_kernel_module(name)
        module.correctness_check()

    def test_silu_mul_fp8(self):
        self._run_vllm_ported_correctness("silu_mul_fp8")

    def test_dynamic_per_token_scaled_fp8_quant(self):
        self._run_vllm_ported_correctness("dynamic_per_token_scaled_fp8_quant")

    def test_per_token_group_fp8_quant(self):
        self._run_vllm_ported_correctness("per_token_group_fp8_quant")

    # CuTe compiles these kernels cold in ~40-50s on B200.
    @slowIfBackends(["cute"])
    @pytest.mark.timeout(300)
    def test_rms_norm_dynamic_per_token_quant(self):
        self._run_vllm_ported_correctness("rms_norm_dynamic_per_token_quant")

    # CuTe compiles these kernels cold in ~40-50s on B200.
    @slowIfBackends(["cute"])
    @pytest.mark.timeout(300)
    def test_rms_norm_per_block_quant(self):
        self._run_vllm_ported_correctness("rms_norm_per_block_quant")

    def test_silu_and_mul_per_block_quant(self):
        self._run_vllm_ported_correctness("silu_and_mul_per_block_quant")

    def test_fused_qk_norm_rope(self):
        self._run_vllm_ported_correctness("fused_qk_norm_rope", needs_fp8=False)

    @pytest.mark.timeout(300)
    @skipIfCute(_PINNED_TO_TRITON)
    def test_kda_decode(self):
        if not is_cuda() or torch.cuda.get_device_capability() != (10, 0):
            self.skipTest("kda_decode is pretuned for NVIDIA SM100.")
        module = _import_pretuned_kernel_module("kda_decode")
        if not module.has_vllm():
            self.skipTest("kda_decode correctness requires vLLM.")
        module.correctness_check()

    @pytest.mark.timeout(300)
    @skipIfCute(_PINNED_TO_TRITON)
    def test_qwen3_decode_layer(self):
        if not is_cuda() or torch.cuda.get_device_capability() != (10, 0):
            self.skipTest("qwen3_decode_layer is pretuned for NVIDIA SM100.")
        module = _import_pretuned_kernel_module("qwen3_decode_layer")
        if not module.has_vllm():
            self.skipTest("qwen3_decode_layer correctness requires vLLM.")
        module.correctness_check()

    @pytest.mark.timeout(1200)
    @skipIfCute(_PINNED_TO_TRITON)
    def test_qwen3_decode_layer_bf16(self):
        if not is_cuda() or torch.cuda.get_device_capability() != (10, 0):
            self.skipTest("qwen3_decode_layer_bf16 is pretuned for NVIDIA SM100.")
        module = _import_pretuned_kernel_module("qwen3_decode_layer_bf16")
        if not module.has_vllm():
            self.skipTest("qwen3_decode_layer_bf16 correctness requires vLLM.")
        module.correctness_check()

    @pytest.mark.timeout(1200)
    @skipIfCute(_PINNED_TO_TRITON)
    def test_llama32_1b_decode_layer_bf16(self):
        if not is_cuda() or torch.cuda.get_device_capability() != (10, 0):
            self.skipTest("llama32_1b_decode_layer_bf16 is pretuned for NVIDIA SM100.")
        module = _import_pretuned_kernel_module("llama32_1b_decode_layer_bf16")
        if not module.has_vllm():
            self.skipTest("llama32_1b_decode_layer_bf16 correctness requires vLLM.")
        module.correctness_check()

    @pytest.mark.timeout(600)
    @skipIfCute(_PINNED_TO_TRITON)
    def test_qwen3_30b_a3b_moe(self):
        cap = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
        if not ((is_cuda() and cap == (10, 0)) or (is_rocm() and cap == (9, 5))):
            self.skipTest(
                "qwen3_30b_a3b_moe is pretuned for NVIDIA SM100 and AMD gfx950."
            )
        # The FP32 reference needs no vLLM; only main()'s baseline does.
        _import_pretuned_kernel_module("qwen3_30b_a3b_moe").correctness_check()

    @pytest.mark.timeout(300)
    @skipIfCute(_PINNED_TO_TRITON)
    def test_gemma4_a4b_moe(self):
        if not is_cuda() or torch.cuda.get_device_capability() != (10, 0):
            self.skipTest("gemma4_a4b_moe is pretuned for NVIDIA SM100.")
        module = _import_pretuned_kernel_module("gemma4_a4b_moe")
        if not module.has_vllm():
            self.skipTest("gemma4_a4b_moe correctness requires vLLM.")
        module.correctness_check()

    @pytest.mark.timeout(300)
    @skipIfCute(_PINNED_TO_TRITON)
    def test_gpt_oss_moe(self):
        if not is_cuda() or torch.cuda.get_device_capability() != (10, 0):
            self.skipTest("gpt_oss_moe is pretuned for NVIDIA SM100.")
        module = _import_pretuned_kernel_module("gpt_oss_moe")
        if not module.has_vllm():
            self.skipTest("gpt_oss_moe correctness requires vLLM with FlashInfer.")
        module.correctness_check()

    @onlyBackends(["cute"])
    def test_flash_mla_cute_pretuned(self) -> None:
        capability = torch.cuda.get_device_capability() if is_cuda() else None
        if capability not in ((10, 0), (10, 3)):
            self.skipTest("requires an SM100/SM103 device")
        module = _import_pretuned_kernel_module("flash_mla")
        kernel = (
            module.flash_mla_cute_gb300
            if capability == (10, 3)
            else module.flash_mla_cute
        )
        self.assertIs(kernel.fn, module.flash_mla.fn)
        if not module._cute_grid_available(capability):
            requirement = cooperative_grid_ptx.grid_sync_requirement(capability)
            if os.environ.get("GITHUB_ACTIONS") == "true":
                self.fail(
                    f"SM{capability[0]}{capability[1]} CuTe CI must run the MLA preset: {requirement}"
                )
            self.skipTest(requirement)
        # 513 pages require repeated softmax updates within a split. Within
        # each page, the nine 64-column QK panels wrap the eight-stage ring.
        data = module._make_inputs(32769, seed=41)
        args = module._kernel_args(data)
        # The same graph and pointers must observe new page IDs and the new
        # live length. The CuTe preset must never cache them in the config key.
        kernel(*args)
        original_bound = kernel.bind(args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = kernel(*args)
        graph.replay()
        torch.testing.assert_close(
            output.float(), module.reference(data).float(), atol=0.02, rtol=0.05
        )
        if capability == (10, 3):
            self.assertEqual(original_bound._config, module._GB300_CUTE_CONFIG.config)
            for context in (*module._GB300_CUTE_CONTEXTS, 1024):
                data["seq_lens"].fill_(context)
                graph.replay()
                torch.testing.assert_close(
                    output.float(), module.reference(data).float(), atol=0.02, rtol=0.05
                )
                self.assertIs(kernel.bind(args), original_bound)
        table = data["block_tables"]
        table.copy_(table.roll(1, 1))
        table[0, 0] = -1
        table[0, 1] = -data["kv_cache"].shape[0]
        # Both signed page IDs are live at 65 tokens; only the first is live
        # at 31. These replays use the same graph and storage addresses.
        for length in (65, 31):
            data["seq_lens"].fill_(length)
            graph.replay()
            torch.testing.assert_close(
                output.float(), module.reference(data).float(), atol=0.02, rtol=0.05
            )
        with self.assertRaisesRegex(ValueError, "single-query"):
            kernel.bind((args[0].expand(1, 2, -1, -1), *args[1:]))
        query = data["query"]
        offset_query = query.new_empty(query.numel() + 1)[1:].view_as(query)
        with self.assertRaisesRegex(ValueError, "16-byte aligned"):
            kernel.bind((offset_query, *args[1:]))
        # The lazy and materialized negatives have equal logical values but
        # different storage values. A warm eager bind may only use the latter.
        for i in (0, 1):
            lazy = list(args)
            lazy[i] = torch._neg_view(args[i])
            with self.assertRaisesRegex(ValueError, "resolved negative views"):
                kernel(*lazy)

    @pytest.mark.slow
    @onlyBackends(["cute"])
    def test_flash_mla_cute_compiled_alignment(self) -> None:
        capability = torch.cuda.get_device_capability() if is_cuda() else None
        if capability not in ((10, 0), (10, 3)) or (
            not supports_torch_compile_template_lowering()
        ):
            self.skipTest("requires SM100/SM103 and torch.compile template lowering")
        module = _import_pretuned_kernel_module("flash_mla")
        if not module._cute_grid_available(capability):
            self.skipTest("requires matching NVRTC and cooperative-groups headers")
        data = module._make_inputs(65, seed=41)
        args = module._kernel_args(data)
        expected = module.reference(data).float()
        preset = (
            module.flash_mla_cute_gb300
            if capability == (10, 3)
            else module.flash_mla_cute
        )
        eager = torch.compile(preset, backend="eager", fullgraph=True)
        # Exercise the copying policy even if this installation normally asks
        # Inductor to assert alignment instead. Older versions always copy.
        options = (
            {"alignment_asserts_inputs": False}
            if hasattr(inductor_config, "alignment_asserts_inputs")
            else {}
        )
        compiled = torch.compile(preset, fullgraph=True, options=options)
        for run in (eager, compiled):
            torch.testing.assert_close(
                run(*args).float(), expected, atol=0.02, rtol=0.05
            )

        for name in ("query", "kv_cache"):
            src = data[name]
            lazy_args = module._kernel_args({**data, name: torch._neg_view(src)})
            for run in (eager, compiled):
                with self.assertRaisesRegex(
                    (ValueError, RuntimeError), "resolved negative views"
                ):
                    run(*lazy_args)
            shifted = src.new_empty(src.numel() + 1)[1:].view_as(src)
            shifted.copy_(-src)
            changed = {**data, name: shifted}
            actual_args = module._kernel_args(changed)
            other = module.reference(changed).float()
            self.assertFalse(torch.equal(expected, other))
            # An unallocated operand does not exempt the other (real) pointer.
            counterpart = 1 if name == "query" else 0
            mixed = list(actual_args)
            mixed[counterpart] = FakeTensorMode().from_tensor(args[counterpart])
            with self.assertRaisesRegex(ValueError, "16-byte aligned"):
                key = (
                    module._cute_key_gb300
                    if capability == (10, 3)
                    else module._cute_key
                )
                key(*mixed)
            # Eager dispatch checks the caller's pointer. The default
            # Inductor graph realigns its input before the generated launch.
            with self.assertRaisesRegex(ValueError, "16-byte aligned"):
                eager(*actual_args)
            torch.testing.assert_close(
                compiled(*actual_args).float(), other, atol=0.02, rtol=0.05
            )

    @pytest.mark.timeout(600)
    @skipIfCute(_PINNED_TO_TRITON)
    def test_flash_mla(self):
        if not is_cuda() or torch.cuda.get_device_capability() != (10, 0):
            self.skipTest("flash_mla is pretuned for NVIDIA SM100.")
        module = _import_pretuned_kernel_module("flash_mla")
        if not module.has_flashinfer():
            self.skipTest("flash_mla correctness requires FlashInfer.")
        module.correctness_check()

    @skipIfCute("mxfp8_gemm is pinned to backend='triton'; see mxfp8_gemm_cute")
    def test_mxfp8_gemm(self):
        if not is_cuda() or torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("mxfp8_gemm is pretuned for NVIDIA SM100.")
        module = _import_pretuned_kernel_module("mxfp8_gemm")
        module.correctness_check()

    @pytest.mark.slow
    @pytest.mark.timeout(900)
    @skipIfCute("mxfp4_gemm is pinned to backend='triton'")
    def test_mxfp4_gemm(self):
        if not is_rocm() or torch.cuda.get_device_capability() != (9, 5):
            self.skipTest("mxfp4_gemm is pretuned for AMD gfx950.")
        _import_pretuned_kernel_module("mxfp4_gemm").correctness_check()

    @pytest.mark.timeout(900)
    @skipIfCute(_PINNED_TO_TRITON)
    def test_deepseek_v3_moe_nvfp4(self):
        if not is_cuda() or torch.cuda.get_device_capability() != (10, 0):
            self.skipTest("deepseek_v3_moe_nvfp4 is pretuned for NVIDIA SM100.")
        module = _import_pretuned_kernel_module("deepseek_v3_moe_nvfp4")
        if not module.has_vllm():
            self.skipTest("deepseek_v3_moe_nvfp4 correctness requires vLLM.")
        module.correctness_check()

    @pytest.mark.slow
    @pytest.mark.timeout(900)
    @skipIfCute(_PINNED_TO_GLUON)
    @skipIfTileIR(_PINNED_TO_GLUON)
    @skipUnlessGluon()
    def test_llama32_1b_verify_layer_bf16(self):
        # The FP32 PyTorch reference needs no vLLM.
        module = _import_pretuned_kernel_module("llama32_1b_verify_layer_bf16")
        for tokens in _VERIFY_TOKENS:
            module.correctness_check(tokens)

    @pytest.mark.slow
    @pytest.mark.timeout(900)
    @skipIfCute(_PINNED_TO_GLUON)
    @skipIfTileIR(_PINNED_TO_GLUON)
    @skipUnlessGluon()
    def test_qwen3_verify_layer_bf16(self):
        module = _import_pretuned_kernel_module("qwen3_verify_layer_bf16")
        for tokens in _VERIFY_TOKENS:
            module.correctness_check(tokens)

    @pytest.mark.slow
    @pytest.mark.timeout(900)
    @skipIfCute(_PINNED_TO_GLUON)
    @skipIfTileIR(_PINNED_TO_GLUON)
    @skipUnlessGluon()
    def test_deepseek_v3_moe_nvfp4_verify(self):
        module = _import_pretuned_kernel_module("deepseek_v3_moe_nvfp4_verify")
        for tokens in _VERIFY_TOKENS:
            module.correctness_check(tokens)

    def test_mxfp8_reference_decodes_e8m0(self) -> None:
        """The MXFP8 GEMMs' reference reads a scale byte e as 2**(e - 127),
        and 255 as NaN (E8M0)."""
        module = _import_pretuned_kernel_module("mxfp8_gemm")
        ones = torch.ones(1, 32, dtype=torch.float8_e4m3fn)
        for byte, expected in ((126, 16.0), (128, 64.0), (255, math.nan)):
            with self.subTest(byte=byte):
                result = module.reference_mxfp8_gemm(
                    ones,
                    ones,
                    torch.tensor([[byte]], dtype=torch.uint8),
                    torch.tensor([[127]], dtype=torch.uint8),
                )
                torch.testing.assert_close(
                    result.float(), torch.tensor([[expected]]), equal_nan=True
                )

    def _run_gpt_oss_check(self, name: str) -> None:
        # The FP32 PyTorch reference needs neither SGLang nor a checkpoint.
        if not is_cuda() or torch.cuda.get_device_capability()[0] != 10:
            self.skipTest(f"{name} is pretuned for NVIDIA SM100.")
        _import_pretuned_kernel_module(name).correctness_check()

    @pytest.mark.slow
    @pytest.mark.timeout(900)
    @skipIfCute(_PINNED_TO_GLUON)
    @skipIfTileIR(_PINNED_TO_GLUON)
    @skipUnlessGluon()
    def test_gpt_oss_decode_layer(self):
        self._run_gpt_oss_check("gpt_oss_decode_layer")

    @pytest.mark.slow
    @pytest.mark.timeout(900)
    @skipIfCute(_PINNED_TO_GLUON)
    @skipIfTileIR(_PINNED_TO_GLUON)
    @skipUnlessGluon()
    def test_gpt_oss_verify_layer(self):
        self._run_gpt_oss_check("gpt_oss_verify_layer")

    @pytest.mark.slow
    @pytest.mark.timeout(900)
    @skipIfCute(_PINNED_TO_GLUON)
    @skipIfTileIR(_PINNED_TO_GLUON)
    @skipUnlessGluon()
    def test_kda_mtp_verify(self):
        # T=8 only; the FP32 PyTorch reference needs no SGLang.
        _import_pretuned_kernel_module("kda_mtp_verify").correctness_check()


@onlyBackends(["cute"])
@skipIfRefEager("Pretuned kernels use AOT; ref-eager bypasses heuristic logic.")
class TestPretunedCuteCodegen(TestCase):
    def test_grouped_gemm_deepgemm_aot_global_tile_extent(self) -> None:
        """Exercise the AOT module's TILE_M source, not a literal tile extent."""
        if not is_cuda() or torch.cuda.get_device_capability() != (10, 0):
            self.skipTest("grouped_gemm_deepgemm is pretuned for NVIDIA SM100.")
        module = _import_pretuned_kernel_module("grouped_gemm_deepgemm")
        a = torch.randn(672, 512, dtype=torch.bfloat16, device=DEVICE)
        b = torch.randn(2, 128, 512, dtype=torch.bfloat16, device=DEVICE)
        worklist = torch.tensor(
            [[0, 0, 193, 224], [1, 224, 257, 448]],
            dtype=torch.int32,
            device=DEVICE,
        )
        args = (a, b, worklist)
        expected = module._reference(*args)
        with patch.dict(os.environ, HELION_CUTE_MMA_IMPL="tcgen05"):
            bound = module.grouped_gemm_deepgemm.bind(args)
            bound.env.config_spec.tcgen05.search_enabled = True
            actual = bound(*args)
            torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
            with helion.runtime.cute_cuda_graph() as graph:
                actual = bound(*args)
            actual.fill_(13)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
            self.assertEqual(torch.count_nonzero(actual[193:224]).item(), 0)
            self.assertEqual(torch.count_nonzero(actual[481:]).item(), 0)

    def _run_tcgen05_fragment_epilogue_correctness(self, name: str) -> None:
        _skip_unless_tcgen05(self)
        module = _import_pretuned_kernel_module(name)
        module.correctness_check()

    def _check_matrix_presets(self, name: str, *, remaining: bool) -> None:
        _require_table_gpu(self, "sm103")
        module = _import_pretuned_kernel_module(name)
        kernel = getattr(module, name)
        kernel.reset()
        smoke = (
            ((16, 512, 768, 1024), "NN")
            if name == "bmm_cute"
            else next(iter(module.CASES))
        )
        cases = tuple(case for case in module.CASES if (case != smoke) == remaining)
        self.assertTrue(cases)
        with patch.object(
            module._example_kernel,
            "default_autotuner_fn",
            side_effect=AssertionError(f"a measured {name} input searched"),
        ):
            module.correctness_check(cases)
        table = _import_pretuned_heuristic(name, "sm103")
        # Default arguments can give one binding more than one cache key.
        for case in cases:
            bound = kernel.bind(module._bench.inputs(case))
            self.assertEqual(
                bound._config, helion.Config.from_dict(table._CONFIGS[case])
            )

    def test_bmm_cute(self) -> None:
        self._check_matrix_presets("bmm_cute", remaining=False)

    def test_matmul_cute(self) -> None:
        self._check_matrix_presets("matmul_cute", remaining=False)

    def test_normalization_presets(self) -> None:
        _require_table_gpu(self, "sm103")
        for name in _NORM_FORWARDS:
            with self.subTest(kernel=name):
                module = _import_pretuned_kernel_module(name)
                table = _import_pretuned_heuristic(name, "sm103")
                kernel = getattr(module, name)
                args = module.inputs(*module.SHAPE)
                if name == "group_norm_cute":
                    args[1].uniform_(-1, 1)
                    args[2].uniform_(-1, 1)
                    # Variance is one. Subtracting the squared mean from
                    # the second moment would round it to zero in FP32.
                    args[0][1, :, ::2] = 8191
                    args[0][1, :, 1::2] = 8193
                args[0][0].zero_()
                actual = kernel(*args)
                expected = module.reference(*args)
                torch.testing.assert_close(actual, expected)
                if name == "group_norm_cute":
                    self.assertEqual(actual[1].data_ptr(), args[0].data_ptr())
                if name == "weight_norm_cute":
                    self.assertEqual(
                        actual[1][0].item(), math.sqrt(torch.finfo(torch.float32).tiny)
                    )
                bound = kernel.bind(args)
                config = helion.Config.from_dict(table._CONFIG)
                self.assertEqual(
                    bound._config, bound.config_spec.normalized_config(config)
                )

    def test_addmv_presets(self) -> None:
        _require_table_gpu(self, "sm103")
        module = _import_pretuned_kernel_module("addmv_cute")
        table = _import_pretuned_heuristic("addmv_cute", "sm103")
        for shape in module.SHAPES:
            args = module.inputs(*shape)
            for x in args:
                x.random_(-2, 3)
            actual = module.addmv_cute(*args)
            torch.testing.assert_close(actual, torch.addmv(*args), atol=0, rtol=0)
            bound = module.addmv_cute.bind(args)
            expected = helion.Config.from_dict(table._CONFIGS[shape])
            self.assertEqual(
                bound._config, bound.config_spec.normalized_config(expected)
            )

    def test_chunk_bmm_presets(self) -> None:
        _require_table_gpu(self, "sm103")
        module = _import_pretuned_kernel_module("chunk_bmm_cute")
        table = _import_pretuned_heuristic("chunk_bmm_cute", "sm103")
        for shape in module.SHAPES:
            a, b, ids = module.inputs(*shape)
            # One sequence in the first batch item, several in the rest.
            ids[0].zero_()
            a.random_(-2, 3)
            b.random_(-2, 3)
            width, k = shape[-2:]
            lhs, rhs = a.view(-1, width, k), b.view(-1, width, k).mT
            with patch.object(
                module._example_kernel,
                "default_autotuner_fn",
                side_effect=AssertionError("the chunk BMM product started a search"),
            ):
                actual = module.chunk_bmm_cute(a, b, ids)
            expected = module.reference(a, b, ids)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            key = (lhs.size(0), width)
            product = module._product.bind((lhs, rhs))
            self.assertEqual(
                product._config, helion.Config.from_dict(table._PRODUCT[key])
            )
            mask = module.zero_between_segments.bind(
                (actual.view(-1, width, width), ids.view(-1, width))
            )
            config = helion.Config.from_dict(table._MASK[key])
            self.assertEqual(mask._config, mask.config_spec.normalized_config(config))

    def test_residual_matrix_presets(self) -> None:
        _require_table_gpu(self, "sm103")

        def matrix(*size: int) -> torch.Tensor:
            return torch.randint(-2, 3, size, device=DEVICE, dtype=torch.bfloat16)

        for name in ("addmm_cute", "baddbmm_cute"):
            module = _import_pretuned_kernel_module(name)
            table = _import_pretuned_heuristic(name, "sm103")
            for shape, layout in module.CASES:
                *batch, m, n, k = shape

                residual, a = matrix(*batch, m, n), matrix(*batch, m, k)
                b = matrix(*batch, k, n) if layout == "NN" else matrix(*batch, n, k).mT
                if batch:
                    out = module.baddbmm_cute(residual, a, b)
                    bound = module.baddbmm_cute.bind((residual, a, b))
                    saved = table._CONFIGS[m]
                else:
                    out = module.addmm_cute(residual, a, b)
                    args = (
                        (residual.T, b.T, a.T) if layout == "NN" else (residual, a, b)
                    )
                    bound = module.addmm_kernel.bind(args)
                    saved = table._CONFIGS[layout]
                self.assertEqual(bound._config, helion.Config.from_dict(saved))
                self.assertTrue(out.is_contiguous())
                expected = (a.float() @ b.float() + residual.float()).to(out.dtype)
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @pytest.mark.slow
    def test_remaining_matrix_presets(self) -> None:
        for name in ("bmm_cute", "matmul_cute"):
            self._check_matrix_presets(name, remaining=True)

    def test_projection_rotary(self) -> None:
        self._run_tcgen05_fragment_epilogue_correctness("projection_rotary")

    def test_interleaved_swiglu(self) -> None:
        self._run_tcgen05_fragment_epilogue_correctness("interleaved_swiglu")

    def test_mxfp8_gemm_cute(self) -> None:
        if not is_cuda() or torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("mxfp8_gemm_cute is pretuned for NVIDIA SM100.")
        module = _import_pretuned_kernel_module("mxfp8_gemm_cute")
        module.correctness_check()

    @pytest.mark.slow
    @pytest.mark.sm120
    def test_int4_int8_cute(self) -> None:
        """The int4 x int8 entries take their configs on sm120 and match the
        exact result within the BF16 bound, at gs 256 (the register-MMA
        program, tuned), gs 128 (the register-MMA program as Helion's default
        config) and gs 32 (Helion's default lowering)."""
        if not is_cuda() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("the int4 x int8 entries are pretuned for NVIDIA SM120.")
        for name in sorted(_INT4_INT8_ENTRIES):
            with self.subTest(name=name):
                _import_pretuned_kernel_module(name).correctness_check()

    @pytest.mark.slow
    @pytest.mark.sm120
    def test_int4_int8_cute_dynamic_m(self) -> None:
        """The int4 x int8 entries' dynamic-M kernels match the exact result
        within the BF16 bound at gs 256 (each M at its range's config, M on
        both sides of each range edge, and odd), gs 128 and gs 32 (Helion's
        default config), and M = 5 and 37 reuse one compiled kernel: for each
        entry at a small weight (the ranges of its nearest table weight), and
        for the linear at 8704 x 6656, whose table has seven ranges."""
        if not is_cuda() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("the int4 x int8 entries are pretuned for NVIDIA SM120.")
        for name in sorted(_INT4_INT8_ENTRIES):
            with self.subTest(name=name):
                _import_pretuned_kernel_module(name).dynamic_correctness_check()
        with self.subTest(name="int4_int8_gemm_cute 8704 x 6656"):
            _import_pretuned_kernel_module(
                "int4_int8_gemm_cute"
            ).dynamic_correctness_check(n=8704, k=6656)

    @pytest.mark.sm120
    def test_bf16_kv_prefill_attention_cute(self) -> None:
        """The BF16-KV attention entry takes its configs on sm120 and matches
        the fp32 reference within 5e-3 at each shape of its sweep."""
        if not is_cuda() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest(
                "bf16_kv_prefill_attention_cute is pretuned for NVIDIA SM120."
            )
        _import_pretuned_kernel_module(
            "bf16_kv_prefill_attention_cute"
        ).correctness_check()

    @pytest.mark.slow
    @pytest.mark.sm120
    def test_bf16_kv_prefill_attention_cute_dynamic(self) -> None:
        """The BF16-KV attention entry's runtime-length kernel matches the fp32 reference within 5e-3 for both layer
        kinds at T = 1, 5, 37, both sides of each range edge and 4096, and T = 256 and 512 reuse one binding and
        one compiled launch."""
        if not is_cuda() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest(
                "bf16_kv_prefill_attention_cute is pretuned for NVIDIA SM120."
            )
        _import_pretuned_kernel_module(
            "bf16_kv_prefill_attention_cute"
        ).dynamic_correctness_check()

    def test_mxfp8_gemm_cute_untuned_small_k(self) -> None:
        """An untuned shape takes the nearest tuned config, which loads its
        scales through a TMA that cannot map the one scale word per row of
        a K of at most 128: such a shape gets the config without it."""
        if not is_cuda() or torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("mxfp8_gemm_cute is pretuned for NVIDIA SM100.")
        module = _import_pretuned_kernel_module("mxfp8_gemm_cute")
        module.correctness_check([(128, 256, 128), (8, 512, 96)])

    @onlyBackends(["cute"])
    def test_shared_expert_gate_presets(self) -> None:
        _require_table_gpu(self, "sm103")
        name = "shared_expert_gate_cute"
        entry = _import_pretuned_kernel_module(name)
        table = _import_pretuned_heuristic(name, "sm103")
        kernel = entry.shared_expert_gate_cute
        for width in entry.WIDTHS:
            with self.subTest(width=width):
                args = entry.inputs(width)
                actual = kernel(*args)
                expected = entry.reference(*args)
                self.assertTrue(
                    torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                )
                saved = table.autotune_shared_expert_gate_cute(*args)
                self.assertIsNotNone(saved)
                bound = kernel.bind(args)
                self.assertEqual(
                    bound._config,
                    bound.config_spec.normalized_config(helion.Config.from_dict(saved)),
                )

    def _check_shared_expert_gate_grad(self, *, remaining: bool) -> None:
        """The bits of autograd, also where the order of a row's additions decides."""
        _require_table_gpu(self, "sm103")
        name = "shared_expert_gate_cute"
        entry = _import_pretuned_kernel_module(name)
        table = _import_pretuned_heuristic(name, "sm103")
        kernel = entry.shared_expert_gate_grad_cute
        for width in entry.WIDTHS:
            if (width != 8192) != remaining:
                continue
            with self.subTest(width=width):
                lanes = entry.lanes(width)
                gate, outputs = entry.inputs(width)
                grad = torch.randn_like(outputs)
                # Rows of 1, 2**28 and -2**28 whose sum is 1 or 0 by the order: in three
                # of a lane's eight sums, three lanes, three steps or three warps.
                columns = [
                    [places[(turn + i) % 3] * stride for i in range(3)]
                    for count, stride in (
                        (8, 1),
                        (32, 8),
                        (width // (8 * lanes), 8 * lanes),
                        (lanes // 32, 256),
                    )
                    for places in itertools.combinations(range(count), 3)
                    for turn in range(3)
                ]
                columns = random.Random(0).sample(columns, min(len(columns), 12288))
                # And across two of them, so that which is added first decides.
                columns += [[1, 0, 8], [1, 0, 8 * lanes], [8, 0, 256]]
                rows = len(columns)
                gate[:rows], outputs[:rows], grad[:rows] = 0, 0, 1
                outputs[:rows].scatter_(
                    1,
                    torch.tensor(columns, device=DEVICE),
                    torch.tensor([1.0, 2.0**28, -(2.0**28)], device=DEVICE)
                    .to(outputs.dtype)
                    .expand(rows, -1),
                )
                leaves = [x.clone().requires_grad_() for x in (gate, outputs)]
                eager = torch.autograd.grad(entry.reference(*leaves), leaves, grad)
                # The kernel computes the gate's gradient from PyTorch's sum of the row
                # in fp32 and rounds it once, as autograd does since
                # pytorch/pytorch#207780. An older PyTorch rounds each operation.
                total = (grad * outputs).sum(1, keepdim=True)
                scale = torch.sigmoid(gate)
                gate_grad = total.float() * (1 - scale.float()) * scale.float()
                expected = (gate_grad.to(gate.dtype), eager[1])
                self.assertGreater(torch.unique(expected[0][:rows]).numel(), 1)

                def same_bits(x: torch.Tensor, y: torch.Tensor) -> bool:
                    return torch.equal(x.view(torch.int16), y.view(torch.int16))

                self.assertTrue(
                    same_bits(eager[0], expected[0])
                    or same_bits(eager[0], total * (1 - scale) * scale)
                )
                args = (gate, outputs, grad, lanes)
                for result, reference in (
                    (kernel(*args), expected),
                    (entry.reference_grad(*args[:3]), eager),
                ):
                    for x, y in zip(result, reference, strict=True):
                        self.assertTrue(same_bits(x, y))
                saved = table.autotune_shared_expert_gate_grad_cute(*args)
                self.assertIsNotNone(saved)
                bound = kernel.bind(args)
                self.assertEqual(
                    bound._config,
                    bound.config_spec.normalized_config(helion.Config.from_dict(saved)),
                )

    @onlyBackends(["cute"])
    def test_shared_expert_gate_grad_presets(self) -> None:
        self._check_shared_expert_gate_grad(remaining=False)

    @pytest.mark.slow
    @onlyBackends(["cute"])
    def test_remaining_shared_expert_gate_grad_presets(self) -> None:
        self._check_shared_expert_gate_grad(remaining=True)

    @onlyBackends(["cute"])
    def test_pointwise_presets(self) -> None:
        _require_table_gpu(self, "sm103")
        entry = _import_pretuned_kernel_module("pointwise_cute")
        table = _import_pretuned_heuristic("pointwise_cute", "sm103")
        # Each function has a config of its own for each type.
        for op, (kernel, reference) in entry.OPERATIONS.items():
            for dtype in entry.LENGTHS:
                with self.subTest(operation=op, dtype=dtype):
                    args = entry.inputs(op, dtype)
                    special = torch.tensor(
                        [
                            float("nan"),
                            float("inf"),
                            float("-inf"),
                            0.0,
                            -0.0,
                            0.25,
                            -0.5,
                            -1.0,
                            -2.0,
                        ],
                        device=DEVICE,
                        dtype=dtype,
                    )
                    if op == "where":
                        mask, x, y = args
                        mask[:9], mask[9:18] = True, False
                        x[:9] = y[9:18] = special
                    else:
                        args[0][:9] = special
                    if op == "addcdiv":
                        args[2][9:13] = torch.tensor(
                            [0.0, -0.0, float("inf"), float("nan")],
                            device=DEVICE,
                            dtype=dtype,
                        )
                    if op in entry.IN_PLACE:
                        expected = reference(args[0].clone())
                        actual = kernel(*args)
                        self.assertEqual(actual.data_ptr(), args[0].data_ptr())
                    else:
                        actual = kernel(*args)
                        expected = reference(*args)
                    if op in ("heaviside", "threshold", "where"):
                        self.assertTrue(
                            torch.equal(
                                actual.view(torch.uint8), expected.view(torch.uint8)
                            )
                        )
                    else:
                        torch.testing.assert_close(actual, expected, equal_nan=True)
                        zero = expected == 0
                        self.assertTrue(
                            torch.equal(
                                actual[zero].signbit(), expected[zero].signbit()
                            )
                        )
                    saved = getattr(table, f"autotune_{op}")(*args)
                    self.assertTrue(saved)
                    bound = kernel.bind(args)
                    self.assertEqual(
                        bound._config,
                        bound.config_spec.normalized_config(
                            helion.Config.from_dict(saved)
                        ),
                    )

    @onlyBackends(["cute"])
    def test_route_mask_presets(self) -> None:
        _require_table_gpu(self, "sm103")
        name = "mask_padded_routes_cute"
        entry = _import_pretuned_kernel_module(name)
        table = _import_pretuned_heuristic(name, "sm103")
        for width in entry.ROUTES:
            ids, scores, padding = entry.inputs(width)
            ids[0, 0] = 2**42 + 7
            padding[:2] = False
            padding[2:4] = True
            scores[:4, :2] = torch.tensor([-0.0, float("nan")], device=DEVICE)
            expected_ids, expected_scores = entry.reference(ids, scores, padding)
            actual_ids, actual_scores = entry.mask_padded_routes_cute(
                ids, scores, padding
            )
            actual_grad = entry.mask_route_grad_cute(scores, padding)
            self.assertTrue(torch.equal(actual_ids, expected_ids))
            for actual in (actual_scores, actual_grad):
                self.assertTrue(
                    torch.equal(
                        actual.view(torch.uint8), expected_scores.view(torch.uint8)
                    )
                )
            for kernel, args in (
                (entry.mask_padded_routes_cute, (ids, scores, padding)),
                (entry.mask_route_grad_cute, (scores, padding)),
            ):
                key = kernel.fn.__name__
                selected = getattr(table, f"autotune_{key}")(*args)
                self.assertTrue(selected)
                bound = kernel.bind(args)
                self.assertEqual(
                    bound._config,
                    bound.config_spec.normalized_config(
                        helion.Config.from_dict(selected)
                    ),
                )

    @onlyBackends(["cute"])
    def test_row_reduction_presets(self) -> None:
        _require_table_gpu(self, "sm103")
        for name in _ROW_REDUCTIONS:
            with self.subTest(kernel=name):
                entry = _import_pretuned_kernel_module(name)
                kernel = getattr(entry, name)
                args = entry.inputs()
                x = args[0]
                if name == "l2_normalize_cute":
                    x[0].zero_()
                if name == "logsumexp_cute":
                    x[0, 0] = float("inf")
                    x[1].fill_(float("-inf"))
                actual = kernel(*args)
                torch.testing.assert_close(actual, entry.reference(*args))
                table = _import_pretuned_heuristic(name, "sm103")
                select = getattr(table, f"autotune_{name}")
                saved = select(*args)
                self.assertTrue(saved)
                self.assertIsNone(select(args[0][:1], *args[1:]))
                bound = kernel.bind(args)
                self.assertEqual(
                    bound._config,
                    bound.config_spec.normalized_config(helion.Config.from_dict(saved)),
                )

    @onlyBackends(["cute"])
    def test_sum_cute(self) -> None:
        """Exercise the padded 3,072-column row without online tuning."""
        self._check_gb300_rows("sum_cute", remaining=False)

    @pytest.mark.slow
    @onlyBackends(["cute"])
    def test_sum_cute_other_shapes(self) -> None:
        """Check all other saved row sums against FP64 with no search."""
        self._check_gb300_rows("sum_cute", remaining=True)

    @onlyBackends(["cute"])
    def test_rms_norm_fwd_cute(self) -> None:
        self._check_gb300_rows("rms_norm_fwd_cute", remaining=False)

    @pytest.mark.slow
    @onlyBackends(["cute"])
    def test_rms_norm_fwd_cute_other_shapes(self) -> None:
        self._check_gb300_rows("rms_norm_fwd_cute", remaining=True)

    def _check_gb300_rows(self, name: str, *, remaining: bool) -> None:
        _require_table_gpu(self, "sm103")
        module = _import_pretuned_kernel_module(name)
        kernel = getattr(module, name)
        kernel.reset()
        with patch.object(
            module._example_kernel,
            "default_autotuner_fn",
            side_effect=AssertionError(f"a measured {name} input searched"),
        ):
            shapes = [s for s in module.SHAPES if (s[1] != 3072) == remaining]
            self.assertTrue(shapes)
            module.correctness_check(shapes)
        heuristic = _import_pretuned_heuristic(name, "sm103")
        for shape, bound in zip(shapes, kernel._bound_kernels.values(), strict=True):
            expected = helion.Config.from_dict(heuristic._CUTE_CONFIGS[shape])
            self.assertEqual(
                bound._config, bound.config_spec.normalized_config(expected)
            )

    @onlyBackends(["cute"])
    def test_norm_bwd_cute(self) -> None:
        """The norm backward entries run their examples' kernels with the
        configs of their tables: an input of the table does not search."""
        _require_table_gpu(self, "sm100")
        for name in ("layer_norm_bwd_cute", "rms_norm_bwd_cute"):
            with self.subTest(name=name):
                module = _import_pretuned_kernel_module(name)
                kernel = getattr(module, name)
                kernel.reset()
                searched = AssertionError("an input of the table searched")
                with patch.object(
                    module._example_kernel, "default_autotuner_fn", side_effect=searched
                ):
                    module.correctness_check()
                (bound,) = kernel._bound_kernels.values()
                # The smallest input's config has the kernel sum its rows.
                self.assertEqual(
                    bound._config.config["cute_host_paired_sum"], "epilogue"
                )

    @pytest.mark.slow
    @onlyBackends(["cute"])
    def test_norm_bwd_cute_at_the_other_inputs(self) -> None:
        """Every config of the norm backward tables compiles and computes the
        gradients of its input (``main()`` times the configs without checking
        them): the inputs after the smallest, which test_norm_bwd_cute runs."""
        compute = _require_table_gpu(self, "sm100")
        for name in ("layer_norm_bwd_cute", "rms_norm_bwd_cute"):
            module = _import_pretuned_kernel_module(name)
            kernel = getattr(module, name)
            heuristic = _import_pretuned_heuristic(name, compute)
            table = dict(
                zip(
                    getattr(heuristic, f"_KEYS_{name}"),
                    getattr(heuristic, f"_CONFIGS_{name}"),
                    strict=True,
                )
            )
            searched = AssertionError("an input of the table searched")
            with patch.object(
                module._example_kernel, "default_autotuner_fn", side_effect=searched
            ):
                for shape in module.SHAPES[1:]:
                    with self.subTest(name=name, shape=shape):
                        module.correctness_check([shape])
            # The kernel that an input bound has that input's config.
            bound_configs = {
                tuple(map(int, bound.fake_args[1].shape)): bound._config
                for bound in kernel._bound_kernels.values()
            }
            for shape in module.SHAPES[1:]:
                with self.subTest(name=name, shape=shape):
                    self.assertEqual(
                        bound_configs[shape], helion.Config.from_dict(table[shape])
                    )

    @onlyBackends(["cute"])
    def test_norm_bwd_cute_other_tensors_of_a_tuned_shape(self) -> None:
        """Tensors of a tuned shape that are not the benchmark's compute their
        gradients as well, with the config that the search gives the entry: a
        transposed ``x``, which the heuristic's key leaves out, and data that
        starts off a 16-byte boundary, which the key takes and the backend
        declines the table's config for (when this test was written)."""
        _require_table_gpu(self, "sm100")
        name = "rms_norm_bwd_cute"
        module = _import_pretuned_kernel_module(name)
        # An entry of the test's own, so that its bindings are not the
        # module's: no table config is compiled here.
        kernel = module._example_kernel.pretuned_cute_kernel(
            import_example("rms_norm").rms_norm_bwd,
            PRETUNED_KERNELS_DIR / name / f"{name}.py",
        )
        shape = module.SHAPES[0]
        leaf, weight = module._inputs(shape)
        with torch.no_grad():
            weight.uniform_()
        grad_out = 0.1 * torch.randn_like(leaf)
        expected = torch.autograd.grad(
            module._rms_norm_torch(leaf, weight), (leaf, weight), grad_out
        )
        x = leaf.detach()
        rsqrt = module._inverse_rms(x)

        def shifted(tensor: torch.Tensor) -> torch.Tensor:
            # Contiguous, one element into its buffer.
            view = tensor.new_empty(tensor.numel() + 1)[1:].view_as(tensor)
            return view.copy_(tensor)

        searches = []

        def search(bound: object, args: object, **options: object) -> object:
            # (The kernel's default config stands in for a search's choice.)
            searches.append(args)
            default = bound.config_spec.default_config()  # type: ignore[attr-defined]
            return SimpleNamespace(autotune=lambda *, skip_cache=False: default)

        with (
            patch.object(module._example_kernel, "default_autotuner_fn", search),
            torch.no_grad(),
        ):
            actual = kernel(grad_out, x.T.contiguous().T, weight, rsqrt)
            self.assertEqual(len(searches), 1)
            for got, want in zip(actual, expected, strict=True):
                torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
            actual = kernel(shifted(grad_out), shifted(x), weight, rsqrt)
            for got, want in zip(actual, expected, strict=True):
                torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)

    @onlyBackends(["cute"])
    def test_gather_gemv_cute(self) -> None:
        """The gather_gemv entry runs its example's kernel with the config of
        its table: an input of the table does not search."""
        compute = _require_table_gpu(self, "sm100", "sm103")
        name = "gather_gemv_cute"
        module = _import_pretuned_kernel_module(name)
        heuristic = _import_pretuned_heuristic(name, compute)
        kernel = module.gather_gemv_cute
        kernel.reset()
        searched = AssertionError("an input of the table searched")
        with patch.object(
            module._example_kernel, "default_autotuner_fn", side_effect=searched
        ):
            module.correctness_check()
        (bound,) = kernel._bound_kernels.values()
        self.assertEqual(
            bound._config,
            helion.Config.from_dict(heuristic._CONFIGS_gather_gemv_cute[0]),
        )

    @pytest.mark.slow
    @onlyBackends(["cute"])
    def test_gather_gemv_cute_at_the_other_inputs(self) -> None:
        """Every config of the gather_gemv table compiles and computes the
        result of its input (``main()`` times the configs on weights of
        zeros): the inputs after the smallest, which test_gather_gemv_cute
        runs.  The largest takes 2 GiB of weights and as much again for the
        reference of one gathered matrix."""
        compute = _require_table_gpu(self, "sm100", "sm103")
        name = "gather_gemv_cute"
        module = _import_pretuned_kernel_module(name)
        heuristic = _import_pretuned_heuristic(name, compute)
        kernel = module.gather_gemv_cute
        table = dict(
            zip(
                heuristic._KEYS_gather_gemv_cute,
                heuristic._CONFIGS_gather_gemv_cute,
                strict=True,
            )
        )
        searched = AssertionError("an input of the table searched")
        with patch.object(
            module._example_kernel, "default_autotuner_fn", side_effect=searched
        ):
            for size in module.SHAPES[1:]:
                with self.subTest(size=size):
                    module.correctness_check([size])
        # The kernel that an input bound has that input's config.
        bound_configs = {
            int(bound.fake_args[2].shape[0]): bound._config
            for bound in kernel._bound_kernels.values()
        }
        for size in module.SHAPES[1:]:
            with self.subTest(size=size):
                self.assertEqual(
                    bound_configs[size], helion.Config.from_dict(table[size])
                )

    @pytest.mark.slow
    @onlyBackends(["cute"])
    def test_gather_gemv_cute_triton_baseline(self) -> None:
        """The baseline of the gather_gemv entry on the Triton backend, which
        only ``main()`` runs, compiles with each of its checked-in configs and
        computes the result of its input."""
        _require_table_gpu(self, "sm100", "sm103")
        module = _import_pretuned_kernel_module("gather_gemv_cute")
        for size in module.SHAPES:
            with self.subTest(size=size):
                args, expected = module._random_case(size)
                baseline = module._helion_triton(size)
                module._assert_close(baseline(*args), expected)
                (bound,) = baseline._bound_kernels.values()
                self.assertEqual(
                    bound._config, helion.Config(**module._triton_configs()[size])
                )

    def test_b200_kernels_are_registered(self) -> None:
        runner = _import_pretuned_runner()
        for name in (
            "projection_rotary",
            "interleaved_swiglu",
            "mxfp8_gemm",
            "mxfp8_gemm_cute",
        ):
            with self.subTest(name=name):
                self.assertIn(name, runner.KERNELS)
                self.assertEqual(runner._supported_hardware(name), {"b200"})

    def test_scale_mm_pretuned_explicit_epilogue_configs(self) -> None:
        path = (
            PRETUNED_KERNELS_DIR
            / "scale_mm_cute"
            / "_helion_aot_scale_mm_cute_cuda_sm100.py"
        )
        spec = importlib.util.spec_from_file_location("_scale_mm_cute_aot", path)
        assert spec is not None and spec.loader is not None
        heuristic = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(heuristic)

        expected_layouts = {
            (64, 2048, 2048): (64, 32, 32),
            (64, 4096, 6144): (64, 64, 64),
            (64, 5120, 10240): (64, 64, 64),
            (64, 5120, 5120): (64, 64, 64),
        }
        explicit_configs = {
            tuple(shape): config
            for shape, config in zip(
                heuristic._KEYS_scale_mm_cute,
                heuristic._CONFIGS_scale_mm_cute,
                strict=True,
            )
            if config.get("tcgen05_layout_strategy") == "explicit_epi_tile"
        }
        self.assertEqual(set(explicit_configs), set(expected_layouts))
        for shape, config in explicit_configs.items():
            with self.subTest(shape=shape):
                self.assertEqual(
                    (
                        config["tcgen05_layout_overrides_epi_tile_m"],
                        config["tcgen05_layout_overrides_epi_tile_n"],
                        config["tcgen05_layout_overrides_d_store_box_n"],
                    ),
                    expected_layouts[shape],
                )

    def test_scale_mm_pretuned_swap_ab_aux_load_placement(self) -> None:
        """Checked-in M=16/32 configs opt into pre-wait auxiliary loads."""

        path = (
            PRETUNED_KERNELS_DIR
            / "scale_mm_cute"
            / "_helion_aot_scale_mm_cute_cuda_sm100.py"
        )
        spec = importlib.util.spec_from_file_location("_scale_mm_cute_aot", path)
        assert spec is not None and spec.loader is not None
        heuristic = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(heuristic)

        configs = dict(
            zip(
                heuristic._KEYS_scale_mm_cute_swap_ab,
                heuristic._CONFIGS_scale_mm_cute_swap_ab,
                strict=True,
            )
        )
        selected = [config for (m, _k, _n), config in configs.items() if m in (16, 32)]
        self.assertTrue(selected)
        for config in selected:
            self.assertEqual(config["tcgen05_aux_load_placement"], "pre_acc_wait")

    def test_scale_mm_pretuned_swapped_configs(self) -> None:
        path = (
            PRETUNED_KERNELS_DIR
            / "scale_mm_cute"
            / "_helion_aot_scale_mm_cute_cuda_sm100.py"
        )
        spec = importlib.util.spec_from_file_location("_scale_mm_cute_aot", path)
        assert spec is not None and spec.loader is not None
        heuristic = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(heuristic)
        module = _import_pretuned_kernel_module("scale_mm_cute")

        configs = dict(
            zip(
                heuristic._KEYS_scale_mm_cute_swap_ab,
                heuristic._CONFIGS_scale_mm_cute_swap_ab,
                strict=True,
            )
        )
        self.assertEqual(set(configs), module._SWAP_AB_SHAPES)

    def test_scale_mm_explicit_epilogue_tile(self) -> None:
        _skip_unless_tcgen05(self)
        module = _import_pretuned_kernel_module("scale_mm_cute")
        args = module._make_inputs(64, 128, 64)
        config = helion.Config(
            block_sizes=[64, 64, 128],
            l2_groupings=[1],
            indexing=["tensor_descriptor"] * 5,
            pid_type="persistent_blocked",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=12,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
            tcgen05_l2_swizzle_size=1,
            tcgen05_persistence_model="static_persistent",
            tcgen05_layout_strategy="explicit_epi_tile",
            tcgen05_layout_overrides_epi_tile_m=64,
            tcgen05_layout_overrides_epi_tile_n=64,
            tcgen05_layout_overrides_d_store_box_n=64,
        )

        with patch_cute_mma_support():
            bound = module.scale_mm_cute.bind(args)
            bound.env.config_spec.tcgen05.search_enabled = True
            code = bound.to_triton_code(config)
            bound.set_config(config)
            out = bound(*args)

        self.assertIn(
            "tcgen05_store_epi_tile = (cute.make_layout(64), cute.make_layout(64))",
            code,
        )
        torch.testing.assert_close(
            out, module._scale_mm_torch(*args), atol=2e-1, rtol=1e-2
        )

    def test_scale_mm_swap_ab_small_n(self) -> None:
        """The swapped small-N path compiles and preserves exact FP8 results."""
        from helion._compiler.cute.mma_support import get_cute_mma_support

        if not get_cute_mma_support().tcgen05_f8:
            self.skipTest("tcgen05 FP8 MMA is not supported on this machine")

        module = _import_pretuned_kernel_module("scale_mm_cute")
        x, y, scale_a, scale_b = module._make_inputs(2, 4096, 256)
        swap_args = (x, y, scale_a[:, 0], scale_b)
        config = helion.Config(
            block_sizes=[64, 16, 256],
            l2_groupings=[1],
            indexing=["tensor_descriptor"] * 5,
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=9,
            tcgen05_acc_stages=1,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
            tcgen05_l2_swizzle_size=1,
            tcgen05_persistence_model="static_persistent",
        )
        bound = module.scale_mm_cute_swap_ab.bind(swap_args)
        code = bound.to_triton_code(config)
        bound.set_config(config)
        actual = bound(*swap_args)
        expected = module._scale_mm_torch(x, y, scale_a, scale_b)

        aux0_loaded = code.index("tcgen05_aux_loaded_0 = tcgen05_aux_rmem_0.load()")
        aux1_loaded = code.index("tcgen05_aux_loaded_1 = tcgen05_aux_rmem_1.load()")
        acc_wait = code.index("if _tcgen05_subtile == 0:")
        tmem_copy = code.index("cute.copy(tcgen05_tiled_copy_t2r")
        self.assertLess(aux0_loaded, acc_wait)
        self.assertLess(aux1_loaded, acc_wait)
        self.assertLess(acc_wait, tmem_copy)
        self.assertEqual(
            code.count(
                "for _edge_i in range(cute.size(tcgen05_tTR_gAux_subtile_0.shape))"
            ),
            1,
        )
        self.assertNotIn(
            "for _edge_i in range(cute.size(tcgen05_tTR_gAux_subtile_1.shape))",
            code,
        )
        self.assertNotIn("while tcgen05_role_local_", code)
        self.assertNotIn(".advance_to_next_work()", code)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_scale_mm_one_shot_uses_target_sm_count(self) -> None:
        """One-shot codegen follows the compile target's actual SM count."""

        _skip_unless_tcgen05(self)
        module = _import_pretuned_kernel_module("scale_mm_cute")
        m, k, n = 64, 5120, 5120
        x = torch.empty((m, k), device=DEVICE, dtype=torch.float8_e4m3fn)
        y = torch.empty((n, k), device=DEVICE, dtype=torch.float8_e4m3fn).T
        scale_a = torch.empty((m, 1), device=DEVICE).expand(m, n)
        scale_b = torch.empty((n,), device=DEVICE)
        args = (x, y, scale_a, scale_b)
        config = helion.Config(
            block_sizes=[64, 64, 128],
            l2_groupings=[1],
            indexing=["tensor_descriptor"] * 5,
            pid_type="persistent_blocked",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=12,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
            tcgen05_l2_swizzle_size=1,
            tcgen05_persistence_model="static_persistent",
        )

        with patch_cute_mma_support():
            bound = module.scale_mm_cute.bind(args)
            bound.env.config_spec.tcgen05.search_enabled = True
            bound.env.config_spec.num_sm = 80
            one_shot_code = bound.to_triton_code(config)
            bound.env.config_spec.num_sm = 79
            persistent_code = bound.to_triton_code(config)
            bound.env.config_spec.num_sm = 80
            swizzled_config_values = dict(config)
            swizzled_config_values["tcgen05_l2_swizzle_size"] = 8
            swizzled_code = bound.to_triton_code(
                helion.Config(**swizzled_config_values)
            )

        self.assertNotIn(
            "while tcgen05_role_local_0_work_tile.is_valid_tile", one_shot_code
        )
        self.assertIn(
            "while tcgen05_role_local_0_work_tile.is_valid_tile", persistent_code
        )
        # One tile per CTA makes the raster swizzle a no-op; the plan drops it
        # and the swizzle-8 render is the one-shot render, byte for byte.
        self.assertNotIn(
            "while tcgen05_role_local_0_work_tile.is_valid_tile", swizzled_code
        )
        self.assertEqual(swizzled_code, one_shot_code)
        self.assertNotIn("while tcgen05_work_tile_valid", one_shot_code)
        self.assertNotIn("while tcgen05_work_tile_valid", persistent_code)

    def test_scale_mm_n_edge_one_shot_is_automatic(self) -> None:
        """A one-wave FP8 N-edge grid automatically uses one-shot scheduling."""

        _skip_unless_tcgen05(self)
        module = _import_pretuned_kernel_module("scale_mm_cute")
        x, y, scale_a, scale_b = module._make_inputs(2, 4096, 256)
        args = (x, y, scale_a[:, 0], scale_b)
        config_values = {
            "block_sizes": [64, 16, 256],
            "l2_groupings": [1],
            "indexing": ["tensor_descriptor"] * 5,
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 9,
            "tcgen05_acc_stages": 1,
            "tcgen05_c_stages": 2,
            "tcgen05_num_epi_warps": 4,
            "tcgen05_l2_swizzle_size": 1,
            "tcgen05_persistence_model": "static_persistent",
        }

        with patch_cute_mma_support():
            bound = module.scale_mm_cute_swap_ab.bind(args)
            original_search_enabled = bound.env.config_spec.tcgen05.search_enabled
            original_num_sm = bound.env.config_spec.num_sm
            try:
                bound.env.config_spec.tcgen05.search_enabled = True
                bound.env.config_spec.num_sm = 4
                one_shot_code = bound.to_triton_code(helion.Config(**config_values))
                bound.env.config_spec.num_sm = 3
                persistent_code = bound.to_triton_code(helion.Config(**config_values))
            finally:
                bound.env.config_spec.tcgen05.search_enabled = original_search_enabled
                bound.env.config_spec.num_sm = original_num_sm

        role_loop = "while tcgen05_role_local_0_work_tile.is_valid_tile"
        self.assertNotIn(role_loop, one_shot_code)
        self.assertIn(role_loop, persistent_code)

    def test_scale_mm_swap_ab_aux_load_placement(self) -> None:
        """The placement config hoists full-tile SIMT scale loads."""

        _skip_unless_tcgen05(self)
        module = _import_pretuned_kernel_module("scale_mm_cute")
        x, y, scale_a, scale_b = module._make_inputs(16, 4096, 256)
        swap_args = (x, y, scale_a[:, 0], scale_b)
        base = {
            "block_sizes": [64, 16, 256],
            "l2_groupings": [1],
            "indexing": ["tensor_descriptor"] * 5,
            "pid_type": "persistent_blocked",
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 9,
            "tcgen05_acc_stages": 1,
            "tcgen05_c_stages": 2,
            "tcgen05_num_epi_warps": 4,
            "tcgen05_l2_swizzle_size": 1,
            "tcgen05_persistence_model": "static_persistent",
        }
        with patch_cute_mma_support():
            bound = module.scale_mm_cute_swap_ab.bind(swap_args)
            codes = {
                placement: bound.to_triton_code(
                    helion.Config(
                        **base,
                        tcgen05_aux_load_placement=placement,
                    )
                )
                for placement in ("pre_acc_wait", "post_acc_wait")
            }

        for placement, code in codes.items():
            loop = code.index("for _tcgen05_subtile in cutlass.range")
            aux_load = code.index("tcgen05_aux_loaded_0", loop)
            tmem_copy = code.index("cute.copy(tcgen05_tiled_copy_t2r", loop)
            if placement == "pre_acc_wait":
                acc_wait = code.index("tcgen05_acc_pipeline.consumer_wait", loop)
                self.assertLess(aux_load, acc_wait)
                self.assertLess(acc_wait, tmem_copy)
            else:
                acc_wait = code.index("tcgen05_acc_pipeline.consumer_wait")
                self.assertLess(acc_wait, loop)
                self.assertLess(acc_wait, tmem_copy)
                self.assertLess(tmem_copy, aux_load)


# The perf targets were measured with the Triton backend running the checked-in
# Triton-tuned heuristics; a cute run of those configs has no calibrated target.
@pytest.mark.slow
@onlyBackends(["triton"])
@skipIfRefEager("Pretuned kernels use AOT; ref-eager bypasses heuristic logic.")
class TestPretunedKernelsPerformance(TestCase):
    """Run each kernel's main() on hardware matching its checked-in heuristic."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        if _under_xdist():
            raise unittest.SkipTest(
                "Perf gating is unreliable under pytest-xdist GPU contention."
            )
        if is_fbcode():
            raise unittest.SkipTest(
                "Perf gating is unreliable under fbcode GPU contention/deadlines."
            )

    def _run_pretuned_kernel_perf(self, name: str) -> None:
        expected_by_compute = _EXPECTED_PERF[name]
        current_compute = _current_compute_capability()
        if current_compute not in expected_by_compute:
            expected_compute = ", ".join(expected_by_compute)
            self.skipTest(
                f"{name}: pretuned perf target is {expected_compute}; "
                f"current device is {current_compute or 'none'}."
            )
        expected = expected_by_compute[current_compute]

        actual = _run_pretuned_kernel_main_and_parse_summary(name)
        gated_actual = actual
        if name in _MATCHED_STANDALONE_GEOMEAN_FLOOR:
            standalone = actual["baselines"]["standalone_helion_pdl"]
            self.assertGreaterEqual(
                standalone["geomean"],
                _MATCHED_STANDALONE_GEOMEAN_FLOOR[name],
                f"{name}: persistent kernel fell below its matched standalone "
                f"Helion floor ({standalone['geomean']:.3f}x < "
                f"{_MATCHED_STANDALONE_GEOMEAN_FLOOR[name]:.3f}x).",
            )
            production = [
                metrics
                for baseline_name, metrics in actual["baselines"].items()
                if baseline_name.startswith("vllm_auto (")
            ]
            self.assertEqual(len(production), 1)
            (production_metrics,) = production
            gated_actual = {
                "total": production_metrics["total"],
                "helion_wins": production_metrics["wins"],
                "geomean": production_metrics["geomean"],
            }
        self.assertEqual(
            gated_actual["total"],
            expected.total,
            f"{name}: shape sweep size changed "
            f"({gated_actual['total']} vs expected {expected.total}); "
            f"update _EXPECTED_PERF if intentional.",
        )
        if expected.wins_slack is not None:
            wins_floor = max(0, expected.helion_wins - expected.wins_slack)
            self.assertGreaterEqual(
                gated_actual["helion_wins"],
                wins_floor,
                f"{name}: Helion wins {gated_actual['helion_wins']}/"
                f"{gated_actual['total']} "
                f"shapes, below floor {wins_floor} "
                f"(expected ~{expected.helion_wins}, slack {expected.wins_slack}).",
            )
        geomean_floor = _PRODUCTION_GEOMEAN_FLOOR.get(
            name, expected.geomean * (1 - _GEOMEAN_NOISE_BAND)
        )
        self.assertGreaterEqual(
            gated_actual["geomean"],
            geomean_floor,
            f"{name}: geomean {gated_actual['geomean']:.3f}x below floor "
            f"{geomean_floor:.3f}x "
            f"(expected ~{expected.geomean:.3f}x, "
            f"noise band {_GEOMEAN_NOISE_BAND:.0%}).",
        )

    def test_vector_add(self):
        self._run_pretuned_kernel_perf("vector_add")

    # softmax/layer_norm sweep enough shapes to need >60s under xdist contention.
    @pytest.mark.timeout(120)
    def test_softmax(self):
        self._run_pretuned_kernel_perf("softmax")

    @pytest.mark.timeout(120)
    def test_layer_norm(self):
        self._run_pretuned_kernel_perf("layer_norm")

    def test_rms_norm(self):
        self._run_pretuned_kernel_perf("rms_norm")

    def test_cross_entropy(self):
        self._run_pretuned_kernel_perf("cross_entropy")

    @pytest.mark.timeout(120)
    def test_rope(self):
        self._run_pretuned_kernel_perf("rope")

    # The cudagraph-timed kernels below use tritonbench's L2-cache-clearing
    # timer, which is ~9x slower per measurement than triton's do_bench_cudagraph
    # (it captures/replays a large graph and zeroes L2 each iteration), so these
    # get a generous timeout. These perf tests are local-only (skipped under CI
    # xdist), so the long runtime does not affect CI.
    @pytest.mark.timeout(600)
    def test_scaled_mm(self):
        self._run_pretuned_kernel_perf("scaled_mm")

    @pytest.mark.timeout(600)
    def test_silu_mul_fp8(self):
        self._run_pretuned_kernel_perf("silu_mul_fp8")

    @pytest.mark.timeout(600)
    def test_dynamic_per_token_scaled_fp8_quant(self):
        self._run_pretuned_kernel_perf("dynamic_per_token_scaled_fp8_quant")

    @pytest.mark.timeout(600)
    def test_per_token_group_fp8_quant(self):
        self._run_pretuned_kernel_perf("per_token_group_fp8_quant")

    @pytest.mark.timeout(600)
    def test_rms_norm_dynamic_per_token_quant(self):
        self._run_pretuned_kernel_perf("rms_norm_dynamic_per_token_quant")

    @pytest.mark.timeout(600)
    def test_rms_norm_per_block_quant(self):
        self._run_pretuned_kernel_perf("rms_norm_per_block_quant")

    @pytest.mark.timeout(600)
    def test_silu_and_mul_per_block_quant(self):
        self._run_pretuned_kernel_perf("silu_and_mul_per_block_quant")

    @pytest.mark.timeout(600)
    def test_fused_qk_norm_rope(self):
        self._run_pretuned_kernel_perf("fused_qk_norm_rope")

    @pytest.mark.timeout(600)
    def test_kda_decode(self):
        module = _import_pretuned_kernel_module("kda_decode")
        if not module.has_vllm():
            self.skipTest("kda_decode performance requires vLLM.")
        self._run_pretuned_kernel_perf("kda_decode")

    @pytest.mark.timeout(600)
    def test_qwen3_decode_layer(self):
        module = _import_pretuned_kernel_module("qwen3_decode_layer")
        if not module.has_vllm():
            self.skipTest("qwen3_decode_layer performance requires vLLM.")
        self._run_pretuned_kernel_perf("qwen3_decode_layer")

    @pytest.mark.timeout(1800)
    def test_qwen3_decode_layer_bf16(self):
        module = _import_pretuned_kernel_module("qwen3_decode_layer_bf16")
        if not module.has_vllm():
            self.skipTest("qwen3_decode_layer_bf16 performance requires vLLM.")
        self._run_pretuned_kernel_perf("qwen3_decode_layer_bf16")

    @pytest.mark.timeout(1800)
    def test_llama32_1b_decode_layer_bf16(self):
        module = _import_pretuned_kernel_module("llama32_1b_decode_layer_bf16")
        if not module.has_vllm():
            self.skipTest("llama32_1b_decode_layer_bf16 performance requires vLLM.")
        self._run_pretuned_kernel_perf("llama32_1b_decode_layer_bf16")

    @pytest.mark.timeout(900)
    def test_qwen3_30b_a3b_moe(self):
        module = _import_pretuned_kernel_module("qwen3_30b_a3b_moe")
        if not module.has_vllm():
            self.skipTest("qwen3_30b_a3b_moe performance requires vLLM.")
        self._run_pretuned_kernel_perf("qwen3_30b_a3b_moe")

    @pytest.mark.timeout(600)
    def test_gemma4_a4b_moe(self):
        module = _import_pretuned_kernel_module("gemma4_a4b_moe")
        if not module.has_vllm():
            self.skipTest("gemma4_a4b_moe performance requires vLLM.")
        self._run_pretuned_kernel_perf("gemma4_a4b_moe")

    @pytest.mark.timeout(600)
    def test_gpt_oss_moe(self):
        module = _import_pretuned_kernel_module("gpt_oss_moe")
        if not module.has_vllm():
            self.skipTest("gpt_oss_moe performance requires vLLM with FlashInfer.")
        self._run_pretuned_kernel_perf("gpt_oss_moe")

    @pytest.mark.timeout(600)
    def test_flash_mla(self):
        module = _import_pretuned_kernel_module("flash_mla")
        if not module.has_flashinfer():
            self.skipTest("flash_mla performance requires FlashInfer.")
        self._run_pretuned_kernel_perf("flash_mla")

    @pytest.mark.timeout(900)
    def test_deepseek_v3_moe_nvfp4(self):
        module = _import_pretuned_kernel_module("deepseek_v3_moe_nvfp4")
        if not module.has_vllm():
            self.skipTest("deepseek_v3_moe_nvfp4 performance requires vLLM.")
        self._run_pretuned_kernel_perf("deepseek_v3_moe_nvfp4")


if __name__ == "__main__":
    unittest.main()
