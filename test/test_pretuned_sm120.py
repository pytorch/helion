"""Tests of the pretuned entries of the CuTe backend's native SM120 plans (``pretuned_kernels/*_sm120``).

The prefill suite also checks dispatch, pool layout, numerics and saved-run gating on CPU.

The entries are pretuned for SM120 (RTX 50xx, RTX PRO Blackwell) alone. Without such a GPU, the tests check their
registration, the attention entry's copy of the proved source and that each checked-in config generates the
native plan's code for the modelled RTX 5090; on an SM120 GPU they run the entries against their references.
"""

from __future__ import annotations

import ast
import inspect
import json
import textwrap
from typing import TYPE_CHECKING

from pretuned_kernels.sm120 import bf16_kv_attention
from pretuned_kernels.sm120 import nvfp4_pool_attention
from pretuned_kernels.sm120.__main__ import dashboard
from pretuned_kernels.sm120.__main__ import protocol
from pretuned_kernels.sm120.__main__ import regressions
from pretuned_kernels.sm120.__main__ import timings
from pretuned_kernels.sm120.cases import Attention
from pretuned_kernels.sm120.cases import Linear
from pretuned_kernels.sm120.cases import cases
from pretuned_kernels.sm120.workloads import attention_inputs
from pretuned_kernels.sm120.workloads import check
from pretuned_kernels.sm120.workloads import linear_reference
import pytest
import torch

import helion
from helion._compiler.cute.nvfp4_attention_sm120 import NVFP4_ATTENTION_KIND
from helion._compiler.cute.sm120_block_scaled_plan import SM120_KIND
from helion._testing import PRETUNED_KERNELS_DIR
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import bf16_kv_attention as legacy_bf16
from helion._testing import import_path
from helion._testing import nvfp4_kv_attention
from helion._testing import nvfp4_pool_attention as legacy_nvfp4
from helion._testing import onlyBackends
from helion._testing import skipIfFn
from helion._testing.cute_sm120 import not_sm120
from helion._testing.cute_sm120 import sm120_render_target

if TYPE_CHECKING:
    from types import ModuleType

pytestmark = pytest.mark.cpu_only

ENTRIES = (
    "mxfp8_gemm_sm120",
    "nvfp4_gemm_sm120",
    "w4a8_gemm_sm120",
    "nvfp4_kv_attention_sm120",
)


def _entry(name: str) -> ModuleType:
    return import_path(PRETUNED_KERNELS_DIR / name / f"{name}.py")


def _heuristic(name: str) -> ModuleType:
    return import_path(
        PRETUNED_KERNELS_DIR / name / f"_helion_aot_{name}_cuda_sm120.py"
    )


def _function_body(fn: object) -> tuple[list[str], str]:
    """The statements of ``fn`` after its docstring, and its parameters, as AST dumps."""
    (node,) = ast.parse(textwrap.dedent(inspect.getsource(fn))).body  # pyrefly: ignore[bad-argument-type]
    assert isinstance(node, ast.FunctionDef)
    statements = node.body[1:] if ast.get_docstring(node) else node.body
    return [ast.dump(statement) for statement in statements], ast.dump(node.args)


def test_entries_run_on_sm120_alone() -> None:
    """The runner benchmarks the entries on SM120 alone (their only heuristic files are for sm120)."""
    runner = import_path(PRETUNED_KERNELS_DIR / "run.py")
    for name in ENTRIES:
        assert name in runner.KERNELS
        assert runner._supported_hardware(name) == {"sm120"}
        assert "skipped" in runner.run_kernel(name, "b200")


def test_attention_entry_is_the_proved_source() -> None:
    """``nvfp4_kv_attention_sm120`` copies the source that the SM120 attention plan's matcher follows (the AOT
    runtime finds a kernel's heuristic beside the file that defines it): the same parameters and statements,
    docstrings aside, calling the same E2M1 decode."""
    entry = _entry("nvfp4_kv_attention_sm120")
    assert _function_body(entry.nvfp4_kv_attention_sm120.fn) == _function_body(
        nvfp4_kv_attention.nvfp4_kv_prefill_attention
    )
    assert entry._e2m1 is nvfp4_kv_attention._e2m1


@onlyBackends(["cute"])
@pytest.mark.parametrize("name", ENTRIES)
def test_configs_take_the_native_plans(name: str) -> None:
    """At every shape of an entry, the config of its heuristic generates the native plan's code for the modelled
    RTX 5090 (CPU tensors; CI has no SM120 GPU, and the device tests below run the plans)."""
    module = _entry(name)
    select = getattr(_heuristic(name), f"autotune_{name}")
    kind = NVFP4_ATTENTION_KIND if name == "nvfp4_kv_attention_sm120" else SM120_KIND
    for shape in module.SHAPES:
        args = module.make_inputs(*shape, device=torch.device("cpu"))
        with sm120_render_target():
            bound = getattr(module, name)._bind_isolated(tuple(args))
            code = bound.to_code(helion.Config.from_dict(select(*args)))
        assert kind in code, shape


@pytest.mark.sm120
@pytest.mark.cuda
@onlyBackends(["cute"])
@skipIfFn(not_sm120, "the SM120 entries are pretuned for SM120 alone")
class TestPretunedSm120Gpu(RefEagerTestDisabled, TestCase):
    """The entries against their references on an SM120 GPU, with the configs of their heuristics: a small and a
    prefill shape of each GEMM, and both layer kinds of the attention."""

    def _check(self, name: str, shapes: list[tuple[int, ...]]) -> None:
        module = _entry(name)
        module.correctness_check(shapes)
        select = getattr(_heuristic(name), f"autotune_{name}")
        for shape in shapes:
            args = module.make_inputs(*shape)
            config = getattr(module, name).bind(tuple(args))._config
            assert config is not None
            # The bound kernel's config is the heuristic's, normalized: it holds every key the heuristic gives.
            for key, value in select(*args).items():
                self.assertEqual(config.config[key], value, (shape, key))

    def test_mxfp8_gemm_sm120(self) -> None:
        self._check("mxfp8_gemm_sm120", [(16, 6656, 4096), (4096, 8704, 6656)])

    def test_nvfp4_gemm_sm120(self) -> None:
        self._check("nvfp4_gemm_sm120", [(16, 19968, 6656), (4096, 6656, 19968)])

    def test_w4a8_gemm_sm120(self) -> None:
        self._check("w4a8_gemm_sm120", [(16, 6656, 4096), (4096, 8704, 6656)])

    def test_nvfp4_kv_attention_sm120(self) -> None:
        self._check(
            "nvfp4_kv_attention_sm120",
            [(4096, 8192, 2048, 6143), (4096, 4096, 0, 8192)],
        )


def test_prefill_imports_share_the_pretuned_sources() -> None:
    # The ExecuTorch CUDA tests use the historical _testing imports.
    assert (
        legacy_bf16.bf16_kv_varlen_prefill_attention
        is bf16_kv_attention.bf16_kv_varlen_prefill_attention
    )
    assert (
        legacy_nvfp4.nvfp4_pool_varlen_prefill_attention
        is nvfp4_pool_attention.nvfp4_pool_varlen_prefill_attention
    )


def test_attention_routes() -> None:
    for sliding, minimum, large_bn in ((True, 192, 16), (False, 256, 32)):
        with pytest.raises(ValueError, match="SDPA"):
            _ = Attention(minimum - 1, 0, sliding).config
        small = Attention(1023, 0, sliding).config
        large = Attention(1024, 0, sliding).config
        assert small["cute_bf16_kv_attn_bn"] == 48
        assert small["cute_bf16_kv_attn_ctas"] == 2
        assert large["cute_bf16_kv_attn_bn"] == large_bn
        assert large["cute_bf16_kv_attn_ctas"] == 3
    with pytest.raises(ValueError, match="segmented global"):
        _ = Attention(256, 0, nvfp4=True).config
    packed = Attention(256, 0, segmented=True, nvfp4=True).config
    assert packed["cute_bf16_kv_attn_bn"] == 32
    assert packed["cute_bf16_kv_attn_ctas"] == 2


def test_linear_dispatch():
    # Inside 257..1024, these are not the standalone entries' coarser ranges.
    for m, tile in ((448, [64, 128]), (449, [128, 128]), (641, [64, 128])):
        config = Linear(m, 8704, 6656).config
        assert config["block_sizes"] == tile
        assert config["cute_mma_dag_unroll"] == (2 if tile == [128, 128] else 1)
    assert Linear(512, 19968, 6656, gated=True).config["block_sizes"] == [128, 64]
    assert Linear(513, 19968, 6656, gated=True).config["block_sizes"] == [64, 128]
    assert Linear(256, 6656, 4096, group_size=128, static=True).config is None
    with pytest.raises(ValueError, match="group size"):
        _ = Linear(256, 6656, 4096, group_size=128).config


@pytest.mark.parametrize("packed", [False, True])
def test_segment_views_and_compacted_pool(packed):
    case = Attention(256, 0, segmented=True, nvfp4=packed)
    args, k, _, info = attention_inputs(case, "cpu")
    flat, start, length, end, base, pitch = args[1], *args[3:8]
    assert start.stride() == end.stride() == base.stride() == (5,)
    assert length.stride() == ((5,) if packed else (1,))
    assert pitch.tolist() == [5]
    assert start[:3].tolist() == [0, 222, 255]
    assert length[:3].tolist() == [222, 33, int(packed)]
    assert torch.equal(info[:, 1], length)
    assert base[0] == 3 and end[0] == 222
    assert flat.shape == (17 * k.size(0), 2, 72 if packed else 128)
    if packed:
        assert (flat[-1] == 255).all()
    else:
        assert flat[-1].isnan().all()
        assert torch.equal(flat[5 * 7 + 3], k[7, 3])


def test_projection_math_and_bounds():
    # A byte stores weights 128 apart, not adjacent. Nonzero offsets and
    # deliberately wrong group sums exercise independence from the kernel.
    a = torch.zeros(1, 256, dtype=torch.int8)
    a[0, 0], a[0, 128] = 3, -1
    args = (
        a,
        torch.tensor([0.5], dtype=torch.float16),
        torch.zeros(1, 1, dtype=torch.int32),
        torch.full((2, 128), 0x42, dtype=torch.uint8),
        torch.tensor([[1], [2]], dtype=torch.float16),
        torch.tensor([[-0.5], [1]], dtype=torch.float16),
    )
    dense, expected = linear_reference(args, False)
    assert expected.tolist() == [[0.5, 4.0]]
    case = Linear(1, 2, 256, static=True)
    assert check(dense(), expected, case) == (0, 0)
    _, gated = linear_reference(args, True)
    torch.testing.assert_close(gated, torch.tensor([[2 / (1 + 0.60653066)]]))
    for value in (float("nan"), 0.0):
        with pytest.raises(ValueError, match="relative L2"):
            check(
                torch.full_like(expected, value, dtype=torch.bfloat16), expected, case
            )


def _report():
    return {
        "schema_version": 1,
        "quick": True,
        "environment": {"device": "test"},
        "regressions": [],
        "results": [
            {
                "name": case.name,
                "config": case.config,
                "helion_us": 100,
                "reference_us": 200,
                "speedup": 2,
                "relative_l2": 0,
                "max_abs": 0,
            }
            for case in cases(True)
        ],
    }


def test_dashboard_groups_full_chunk_with_shorter_calls() -> None:
    report = _report()
    report["results"].append({"name": Linear(4096, 8704, 6656).name, "speedup": 0.5})
    records = dashboard(report)
    assert sum(r["total"] for r in records) == len(report["results"])
    gemm = next(r for r in records if r["kernel"] == "et_q4_zpf16_a8_gemm_dynamic")
    assert gemm["total"] == 2
    assert gemm["helion_wins"] == 1
    assert gemm["geomean"] == pytest.approx(1.0)
    assert gemm["best_speedup"] == 2
    assert len(protocol()) == 64


def test_saved_baseline() -> None:
    report = json.loads(json.dumps(_report()))
    report["results"].reverse()
    baseline = timings(report, True, {"device": "test"})
    name = next(iter(baseline))
    assert not regressions({**baseline, name: 115}, baseline)
    assert name in regressions({**baseline, name: 116}, baseline)[0]
    assert set(baseline) < {case.name for case in cases(False)}
    with pytest.raises(ValueError, match="environment"):
        timings(report, True, {"device": "other"})
    with pytest.raises(ValueError, match="mode"):
        timings(report, False, report["environment"])
    report["regressions"] = [name]
    with pytest.raises(ValueError, match="failed baseline"):
        timings(report, True, report["environment"])


def test_incomplete_or_corrupt_baseline():
    report = _report()
    rows = report["results"]
    row = rows.pop()
    with pytest.raises(ValueError, match="missing cases"):
        timings(report, True, report["environment"])
    rows.append(rows[0])
    with pytest.raises(ValueError, match="duplicate"):
        timings(report, True, report["environment"])
    rows[-1] = {**row, "config": {}}
    with pytest.raises(ValueError, match="incompatible case"):
        timings(report, True, report["environment"])
    for value in (0, -1, True, float("nan"), float("inf")):
        rows[-1] = {**row, "helion_us": value}
        with pytest.raises(ValueError, match="invalid helion_us"):
            timings(report, True, report["environment"])
