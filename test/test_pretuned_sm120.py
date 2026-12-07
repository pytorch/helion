"""Tests of the pretuned entries of the CuTe backend's native SM120 plans (``pretuned_kernels/*_sm120``).

The entries are pretuned for SM120 (RTX 50xx, RTX PRO Blackwell) alone. Without such a GPU, the tests check their
registration, the attention entry's copy of the proved source and that each checked-in config generates the
native plan's code for the modelled RTX 5090; on an SM120 GPU they run the entries against their references.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.nvfp4_attention_sm120 import NVFP4_ATTENTION_KIND
from helion._compiler.cute.sm120_block_scaled_plan import SM120_KIND
from helion._testing import PRETUNED_KERNELS_DIR
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import import_path
from helion._testing import nvfp4_kv_attention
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
