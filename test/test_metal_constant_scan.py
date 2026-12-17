"""CPU-only tests for Metal's strict scan address-space specialization."""

from __future__ import annotations

import ast
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.metal import metal_jit
from helion._compiler.metal.metal_jit import _constant_scan_inputs
from helion._compiler.metal.metal_jit import _MetalKernel
from helion._compiler.metal.msl_phases import REPEATED_READS_GLOBAL
from helion._testing import skipUnlessBackends
from helion._testing.metal import _load
from helion._testing.metal import explicit_row_max
from helion._testing.metal import render_msl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


def _config(width: int) -> helion.Config:
    return helion.Config(
        block_sizes=[1, width], num_threads=[1, width], num_warps=width // 32
    )


@pytest.mark.parametrize("width", [128, 256, 1024])
def test_complete_real_row_scan_changes_only_input_address_space(width: int) -> None:
    args = (
        torch.empty(2, 2 * width, device=torch.device("cpu")),
        torch.empty(2, device=torch.device("cpu")),
    )
    cfg = _config(width)
    with patch.object(metal_jit, "_constant_scan_inputs", return_value=frozenset()):
        baseline = render_msl(explicit_row_max, args, cfg)
    msl = render_msl(explicit_row_max, args, cfg)
    assert f"required_threads_per_threadgroup({width}, 1, 1)" in msl
    assert "metal::isnan(acc)" in msl
    assert msl.count("constant float* x [[buffer(0)]]") == 1
    assert msl.replace("constant float* x", "device float* x") == baseline


def test_ragged_and_nonzero_offset_loads_keep_device_address_space() -> None:
    out = torch.empty(2, device=torch.device("cpu"))
    cfg = _config(128)
    ragged = torch.empty(2, 257, device=torch.device("cpu"))
    offset = torch.empty(513, device=torch.device("cpu"))[1:].view(2, 256)
    for x in (ragged, offset):
        msl = render_msl(explicit_row_max, (x, out), cfg)
        assert "device float* x [[buffer(0)]]" in msl
        assert "constant float* x" not in msl


def test_offset_rebind_cannot_reuse_base_pointer_shader() -> None:
    base = torch.empty(513, device=torch.device("cpu"))
    out = torch.empty(2, device=torch.device("cpu"))
    a, b = (base[:-1].view(2, 256), out), (base[1:].view(2, 256), out)
    mod, _, _ = _load(explicit_row_max, a, _config(128), module_key="constant_offset")
    kernel = next(v for v in vars(mod).values() if isinstance(v, _MetalKernel))
    # Same underlying buffers and overlap relation, different alignment fact.
    assert kernel._plan_key((128, 1, 1), a, ()) == kernel._plan_key((128, 1, 1), b, ())
    with patch.object(
        kernel, "_plan", return_value=(lambda *a, **kwargs: None, (0, 1), "")
    ) as plan:
        for args in (a, b, a):
            kernel.launch((2,), (128, 1, 1), args, ())
    assert plan.call_count == 2


_DIRECT = """
a = tl.load(x + tid[0], None)
b = tl.load(flat + tid[0], None)
tl.store(out + tid[0], a + b, None)
"""


def test_readonly_aliases_allowed_but_possible_writers_are_not() -> None:
    x = torch.empty(32, device=torch.device("cpu"))
    flat = x.view(-1)
    out = torch.empty_like(x)
    globals_ = {REPEATED_READS_GLOBAL: {"out": ("x", "flat")}}
    params = ["x", "flat", "out"]
    body = ast.parse(_DIRECT).body
    assert _constant_scan_inputs(body, params, (x, flat, out), globals_) == {
        "x",
        "flat",
    }
    assert not _constant_scan_inputs(body, params, (x, flat, x), globals_)
    with patch.object(
        metal_jit, "lane_arg_relations", return_value=((0, 2, False), (1, 2, False))
    ):
        assert not _constant_scan_inputs(body, params, (x, flat, out), globals_)


@pytest.mark.parametrize(
    "extra",
    ["opaque(x)", "tl.load(x, tid[0] == 0, other=0)", "a = x\nopaque(a)"],
)
def test_mask_helpers_and_pointer_escapes_do_not_qualify(extra: str) -> None:
    args = tuple(torch.empty(32, device=torch.device("cpu")) for _ in range(3))
    globals_ = {REPEATED_READS_GLOBAL: {"out": ("x", "flat")}}
    assert not _constant_scan_inputs(
        ast.parse(_DIRECT + extra).body, ["x", "flat", "out"], args, globals_
    )
