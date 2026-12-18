"""Dist-MoE's two NVFP4 projections bind to the native block-scaled contraction
with the GB300 configurations recorded in their note."""

from __future__ import annotations

import math
from pathlib import Path
import re
from unittest.mock import patch

from benchmarks.cute.dist_moe import nvfp4_projections
import pytest

import helion
from helion._compiler.cute.block_scaled_config import valid_gate_clamp
from helion._compiler.cute.target_facts import GB300
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion._testing.cute_dense_tcgen05 import sole_block_scaled_plan

pytestmark = pytest.mark.cpu_only


def _recorded_config(role: str) -> helion.Config:
    """``w13`` or ``w2`` of the note's historical configurations."""
    note = Path(nvfp4_projections.__file__).with_suffix(".md").read_text()
    (block,) = re.findall(r"```python\n(shared = dict\(.*?)```", note, re.DOTALL)
    scope: dict[str, dict[str, object]] = {}
    exec(block, scope)
    return helion.Config.from_dict(scope[role])


def _render(
    role: str,
    *,
    clamped: bool = True,
    coefficients: tuple[object, object] | None = None,
) -> tuple[dict[str, object], str]:
    kernel = (
        nvfp4_projections._nvfp4_g8_batched_gate
        if role == "w13"
        else nvfp4_projections._nvfp4_batched_peer_rows
    )
    args = list(nvfp4_projections.projection_inputs(role, "cpu"))
    if role == "w13" and not clamped:
        args[-2:] = [None, None]
    if coefficients is not None:
        args[-2:] = coefficients
    with cpu_render_target(
        GB300,
        matmul_num_sm=152,
        mma_support=default_cute_mma_support(),
        fake_device_sm_count=152,
        reduction_smem_budget_bytes=232448,
    ):
        bound = kernel.bind(kernel.normalize_args(*args))
        source = bound.to_code(_recorded_config(role))
    return sole_block_scaled_plan(source), source


@pytest.mark.parametrize("clamped", [True, False])
def test_w13_is_a_gated_two_accumulator_batched_contraction(clamped: bool) -> None:
    plan, source = _render("w13", clamped=clamped)
    expected = {
        "m": 2048,
        "n": 6144,
        "k": 3584,
        "bn": 128,
        "bk": 256,
        "stages": 6,
        "cluster_m": 2,
        "persistent": True,
        # ``cute_scaled_persistent="shared"``: the four experts share the SMs.
        "num_sm": 38,
        "prepare": "fused",
        "fused": {"lhs": ("direct", 1792), "rhs": ("direct", 1792)},
        "block_scaled_batch_size": 4,
        "accumulator_stages": 2,
        "gated_columns": 8,
        "gated_lane_pairs": True,
        "reuse_row_scale": True,
        "epilogue_n": 64,
        "row_prefix_indices": (1, 0),
    }
    assert {key: plan.get(key) for key in expected} == expected
    assert plan.get("gated_clamp") == ((1.702, 7.0) if clamped else None)
    assert plan.get("gated_clamp_propagates_nan", False) is clamped
    assert "row_placement_slots" not in plan
    assert "(196608,)" in source and "block=(192, 1, 1)" in source
    # The gate divides: the launch asks for IEEE division.
    assert "cute_compile_options='nvvm-options=-prec-div=1'" in source


def test_w13_wrapper_hands_the_gate_only_coefficients_it_matches() -> None:
    """W13 has no generic lowering, so its wrapper converts the clamp
    coefficients to floats and refuses those the paired-column gate would
    not match, instead of failing at compile time."""
    args = nvfp4_projections.projection_inputs("w13", "cpu")[:-2]
    low, high = 2.0**-149, float.fromhex("0x1.fffffep127")
    with patch.object(nvfp4_projections, "_nvfp4_g8_batched_gate") as kernel:
        for alpha, limit in ((2, 7), (low, high), (1.702, 7.0)):
            nvfp4_projections.w13(*args, alpha, limit)
            passed = kernel.call_args.args[-2:]
            assert passed == (alpha, limit) and valid_gate_clamp(passed)
        nvfp4_projections.w13(*args)
        assert kernel.call_args.args[-2:] == (None, None)
        calls = kernel.call_count
        for alpha, limit in (
            (math.nextafter(low, 0.0), 7.0),
            (1.702, math.nextafter(high, math.inf)),
            (0, 7.0),
            (-1.0, 7.0),
            (float("nan"), 7.0),
            (1.702, float("inf")),
            (True, 7.0),
            (1.702, None),
            (None, 7.0),
        ):
            with pytest.raises(ValueError, match="FP32"):
                nvfp4_projections.w13(*args, alpha, limit)
        assert kernel.call_count == calls
    # What the wrapper makes of two integers lowers to the clamped gate; the
    # integers themselves do not (the gate matches float constants only).
    plan, _ = _render("w13", coefficients=(2.0, 7.0))
    assert plan["gated_clamp"] == (2.0, 7.0)
    with pytest.raises(helion.exc.InvalidConfig, match="paired-column gate"):
        _render("w13", coefficients=(2, 7))


def test_w2_places_rows_in_two_routed_destinations() -> None:
    plan, source = _render("w2")
    expected = {
        "m": 2048,
        "n": 3584,
        "k": 3072,
        "bn": 256,
        "bk": 256,
        "stages": 5,
        "cluster_m": 2,
        "persistent": True,
        "num_sm": 38,
        "prepare": "fused",
        "fused": {"lhs": ("direct", 1536), "rhs": ("direct", 1536)},
        "block_scaled_batch_size": 4,
        "row_placement_slots": 2048,
        "warp_route": True,
        "epilogue_n": 64,
        "row_prefix_indices": (1, 0),
    }
    assert {key: plan.get(key) for key in expected} == expected
    assert "accumulator_stages" not in plan and "gated_columns" not in plan
    assert "(114688,)" in source and "block=(192, 1, 1)" in source
    assert "cute_compile_options" not in source
