"""CPU checks for the visible strict max schedule (no MPS required)."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.metal import metal_jit
from helion._compiler.metal._constants import FAST_MATH_GLOBAL
from helion._compiler.metal.metal_jit import _can_replay_visible_max
from helion._compiler.metal.metal_jit import _generate_msl_kernel
from helion._compiler.metal.metal_jit import _MetalKernel
from helion._compiler.metal.msl_phases import REPEATED_READS_GLOBAL
from helion._compiler.metal.reduction import RED_SITE_GLOBAL_PREFIX
from helion._compiler.metal.reduction import TG_BUFFER_GLOBAL_PREFIX
from helion._testing import skipUnlessBackends
from helion._testing.metal import _load
from helion._testing.metal import explicit_row_max
from helion._testing.metal import render_msl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

_PARAMS = ["x", "out"]
_LAUNCH = (32, 1, 1)
_GLOBALS: dict[str, object] = {
    "_BLOCK_SIZE_0": 32,
    RED_SITE_GLOBAL_PREFIX + "site": ("site", 0, False),
    TG_BUFFER_GLOBAL_PREFIX + "scratch": ("scratch", "float", "site"),
    REPEATED_READS_GLOBAL: {"out": ("x",)},
}
_SOURCE = """
m = float(float('-inf'))
for i in tl.range(0, 64, _BLOCK_SIZE_0):
    idx = i + tid[0]
    v = static_cast(float, tl.load(x + idx, None))
    part = static_cast(float, helion_red.group_max(site, scratch, static_cast(float, v), tid, 0, 32, _TG_SIZE_X, _TG_SIZE_Y, _TG_SIZE_Z))
    m = c10.metal.max(m, part)
tl.store(out, m, None)
"""


def _args() -> tuple[torch.Tensor, torch.Tensor]:
    backing = torch.empty(65, device=torch.device("cpu"), dtype=torch.float32)
    # Use distinct byte ranges within one backing storage.
    return backing[:64], backing[64:]


def _render(src: str, args=None, globals_=None) -> str:
    return _generate_msl_kernel(
        "explicit_max",
        ast.parse(src).body,
        _PARAMS,
        _args() if args is None else args,
        _GLOBALS if globals_ is None else globals_,
        _LAUNCH,
    ).render()


def test_replay_overlap_relation_is_in_warm_shader_key():
    args = (
        torch.empty(2, 256, device=torch.device("cpu")),
        torch.empty(2, device=torch.device("cpu")),
    )
    config = helion.Config(block_sizes=[1, 32], num_threads=[1, 32], num_warps=1)
    mod, _, _ = _load(explicit_row_max, args, config, module_key="max_replay_overlap")
    kernel = next(v for v in vars(mod).values() if isinstance(v, _MetalKernel))
    assert kernel._may_replay_visible_max
    assert not kernel._lane_alias_checks
    # The legacy storage-relative key stays the same. Simulate the shared
    # classifier changing from owned/disjoint to unknown/possibly overlapping.
    with (
        patch.object(
            metal_jit, "lane_arg_relations", side_effect=[(), ((0, 1, False),), ()]
        ),
        patch.object(
            kernel, "_plan", return_value=(lambda *a, **kw: None, (0, 1), "")
        ) as plan,
    ):
        for _ in range(3):
            kernel.launch((2,), _LAUNCH, args, ())
        assert plan.call_count == 2


def test_possible_external_overlap_keeps_original_max():
    # CPU stand-in for unclassified distinct MTLBuffer handles: legacy
    # byte spans say disjoint, but the conservative classifier does not.
    with patch.object(metal_jit, "lane_arg_relations", return_value=((0, 1, False),)):
        assert not _can_prove(_SOURCE)
        body = _render(_SOURCE).split("kernel void", 1)[1]
    assert "metal::isnan(m)" not in body
    assert body.count("helion_red::group_max(") == 1


@pytest.mark.parametrize("ragged", [False, True])
def test_visible_max_replay_from_actual_codegen(ragged: bool) -> None:
    backing = torch.empty(2, 256, device=torch.device("cpu"))
    x = backing[:, :249] if ragged else backing
    args = (x, torch.empty(2, device=torch.device("cpu")))
    config = helion.Config(block_sizes=[1, 32], num_threads=[1, 32], num_warps=1)
    msl = render_msl(explicit_row_max, args, config)
    body = msl.split("kernel void", 1)[1]
    assert body.count("helion_red::group_max(") == 2
    assert body.count("for (int offset_") == 2
    assert "metal::isnan(acc)" in body


def test_replay_loads_an_input_that_may_overlap_under_its_mask() -> None:
    # A visible-max replay keys its plan on lane_arg_relations, so a masked
    # load of an input that may overlap the written output loads under its
    # mask rather than at element 0, which the output's writes may cover.
    backing = torch.empty(2, 256, device=torch.device("cpu"))
    args = (backing[:, :249], torch.empty(2, device=torch.device("cpu")))
    config = helion.Config(block_sizes=[1, 32], num_threads=[1, 32], num_warps=1)
    assert "_helion_masked(x[" in render_msl(explicit_row_max, args, config)
    with patch.object(metal_jit, "lane_arg_relations", return_value=((0, 1, False),)):
        assert "_helion_masked(x[" not in render_msl(explicit_row_max, args, config)


def test_replays_original_order_for_both_zero_signs_or_nan_before_store():
    body = _render(_SOURCE).split("kernel void", 1)[1]
    first, replay = body.split("if (((m == 0.0) || metal::isnan(m)))", 1)
    assert first.count("for (int i = 0;") == 1
    assert first.count("helion_red::group_max(") == 1
    assert first.index("helion_red::group_max(") > first.index("\n    }")
    assert replay.index("m = float((-INFINITY));") < replay.index("for (int i = 0;")
    assert replay.index("for (int i = 0;") < replay.index("helion_red::group_max(")
    assert replay.index("helion_red::group_max(") < replay.index("*(out) = m;")


@pytest.mark.parametrize("step", [0, -32, None])
def test_unknown_or_nonpositive_step_keeps_original(step):
    globals_ = dict(_GLOBALS)
    if step is None:
        globals_.pop("_BLOCK_SIZE_0")
    else:
        globals_["_BLOCK_SIZE_0"] = step
    assert not _can_prove(_SOURCE, globals_=globals_)


def _can_prove(src: str, *, globals_=None, launch=_LAUNCH, args=None) -> bool:
    body = ast.parse(src).body
    loop = next(s for s in body if isinstance(s, ast.For))
    call = next(
        n
        for n in ast.walk(loop)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "helion_red.group_max"
    )
    return _can_replay_visible_max(
        loop,
        call,
        "m",
        body,
        _PARAMS,
        _args() if args is None else args,
        _GLOBALS if globals_ is None else globals_,
        launch,
        {},
    )


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.replace("tl.range(0, 64,", "tl.range(64, 64,"),
        lambda s: s.replace("tl.range(0, 64,", "tl.range(0, limit,"),
        lambda s: s.replace("tl.store(out, m, None)", "tl.store(out, m, m > 0)"),
        lambda s: s.replace("tl.store(out, m, None)", "tl.atomic_add(out, m)"),
        lambda s: s.replace(
            "tl.load(x + idx, None)", "tl.load(x + idx, idx < 64, other=0)"
        ),
        lambda s: s.replace("    idx = i", "    shadow = shadow + 1\n    idx = i"),
    ],
    ids=[
        "empty",
        "unknown-end",
        "masked-store",
        "atomic",
        "masked-load",
        "loop-carried-effect",
    ],
)
def test_unknown_effects_or_bounds_refuse_replay(change: Callable[[str], str]):
    assert not _can_prove(change(_SOURCE))


def test_site_geometry_and_runtime_overlap_are_proved():
    assert _can_prove(_SOURCE)
    assert not _can_prove(_SOURCE, launch=(32, 2, 1))
    assert not _can_prove(
        _SOURCE,
        globals_={**_GLOBALS, RED_SITE_GLOBAL_PREFIX + "site": ("site", 1, False)},
    )
    assert not _can_prove(_SOURCE, globals_={**_GLOBALS, REPEATED_READS_GLOBAL: {}})
    x, _ = _args()
    assert not _can_prove(_SOURCE, args=(x, x[:1]))
    with pytest.raises(exc.BackendUnsupported, match="out overlaps x"):
        _render(_SOURCE, args=(x, x[:1]))


_RAGGED = (
    _SOURCE.replace("0, 64,", "0, 63,")
    .replace(
        "v = static_cast(float, tl.load(x + idx, None))",
        "mask = tid[0] < _BLOCK_SIZE_0 and idx < 63\n"
        "    v = static_cast(float, tl.load(x + idx, mask, other=0))\n"
        "    term = v if mask else static_cast(float, float('-inf'))",
    )
    .replace("static_cast(float, v), tid", "static_cast(float, term), tid")
)


@pytest.mark.parametrize("mask_alias", [False, True])
def test_canonical_ragged_max_replays_before_exposing_result(mask_alias: bool) -> None:
    src = _RAGGED
    guard = "mask"
    if mask_alias:
        src = src.replace("term = v if mask", "valid = mask\n    term = v if valid")
        guard = "valid"
    assert _can_prove(src)
    source = _render(src).split("kernel void", 1)[1]
    common, replay = source.split("if (((m == 0.0) || metal::isnan(m)))", 1)
    assert common.count("helion_red::group_max(") == 1
    assert ") && (idx < 63)" in replay
    assert f"{guard} ? v : static_cast<float>((-INFINITY))" in replay
    assert replay.index("helion_red::group_max(") < replay.index("*(out) = m;")


@pytest.mark.parametrize(
    "old,new",
    [
        ("idx < 63", "idx <= 63"),
        ("else static_cast(float, float('-inf'))", "else static_cast(float, 0)"),
        ("v if mask else", "v if not mask else"),
        ("idx = i + tid[0]", "idx = i + 2 * tid[0]"),
        ("x + idx, mask, other=0", "x + idx, mask, other=1"),
    ],
)
def test_noncanonical_ragged_masks_keep_original(old: str, new: str) -> None:
    assert not _can_prove(_RAGGED.replace(old, new))


def test_ragged_replay_requires_existing_launch_overlap_guard() -> None:
    assert not _can_prove(_RAGGED, globals_={**_GLOBALS, REPEATED_READS_GLOBAL: {}})
    with patch.object(metal_jit, "lane_arg_relations", return_value=((0, 1, False),)):
        assert not _can_prove(_RAGGED)


def test_nonidentity_floor_and_fast_math_keep_original():
    for msl in (
        _render(_SOURCE.replace("float(float('-inf'))", "float(-1.0)")),
        _render(_SOURCE, globals_={**_GLOBALS, FAST_MATH_GLOBAL: True}),
    ):
        body = msl.split("kernel void", 1)[1]
        assert "metal::isnan(m)" not in body
        assert body.count("helion_red::group_max(") == 1
        assert body.count("for (int i = 0;") == 1
