"""CPU-only proofs for changing ownership of a replicated slice epilogue."""

from __future__ import annotations

import ast
import functools
import re
import textwrap
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler.metal import metal_jit
from helion._compiler.metal.slice_epilogue import distribute_slice_epilogue
from helion._testing import skipUnlessBackends
from helion._testing.metal import msl_renderer
from helion._testing.metal import rotate_half_rows
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

_SOURCE = textwrap.dedent("""\
    base = tgid[0] * 64
    v = tl.load(x + (base + tid[0]), None)
    for slice_lane_0 in range(16):
        i = slice_lane_0
        value = tl.load(x + (base + i), None)
        s = static_cast(float, helion_red.group_sum(
            site, scratch, static_cast(float, v), tid, 0, 32,
            _TG_SIZE_X, _TG_SIZE_Y, _TG_SIZE_Z))
        inv = metal.precise.rsqrt(s / 32.0)
        result = static_cast(bfloat, value * inv)
        tl.store(out + (base + i), result, None)
        tl.store(out + (base + 16 + i), result, None)
    """)


def test_slice_owns_disjoint_store_intervals() -> None:
    before = ast.parse(_SOURCE).body
    result = distribute_slice_epilogue(before, (32, 1, 1), {"out": ("x",)})
    text = ast.unparse(ast.Module(body=result, type_ignores=[]))
    assert "range(int(tid[0]), 16, 32)" in text
    assert (
        text.index("group_sum")
        < text.index("precise.rsqrt")
        < text.index("for slice_lane")
    )
    assert text.index("for slice_lane") < text.index("static_cast(bfloat")
    assert "range(16)" in ast.unparse(
        ast.Module(body=before, type_ignores=[])
    )  # No mutation.


# Nine cases: each edit breaks a different condition of the ownership proof
# (a per-slice sum operand, a value that varies by thread, overlapping or
# strided store runs, a load of the output, a carried value, an unknown
# call, a partial-group sum, a scalar tensor's read), so none stands in for
# another.
@pytest.mark.parametrize(
    "old,new",
    [
        ("static_cast(float, v), tid", "static_cast(float, value), tid"),
        ("value * inv", "value * inv + tid[0]"),
        ("base + 16 + i", "base + 15 + i"),
        ("base + 16 + i", "base + 16 + i * 2"),
        ("x + (base + i)", "out + (base + i)"),
        ("value * inv", "value * inv + result"),
        ("rsqrt(s / 32.0)", "rsqrt(s / 32.0) + local_unknown()"),
        ("tid, 0, 32", "tid, 0, 16"),
        # A scalar tensor's read, ``idx[0]``, is a load: it stays in its
        # iteration, after the stores before it, and must be proven apart.
        (
            "value = tl.load(x + (base + i), None)",
            "k = idx[0]\n    value = tl.load(x + (base + i + k), None)",
        ),
    ],
)
def test_incomplete_slice_proofs_leave_original(old: str, new: str) -> None:
    before = ast.parse(_SOURCE.replace(old, new)).body
    assert distribute_slice_epilogue(before, (32, 1, 1), {"out": ("x",)}) is before


@pytest.mark.parametrize("offset", ["slice_lane_0 // 2", "slice_lane_0 % 8"])
def test_divided_slice_index_is_not_a_proven_store_interval(offset: str) -> None:
    before = ast.parse(_SOURCE.replace("i = slice_lane_0", f"i = {offset}")).body
    assert distribute_slice_epilogue(before, (32, 1, 1), {"out": ("x",)}) is before


def test_opaque_floor_divide_only_used_by_value_does_not_block_ownership() -> None:
    code = _SOURCE.replace(
        "result = static_cast(bfloat, value * inv)",
        "bucket = c10.metal.floor_divide(base, 2)\n"
        "    result = static_cast(bfloat, value * inv + bucket)",
    )
    before = ast.parse(code).body
    after = distribute_slice_epilogue(before, (32, 1, 1), {"out": ("x",)})
    assert after is not before
    loop = after[-1]
    assert isinstance(loop, ast.For)
    assert "c10.metal.floor_divide(base, 2)" in ast.unparse(loop)


def test_slice_needs_its_loads_proven_apart() -> None:
    before = ast.parse(_SOURCE).body
    assert distribute_slice_epilogue(before, (32, 1, 1), {}) is before
    assert distribute_slice_epilogue(before, (32, 2, 1), {"out": ("x",)}) is before


@functools.cache
def _half_rows(width: int, warps: int) -> Callable[[tuple[object, ...]], str]:
    """The MSL each call of ``rotate_half_rows`` on 5 bfloat rows renders,
    from one generation per configuration."""
    x = torch.empty(5, width, dtype=torch.bfloat16)
    config = helion.Config(block_sizes=[1], num_warps=warps, reduction_loops=[None])
    return msl_renderer(rotate_half_rows, (x, torch.empty_like(x)), config)[1]


def test_full_row_group_sum_then_parallel_slice_owners() -> None:
    x = torch.empty(5, 128, dtype=torch.bfloat16)
    shader = _half_rows(128, 4)((x, torch.empty_like(x)))
    body = shader[shader.index("kernel void") :]
    assert body.count("helion_red::group_sum(") == 1
    loop = re.search(r"for \(int slice_lane_\d+ = int\(tid\[0\]\);", body)
    assert loop is not None, body
    assert (
        body.index("helion_red::group_sum(")
        < body.index("metal::precise::rsqrt(")
        < loop.start()
    )
    assert body.count("out[") == 2


_OWNED_SLICE = re.compile(r"for \(int slice_lane_\d+ = int\(tid\[0\]\);")


def _half_row_views(width: int, offset: int) -> tuple[torch.Tensor, torch.Tensor]:
    """x and out as two storages over one host buffer, out ``offset`` bytes
    after x: distinct storage pointers, overlapping bytes if ``offset`` is
    below x's size."""
    backing = bytearray(2 * 5 * width * 2)
    x, out = (
        torch.frombuffer(backing, dtype=torch.bfloat16, count=5 * width, offset=start)
        for start in (0, offset)
    )
    return x.view(5, width), out.view(5, width)


def test_parallel_slice_keeps_the_launch_overlap_check() -> None:
    render = _half_rows(128, 4)
    x = torch.empty(5, 128, dtype=torch.bfloat16)
    with pytest.raises(exc.BackendUnsupported, match="overlaps .* in memory"):
        render((x, x))
    # Owners need the call's buffers proven apart, beyond one storage.
    for offset, owned in ((2 * 128, False), (2 * 5 * 128, True)):
        views = _half_row_views(128, offset)
        assert len({t.untyped_storage().data_ptr() for t in views}) == 2
        assert bool(_OWNED_SLICE.search(render(views))) is owned


def test_elected_writer_needs_its_target_proven_apart(monkeypatch) -> None:
    # 256-wide rows on 32 threads fold lanes beside the slices: the slice
    # stores' elected writer needs out apart from x at the call.
    render = _half_rows(256, 1)
    with pytest.raises(exc.BackendUnsupported, match="out overlaps x in memory"):
        render(_half_row_views(256, 2 * 256))
    # Nor can MPS storage the allocator does not vouch for (any, on a Torch
    # without its ownership check) prove the pair apart.
    monkeypatch.setattr(metal_jit, "lane_arg_relations", lambda args: ((0, 1, False),))
    x = torch.empty(5, 256, dtype=torch.bfloat16)
    with pytest.raises(exc.BackendUnsupported, match="out may share memory with x"):
        render((x, torch.empty_like(x)))


@pytest.mark.parametrize("width,warps", [(128, 4), (256, 8)])
def test_slice_seeds_are_additive(width: int, warps: int) -> None:
    # One SIMD group per row first, then the whole row on its own threads;
    # both widths render in the tests below.
    x = torch.empty(5, width, dtype=torch.bfloat16)
    args = (x, torch.empty_like(x))
    spec = rotate_half_rows.bind(args).config_spec
    assert spec.autotuner_heuristics == ["metal_slice_epilogue"]
    assert spec.compiler_default_config is None
    assert spec.default_config() == spec.autotune_reference_config()
    seeds = spec.compiler_seed_configs
    assert [seed.config for seed in seeds] == [
        spec.autotune_reference_config().config
        | {"block_sizes": [1], "num_warps": w, "reduction_loops": [None]}
        for w in (1, warps)
    ]


@pytest.mark.parametrize("warps", [1, 2, 4, 8])
def test_rows_wider_than_the_threadgroup_own_their_slices(warps: int) -> None:
    # 256-wide rows on 32-128 threads: each thread folds its lanes into the
    # sum's operand, and the replicated slice stores carry an elected
    # writer; both still yield one sum before the loop and thread owners,
    # as 256 threads, a lane each, do.
    x = torch.empty(5, 256, dtype=torch.bfloat16)
    shader = _half_rows(256, warps)((x, torch.empty_like(x)))
    body = shader[shader.index("kernel void") :]
    threads = 32 * warps
    loop = re.search(
        rf"for \(int slice_lane_\d+ = int\(tid\[0\]\); slice_lane_\d+ < 128; "
        rf"slice_lane_\d+ \+= {threads}\)",
        body,
    )
    assert loop is not None, body
    assert body.count("helion_red::group_sum(") == 1
    assert body.index("helion_red::group_sum(") < loop.start()
    assert "tid[0] == 0" not in body


@helion.kernel(backend="metal", static_shapes=True)
def row_sum_without_slice_epilogue(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        out[row] = x[row, :].to(torch.float32).sum(-1)


def test_no_slice_seed_for_plain_row_sum() -> None:
    x = torch.empty(5, 256, dtype=torch.bfloat16)
    bound = row_sum_without_slice_epilogue.bind((x, torch.empty(5)))
    assert "metal_slice_epilogue" not in bound.config_spec.autotuner_heuristics
