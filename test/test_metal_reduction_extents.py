from __future__ import annotations

import ast
from dataclasses import dataclass
import logging
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler.metal.backend import MetalBackend
from helion._compiler.metal.backend import _lane_floor
from helion._compiler.metal.lane_fold import unroll_lane_folds
from helion._compiler.metal.mpp_matmul import _jam_lane_loop
from helion._compiler.metal.mpp_matmul import names_read
from helion._compiler.metal.multi_root import guard_surplus_stores
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.metal import folded_rms_rotary
from helion._testing.metal import render_code_and_msl
from helion._testing.metal import render_msl
from helion._testing.metal import row_sums_and_positives
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@pytest.fixture(autouse=True)
def _no_cuda_work() -> Iterator[None]:
    with forbid_cuda_work():
        yield


@pytest.mark.parametrize("width", [128, 256])
def test_persistent_fold_beside_half_row_slices(width: int) -> None:
    heads = 2048 // width
    x = torch.empty(33, heads, width, dtype=torch.bfloat16)
    angle = torch.empty(33, width, dtype=x.dtype)
    config = helion.Config(block_sizes=[32, heads], num_warps=4)
    code, msl = render_code_and_msl(folded_rms_rotary, (x, angle), config)
    # Only the contracted axis requests a jam. The epilogue's own slice
    # stays a loop; its stores have one writer across the reduction threads.
    assert code.count("_metal_lane_fold('sum'") == 1
    assert "__lane1" in msl
    assert re.search(
        rf"for \(int slice_lane_\d+ = 0; slice_lane_\d+ < {width // 2};", msl
    )
    assert msl.count("tid[0] == 0") == 2
    # The elected writer's out is the kernel's own allocation, proven apart
    # from x and angle: no launch check, so no Torch refuses the call.
    assert "_METAL_LANE_ALIAS_CHECKS_" not in code


@pytest.mark.parametrize("width", [128, 256])
def test_persistent_fold_refuses_overlapping_full_and_half_stores(width: int) -> None:
    @helion.kernel(backend="metal", static_shapes=True)
    def overlap(x: torch.Tensor) -> torch.Tensor:
        half = hl.specialize(x.size(-1)) // 2
        y, h, _ = x.shape
        out = torch.empty_like(x)
        for ty, th in hl.tile([y, h]):
            row = x[ty, th, :].float()
            r = row.sum(-1, keepdim=True)
            out[ty, th, :] = (row + r).to(x.dtype)
            out[ty, th, :half] = (x[ty, th, :half].float() + r + 1).to(x.dtype)
        return out

    heads = 2048 // width
    bound = cpu_bind(overlap, (torch.empty(33, heads, width, dtype=torch.bfloat16),))
    # The shared lane placement already rejects this exact full/half shape.
    with pytest.raises(exc.BackendUnsupported, match="lane-invariant store to out"):
        bound.to_code(helion.Config(block_sizes=[32, heads], num_warps=4))


def test_persistent_fold_checks_overlapping_stores_after_lane_placement() -> None:
    # At the ownership layer, ignore whether the grid's lane placement would
    # independently refuse this schedule. The first store varies over tid;
    # every reduction replica used to write the second store's addresses.
    body = ast.parse("""
for row in range(4):
    r = helion_red.group_sum(site, scratch, tid[0], tid, 0, 64, 64, 1, 1)
    tl.store(out + row * 64 + tid[0], r, None)
    for slice_lane in range(32):
        tl.store(out + row * 64 + slice_lane, r + 1, None)
""").body
    frame = (64, 1, 1)
    with pytest.raises(exc.BackendUnsupported, match="overlapping stores to out"):
        guard_surplus_stores(
            [body], [frame], [frame], body, {}, prove_store_owners=True
        )


@pytest.mark.parametrize("rhs", ["r + tid[0]", "r + tl.load(out, None, other=0)"])
def test_persistent_fold_refuses_store_without_an_owner(rhs: str) -> None:
    # Replicas may neither store different values nor rely on each other
    # writing a tensor before reading it. The collective itself is uniform.
    body = ast.parse(
        f"r = helion_red.group_sum(site, scratch, tid[0], tid, 0, 16, 16, 1, 1)\n"
        f"tl.store(out, {rhs}, None)"
    ).body
    frame = (16, 1, 1)
    with pytest.raises(
        exc.BackendUnsupported, match="replicated store has no provable owner"
    ):
        guard_surplus_stores(
            [body], [frame], [frame], body, {}, prove_store_owners=True
        )


@pytest.mark.parametrize("block_size", [16, 32])
def test_configured_free_reduction_reaches_free_axis_refusal(block_size: int) -> None:
    @helion.kernel(backend="metal", static_shapes=True)
    def free_reduce(x: torch.Tensor) -> torch.Tensor:
        m, n = x.shape
        out = torch.zeros([m], dtype=x.dtype, device=x.device)
        bn = hl.register_block_size(16, 32)
        for g in hl.grid(m):
            cols = hl.arange(bn)
            out[g] = hl.load(x, [g, cols], extra_mask=cols < n).sum(0)
        return out

    bound = cpu_bind(free_reduce, (torch.randn(64, 64),))
    with pytest.raises(exc.BackendUnsupported, match="kernel has a reduction"):
        bound.to_code(helion.Config(block_sizes=[block_size]))


@pytest.mark.parametrize(
    ("extent", "static", "index_type"),
    [(2**32 + 1, True, "long"), (1024, False, "long"), (1024, True, "uint")],
)
def test_wide_rolled_argreduction(extent: int, static: bool, index_type: str) -> None:
    @helion.kernel(backend="metal", static_shapes=static, index_dtype=torch.int64)
    def row_extrema(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = torch.empty([x.size(0)], dtype=torch.int64, device=x.device)
        low = torch.empty_like(out)
        for rows in hl.tile(x.size(0)):
            out[rows] = x[rows, :].argmax(-1)
            low[rows] = x[rows, :].argmin(-1)
        return out, low

    # A winning position in the last chunk must survive the collective,
    # including when a dynamic binding serves both short and long rows.
    x = torch.empty(1, 1).expand(1, extent)
    config = helion.Config(block_sizes=[1], reduction_loops=[128])
    msl = render_msl(row_extrema, (x,), config)
    body = msl[msl.index("kernel void") :]
    assert body.count(f"threadgroup {index_type} _red_scratch") == 2
    for op in ("argmax", "argmin"):
        assert f"static_cast<{index_type}>({op}_acc_index)" in body
    if index_type == "long":
        # The 64-bit SIMD fallback lives in the headers.
        assert "#include <c10/metal/reduction_utils.h>" in msl


def test_runtime_persistent_reduction_remains_refused() -> None:
    @helion.kernel(backend="metal", static_shapes=False)
    def row_sum(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
        for rows in hl.tile(x.size(0)):
            out[rows] = x[rows, :].sum(-1)
        return out

    bound = cpu_bind(row_sum, (torch.randn(8, 256),))
    with pytest.raises(exc.BackendUnsupported, match="dimension of runtime extent"):
        bound.to_code(helion.Config(block_sizes=[1], reduction_loops=[None]))


def test_specialized_persistent_reduction_still_renders() -> None:
    @helion.kernel(backend="metal", static_shapes=False)
    def row_sum(x: torch.Tensor) -> torch.Tensor:
        hl.specialize(x.size(1))
        out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
        for rows in hl.tile(x.size(0)):
            out[rows] = x[rows, :].sum(-1)
        return out

    bound = cpu_bind(row_sum, (torch.randn(8, 256),))
    code = bound.to_code(
        helion.Config(block_sizes=[1], num_warps=4, reduction_loops=[None])
    )
    assert "_block_dims=(128, 1, 1)" in code
    assert "in range(2)" in code


def test_override_of_none_keeps_a_wide_row_in_folded_lanes() -> None:
    # autotune_config_overrides={"reduction_loops": [None]} keeps a row of
    # 1536, past the 1024 threads of a threadgroup, persistent: its threads
    # walk the row in a lane loop the sum folds
    # (``MetalBackend.walks_wide_persistent_reductions``).  Without the
    # override the thread budget rolls it into chunks.
    def row_sum(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
        for rows in hl.tile(x.size(0)):
            out[rows] = x[rows, :].sum(-1)
        return out

    codes = []
    for overrides in ({}, {"reduction_loops": [None]}):
        kernel = helion.kernel(
            row_sum,
            backend="metal",
            static_shapes=True,
            autotune_config_overrides=overrides,
        )
        bound = cpu_bind(kernel, (torch.randn(16, 1536),))
        codes.append(bound.to_code(bound.config_spec.default_config()))
    rolled, laned = codes
    assert "roffset" in rolled
    assert "slice_lane" not in rolled
    assert "roffset" not in laned
    match = re.search(r"for (slice_lane_\d+) in range\((\d+)\)", laned)
    assert match is not None
    span = re.search(rf"{match.group(1)} \* (\d+)", laned)
    assert span is not None
    assert int(match.group(2)) * int(span.group(1)) >= 1536
    assert "_metal_lane_fold('sum'" in laned


def test_override_of_none_rolls_a_row_of_runtime_extent(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Metal fixes a persistent row's threads and lanes at codegen, so it
    # refuses a row of runtime extent (static_shapes=False), which compiled
    # rolled.  The default config, which keeps the override's None, renders
    # rolled as without the override, with one warning.
    def row_sum(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
        for rows in hl.tile(x.size(0)):
            out[rows] = x[rows, :].sum(-1)
        return out

    codes = []
    for overrides in ({}, {"reduction_loops": [None]}):
        kernel = helion.kernel(
            row_sum,
            backend="metal",
            static_shapes=False,
            autotune_config_overrides=overrides,
        )
        bound = cpu_bind(kernel, (torch.randn(16, 1536),))
        default = bound.config_spec.default_config()
        with caplog.at_level(logging.WARNING, logger="helion.autotuner.config_spec"):
            codes.append(bound.to_code(default))
    assert default.reduction_loops == [None]
    assert codes[0] == codes[1]
    (message,) = [
        record.getMessage()
        for record in caplog.records
        if "autotune_config_overrides" in record.getMessage()
    ]
    assert "a ':' dimension of runtime extent" in message


@helion.kernel(backend="metal", static_shapes=True)
def _configured_broadcast_sum(x: torch.Tensor) -> torch.Tensor:
    bn = hl.register_block_size(16, 32768)
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for g in hl.grid(x.size(0)):
        values = hl.zeros([bn], dtype=x.dtype) + x[g, 0]
        out[g] = values.sum(0)
    return out


@pytest.mark.parametrize(
    "block_size, floor, reserved", [(16, 1, 2), (256, 4, 32), (16384, 256, 256)]
)
def test_configured_reduction_budgets_use_selected_extent(
    block_size: int, floor: int, reserved: int
) -> None:
    bound = cpu_bind(_configured_broadcast_sum, (torch.ones(2, 1),))
    config = helion.Config(block_sizes=[block_size], num_warps=4)
    bound.config_spec.normalize(config)
    with bound.env, bound.host_function:
        assert _lane_floor(config, bound.host_function.device_ir) == floor
        backend = bound.env.backend
        assert isinstance(backend, MetalBackend)
        assert (
            backend._reserved_reduction_threads(
                config, combined=True, device_ir=bound.host_function.device_ir
            )
            == reserved
        )


@pytest.mark.parametrize("block_size", [16, 256, 16384])
def test_configured_broadcast_reduction_folds_lanes(block_size: int) -> None:
    x = torch.tensor([[1.25], [-2.5]])
    bound = cpu_bind(_configured_broadcast_sum, (x,))
    code = bound.to_code(helion.Config(block_sizes=[block_size], num_warps=4))
    torch.testing.assert_close(_broadcast_model(code, x), x[:, 0] * block_size)
    assert ("_metal_lane_fold(" in code) == (block_size > 128)


@dataclass
class _Pointer:
    tensor: torch.Tensor
    offset: int | torch.Tensor = 0

    def __add__(self, offset: int | torch.Tensor) -> _Pointer:
        return _Pointer(self.tensor, self.offset + offset)


def _broadcast_model(code: str, x: torch.Tensor) -> torch.Tensor:
    """Evaluate this scalar-broadcast device IR on CPU, including its lane jam.

    Loads/stores keep their emitted indices. The collective sums the modeled
    threads; it never knows the authored reduction extent, so a missing lane
    fold produces the same truncated multiple as the generated Metal code.
    """
    tree = ast.parse(code)
    device = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.decorator_list
    )
    launch = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_launcher"
    )
    block_dims = ast.literal_eval(
        next(kw.value for kw in launch.keywords if kw.arg == "_block_dims")
    )
    threads = block_dims[0]
    device.decorator_list = []
    device.body = unroll_lane_folds(device.body, names_read)

    def load(pointer: _Pointer, mask: object) -> torch.Tensor:
        return pointer.tensor.flatten()[pointer.offset]

    def store(pointer: _Pointer, value: torch.Tensor, mask: object) -> None:
        pointer.tensor.flatten()[pointer.offset] = value

    def group_sum(
        site: object,
        scratch: object,
        value: torch.Tensor,
        tid: object,
        axis: int,
        span: int,
        tx: int,
        ty: int,
        tz: int,
    ) -> torch.Tensor:
        assert axis == 0 and span == threads
        return value.expand(threads).sum()

    namespace = {
        "tl": SimpleNamespace(load=load, store=store),
        "helion_red": SimpleNamespace(group_sum=group_sum),
        "static_cast": lambda dtype, value: torch.as_tensor(value, dtype=torch.float32),
        "tid": (torch.arange(threads), 0, 0),
        "_BLOCK_SIZE_1": 1,
        "_TG_SIZE_X": threads,
        "_TG_SIZE_Y": 1,
        "_TG_SIZE_Z": 1,
        "_red_site": None,
        "_red_scratch": None,
    }
    module = ast.fix_missing_locations(ast.Module(body=[device], type_ignores=[]))
    exec(compile(module, "<metal-broadcast-model>", "exec"), namespace)
    out = torch.empty(x.size(0))
    for row in range(x.size(0)):
        namespace["tgid"] = (row, 0, 0)
        namespace[device.name](_Pointer(x), _Pointer(out))
    return out


@helion.kernel(backend="metal", static_shapes=True)
def grid_lane_argmax(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m], dtype=torch.int64, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[1, None]):
        out[tile_m] = torch.argmax(x[tile_m, tile_n], -1)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def grid_lane_sum_in_branch(x: torch.Tensor, flag: int) -> torch.Tensor:
    m, n = x.size()
    out = torch.zeros([m], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[1, None]):
        if flag > 0:
            out[tile_m] = x[tile_m, tile_n].sum(-1)
    return out


@pytest.mark.parametrize(
    ("kernel", "args", "op"),
    [
        (grid_lane_argmax, (), "argmax"),
        (grid_lane_sum_in_branch, (1,), "sum"),
    ],
    ids=["argmax", "sum_in_branch"],
)
def test_grid_lane_loop_reduction_rejected(
    kernel: helion.Kernel, args: tuple[object, ...], op: str
) -> None:
    """A root tile's lane loop is split around its reductions
    (``GridLaneSplit``) except where no split applies: argmax has no lane
    fold, and a reduction in a branch is not a top-level statement of the
    lane loop."""
    bound = cpu_bind(kernel, (torch.randn(4, 64), *args))
    with pytest.raises(
        exc.BackendUnsupported,
        match=re.escape(f"{op} reduction over an axis strided by a tile lane loop"),
    ):
        bound.to_code(helion.Config(block_sizes=[64], num_threads=[16]))


@helion.kernel(backend="metal", static_shapes=True)
def row_sums_where_positive(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """A K loop's row sums under an if on a per-element predicate."""
    m, k = x.size()
    out = torch.zeros([m], dtype=torch.float32, device=x.device)
    for _g in hl.grid(1):
        for tile_m in hl.tile(m):
            acc = hl.zeros([tile_m], dtype=torch.float32)
            if c[tile_m] > 0:
                for tile_k in hl.tile(k):
                    acc = acc + x[tile_m, tile_k].sum(1)
            out[tile_m] = acc
    return out


def test_collective_under_a_per_element_predicate_rejected() -> None:
    """A reduction whose block spans threads combines through a threadgroup
    collective, whose barriers every thread must reach; under an if on a
    predicate over M with M's rows on threads, some threads skip them, so
    it is refused.  With K on one thread it combines in registers, and with
    M's rows on one thread's lanes every thread tests the same element, so
    both lower."""
    bound = cpu_bind(row_sums_where_positive, (torch.randn(16, 64), torch.randn(16)))
    with pytest.raises(
        exc.BackendUnsupported,
        match=re.escape("a reduction across threads (a threadgroup collective) under"),
    ):
        bound.to_code(helion.Config(block_sizes=[16, 64], num_threads=[16, 64]))
    for num_threads in ([16, 1], [1, 64]):
        bound.to_code(helion.Config(block_sizes=[16, 64], num_threads=num_threads))


@helion.kernel(backend="metal")
def row_sum_where(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """A row sum over a ':' dim under an if on a per-row predicate."""
    m, _ = x.size()
    out = torch.zeros([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        value = hl.zeros([tile_m], dtype=torch.float32)
        if c[tile_m] > 0:
            value = x[tile_m, :].sum(1)
        out[tile_m] = value
    return out


@helion.kernel(backend="metal")
def row_sum_if(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    """A row sum over a ':' dim under an if on a scalar predicate."""
    m, _ = x.size()
    out = torch.zeros([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        value = hl.zeros([tile_m], dtype=torch.float32)
        if flag[0] > 0:
            value = x[tile_m, :].sum(1)
        out[tile_m] = value
    return out


def test_rolled_reduction_under_an_if_rejected() -> None:
    """Metal refuses a rolled reduction under an if, including when
    the branch owns the sweep. The lanes or threads participating in
    the collective may diverge. Cover per-row predicates (M on threads,
    on one thread's lanes, or one row) and a scalar predicate, which
    the persistent form lowers."""
    match = re.escape("a rolled reduction (reduction_loops) under an if")
    x = torch.randn(16, 256)
    per_row = cpu_bind(row_sum_where, (x, torch.randn(16)))
    scalar = cpu_bind(row_sum_if, (x, torch.randn(1)))
    for bound, config in (
        (per_row, helion.Config(block_sizes=[16], reduction_loops=[64])),
        (
            per_row,
            helion.Config(block_sizes=[16], reduction_loops=[64], num_threads=[1]),
        ),
        (per_row, helion.Config(block_sizes=[1], reduction_loops=[64])),
        (scalar, helion.Config(block_sizes=[16], reduction_loops=[64])),
    ):
        with pytest.raises(exc.BackendUnsupported, match=match):
            bound.to_code(config)
    scalar.to_code(helion.Config(block_sizes=[16], reduction_loops=[None]))


def test_lane_fold_beside_a_lane_dependent_if_rejected() -> None:
    """A row walked in lanes (1024 elements on 32 threads) sums through a
    jam of its lane loop, which can't copy an if on the row's elements per
    lane: refused, rather than an internal assertion."""
    x = torch.empty(15, 1024, dtype=torch.float16)
    config = helion.Config(block_sizes=[4], num_warps=4)
    with pytest.raises(
        exc.BackendUnsupported, match="has control flow on a lane-dependent value"
    ):
        render_msl(row_sums_and_positives, (x, torch.empty_like(x)), config)


def test_lane_loops_the_jam_cant_copy_rejected() -> None:
    """The jam copies each lane-dependent statement per lane: a ``while``
    that reads a lane-dependent value in a folded lane loop, and an ``if``
    on one in a lane loop around an MPP op, are refused."""
    body = ast.parse(
        "for slice_lane_0 in range(2):\n"
        "    v = tl.load(x + slice_lane_0)\n"
        "    while v:\n"
        "        v = v - 1\n"
        "    s = _metal_lane_fold('sum', v, slice_lane_0, 'float')\n"
    ).body
    with pytest.raises(exc.BackendUnsupported, match=r"\(while v:\)"):
        unroll_lane_folds(body, names_read)
    (loop,) = ast.parse(
        "for lane_0 in range(2):\n"
        "    v = tl.load(x + lane_0)\n"
        "    if v:\n"
        "        tl.store(x + lane_0, v)\n"
    ).body
    assert isinstance(loop, ast.For)
    with pytest.raises(exc.BackendUnsupported, match=r"lane-dependent value \(v\)"):
        _jam_lane_loop(loop, set())
