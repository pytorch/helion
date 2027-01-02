from __future__ import annotations

import ast
import json
import operator
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import helion
from helion import exc
from helion._compiler.compile_environment import BlockSizeInfo
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.compile_environment import LoopSpecBlockSizeSource
from helion._compiler.device_function import DeviceFunction
from helion._compiler.device_ir import ReductionLoopGraphInfo
from helion._compiler.metal.backend import MetalBackend
from helion._compiler.reduction_strategy import PersistentReductionStrategy
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.max_min_dim_kernels import mean_decomposed_through_max
from helion._testing.triton_codegen import compile_ttgir
from helion._testing.triton_codegen import compiles_for_nvidia
from helion._testing.triton_codegen import interpret_triton_selection
from helion.autotuner.config_fragment import IntegerFragment
from helion.autotuner.config_spec import BlockSizeSpec
from helion.autotuner.config_spec import ConfigSpec
from helion.exc import ReductionOnNonTile
import helion.language as hl
from helion.runtime.kernel import _overlaps_itself
from helion.runtime.settings import _get_backend

pytestmark = pytest.mark.cpu_only

# Settings for kernels these tests only bind, on CPU under any HELION_BACKEND,
# to see which block sizes become reductions. Pallas refuses
# debug_dtype_asserts (it emits Triton checks), which the dtype-asserts CI job
# turns on through HELION_DEBUG_DTYPE_ASSERTS, so it is pinned off.
_BIND_ONLY: dict[str, Any] = {
    "static_shapes": True,
    "ref_mode": helion.RefMode.OFF,
    "debug_dtype_asserts": False,
}

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from helion._compiler.backend import Backend


class _ThreadLevel64Backend(MetalBackend):
    # A thread-level backend whose reductions use at most 64 threads (one AMD
    # wavefront); stands in for FlyDSL's thread cap only, so this test does not
    # import FlyDSL (test_flydsl_launcher.py pins the cap to the real backend).
    @property
    def name(self) -> str:
        return "_test_thread_level_64"

    def max_reduction_threads(self) -> int | None:
        return 64


@pytest.mark.parametrize(
    ("backend_type", "max_threads"),
    [(MetalBackend, 1024), (_ThreadLevel64Backend, 64)],
)
@pytest.mark.parametrize("tile_size", [4, 8, 16])
@pytest.mark.parametrize("graph_reduction", [False, True])
def test_merged_reduction_preserves_backend_thread_coverage(
    backend_type: type[Backend],
    max_threads: int,
    tile_size: int,
    graph_reduction: bool,
) -> None:
    # Exercise the real backend hooks without requiring Metal or ROCm devices.
    # Small merged reductions must not acquire CuTe lanes; larger reductions
    # must retain their backend's thread count instead of being capped at 32.
    backend = backend_type()
    shape_env = ShapeEnv()
    first_var = shape_env.create_unbacked_symint()
    second_var = shape_env.create_unbacked_symint()
    first, second = first_var.node.expr, second_var.node.expr
    block_ids = {first: 1, second: 2}
    config = helion.Config(block_sizes=[tile_size, tile_size])
    config_spec = ConfigSpec(
        backend=backend, device=torch.device("cpu"), target_device_capability=None
    )
    # The trace hint differs from every selected size, so only actual config
    # resolution can produce the expected thread coverage below.
    config_spec.block_sizes.extend(
        BlockSizeSpec(block_id=block_id, size_hint=64) for block_id in (1, 2)
    )
    tile_infos = [
        BlockSizeInfo(
            block_id=block_id,
            size=64,
            var=var,
            reduction=False,
            block_size_source=LoopSpecBlockSizeSource(),
        )
        for block_id, var in ((1, first_var), (2, second_var))
    ]
    env = SimpleNamespace(
        backend=backend,
        block_sizes=[SimpleNamespace(numel=first * second), *tile_infos],
        config_spec=config_spec,
        specialize_expr=lambda expr: expr,
        shape_env=shape_env,
        get_block_id=block_ids.get,
        known_equal=operator.eq,
    )
    graph = Mock(spec=ReductionLoopGraphInfo, block_ids=[0])
    fn = Mock(
        spec=DeviceFunction,
        config=config,
        block_size_var_cache={},
        tile_strategy=None,
        codegen=SimpleNamespace(codegen_graphs=[graph] if graph_reduction else []),
        new_var=Mock(side_effect=lambda name, **kwargs: name),
    )
    with (
        patch.object(CompileEnvironment, "current", return_value=env),
        patch(
            "helion._compiler.device_function.find_block_size_symbols",
            return_value=(block_ids, set()),
        ),
    ):
        strategy = PersistentReductionStrategy(fn, 0)

    expected_threads = min(tile_size**2, max_threads)
    assert strategy._reduction_thread_count() == expected_threads
    assert strategy._synthetic_cute_lane_var is None


def test_split_k_barrier_binds_on_pallas() -> None:
    # The full slice over the hl.register_tunable-sized split dim needs a
    # reduction dim even though Pallas does not pad factory tensors.
    kernel = helion.kernel(
        import_example("split_k_barrier").split_k_matmul.fn,
        backend="pallas",
        **_BIND_ONLY,
    )
    bound = kernel.bind((torch.randn(150, 200), torch.randn(200, 6)))
    assert any(info.reduction for info in bound.env.block_sizes)


@pytest.mark.parametrize("backend", ["pallas", "triton"])
def test_reduction_over_runtime_extent_is_rejected(backend: str) -> None:
    @helion.kernel(backend=backend, **_BIND_ONLY)
    def kernel(x: torch.Tensor, extent: int) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            values = hl.full([tile, extent], 1.0, x.dtype)
            out[tile] = values.sum(-1)
        return out

    with pytest.raises(ReductionOnNonTile):
        kernel.bind((torch.randn(17), 32))


@pytest.mark.parametrize("dim", [0, -1])
def test_gather_rejects_a_scalar_source(dim: int) -> None:
    @helion.kernel(**_BIND_ONLY)
    def kernel(x: torch.Tensor, ids: torch.Tensor, dim: hl.constexpr) -> torch.Tensor:
        out = torch.empty_like(x)
        for _ in hl.grid(1):
            out[0] = torch.gather(x[0], dim, ids[0])
        return out

    with (
        cpu_render_target(),
        pytest.raises(
            exc.BackendUnsupported, match="torch.gather with a scalar source"
        ),
    ):
        cpu_bind(kernel, (torch.tensor([7.0]), torch.tensor([0]), dim))


def _selection_beside_row_sum() -> helion.Kernel:
    @helion.kernel(**_BIND_ONLY)
    def kernel(x: torch.Tensor, y: torch.Tensor, op: hl.constexpr) -> torch.Tensor:
        out = torch.empty_like(x)
        sums = torch.empty([y.size(0)], dtype=y.dtype, device=y.device)
        for i in hl.grid(x.size(0)):
            if op == "topk":
                values, _ = torch.topk(x[i], 1)
            elif op == "sort":
                values, _ = torch.sort(x[i])
            else:
                values, _ = torch.sort(x[i], stable=True)
            out[i] = values
            sums[i] = y[i, :].sum(-1)
        return out

    return kernel


@pytest.mark.parametrize(
    "op",
    [
        "topk",
        "sort",
        # CuTe takes a stable sort as a selection (``sort_lowering``).
        pytest.param("stable_sort", marks=skipUnlessBackends(["cute"])),
    ],
)
def test_selection_rejects_a_0dim_source(op: str) -> None:
    """A selection of a 0-dim value is refused with the reason, not an
    IndexError in loop pinning or reduction rolling."""
    with (
        cpu_render_target(),
        pytest.raises(exc.BackendUnsupported, match="of a 0-dim value"),
    ):
        cpu_bind(_selection_beside_row_sum(), (torch.randn(4), torch.randn(4, 64), op))


@skipUnlessBackends(["triton", "metal"])
def test_inductor_stable_sort_of_a_0dim_value_rolls() -> None:
    """Inductor's stable sort of a 0-dim value (the value itself, at index
    0) compiles beside a row reduction rolled in chunks of 16."""
    with cpu_render_target():
        bound = cpu_bind(
            _selection_beside_row_sum(),
            (torch.randn(4), torch.randn(4, 64), "stable_sort"),
        )
        config = bound.config_spec.default_config()
        config.config["reduction_loops"] = [16]
        code = bound.to_code(config)
    # The row sum rolls: a loop over the 64 columns in chunks of 16.
    assert re.search(r"for roffset_\d+ in tl\.range\(0, 64, ", code), code


def test_pallas_block_size_slice_keeps_its_extent() -> None:
    # Guards the scope of the tunable-extent fix: only tunable extents take
    # a reduction dim on Pallas; a full slice of a block-size-sized buffer
    # keeps its extent as before.
    @helion.kernel(backend="pallas", **_BIND_ONLY)
    def kernel(x: torch.Tensor) -> torch.Tensor:
        m, n = x.size()
        bm = hl.register_block_size(m)
        scratch = torch.zeros([bm, n], dtype=x.dtype, device=x.device)
        out = torch.empty_like(x)
        for tile in hl.tile(m, block_size=bm):
            out[tile, :] = x[tile, :] + scratch[:, :]
        return out

    bound = kernel.bind((torch.randn(32, 16),))
    assert not any(info.reduction for info in bound.env.block_sizes)


def _add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The combine function of a sum for ``hl.reduce``."""
    return a + b


def _flat_tile_row_ops(
    x: torch.Tensor, index: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    a, b, _c = x.shape
    sums = torch.empty([a, b], device=x.device)
    argmaxes = torch.empty([a, b], dtype=torch.int64, device=x.device)
    reduced = torch.empty([a, b], device=x.device)
    scans = torch.empty_like(x)
    gathered = torch.empty_like(x)
    for tile_a, tile_b in hl.tile([a, b]):
        row = x[tile_a, tile_b, :]
        sums[tile_a, tile_b] = row.sum(-1)
        argmaxes[tile_a, tile_b] = row.argmax(-1)
        reduced[tile_a, tile_b] = hl.reduce(_add, row, dim=2)
        scans[tile_a, tile_b, :] = torch.cumsum(row, dim=2)
        gathered[tile_a, tile_b, :] = torch.gather(row, 2, index[tile_a, tile_b, :])
    return sums, argmaxes, reduced, scans, gathered


def _flat_tile_column_ops(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _c, a, b = x.shape
    reduced = torch.empty([a, b], device=x.device)
    scans = torch.empty_like(x)
    for tile_a, tile_b in hl.tile([a, b]):
        column = x[:, tile_a, tile_b]
        reduced[tile_a, tile_b] = hl.reduce(_add, column, dim=-3)
        scans[:, tile_a, tile_b] = torch.cumsum(column, dim=-3)
    return reduced, scans


def _tile_cumsum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_a, tile_b in hl.tile(x.size()):
        out[tile_a, tile_b] = torch.cumsum(x[tile_a, tile_b], dim=1)
    return out


def _tile_total(x: torch.Tensor) -> torch.Tensor:
    # Without a dim, hl.reduce reduces along both tile dims.
    out = torch.zeros([1], device=x.device)
    for tile_a, tile_b in hl.tile(x.size()):
        hl.atomic_add(out, [0], hl.reduce(_add, x[tile_a, tile_b]))
    return out


def _tile_softmax(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_a, tile_b in hl.tile(x.size()):
        out[tile_a, tile_b] = torch.softmax(x[tile_a, tile_b], dim=-1)
    return out


def _tile_column_max_offsets(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_a, tile_b in hl.tile(x.size()):
        tile = x[tile_a, tile_b]
        out[tile_a, tile_b] = tile - tile.amax(0, keepdim=True)
    return out


def _tile_sort(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_a, tile_b in hl.tile(x.size()):
        values, _ = torch.sort(x[tile_a, tile_b], dim=-1)
        out[tile_a, tile_b] = values
    return out


def _tile_gather(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_a, tile_b in hl.tile(x.size()):
        tile = x[tile_a, tile_b]
        out[tile_a, tile_b] = torch.gather(tile, 1, (tile > 0).long())
    return out


def _tile_gather_then_row_shift(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    gathered = torch.empty_like(x)
    shifted = torch.empty_like(x)
    for tile_a, tile_b in hl.tile(x.size()):
        tile = x[tile_a, tile_b]
        gathered[tile_a, tile_b] = (
            torch.gather(tile, 1, (tile > 0).long()) + x[0, tile_b]
        )
    for tile_c, tile_d in hl.tile(x.size()):
        shifted[tile_c, tile_d] = x[tile_c, tile_d] + x[0, tile_d]
    return gathered, shifted


def _tile_offsets_from_total(x: torch.Tensor) -> torch.Tensor:
    # Keeping the reduced dims, the total has the tile's rank.
    out = torch.empty_like(x)
    for tile_a, tile_b in hl.tile(x.size()):
        tile = x[tile_a, tile_b]
        out[tile_a, tile_b] = tile - hl.reduce(_add, tile, keep_dims=True)
    return out


def _tile_stable_sort(x: torch.Tensor) -> torch.Tensor:
    # aten.sort.stable, which CuTe lowers itself (pre_inductor_lowering).
    out = torch.empty_like(x)
    for tile_a, tile_b in hl.tile(x.size()):
        values, _ = torch.sort(x[tile_a, tile_b], dim=-1, stable=True)
        out[tile_a, tile_b] = values
    return out


def _tile_argmax_over_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape[:2], dtype=torch.int64, device=x.device)
    for tile_a, tile_b in hl.tile(x.shape[:2]):
        out[tile_a, tile_b] = torch.argmax(x[tile_a, tile_b, :], dim=-1)
    return out


def _tile_plus_block_size(x: torch.Tensor, lookup: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_a, tile_b in hl.tile(x.size()):
        out[tile_a, tile_b] = x[tile_a, tile_b] + tile_b.block_size
    return out


def _tile_plus_lookup(x: torch.Tensor, lookup: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_a, tile_b in hl.tile(x.size()):
        out[tile_a, tile_b] = x[tile_a, tile_b] + lookup[tile_b.block_size // 2]
    return out


def _tile_plus_numel(x: torch.Tensor, lookup: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_a, tile_b in hl.tile(x.size()):
        tile = x[tile_a, tile_b]
        out[tile_a, tile_b] = tile + tile.numel()
    return out


def _tile_plus_loop_count(x: torch.Tensor, lookup: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_a, tile_b in hl.tile(x.size()):
        acc = x[tile_a, tile_b]
        for _ in hl.grid(tile_b.block_size):
            acc = acc + 1
        out[tile_a, tile_b] = acc
    return out


def _tile_plus_branch_input(x: torch.Tensor, lookup: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_a, tile_b in hl.tile(x.size()):
        half = tile_b.block_size / 2
        if lookup[0] >= 0:
            out[tile_a, tile_b] = x[tile_a, tile_b] + half
    return out


def _tile_plus_sliced_sum(x: torch.Tensor, lookup: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_a, tile_b in hl.tile(x.size()):
        out[tile_a, tile_b] = x[tile_a, tile_b] + lookup[tile_b.block_size // 2 :].sum()
    return out


def _tile_reshaped_by_half_its_block(
    x: torch.Tensor, lookup: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_a, tile_b in hl.tile(x.size()):
        tile = x[tile_a, tile_b].reshape([tile_a, 2, tile_b.block_size // 2])
        out[tile_a, tile_b] = tile.reshape([tile_a, tile_b])
    return out


def _tile_regrouped_by_half_its_block(
    x: torch.Tensor, lookup: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_a, tile_b in hl.tile(x.size()):
        half = torch.sym_int(tile_b.block_size / 2)
        tile = x[tile_a, tile_b].reshape([tile_a, 2, half])
        out[tile_a, tile_b] = tile.reshape([tile_a, tile_b])
    return out


def _two_root_tile_totals(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    first = torch.empty_like(x)
    second = torch.empty_like(x)
    for tile_a, tile_b in hl.tile(x.size()):
        tile = x[tile_a, tile_b]
        first[tile_a, tile_b] = tile * hl.reduce(_add, tile)
    for tile_c, tile_d in hl.tile(x.size()):
        tile = x[tile_c, tile_d]
        second[tile_c, tile_d] = tile * hl.reduce(_add, tile)
    return first, second


def _dim_operand(call: ast.Call) -> object:
    """The dim a Triton reduction, scan or gather call runs along."""
    assert isinstance(call.func, ast.Attribute)
    if call.func.attr == "gather":
        (axis,) = [keyword.value for keyword in call.keywords if keyword.arg == "axis"]
        return ast.literal_eval(axis)
    position = 2 if call.func.attr == "max_with_index" else 1
    return ast.literal_eval(call.args[position])


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("requires compiler IR")
def test_flattened_tile_ops_use_physical_dims() -> None:
    # The flattened [tile_a, tile_b] is physical dim 0 of a row, so ops along
    # the row's dim 2 run along physical dim 1; it is the last physical dim
    # of a column, so dim -3 maps to -2. Both operations normalize it to 0.
    flat = helion.Config(block_sizes=[2, 4], flatten_loops=[True])
    x = torch.randn(4, 8, 32)
    cases = [
        (
            _flat_tile_row_ops,
            (x, torch.randint(0, 32, x.shape)),
            {
                "sum": 1,
                "max_with_index": 1,
                "reduce": 1,
                "associative_scan": 1,
                "gather": 1,
            },
        ),
        (
            _flat_tile_column_ops,
            (x.permute(2, 0, 1),),
            {"reduce": 0, "associative_scan": 0},
        ),
    ]
    for fn, args, expected in cases:
        with cpu_target():
            bound = cpu_bind(
                helion.kernel(fn, backend="triton", static_shapes=True), args
            )
            code = bound.to_triton_code(flat)
        dims: dict[str, set[object]] = {}
        for node in ast.walk(ast.parse(code)):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in expected
            ):
                dims.setdefault(node.func.attr, set()).add(_dim_operand(node))
        assert dims == {name: {dim} for name, dim in expected.items()}


@skipUnlessBackends(["triton", "cute"])
@helion._testing.skipIfRefEager("requires compiler IR")
def test_a_reduction_along_a_grid_tile_is_not_pointwise() -> None:
    # The reduction seeds do not size a partial reduction along a grid tile,
    # but the kernel depends on the tile: no pointwise fact, so CuTe does not
    # re-offer the flatten choice type propagation dropped.
    with cpu_target():
        bound = cpu_bind(
            helion.kernel(_tile_column_max_offsets, static_shapes=True),
            (torch.randn(8, 32),),
        )
    assert not bound.config_spec.pointwise_facts
    assert not bound.config_spec.flatten_loops


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("requires compiler IR")
def test_an_unpinned_scan_along_a_flattened_tile_is_refused() -> None:
    # Without the pin, the scan along a dim of the flattened tile reaches
    # codegen, which refuses it rather than scanning the whole tile.
    with (
        cpu_target(),
        patch("helion._compiler.compile_environment.BlockSizeInfo.pin_unflattened"),
    ):
        bound = cpu_bind(
            helion.kernel(_tile_cumsum, backend="triton", static_shapes=True),
            (torch.randn(8, 32),),
        )
        with pytest.raises(exc.InvalidConfig, match="dim 1 of a flattened tile"):
            bound.to_triton_code(
                helion.Config(block_sizes=[2, 32], flatten_loops=[True])
            )


@skipUnlessBackends(["triton", "cute"])
@helion._testing.skipIfRefEager("requires compiler IR")
def test_an_argmax_over_a_dim_of_one_pins_nothing() -> None:
    # Over a dim of size 1 the argmax lowers to a constant, whose operand
    # strip_unused_inputs replaces with None: it runs along nothing, so the
    # tile stays flattenable, and the flattened tile renders.
    with cpu_target():
        bound = cpu_bind(
            helion.kernel(_tile_argmax_over_one, static_shapes=True),
            (torch.randn(8, 32, 1),),
        )
        assert [spec.pinned for spec in bound.config_spec.flatten_loops] == [False]
        bound.to_code(helion.Config(block_sizes=[2, 32], flatten_loops=[True]))


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("requires compiler IR")
def test_a_total_in_a_kernel_of_two_roots_pins_flatten_loops(
    tmp_path, monkeypatch
) -> None:
    # In a kernel of two roots a flattened tile keeps a dim per block over its
    # one index (FlattenedTileStrategy.compacts_tiles), so a total over the
    # value would count each element once per lane of the other dim: both
    # loops stay unflattened, and every 2x32 tile of ones totals 64.
    x = torch.ones(8, 32)
    with cpu_target():
        bound = cpu_bind(
            helion.kernel(_two_root_tile_totals, backend="triton", static_shapes=True),
            (x,),
        )
        assert [spec.pinned for spec in bound.config_spec.flatten_loops] == [
            True,
            True,
        ]
        config = helion.Config(block_sizes=[2, 32, 2, 32], flatten_loops=[True, True])
        bound.config_spec.normalize(config)
        code = bound.to_triton_code(config)
    for total in interpret_triton_selection(
        code, (x,), tmp_path / "two_roots.py", monkeypatch
    ):
        torch.testing.assert_close(total, torch.full_like(x, 64.0))


_TRITON = skipUnlessBackends(["triton"])
_CUTE = skipUnlessBackends(["cute"])


@pytest.mark.parametrize(
    ("backend", "fn", "pinned"),
    # One kernel per kind of op on each backend; a lane runs only the cases
    # of its own backend.
    [
        pytest.param("triton", _tile_softmax, [True], marks=_TRITON),
        pytest.param("triton", _tile_cumsum, [True], marks=_TRITON),
        pytest.param("triton", _tile_sort, [True], marks=_TRITON),
        # tl.reduce(x, None, fn) reduces a flattened tile at once.
        pytest.param("triton", _tile_total, [False], marks=_TRITON),
        pytest.param("triton", _tile_offsets_from_total, [True], marks=_TRITON),
        pytest.param("cute", _tile_softmax, [True], marks=_CUTE),
        pytest.param("cute", _tile_cumsum, [True], marks=_CUTE),
        pytest.param("cute", _tile_total, [True], marks=_CUTE),
        pytest.param("cute", _tile_gather, [True], marks=_CUTE),
        pytest.param("cute", _tile_stable_sort, [True], marks=_CUTE),
        # Type propagation drops both choices (``x[0, tile]`` reads part of a
        # tile); CuTe re-offers them to a pointwise kernel, each in its slot so
        # a saved config's choices still bind to the loops they were tuned
        # for, pinned where the gather runs along a tile dim.
        pytest.param("cute", _tile_gather_then_row_shift, [True, False], marks=_CUTE),
    ],
)
@helion._testing.skipIfRefEager("requires compiler IR")
def test_op_along_a_tile_dim_pins_flatten_loops(
    backend: str, fn: Callable[[torch.Tensor], object], pinned: list[bool]
) -> None:
    # A flattened tile's dims share one index, so a reduction, scan, sort or
    # gather along one of them pins its loop unflattened.
    with cpu_target():
        bound = cpu_bind(
            helion.kernel(fn, backend=backend, static_shapes=True),
            (torch.randn(8, 32),),
        )
        assert [spec.pinned for spec in bound.config_spec.flatten_loops] == pinned
        config = helion.Config(
            block_sizes=[2, 32] * len(pinned), flatten_loops=[True] * len(pinned)
        )
        bound.config_spec.normalize(config)
        assert config.flatten_loops == [not p for p in pinned]


@pytest.mark.parametrize(
    ("backend", "fn", "gain"),
    # Each way of reading a block size on each backend; a lane runs only the
    # cases of its own backend.
    [
        pytest.param(backend, fn, gain, marks=mark)
        for backend, mark in (("triton", _TRITON), ("cute", _CUTE))
        for fn, gain in (
            (_tile_plus_block_size, 16.0),
            (_tile_plus_lookup, 8.0),
            (_tile_plus_numel, 64.0),
            # A loop bound, an input of a branch body and a slice bound.
            (_tile_plus_loop_count, 16.0),
            (_tile_plus_branch_input, 8.0),
            (_tile_plus_sliced_sum, float(sum(range(8, 64)))),
        )
    ],
)
@helion._testing.skipIfRefEager("requires compiler IR")
def test_a_block_size_read_as_a_value_pins_flatten_loops(
    backend: str, fn: Callable[..., torch.Tensor], gain: float, tmp_path, monkeypatch
) -> None:
    # A flattened tile's dims share one block size: flattened over [4, 16],
    # tile_b.block_size would read _BLOCK_SIZE_0_1 and add 64 to every
    # element, lookup[tile_b.block_size // 2] would read lookup[32], the
    # numel of a [4, 16] tile would be 64 * 64, hl.grid(tile_b.block_size)
    # would run 64 times, a branch body would add 64 / 2, and
    # lookup[tile_b.block_size // 2 :] would start at 32.  The loop stays
    # unflattened, and a config saved with it flattened still loads,
    # unflattened.
    x, lookup = torch.zeros(8, 32), torch.arange(64, dtype=torch.float32)
    with cpu_target():
        bound = cpu_bind(
            helion.kernel(fn, backend=backend, static_shapes=True), (x, lookup)
        )
        assert [spec.pinned for spec in bound.config_spec.flatten_loops] == [True]
        config = helion.Config(block_sizes=[4, 16], flatten_loops=[True])
        bound.config_spec.normalize(config)
        assert config.flatten_loops == [False]
        code = bound.to_code(config)
    assert "_BLOCK_SIZE_0_1" not in code, code
    if backend == "triton":
        out = interpret_triton_selection(
            code, (x, lookup), tmp_path / "block_size.py", monkeypatch
        )
        torch.testing.assert_close(out, torch.full_like(x, gain))


def _add_one_and_gather(x, y, rows, cols) -> None:
    for tile_a, tile_b in hl.tile(x.size(), block_size=[None, 16]):
        y[tile_a, tile_b] = x[tile_a, tile_b] + 1
        x[tile_a, tile_b] = hl.load(y, [rows[tile_a, tile_b], cols[tile_a, tile_b]])


def _gather_with_a_registered_block(x, y, rows, cols) -> None:
    block = hl.register_block_size(16, 32)
    for tile_a, tile_b in hl.tile(x.size(), block_size=[None, block]):
        x[tile_a, tile_b] = hl.load(x, [rows[tile_a, tile_b], cols[tile_a, tile_b]])


def _count_in_one_element_per_row(x, y, rows, cols) -> None:
    count = y[:, :1]
    for tile_a, tile_b in hl.tile(x.size(), block_size=[1, 16]):
        count[tile_a, tile_b] = count[tile_a, tile_b] + 1


def _scatter_the_rows_in_order(x, y, rows, cols) -> None:
    for tile in hl.tile(1, block_size=1):
        for tile_a, tile_b in hl.tile(x.size(), block_size=[1, 16]):
            hl.store(y, [tile.index[:, None], cols[tile_a, tile_b]], x[tile_a, tile_b])


def _scale_by_the_maximum_of_a_tile(x, y, rows, cols) -> None:
    for tile_a, tile_b in hl.tile(x.size(), block_size=[1, 16]):
        value = x[tile_a, tile_b]
        y[tile_a, tile_b] = value / hl.reduce(torch.maximum, value, other=0.0)


def _double_rows_that_overlap(x, y, rows, cols) -> None:
    overlapping = x.as_strided((8, 12), (8, 1))
    for _tile in hl.tile(1, block_size=1):
        for tile_a, tile_b in hl.tile(overlapping.size(), block_size=[1, 16]):
            overlapping[tile_a, tile_b] = overlapping[tile_a, tile_b] * 2


def _double_each_row(x, y) -> None:
    for _tile in hl.tile(1, block_size=1):
        for tile_a, tile_b in hl.tile([8, 12], block_size=[1, 16]):
            x[tile_a, tile_b] = x[tile_a, tile_b] * 2


def _scale_rows_of_one_registered_size(x, y, rows, cols) -> None:
    row = hl.register_block_size(1, 1)
    for tile_a, tile_b in hl.tile(x.size(), block_size=[row, None]):
        value = x[tile_a, tile_b]
        y[tile_a, tile_b] = value / hl.reduce(torch.maximum, value, other=0.0)


def _scale_by_the_sum_of_a_tile(x, y, rows, cols) -> None:
    for tile_a, tile_b in hl.tile(x.size(), block_size=[2, 16]):
        value = x[tile_a, tile_b]
        y[tile_a, tile_b] = value / value.reshape(32).sum(0)


def _scale_by_the_maximum_in_a_snippet(x, y, rows, cols) -> None:
    for tile_a, tile_b in hl.tile(x.size(), block_size=[1, 16]):
        value = x[tile_a, tile_b]
        y[tile_a, tile_b] = hl.inline_triton(
            "{0} / tl.max({0})", args=(value,), output_like=value
        )


def _double_in_place(x, y, rows, cols) -> None:
    for tile_a, tile_b in hl.tile(x.size(), block_size=[None, 16]):
        x[tile_a, tile_b] = x[tile_a, tile_b] * 2


def _store_two_shifted_views(x, y, rows, cols) -> None:
    left, right = y[:, :-1], y[:, 1:]
    for tile_a, tile_b in hl.tile(left.size(), block_size=[None, 16]):
        left[tile_a, tile_b] = x[tile_a, tile_b]
        right[tile_a, tile_b] = -x[tile_a, tile_b]


def _scatter_the_rows(x, y, rows, cols) -> None:
    for tile_a, tile_b in hl.tile(x.size(), block_size=[None, 16]):
        hl.store(y, [rows[tile_a, tile_b], cols[tile_a, tile_b]], x[tile_a, tile_b])


def _gather_with_blocks_of_the_config(x, y, rows, cols) -> None:
    block = hl.register_block_size(x.size(1))
    for tile_a, tile_b in hl.tile(x.size(), block_size=[None, block]):
        x[tile_a, tile_b] = hl.load(x, [rows[tile_a, tile_b], cols[tile_a, tile_b]])


# A tile of 16 columns holds a row of 12. A flattened one would hold a row and 4
# elements of the next.
_ROWS = 1 + torch.arange(8 * 12, dtype=torch.float32).view(8, 12)
_ZEROS = torch.zeros(8, 12)
_SCALED_ROWS = _ROWS / _ROWS.amax(1, keepdim=True)
# Rows of 12 elements that begin 8 apart, doubled one after the other
_DOUBLED_ROWS = _ROWS.clone()
for _row in _DOUBLED_ROWS.as_strided((8, 12), (8, 1)):
    _row *= 2


@pytest.mark.parametrize(
    ("backend", "fn", "blocks", "expected"),
    [
        # Each way in which a result depends on a stated block, on each backend; a lane
        # runs only the cases of its own backend.
        *(
            pytest.param(backend, *case, marks=skipUnlessBackends([backend]))
            for backend in ("triton", "cute")
            for case in (
                (_add_one_and_gather, [1], ((_ROWS + 1).flip(1), _ROWS + 1)),
                (_gather_with_a_registered_block, [16, 1], (_ROWS.flip(1), _ZEROS)),
                (
                    _count_in_one_element_per_row,
                    [],
                    (_ROWS, torch.cat([_ZEROS[:, :1] + 1, _ZEROS[:, 1:]], 1)),
                ),
                (
                    _scatter_the_rows_in_order,
                    [],
                    (_ROWS, torch.cat([_ROWS[-1:].flip(1), _ZEROS[1:]])),
                ),
                (_double_rows_that_overlap, [], (_DOUBLED_ROWS, _ZEROS)),
                (
                    _store_two_shifted_views,
                    [1],
                    (_ROWS, torch.cat([_ROWS[:, :1], -_ROWS[:, :-1]], 1)),
                ),
                (_scale_by_the_maximum_of_a_tile, [], (_ROWS, _SCALED_ROWS)),
                (_scale_rows_of_one_registered_size, [1, 16], (_ROWS, _SCALED_ROWS)),
                (
                    _scale_by_the_sum_of_a_tile,
                    [],
                    (
                        _ROWS,
                        _ROWS / _ROWS.view(4, 24).sum(1).repeat_interleave(2)[:, None],
                    ),
                ),
                # Each element of the loop has its own elements of x.
                (_double_in_place, [1], None),
                # Two elements stored to one place are undefined in any tiles.
                (_scatter_the_rows, [1], None),
                # The kernel states no block size that its result could depend on.
                (_gather_with_blocks_of_the_config, [16, 1], None),
            )
        ),
        pytest.param(
            "triton",
            _scale_by_the_maximum_in_a_snippet,
            [],
            (_ROWS, _SCALED_ROWS),
            marks=skipUnlessBackends(["triton"]),
        ),
    ],
)
@helion._testing.skipIfRefEager("requires compiler IR")
def test_a_stated_block_that_the_result_depends_on_pins_flatten_loops(
    backend: str,
    fn: Callable[..., None],
    blocks: list[int],
    expected: tuple[torch.Tensor, torch.Tensor] | None,
    tmp_path: Path,
    monkeypatch,
) -> None:
    rows = torch.arange(8)[:, None].expand(8, 12).contiguous()
    cols = torch.arange(11, -1, -1).expand(8, 12).contiguous()
    args = (_ROWS.clone(), _ZEROS.clone(), rows, cols)
    with cpu_target():
        bound = cpu_bind(helion.kernel(fn, backend=backend, static_shapes=True), args)
        pinned = [spec.pinned for spec in bound.config_spec.flatten_loops]
        assert pinned == [expected is not None]
        # (as a search saved it)
        saved = json.dumps({"block_sizes": blocks, "flatten_loops": [True]})
        config = bound.config_spec.normalized_config(helion.Config.from_json(saved))
        assert config.flatten_loops == [expected is None]
        code = bound.to_code(config)
    if expected is not None and backend == "triton":
        interpret_triton_selection(code, args, tmp_path / "kernel.py", monkeypatch)
        torch.testing.assert_close(args[:2], expected, atol=0, rtol=0)


def _add_to_columns(x, y) -> None:
    for tile_a, tile_b in hl.tile(y.size(), block_size=[None, 16]):
        x[tile_a, tile_b] = x[tile_a, tile_b] + y[tile_a, tile_b]


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize(
    ("columns", "of_y", "pinned"),
    [
        (12, 12, False),
        # All elements of a row of y add to one place.
        (1, 12, True),
        # One element per row, in place
        (1, 1, False),
    ],
)
@helion._testing.skipIfRefEager("requires compiler IR")
def test_the_columns_of_a_call_decide_if_a_stated_block_pins(
    columns: int, of_y: int, pinned: bool
) -> None:
    x = torch.zeros(8, columns)
    y = x if of_y == columns else torch.zeros(8, of_y)
    kernel = helion.kernel(_add_to_columns, backend=_get_backend(), static_shapes=False)
    with cpu_target():
        bound = cpu_bind(kernel, (x, y))
    assert [spec.pinned for spec in bound.config_spec.flatten_loops] == [pinned]


def _double_each_row_of_a_view(x, y) -> None:
    view = x.T[1:, ::2].T
    for _tile in hl.tile(1, block_size=1):
        for tile_a, tile_b in hl.tile([4, 11], block_size=[1, 16]):
            view[tile_a, tile_b] = view[tile_a, tile_b] * 2


def _double_rows_laid_out_by_a_size(x, y) -> None:
    rows = x.as_strided((8, 12), (x.size(1), 1))
    for _tile in hl.tile(1, block_size=1):
        for tile_a, tile_b in hl.tile([8, 12], block_size=[1, 16]):
            rows[tile_a, tile_b] = rows[tile_a, tile_b] * 2


_GLOBAL_ROWS = torch.ones(160).as_strided((8, 12), (20, 1))


def _double_global_rows(x, y) -> None:
    for _tile in hl.tile(1, block_size=1):
        for tile_a, tile_b in hl.tile([8, 12], block_size=[1, 16]):
            _GLOBAL_ROWS[tile_a, tile_b] = _GLOBAL_ROWS[tile_a, tile_b] * 2


def _double_rows_of_one_argument(x, y) -> None:
    rows = x if y.size(0) > 3 else y
    for _tile in hl.tile(1, block_size=1):
        for tile_a, tile_b in hl.tile([8, 12], block_size=[1, 16]):
            rows[tile_a, tile_b] = rows[tile_a, tile_b] * 2


def _double_columns_of_a_size(x, y) -> None:
    part = x[:, : y.size(1)]
    for _tile in hl.tile(1, block_size=1):
        for tile_a, tile_b in hl.tile([8, part.size(1)], block_size=[1, 16]):
            part[tile_a, tile_b] = part[tile_a, tile_b] * 2


def _double_one_row_expanded(x, y) -> None:
    rows = x[:1].expand(8, 12)
    for _tile in hl.tile(1, block_size=1):
        for tile_a, tile_b in hl.tile([8, 12], block_size=[1, 16]):
            rows[tile_a, tile_b] = rows[tile_a, tile_b] * 2


def _pins(
    kernel: helion.Kernel, x: torch.Tensor, y: torch.Tensor | None = None
) -> list[bool]:
    with cpu_target():
        bound = cpu_bind(kernel, (x, torch.zeros(8, 12) if y is None else y))
    return [spec.pinned for spec in bound.config_spec.flatten_loops]


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("static_shapes", [True, False])
@helion._testing.skipIfRefEager("requires compiler IR")
def test_rows_that_overlap_pin_a_loop_of_the_device(static_shapes: bool) -> None:
    settings = {"backend": _get_backend(), "static_shapes": static_shapes}
    kernel = helion.kernel(_double_each_row, **settings)
    # Rows of 12 elements that begin 20, 12 and 8 apart: only the last ones overlap.
    calls = [torch.ones(160).as_strided((8, 12), (step, 1)) for step in (20, 12, 8)]
    assert [_pins(kernel, x) for x in calls] == [[False], [False], [True]]
    # Only that call has a key of its own: the configs saved for the others are found.
    keys = [kernel._base_specialization_key((x, x)) for x in calls]
    if not static_shapes:
        assert keys[0] == keys[1] != keys[2]
    # A tensor of another trace is not asked, which would guard its sizes there.
    shape_env = ShapeEnv()
    traced = FakeTensorMode(shape_env=shape_env).from_tensor(calls[2])
    assert not _overlaps_itself(traced) and not shape_env.guards
    # A view keeps the rows of its argument apart. One that the kernel lays out itself
    # may overlap in a call with other sizes.
    views = helion.kernel(_double_each_row_of_a_view, **settings)
    assert _pins(views, calls[0]) == [False]
    by_size = helion.kernel(_double_rows_laid_out_by_a_size, **settings)
    assert _pins(by_size, torch.ones(8, 12)) == [not static_shapes]


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize(
    ("fn", "step", "columns"),
    [
        # A later call may find another tensor in the global, or take the other argument.
        (_double_global_rows, 12, 12),
        (_double_rows_of_one_argument, 12, 12),
        # Rows that begin 8 apart overlap in a call with more than 8 columns.
        (_double_columns_of_a_size, 8, 4),
        # Each row is the first one.
        (_double_one_row_expanded, 12, 12),
    ],
)
@helion._testing.skipIfRefEager("requires compiler IR")
def test_rows_that_may_overlap_in_another_call_pin(
    fn: Callable[..., None], step: int, columns: int
) -> None:
    kernel = helion.kernel(fn, backend=_get_backend(), static_shapes=False)
    x = torch.ones(160).as_strided((8, 12), (step, 1))
    assert _pins(kernel, x, torch.zeros(8, columns)) == [True]


@skipUnlessBackends(["triton", "cute"])
@helion._testing.skipIfRefEager("requires compiler IR")
def test_a_stride_that_a_graph_keeps_open_pins_nothing() -> None:
    # Inductor lowers a graph with dynamic shapes from an example whose open strides
    # are all 1, as if every element of a column were one.
    kernel = helion.kernel(
        _double_each_row, backend=_get_backend(), static_shapes=False
    )
    example = torch.ones(80).as_strided((8, 12), (1, 1))
    with CompileEnvironment.inductor_lowering_context():
        assert _pins(kernel, example) == [False]


def _add_a_column_and_store_another(x, y) -> None:
    hl.specialize((x.stride(), y.stride()))
    for tile_a, tile_b in hl.tile(y.size(), block_size=[None, 16]):
        y[tile_a, tile_b] = y[tile_a, tile_b] + x[tile_a, 1][:, None]
        x[tile_a, 0] = 3.0


def _add_row_sums(x, y) -> None:
    hl.specialize((x.stride(), y.stride()))
    for tile_a, tile_b in hl.tile(y.size(), block_size=[None, 16]):
        total = x[tile_a, :].sum(1, keepdim=True)
        y[tile_a, tile_b] = total + y[tile_a, tile_b]


@skipUnlessBackends(["cute"])
@helion._testing.skipIfRefEager("requires compiler IR")
def test_a_proof_of_a_stated_block_that_fixes_a_size_is_dropped() -> None:
    # The known stride of 60 keeps the rows of x apart if they have 60 columns. Another
    # call may have longer ones, so the pin does not rest on that.
    args = (torch.zeros(256, 60), torch.zeros(256, 32))
    for fn, slots in ((_add_a_column_and_store_another, [True]), (_add_row_sums, [])):
        kernel = helion.kernel(fn, backend="cute", static_shapes=False)
        with cpu_target():
            bound = cpu_bind(kernel, args)
            code = bound.to_code(bound.config_spec.default_config())
        assert [spec.pinned for spec in bound.config_spec.flatten_loops] == slots
    # Nor does the code of the second hold the 32 columns of this y.
    assert "y_size_1" in code


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize(
    "fn", [_tile_reshaped_by_half_its_block, _tile_regrouped_by_half_its_block]
)
@helion._testing.skipIfRefEager("requires compiler IR")
def test_a_block_size_that_only_shapes_pins_nothing(
    fn: Callable[..., torch.Tensor],
) -> None:
    # tile_b.block_size // 2, and torch.sym_int(tile_b.block_size / 2)
    # through SymFloat arithmetic, only size a reshape: no value reads the
    # block size, and the choice CuTe re-offers this pointwise kernel stays
    # free.
    with cpu_target():
        bound = cpu_bind(
            helion.kernel(fn, backend="cute", static_shapes=True),
            (torch.zeros(8, 32), torch.zeros(64)),
        )
    assert [spec.pinned for spec in bound.config_spec.flatten_loops] == [False]


def _consumer_row_first(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        later = y[row, :]
        total = x[row, :].to(torch.float32).sum(-1, keepdim=True)
        out[row, :] = (later.to(torch.float32) * total).to(x.dtype)
    return out


def _consumer_row_before_store(
    x: torch.Tensor, y: torch.Tensor, flags: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        later = y[row, :]
        flags[row] = 1.0
        total = x[row, :].to(torch.float32).sum(-1, keepdim=True)
        out[row, :] = (later.to(torch.float32) * total).to(x.dtype)
    return out


@skipUnlessBackends(["triton", "cute"])
@helion._testing.skipIfRefEager("requires compiler IR")
@pytest.mark.parametrize("split", [False, True])
def test_consumer_only_row_loaded_first_stays_in_the_consumer_sweep(
    split: bool,
) -> None:
    # ``y`` is loaded ahead of the reduction but read only after it, so the
    # reduction sweep loads only ``x`` and the consumer sweep only ``y``, and
    # with ``split`` the store between the two loads adds no sweep of its
    # own.  On CuTe the config turns the loads into cache-hint loads, inline
    # asm the DSL keeps even when dead; the last check confirms it did.
    rows = torch.empty((4, 4096), dtype=torch.bfloat16)
    args = (rows, torch.empty_like(rows))
    if split:
        kernel = helion.kernel(_consumer_row_before_store, static_shapes=True)
        args = (*args, torch.empty(4))
    else:
        kernel = helion.kernel(_consumer_row_first, static_shapes=True)
    cute = kernel.settings.backend == "cute"
    with cpu_render_target():
        bound = cpu_bind(kernel, args)
        spec = bound.config_spec
        extra = {}
        if cute:
            owner = spec.reduction_loops[0].block_id
            extra = {
                "num_threads": [
                    128 if block == owner else 1
                    for block in spec.num_threads.valid_block_ids()
                ],
                "cute_vector_widths": [
                    4 if block == owner else 1
                    for block in spec.cute_vector_widths.valid_block_ids()
                ],
                "load_eviction_policies": ["l2_last"]
                * spec.load_eviction_policies.length,
            }
        code = bound.to_code(
            helion.Config(block_sizes=[1], reduction_loops=[1024], **extra)
        )
    decorator = "cute.kernel" if cute else "triton.jit"
    body = next(
        node.body
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef)
        and any(ast.unparse(item) == decorator for item in node.decorator_list)
    )
    sweeps = [statement for statement in body if isinstance(statement, ast.For)]
    assert [
        {node.id for node in ast.walk(sweep) if isinstance(node, ast.Name)} & {"x", "y"}
        for sweep in sweeps
    ] == [{"x"}, {"y"}]
    if cute:
        assert "_cute_load_l2_evict_last" in ast.unparse(sweeps[0])


def _load_eviction_policies(code: str) -> dict[str, list[str]]:
    """The eviction policy of each Triton ``tl.load``, by the tensor it reads."""
    policies: dict[str, list[str]] = {}
    for node in ast.walk(ast.parse(code)):
        if not (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) == "tl.load"
            and isinstance(node.args[0], ast.BinOp)
            and isinstance(node.args[0].left, ast.Name)
        ):
            continue
        (policy,) = [k.value for k in node.keywords if k.arg == "eviction_policy"]
        assert isinstance(policy, ast.Constant)
        policies.setdefault(node.args[0].left.id, []).append(policy.value)
    return policies


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("requires compiler IR")
def test_saved_per_load_lists_follow_the_loads_a_config_emits() -> None:
    # Per-load config lists are positional over the loads a config emits.
    # While the reduction sweep still loaded the consumer-only ``y`` (dead),
    # this kernel had 5 eviction and 7 indexing slots, and a rolled config
    # emitted y, x, then y and the store: this saved list gave x "last" and
    # the consumer's y "first".  It still loads, and now gives x "first" and
    # y "last" (indexing entries move the same way).
    rows = torch.empty((4, 4096), dtype=torch.bfloat16)
    kernel = helion.kernel(_consumer_row_first, static_shapes=True)
    with cpu_render_target():
        bound = cpu_bind(kernel, (rows, torch.empty_like(rows)))
        spec = bound.config_spec
        assert (spec.load_eviction_policies.length, spec.indexing.length) == (4, 6)
        code = bound.to_code(
            helion.Config(
                block_sizes=[1],
                reduction_loops=[1024],
                load_eviction_policies=["first", "last", "first", "last", "first"],
                indexing=["pointer"] * 7,
            )
        )
    assert _load_eviction_policies(code) == {
        "x": ["evict_first"],
        "y": ["evict_last"],
    }


def _scaled_cumsum_of_row(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        r = x[row, :]
        scale = r.sum(-1, keepdim=True) * 2
        out[row, :] = hl.cumsum(r, 1) * scale
    return out


def _cumsum_of_scaled_row(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        r = x[row, :]
        total = r.sum(-1, keepdim=True)
        out[row, :] = hl.cumsum(r * total, 1)
    return out


def _row_sums_then_cumsum_of_scaled_row(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    sums = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        sums[row] = x[row, :].sum(-1)
    for row in hl.tile(x.size(0)):
        r = x[row, :]
        total = r.sum(-1, keepdim=True)
        out[row, :] = hl.cumsum(r * total, 1)
    return sums, out


@skipUnlessBackends(["triton", "cute"])
@helion._testing.skipIfRefEager("requires compiler IR")
@pytest.mark.parametrize(
    ("fn", "loads", "stores"),
    [
        (_scaled_cumsum_of_row, 1, 1),
        (_cumsum_of_scaled_row, 1, 1),
        (_row_sums_then_cumsum_of_scaled_row, 2, 2),
    ],
)
def test_refused_roll_leaves_no_loop_graphs(
    fn: Callable[[torch.Tensor], object], loads: int, stores: int
) -> None:
    # An hl.cumsum over the rdim refuses its roll: of the row itself, of a
    # value computed from the row after the roller registered the sum's
    # loop, and in a second loop after the first one rolled.  The rdim stays
    # persistent, and none of the refused roll's loop graphs remain to give
    # their loads config slots.
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(fn, static_shapes=True), (torch.empty((4, 4096)),)
        )
    spec = bound.config_spec
    device_ir = bound.host_function.device_ir
    assert not any(
        isinstance(graph, ReductionLoopGraphInfo) for graph in device_ir.graphs
    )
    assert not device_ir.rolled_reductions
    assert len(spec.reduction_loops) == 0
    assert spec.load_eviction_policies.length == loads
    assert spec.indexing.length == loads + stores


@skipUnlessBackends(["triton", "cute"])
@helion._testing.skipIfRefEager("requires compiler IR")
def test_a_config_saved_with_the_dropped_slots_seeds_a_search() -> None:
    # Older versions gave the refused roll's loads slots too: a config they
    # saved lists 3 indexing and 2 load eviction entries, where the kernel
    # has 2 and 1 now.  As a search seed it flattens to the kernel's lengths,
    # its trailing entries cut, and pattern search moves from it.
    from helion.autotuner.config_generation import ConfigGeneration

    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(_cumsum_of_scaled_row, static_shapes=True),
            (torch.empty((4, 4096)),),
        )
        spec = bound.config_spec
        saved = helion.Config(
            **{
                **spec.default_config().config,
                "indexing": ["pointer"] * 3,
                "load_eviction_policies": [""] * 2,
            }
        )
        generation = ConfigGeneration(spec)
        ((flat, config),) = generation.user_seed_flat_config_pairs([saved])
        for index, fragment in enumerate(generation.flat_spec):
            fragment.pattern_neighbors(flat[index])
    # CuTe has no indexing slots.
    assert config.config.get("indexing", ["pointer"] * 2) == ["pointer"] * 2
    assert config.config["load_eviction_policies"] == [""]


def _row_stats_then_cumsum(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    stats = torch.empty([x.size(0), 2], dtype=x.dtype, device=x.device)
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        stats[row, 0] = x[row, :].sum(-1)
        stats[row, 1] = x[row, :].amax(-1)
    for row in hl.tile(x.size(0)):
        out[row, :] = hl.cumsum(x[row, :], 1)
    return stats, out


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("requires compiler IR")
def test_a_refused_roll_offers_no_reduction_fusion() -> None:
    # The first loop's two reductions could fuse, but the hl.cumsum of the
    # second loop keeps the dim persistent: no config rolls either loop.
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(_row_stats_then_cumsum, static_shapes=True),
            (torch.randn(4, 64),),
        )
    spec = bound.config_spec
    assert len(spec.reduction_loops) == 0
    assert not spec.reduction_fusion_available


def _compiles_for_sm_100() -> bool:
    """Whether a test compiles its Triton code for sm_100 on the CPU
    (``compile_ttgir``): not on an XPU build of Triton, which has no NVIDIA
    backend, nor one without the ptxas that it runs for sm_100, nor under
    TileIR's Triton, which compiles otherwise."""
    return _get_backend() != "tileir" and compiles_for_nvidia()


def _row_arg_extrema(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    maxes = torch.empty([x.size(0)], dtype=torch.int64, device=x.device)
    mins = torch.empty([x.size(0)], dtype=torch.int64, device=x.device)
    for row in hl.tile(x.size(0)):
        maxes[row] = torch.argmax(x[row, :], dim=-1)
        mins[row] = torch.argmin(x[row, :], dim=-1)
    return maxes, mins


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("compiles generated code")
@pytest.mark.parametrize(
    "index_dtype", [torch.int8, torch.uint8, torch.int16, torch.uint16]
)
def test_a_looped_argmax_compiles_under_a_narrow_index_dtype(
    index_dtype: torch.dtype, tmp_path: Path
) -> None:
    # The offset of a ``tl.range`` over 48 elements is int32, so the
    # positions ``roffset + tl.arange(...)`` are int32, and Triton refused
    # an int8 index accumulator that the loop reassigns them to.  [2, 48]
    # fits each dtype (the bind compares the element count).
    x = torch.randn(2, 48)
    kernel = helion.kernel(_row_arg_extrema, index_dtype=index_dtype, **_BIND_ONLY)
    with cpu_render_target():
        bound = cpu_bind(kernel, (x,))
        code = bound.to_code(helion.Config(block_sizes=[2], reduction_loops=[16]))
    assert code.count(", 2147483647, tl.int32)") == 2
    if _compiles_for_sm_100():
        compile_ttgir(code, (x,), tmp_path / "kernel.py")


def _row_argmax_past_uint32(a: torch.Tensor) -> torch.Tensor:
    x = a.expand(-1, 1 << 32)  # a row of 2**32 elements, which no argument holds
    out = torch.empty([a.size(0)], dtype=torch.int64, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = torch.argmax(x[tile_m, :], dim=-1)
    return out


def _row_argmax_past_int32_within_uint32(a: torch.Tensor) -> torch.Tensor:
    x = a.expand(-1, 3 << 30)  # past int32, within uint32
    out = torch.empty([a.size(0)], dtype=torch.int64, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = torch.argmax(x[tile_m, :], dim=-1)
    return out


def _row_argmax_just_below_2_31(a: torch.Tensor) -> torch.Tensor:
    x = a.expand(-1, (1 << 31) - 1)  # its last chunk of 256 ends at 2**31
    out = torch.empty([a.size(0)], dtype=torch.int64, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = torch.argmax(x[tile_m, :], dim=-1)
    return out


def _row_argmax_of_a_tunable_width(a: torch.Tensor) -> torch.Tensor:
    width = hl.register_tunable("width", IntegerFragment(1, 1 << 33, 64))
    x = a.expand(-1, width)
    out = torch.empty([a.size(0)], dtype=torch.int64, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = torch.argmax(x[tile_m, :], dim=-1)
    return out


def _row_sum_past_int32_within_uint32(a: torch.Tensor) -> torch.Tensor:
    x = a.expand(-1, 3 << 30)
    out = torch.empty([a.size(0)], dtype=torch.float32, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


def _loop_runs_to(ttgir: str, stop: int) -> bool:
    """Whether the TTGIR keeps the loop from 0 to ``stop`` with int64 bounds,
    whose ``scf.for`` compares them signed: with uint32 bounds from 2**31
    the loop ran no iteration, and Triton removed it."""
    return (
        re.search(rf"scf\.for %\w+ = %c0_i64 to %c{stop}_i64 step ", ttgir) is not None
    )


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("compiles generated code")
@pytest.mark.parametrize(
    ("fn", "index_dtype", "tunables", "stop", "range_stop"),
    [
        (_row_argmax_past_uint32, None, {}, 1 << 32, "4294967296"),
        (_row_argmax_past_uint32, torch.uint32, {}, 1 << 32, "4294967296"),
        (
            _row_argmax_past_int32_within_uint32,
            None,
            {},
            3 << 30,
            "tl.cast(3221225472, tl.int64)",
        ),
        (
            _row_argmax_past_int32_within_uint32,
            torch.int16,
            {},
            3 << 30,
            "tl.cast(3221225472, tl.int64)",
        ),
        (
            _row_argmax_past_int32_within_uint32,
            torch.uint32,
            {},
            3 << 30,
            "tl.cast(3221225472, tl.int64)",
        ),
        (
            _row_argmax_just_below_2_31,
            torch.int8,
            {},
            (1 << 31) - 1,
            "tl.cast(2147483647, tl.int64)",
        ),
        (_row_argmax_of_a_tunable_width, None, {"width": 1 << 32}, 1 << 32, "width"),
        (
            _row_argmax_of_a_tunable_width,
            torch.int8,
            {"width": 3 << 30},
            3 << 30,
            "tl.cast(width, tl.int64)",
        ),
    ],
)
def test_a_looped_argmax_over_a_literal_stop_past_int32_takes_the_offsets_type(
    fn: Callable[[torch.Tensor], torch.Tensor],
    index_dtype: torch.dtype | None,
    tunables: dict[str, int],
    stop: int,
    range_stop: str,
    tmp_path: Path,
) -> None:
    # Triton types a literal or constexpr stop (a tunable here, whose
    # default is 64) uint32 from 2**31 and int64 from 2**32, and the loop's
    # offset and positions with it: an index accumulator of another type,
    # which the loop reassigns them to, was refused.  A stop within uint32
    # takes int64, since Triton's loop compares its bounds signed, and so
    # does a stop below 2**31 whose last chunk ends past int32, which the
    # counter's last increment reaches.  The positions take the offset's
    # type in the code (Triton's CPU interpreter adds a Python int offset
    # to them).  None is the automatic index dtype.
    a = torch.empty(2, 1)
    kernel = helion.kernel(fn, index_dtype=index_dtype, **_BIND_ONLY)
    with cpu_render_target():
        bound = cpu_bind(kernel, (a,))
        code = bound.to_code(
            helion.Config(block_sizes=[1], reduction_loops=[256], **tunables)
        )
    assert f"in tl.range(0, {range_stop}, _REDUCTION_BLOCK_1" in code
    assert (
        "rindex_1 = roffset_1 + tl.arange(0, _REDUCTION_BLOCK_1).to(tl.int64)" in code
    )
    assert code.count(f", {2**63 - 1}, tl.int64)") == 1
    if _compiles_for_sm_100():
        ttgir, _ = compile_ttgir(code, (a,), tmp_path / "kernel.py")
        assert _loop_runs_to(ttgir, stop)


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("compiles generated code")
def test_a_looped_sum_over_a_stop_within_uint32_keeps_its_loop(
    tmp_path: Path,
) -> None:
    # With the uint32 stop that Triton gives 3 << 30, the loop from 0 ran no
    # iteration (its signed compare reads the stop as below zero), and the
    # sum was 0.
    a = torch.empty(2, 1)
    kernel = helion.kernel(_row_sum_past_int32_within_uint32, **_BIND_ONLY)
    with cpu_render_target():
        bound = cpu_bind(kernel, (a,))
        code = bound.to_code(helion.Config(block_sizes=[1], reduction_loops=[256]))
    assert "in tl.range(0, tl.cast(3221225472, tl.int64), _REDUCTION_BLOCK_1" in code
    if _compiles_for_sm_100():
        ttgir, _ = compile_ttgir(code, (a,), tmp_path / "kernel.py")
        assert _loop_runs_to(ttgir, 3 << 30)


def _row_argmax_of_an_int_argument(a: torch.Tensor, n: int) -> torch.Tensor:
    x = a.expand(-1, n)
    out = torch.empty([a.size(0)], dtype=torch.int64, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = torch.argmax(x[tile_m, :], dim=-1)
    return out


def _row_argmax(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.int64, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m] = torch.argmax(x[tile_m, :], dim=-1)
    return out


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("compiles generated code")
def test_a_looped_argmax_over_an_int_argument_compiles_for_every_value(
    tmp_path: Path,
) -> None:
    # Under an 8- or 16-bit index dtype: Triton types an int argument by its
    # value at the launch, int64 from 2**31, and the loop's counter by its
    # stop.  The loop stops at n rounded up to a multiple of the chunk, which
    # the host computes, so that the counter's last increment fits it (with
    # an int32 stop of 2**31 - 1 it wrapped below the stop, and the loop did
    # not end).  ``+ 0 * reduction_stop`` gives the positions (also in
    # Triton's CPU interpreter, whose offset is a Python int) and the
    # accumulator's first value the counter's type: the code compiles for
    # n = 1024 and for the n that were refused, with an int64 counter there.
    # The four index dtypes render the same code (int32 positions), which is
    # compiled once.
    a = torch.empty(2, 1)
    codes = []
    with cpu_render_target():
        for index_dtype in (torch.int8, torch.uint8, torch.int16, torch.uint16):
            kernel = helion.kernel(
                _row_argmax_of_an_int_argument, index_dtype=index_dtype, **_BIND_ONLY
            )
            bound = cpu_bind(kernel, (a, 1024))
            codes.append(
                bound.to_code(helion.Config(block_sizes=[1], reduction_loops=[256]))
            )
    code = codes[0]
    assert codes == [code] * 4
    assert "    reduction_stop = 256 * ((255 + n) // 256)\n" in code
    assert "in tl.range(0, reduction_stop, _REDUCTION_BLOCK_1" in code
    assert "mask_1 = rindex_1 < n" in code
    assert (
        "rindex_1 = roffset_1 + "
        "(tl.arange(0, _REDUCTION_BLOCK_1).to(tl.int32) + 0 * reduction_stop)"
    ) in code
    assert f", {2**31 - 1}, tl.int32) + 0 * reduction_stop" in code
    if _compiles_for_sm_100():
        for n, counter in ((1024, "i32"), ((1 << 31) - 1, "i64"), (1 << 32, "i64")):
            ttgir, _ = compile_ttgir(code, (a, n), tmp_path / f"kernel_{n}.py")
            assert re.search(
                rf"scf\.for %\w+ = %c0_{counter} to %\w+ step %c256_{counter} ", ttgir
            )


# A looped reduction over a symbolic extent ``{stop}``: the loop runs to the
# extent, which the mask reads, as origin/main renders them (148b6d980), and
# the positions, which origin/main writes
# ``roffset_1 + tl.arange(0, _REDUCTION_BLOCK_1).to({dtype})``, gain
# ``+ 0 * {stop}``.
_LOOP_TO_THE_EXTENT = (
    "    for roffset_1 in tl.range(0, {stop}, _REDUCTION_BLOCK_1):\n"
    "        rindex_1 = roffset_1 + "
    "(tl.arange(0, _REDUCTION_BLOCK_1).to({dtype}) + 0 * {stop})\n"
    "        mask_1 = rindex_1 < {stop}\n"
)


def _without_the_positions_term(code: str, stop: str) -> str:
    """``code`` with the positions of its looped reductions over ``stop`` as
    origin/main writes them, without ``+ 0 * stop``."""
    return re.sub(
        rf"\((tl\.arange\(0, _REDUCTION_BLOCK_\d+\)\.to\(tl\.\w+\)) \+ 0 \* {stop}\)",
        r"\1",
        code,
    )


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("compiles generated code")
@pytest.mark.parametrize(
    ("index_dtype", "dtype", "largest"),
    [
        (None, "tl.int32", 2**31 - 1),
        (torch.int32, "tl.int32", 2**31 - 1),
        (torch.uint32, "tl.uint32", 2**32 - 1),
        (torch.int64, "tl.int64", 2**63 - 1),
        (torch.uint64, "tl.uint64", 2**64 - 1),
    ],
)
def test_a_looped_argmax_over_an_int_argument_keeps_its_loop(
    index_dtype: torch.dtype | None, dtype: str, largest: int, tmp_path: Path
) -> None:
    # Under a 32- or 64-bit index dtype the loop is the one that pretuned and
    # searched configs were measured with: it runs to n, which the mask
    # reads too, without a stop that the host computes.  A loop to a second
    # stop compiled to slower machine code (ptxas no longer kept the loop's
    # loads in flight together).  The positions and the index accumulator's
    # first value gain ``+ 0 * n``, which promotes them with the type that
    # Triton gives n at the launch, int64 from 2**31, as it gives the loop's
    # offset: an accumulator in the index dtype was refused there
    # ("Loop-carried variable") under the automatic index dtype, int32 and
    # uint32, and Triton's CPU interpreter, whose offset is a Python int,
    # refused positions in the index dtype
    # (test_the_cpu_interpreter_runs_a_looped_reduction_past_int32).  The
    # zero folds: the TTGIR at an int32 launch is that of the same code
    # without both terms, whose loop lines are origin/main's, and at an
    # int64 launch that without the positions' term.  None is the automatic
    # index dtype.
    a = torch.empty(2, 1)
    kernel = helion.kernel(
        _row_argmax_of_an_int_argument, index_dtype=index_dtype, **_BIND_ONLY
    )
    with cpu_render_target():
        bound = cpu_bind(kernel, (a, 1024))
        code = bound.to_code(helion.Config(block_sizes=[1], reduction_loops=[256]))
    assert "def _helion__row_argmax_of_an_int_argument(x, out, n, _REDUCTION" in code
    assert _LOOP_TO_THE_EXTENT.format(stop="n", dtype=dtype) in code
    accumulator = (
        f"    argmax_acc_index = helion_triton_helpers.integer_full("
        f"[_BLOCK_SIZE_0, _REDUCTION_BLOCK_1], {largest}, {dtype})"
    )
    assert f"{accumulator} + 0 * n\n" in code
    assert code.count("+ 0 * ") == 2
    assert "reduction_stop" not in code
    if _compiles_for_sm_100():
        positions_as_before = _without_the_positions_term(code, "n")
        as_before = positions_as_before.replace(
            f"{accumulator} + 0 * n\n", f"{accumulator}\n"
        )
        assert "+ 0 * " not in as_before
        ttgir, _ = compile_ttgir(code, (a, 1024), tmp_path / "kernel.py")
        assert re.search(r"scf\.for %\w+ = %c0_i32 to %\w+ step %c256_i32 ", ttgir)
        without, _ = compile_ttgir(as_before, (a, 1024), tmp_path / "without.py")
        assert _without_locations(ttgir) == _without_locations(without)
        for n in (3 << 30, 1 << 32):
            ttgir, _ = compile_ttgir(code, (a, n), tmp_path / f"kernel_{n}.py")
            assert re.search(r"scf\.for %\w+ = %c0_i64 to %\w+ step %c256_i64 ", ttgir)
        without, _ = compile_ttgir(
            positions_as_before, (a, 1 << 32), tmp_path / "positions_as_before.py"
        )
        assert _without_locations(ttgir) == _without_locations(without)


def _row_sum_and_argmax_of_an_int_argument(
    a: torch.Tensor, n: int
) -> tuple[torch.Tensor, torch.Tensor]:
    x = a.expand(-1, n)
    sums = torch.empty([a.size(0)], dtype=torch.float32, device=a.device)
    maxes = torch.empty([a.size(0)], dtype=torch.int64, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        sums[tile_m] = x[tile_m, :].sum(-1)
        maxes[tile_m] = torch.argmax(x[tile_m, :], dim=-1)
    return sums, maxes


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("interprets generated code")
@pytest.mark.parametrize(
    ("index_dtype", "offset"),
    [(None, 1 << 31), (torch.int32, 1 << 31), (torch.uint32, 1 << 32)],
)
def test_the_cpu_interpreter_runs_a_looped_reduction_past_int32(
    index_dtype: torch.dtype | None,
    offset: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Triton's CPU interpreter runs the loop's offset as a Python int and
    # adds it to the positions in their type.  Positions in the index dtype
    # refused the first offset that it does not hold ("Scalar 2147483648 is
    # out of range for type int32"; 2**32 under uint32), where compiled code
    # adds them to an int64 offset.  ``+ 0 * n`` promotes their type with
    # the one that the interpreter, like the compiled code, gives n by its
    # value at the launch, int64 here.  The whole row would take over 2**23
    # chunks in the interpreter (2**23 + 1, 2**24 + 1 under uint32), so each
    # loop starts at that offset and runs the chunk there alone, over a row
    # that the kernel expands without allocating.
    a = torch.tensor([[1.0], [2.0]])
    kernel = helion.kernel(
        _row_sum_and_argmax_of_an_int_argument, index_dtype=index_dtype, **_BIND_ONLY
    )
    with cpu_render_target():
        code = cpu_bind(kernel, (a, 1024)).to_code(
            helion.Config(block_sizes=[1], reduction_loops=[256])
        )
    # A loop for each reduction, with the term on its positions.
    loop = "in tl.range(0, n, _REDUCTION_BLOCK_1)"
    assert code.count(loop) == 2
    assert code.count(" + 0 * n)\n") == 2
    last_chunk = code.replace(loop, f"in tl.range({offset}, n, _REDUCTION_BLOCK_1)")
    sums, maxes = interpret_triton_selection(
        last_chunk, (a, offset + 256), tmp_path / "kernel.py", monkeypatch
    )
    torch.testing.assert_close(sums, a[:, 0] * 256, rtol=0, atol=0)
    assert maxes.tolist() == [offset, offset]


def _without_locations(ir: str) -> str:
    """``ir`` without its source locations, which name the file and column.  An
    argument inlined from a Triton function prints as ``loc(callsite(#loc1 at #loc78))``
    in some versions."""
    location = re.compile(r" loc\((?:#loc\d*|callsite\(#loc\d* at #loc\d*\))\)")
    return "\n".join(
        location.sub("", line)
        for line in ir.splitlines()
        if not line.startswith("#loc")
    )


def _row_rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # The pretuned rms_norm's looped form: two loops over the row.
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :].to(torch.float32)
        scale = torch.rsqrt((row * row).mean(-1) + 1e-5)
        out[tile_m, :] = (row * scale[:, None] * weight[None, :]).to(x.dtype)
    return out


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("compiles generated code")
@pytest.mark.parametrize("index_dtype", [None, torch.int64])
def test_a_looped_norm_over_a_dynamic_size_keeps_its_loops(
    index_dtype: torch.dtype | None, tmp_path: Path
) -> None:
    # Without static shapes, as the pretuned norms are bound, the two loops
    # run to the size argument that the mask reads, as on origin/main: no
    # ``reduction_stop`` argument.  Their positions gain ``+ 0 * x_size_1``
    # (test_a_looped_argmax_over_an_int_argument_keeps_its_loop), which
    # folds: the TTGIR is origin/main's, the one without it.
    x = torch.randn(4, 1000, dtype=torch.bfloat16)
    weight = torch.randn(1000, dtype=torch.bfloat16)
    kernel = helion.kernel(
        _row_rms_norm,
        index_dtype=index_dtype,
        **{**_BIND_ONLY, "static_shapes": False},
    )
    with cpu_render_target():
        bound = cpu_bind(kernel, (x, weight))
        code = bound.to_code(helion.Config(block_sizes=[1], reduction_loops=[256]))
    dtype = "tl.int64" if index_dtype == torch.int64 else "tl.int32"
    assert code.count(_LOOP_TO_THE_EXTENT.format(stop="x_size_1", dtype=dtype)) == 2
    assert code.count("+ 0 * ") == 2
    assert "reduction_stop" not in code
    assert "reduction_extent" not in code
    if _compiles_for_sm_100():
        as_before = _without_the_positions_term(code, "x_size_1")
        assert "+ 0 * " not in as_before
        ttgir, _ = compile_ttgir(code, (x, weight), tmp_path / "kernel.py")
        without, _ = compile_ttgir(as_before, (x, weight), tmp_path / "without.py")
        assert _without_locations(ttgir) == _without_locations(without)


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("compiles generated code")
def test_a_looped_argmax_over_a_dynamic_size_compiles_past_int32_under_uint32(
    tmp_path: Path,
) -> None:
    # Under uint32 the bind admits a row of 2**31 elements, whose size
    # argument Triton types int64.  The loop runs to it as on origin/main,
    # and the positions take its int64 offset; the positions and the
    # accumulator's first value take it through ``+ 0 * x_size_1`` as well
    # (a uint32 accumulator was refused).
    rows = torch.empty(1, 1)
    kernel = helion.kernel(
        _row_argmax, index_dtype=torch.uint32, **{**_BIND_ONLY, "static_shapes": False}
    )
    with cpu_render_target():
        bound = cpu_bind(kernel, (rows.expand(1, 1024),))
        code = bound.to_code(helion.Config(block_sizes=[1], reduction_loops=[256]))
    assert _LOOP_TO_THE_EXTENT.format(stop="x_size_1", dtype="tl.uint32") in code
    assert ", 4294967295, tl.uint32) + 0 * x_size_1\n" in code
    assert "reduction_stop" not in code
    if _compiles_for_sm_100():
        for n, counter in ((1024, "i32"), (1 << 31, "i64")):
            ttgir, _ = compile_ttgir(
                code, (rows.expand(1, n),), tmp_path / f"kernel_{n}.py"
            )
            assert re.search(
                rf"scf\.for %\w+ = %c0_{counter} to %\w+ step %c256_{counter} ", ttgir
            )


def _row_argmax_of_an_extent_with_a_block_size(a: torch.Tensor, n: int) -> torch.Tensor:
    width = hl.register_block_size(16, 64)
    x = a.expand(-1, n + width)  # the host passes the size n + 64
    out = torch.empty([a.size(0)], dtype=torch.int64, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = torch.argmax(x[tile_m, :], dim=-1)
    return out


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("compiles generated code")
def test_an_extent_with_a_block_size_takes_its_stop_from_the_host(
    tmp_path: Path,
) -> None:
    # The extent n + width holds a block size, which the config fixes: the
    # host computes it with the block size in it, and the loop's stop
    # rounded up to the chunk, so that the counter is int64 where n + 64
    # leaves its last increment past int32.
    a = torch.empty(4, 1)
    kernel = helion.kernel(
        _row_argmax_of_an_extent_with_a_block_size,
        index_dtype=torch.int8,
        **_BIND_ONLY,
    )
    with cpu_render_target():
        bound = cpu_bind(kernel, (a, 1024))
        code = bound.to_code(helion.Config(block_sizes=[64, 1], reduction_loops=[256]))
    assert "    reduction_extent = 64 + n\n" in code
    assert "    reduction_stop = 256 * ((319 + n) // 256)\n" in code
    assert "in tl.range(0, reduction_stop, _REDUCTION_BLOCK_2" in code
    assert "mask_2 = rindex_2 < reduction_extent" in code
    if _compiles_for_sm_100():
        for n, counter in ((1024, "i32"), ((1 << 31) - 65, "i64")):
            ttgir, _ = compile_ttgir(code, (a, n), tmp_path / f"kernel_{n}.py")
            assert re.search(
                rf"scf\.for %\w+ = %c0_{counter} to %\w+ step %c256_{counter} ", ttgir
            )


def _row_argmax_of_an_extent_that_a_block_size_settles(
    a: torch.Tensor, n: int
) -> torch.Tensor:
    width = hl.register_block_size(16, 64)
    x = a.expand(-1, (1 << 31) - 1 + (width - 16) * n)  # 2**31 - 1 at a width of 16
    out = torch.empty([a.size(0)], dtype=torch.int64, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = torch.argmax(x[tile_m, :], dim=-1)
    return out


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("compiles generated code")
@pytest.mark.parametrize(
    ("index_dtype", "stop"), [(None, "x_size_1"), (torch.int8, "2147483647")]
)
def test_an_extent_that_the_block_sizes_settle_takes_an_int64_counter(
    index_dtype: torch.dtype | None, stop: str, tmp_path: Path
) -> None:
    # A width of 16 cancels n: the extent is the integer 2**31 - 1, whose
    # last chunk of 256 ends at 2**31.  Its stop is cast to int64 as the
    # literal 2**31 - 1 is, and the positions and the accumulator take
    # int64 with it.  The argument x_size_1, typed int32 at the launch, gave
    # the counter a last increment that wraps, and the loop did not end.
    # Under an 8- or 16-bit index dtype, which takes a symbolic extent's
    # bounds from the host, the integer is a literal (a literal stop 2**31,
    # which Triton types uint32, would run no iteration); under the others
    # the device code reads x_size_1 as on origin/main.
    a = torch.empty(4, 1)
    kernel = helion.kernel(
        _row_argmax_of_an_extent_that_a_block_size_settles,
        index_dtype=index_dtype,
        **_BIND_ONLY,
    )
    with cpu_render_target():
        bound = cpu_bind(kernel, (a, 1024))
        code = bound.to_code(helion.Config(block_sizes=[16, 1], reduction_loops=[256]))
    assert f"in tl.range(0, tl.cast({stop}, tl.int64), _REDUCTION_BLOCK_2" in code
    assert f"mask_2 = rindex_2 < {stop}\n" in code
    assert (
        "rindex_2 = roffset_2 + tl.arange(0, _REDUCTION_BLOCK_2).to(tl.int64)\n" in code
    )
    assert code.count(f", {2**63 - 1}, tl.int64)\n") == 1
    assert "reduction_stop" not in code
    if _compiles_for_sm_100():
        ttgir, _ = compile_ttgir(code, (a, 1024), tmp_path / "kernel.py")
        if stop == "x_size_1":
            assert re.search(r"scf\.for %\w+ = %c0_i64 to %\w+ step %c256_i64 ", ttgir)
        else:
            assert _loop_runs_to(ttgir, (1 << 31) - 1)


def _computed_extent_row_argmax(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    s = x.size(1)
    y = a.expand(-1, 1 << 33)
    out = torch.empty([a.size(0)], dtype=torch.int64, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = torch.argmax(y[tile_m, s : (2**27 + 1) * s], dim=-1)
    return out


def _computed_extent_row_sum(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    s = x.size(1)
    y = a.expand(-1, 4 * s)
    out = torch.empty([a.size(0)], dtype=torch.float32, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = y[tile_m, s : 3 * s].sum(-1)
    return out


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("compiles and interprets generated code")
def test_a_computed_symbolic_extent_comes_from_the_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without static shapes, device code computed the extent 134217728 * s
    # of the slice from the size argument s in int32, where it wraps to 0
    # for s = 32, and the loop ran no iteration.  Under an 8- or 16-bit
    # index dtype the host computes it, and the argument takes the type of
    # its value at the launch (under the others device code computes it as
    # on origin/main: KNOWN_GAPS.md,
    # looped-reduction-over-a-symbolic-stop-near-int32-on-triton).
    x = torch.zeros(1, 32, dtype=torch.int32)
    a = torch.arange(2, dtype=torch.float32).reshape(2, 1)
    settings = {**_BIND_ONLY, "static_shapes": False, "index_dtype": torch.int8}
    with cpu_render_target():
        kernel = helion.kernel(_computed_extent_row_argmax, **settings)
        code = cpu_bind(kernel, (x, a)).to_code(
            helion.Config(block_sizes=[1], reduction_loops=[256])
        )
        summed = cpu_bind(
            helion.kernel(_computed_extent_row_sum, **settings), (x, a)
        ).to_code(helion.Config(block_sizes=[1], reduction_loops=[16]))
    assert "    reduction_extent = 134217728 * s\n" in code
    assert "in tl.range(0, reduction_extent, _REDUCTION_BLOCK_1" in code
    assert "symnode" not in code
    if _compiles_for_sm_100():
        compile_ttgir(code, (x, a), tmp_path / "kernel.py")
    # Under the automatic index dtype device code computes the extent, and
    # the loop runs to it (KNOWN_GAPS.md,
    # looped-reduction-over-a-symbolic-stop-near-int32-on-triton).
    with cpu_render_target():
        automatic = cpu_bind(
            helion.kernel(
                _computed_extent_row_argmax, **{**settings, "index_dtype": None}
            ),
            (x, a),
        ).to_code(helion.Config(block_sizes=[1], reduction_loops=[256]))
    assert "    symnode_0 = 134217728 * s\n" in automatic
    assert "in tl.range(0, symnode_0, _REDUCTION_BLOCK_1" in automatic
    assert "reduction_extent" not in automatic
    # A small extent, 2 * s, runs in Triton's CPU interpreter; its loop stops
    # at the extent rounded up to a multiple of the chunk.
    assert "    reduction_extent = 2 * s\n" in summed
    assert "    reduction_stop = 16 * ((15 + 2 * s) // 16)\n" in summed
    assert "in tl.range(0, reduction_stop, _REDUCTION_BLOCK_1" in summed
    assert "mask_1 = rindex_1 < reduction_extent" in summed
    out = interpret_triton_selection(summed, (x, a), tmp_path / "sum.py", monkeypatch)
    torch.testing.assert_close(out, a[:, 0] * 64, rtol=0, atol=0)


def _row_max_of_an_int_argument(
    a: torch.Tensor, n: int
) -> tuple[torch.Tensor, torch.Tensor]:
    x = a.expand(-1, n)
    values = torch.empty([a.size(0)], dtype=a.dtype, device=a.device)
    indices = torch.empty([a.size(0)], dtype=torch.int64, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        value, index = torch.max(x[tile_m, :], dim=-1)
        values[tile_m] = value
        indices[tile_m] = index
    return values, indices


def _row_sum_beside_a_discarded_max(a: torch.Tensor, n: int) -> torch.Tensor:
    x = a.expand(-1, n)
    out = torch.empty([a.size(0)], dtype=a.dtype, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        torch.max(x[tile_m, :], dim=-1)
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


def _row_mean_of_an_int_argument(a: torch.Tensor, n: int) -> torch.Tensor:
    x = a.expand(-1, n)
    out = torch.empty([a.size(0)], dtype=a.dtype, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = x[tile_m, :].mean(-1)
    return out


def _computed_extent_row_max(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    s = x.size(1)
    y = a.expand(-1, 1 << 33)
    out = torch.empty([a.size(0)], dtype=torch.int64, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = torch.max(y[tile_m, s : (2**27 + 1) * s], dim=-1).indices
    return out


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("compiles generated code")
def test_torch_max_over_a_symbolic_extent_takes_the_hosts_bounds(
    tmp_path: Path,
) -> None:
    # ``torch.max`` and ``torch.min`` over a dim of more than one element
    # compile since their decomposition (an argmax and an amax), and no
    # kernel that takes them compiled before it: under every index dtype,
    # the automatic one here, their loops take the bounds that the host
    # computes, as every kernel's do under an 8- or 16-bit index dtype.
    # The loop that ran to n, an int32 for n = 2**31 - 1, whose counter's
    # last increment wrapped below it so that the loop did not end, runs to
    # n rounded up to a multiple of the chunk, an int64 there, and so does
    # its counter; and the extent 134217728 * s, which device code computed
    # in int32, where it wraps to 0 for s = 32, is an argument that the host
    # computes (KNOWN_GAPS.md,
    # looped-reduction-over-a-symbolic-stop-near-int32-on-triton, which
    # kernels without them keep).
    a = torch.empty(2, 1)
    x = torch.zeros(1, 32, dtype=torch.int32)
    rows = torch.arange(2, dtype=torch.float32).reshape(2, 1)
    with cpu_render_target():
        code = cpu_bind(
            helion.kernel(_row_max_of_an_int_argument, **_BIND_ONLY), (a, 1024)
        ).to_code(helion.Config(block_sizes=[1], reduction_loops=[256]))
        computed = cpu_bind(
            helion.kernel(
                _computed_extent_row_max, **{**_BIND_ONLY, "static_shapes": False}
            ),
            (x, rows),
        ).to_code(helion.Config(block_sizes=[1], reduction_loops=[256]))
        discarded = cpu_bind(
            helion.kernel(_row_sum_beside_a_discarded_max, **_BIND_ONLY), (a, 1024)
        ).to_code(helion.Config(block_sizes=[1], reduction_loops=[256]))
        with mean_decomposed_through_max():
            nested = cpu_bind(
                helion.kernel(_row_mean_of_an_int_argument, **_BIND_ONLY), (a, 1024)
            ).to_code(helion.Config(block_sizes=[1], reduction_loops=[256]))
    assert "    reduction_stop = 256 * ((255 + n) // 256)\n" in code
    # The argmax's loop, then the amax's.
    assert code.count("in tl.range(0, reduction_stop, _REDUCTION_BLOCK_1") == 2
    assert code.count("mask_1 = rindex_1 < n\n") == 2
    assert "    reduction_extent = 134217728 * s\n" in computed
    assert "in tl.range(0, reduction_extent, _REDUCTION_BLOCK_1" in computed
    assert "symnode" not in computed
    # A call whose result is unused goes with the dead code, and the
    # kernel's other loops keep the bounds they had without it.
    assert "reduction_stop" not in discarded
    assert _LOOP_TO_THE_EXTENT.format(stop="n", dtype="tl.int32") in discarded
    # A pair that another operation's decomposition takes, whose nodes FX
    # attributes to that operation, takes them too.
    assert "    reduction_stop = 256 * ((255 + n) // 256)\n" in nested
    assert nested.count("in tl.range(0, reduction_stop, _REDUCTION_BLOCK_1") == 2
    if _compiles_for_sm_100():
        for n, counter in ((1024, "i32"), ((1 << 31) - 1, "i64")):
            ttgir, _ = compile_ttgir(code, (a, n), tmp_path / f"kernel_{n}.py")
            loops = re.findall(
                rf"scf\.for %\w+ = %c0_{counter} to %\w+ step %c256_{counter} ",
                ttgir,
            )
            assert len(loops) == 2, ttgir
        compile_ttgir(computed, (x, rows), tmp_path / "computed.py")


def _table_row_argmax(x: torch.Tensor) -> torch.Tensor:
    # A table that the kernel allocates: the bind compares only the
    # arguments' element counts with the index dtype.
    table = torch.arange(4 * 1024, dtype=torch.float32, device=x.device).reshape(
        4, 1024
    )
    out = torch.empty([4], dtype=torch.int64, device=x.device)
    for row in hl.tile(4, block_size=4):
        out[row] = torch.argmax(table[row, :], dim=-1)
    return out


def _symbolic_table_row_argmax(x: torch.Tensor) -> torch.Tensor:
    # Without static shapes the table's width is symbolic when the code is
    # written: 8 * x.size(1) when it runs.
    n = 8 * x.size(1)
    table = torch.arange(4 * n, dtype=torch.float32, device=x.device).reshape(4, n)
    out = torch.empty([4], dtype=torch.int64, device=x.device)
    for row in hl.tile(4, block_size=4):
        out[row] = torch.argmax(table[row, :], dim=-1)
    return out


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("compiles and interprets generated code")
@pytest.mark.parametrize(
    ("fn", "static_shapes", "index_dtype", "chunk", "width"),
    [
        (_table_row_argmax, True, torch.int8, 128, 1024),
        (_table_row_argmax, True, torch.int8, 256, 1024),
        (_table_row_argmax, True, torch.uint8, 512, 1024),
        (_symbolic_table_row_argmax, False, torch.int8, 128, 256),
    ],
)
def test_looped_positions_take_int32_under_a_narrow_index_dtype(
    fn: Callable[[torch.Tensor], torch.Tensor],
    static_shapes: bool,
    index_dtype: torch.dtype,
    chunk: int,
    width: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A chunk's positions take int32 under an 8- or 16-bit index dtype, over
    # a literal stop and a symbolic one.  In the dtype, lanes 128 to 255 of
    # a chunk of 256 addressed the 128 elements before it under int8, and
    # the TTGIR truncated them to i8; Triton's CPU interpreter, whose offset
    # is a Python int, refused even a chunk of 128 at the offset 128
    # ("Scalar 128 is out of range for type int8").
    x = torch.zeros(1, 32, dtype=torch.int32)
    settings = {**_BIND_ONLY, "static_shapes": static_shapes}
    kernel = helion.kernel(fn, index_dtype=index_dtype, **settings)
    with cpu_render_target():
        bound = cpu_bind(kernel, (x,))
        code = bound.to_code(helion.Config(block_sizes=[], reduction_loops=[chunk]))
    (positions,) = [line for line in code.splitlines() if "rindex_1 = " in line]
    assert "tl.arange(0, _REDUCTION_BLOCK_1).to(tl.int32)" in positions
    if _compiles_for_sm_100():
        ttgir, _ = compile_ttgir(code, (x,), tmp_path / "kernel.py")
        assert "arith.trunci" not in ttgir
    out = interpret_triton_selection(code, (x,), tmp_path / "run.py", monkeypatch)
    torch.testing.assert_close(out, torch.full([4], width - 1), rtol=0, atol=0)


def _wide_table_rows(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    table = torch.arange(4 * 256, dtype=torch.int32, device=x.device).reshape(4, 256)
    maxes = torch.empty([4], dtype=torch.int64, device=x.device)
    sums = torch.empty([4], dtype=torch.int32, device=x.device)
    order = torch.empty([4, 256], dtype=torch.int64, device=x.device)
    for row in hl.tile(4, block_size=4):
        values = table[row, :]
        maxes[row] = torch.argmax(values, dim=-1)
        sums[row] = values.sum(-1)
        _, indices = torch.sort(values, dim=-1, descending=True)
        order[row, :] = indices
    return maxes, sums, order


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("runs generated code in Triton's interpreter")
@pytest.mark.parametrize("index_dtype", [torch.int8, torch.uint8])
def test_persistent_positions_take_int32_under_a_narrow_index_dtype(
    index_dtype: torch.dtype, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A persistent reduction and a sort over a static dim of 256 elements:
    # under int8 the positions in the dtype wrapped (the argmax returned -1
    # and 127, and the sum and the sort read the wrapped columns).  Under
    # uint8, which holds the 256 positions, they take int32 as well.
    x = torch.zeros(1, 32, dtype=torch.int32)
    kernel = helion.kernel(_wide_table_rows, index_dtype=index_dtype, **_BIND_ONLY)
    with cpu_render_target():
        bound = cpu_bind(kernel, (x,))
        code = bound.to_code(helion.Config(block_sizes=[]))
    assert "indices_1 = tl.arange(0, _RDIM_SIZE_1).to(tl.int32)" in code
    table = torch.arange(4 * 256, dtype=torch.int32).reshape(4, 256)
    maxes, sums, order = interpret_triton_selection(
        code, (x,), tmp_path / "kernel.py", monkeypatch
    )
    torch.testing.assert_close(maxes, table.argmax(-1), rtol=0, atol=0)
    torch.testing.assert_close(sums, table.sum(-1).to(torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(
        order, torch.sort(table, dim=-1, descending=True)[1], rtol=0, atol=0
    )


def _strided_table_row_argmax(x: torch.Tensor) -> torch.Tensor:
    # 256 positions, which uint8 holds; twice the last is 510.
    table = torch.arange(4 * 512, dtype=torch.float32, device=x.device).reshape(4, 512)
    out = torch.empty([4], dtype=torch.int64, device=x.device)
    for row in hl.tile(4, block_size=4):
        out[row] = torch.argmax(table[row, ::2], dim=-1)
    return out


def _sliced_table_row_argmax(x: torch.Tensor) -> torch.Tensor:
    # 128 positions from the column 128 on.
    table = torch.arange(4 * 512, dtype=torch.float32, device=x.device).reshape(4, 512)
    out = torch.empty([4], dtype=torch.int64, device=x.device)
    for row in hl.tile(4, block_size=4):
        out[row] = torch.argmax(table[row, 128:256], dim=-1)
    return out


def _tunable_table_row_sum(x: torch.Tensor) -> torch.Tensor:
    # The width is fixed by the config but is not a block size.
    width = hl.register_tunable("width", IntegerFragment(1, 128, 16))
    table = torch.ones([4, width], dtype=torch.float32, device=x.device)
    out = torch.empty([4], dtype=torch.float32, device=x.device)
    for row in hl.tile(4, block_size=4):
        out[row] = table[row, :].sum(-1)
    return out


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("runs generated code in Triton's interpreter")
@pytest.mark.parametrize(
    ("fn", "index_dtype", "static_shapes", "config", "expected"),
    [
        (_symbolic_table_row_argmax, torch.int8, False, {}, [255] * 4),
        (_strided_table_row_argmax, torch.uint8, True, {}, [255] * 4),
        (_sliced_table_row_argmax, torch.int8, True, {}, [127] * 4),
        (_tunable_table_row_sum, torch.int8, True, {"width": 128}, [128.0] * 4),
    ],
    ids=["symbolic-width", "strided-slice", "slice-start", "tunable-width"],
)
def test_positions_that_the_index_dtype_cannot_hold_or_compute_with(
    fn: Callable[[torch.Tensor], torch.Tensor],
    index_dtype: torch.dtype,
    static_shapes: bool,
    config: dict[str, object],
    expected: list[float],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Persistent forms whose positions in the index dtype were wrong: a
    # width that is symbolic when the code is written (int8 positions
    # returned 127 for 255), arithmetic on positions that fit (``2 *
    # position`` in uint8 read the first half of the row twice; Triton
    # refused ``128 + int8_positions``) and a width that a tunable fixes
    # (Triton refused ``int8_positions < 128``).
    x = torch.zeros(1, 32, dtype=torch.int32)
    settings = {**_BIND_ONLY, "static_shapes": static_shapes}
    kernel = helion.kernel(fn, index_dtype=index_dtype, **settings)
    with cpu_render_target():
        bound = cpu_bind(kernel, (x,))
        code = bound.to_code(helion.Config(block_sizes=[], **config))
    assert "indices_1 = tl.arange(0, _RDIM_SIZE_1).to(tl.int32)" in code
    out = interpret_triton_selection(code, (x,), tmp_path / "kernel.py", monkeypatch)
    torch.testing.assert_close(
        out, torch.tensor(expected, dtype=out.dtype), rtol=0, atol=0
    )


@skipUnlessBackends(["triton"])
@helion._testing.skipIfRefEager("runs generated code in Triton's interpreter")
@pytest.mark.parametrize("reduction_loop", [None, 16])
def test_strided_argument_positions_take_int32_under_int8(
    reduction_loop: int | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 96 elements, which the bind accepts under int8, over a storage of 768:
    # the address multiplies the 48 positions of a row, which int8 holds,
    # by the static stride 4, which wrapped in int8 from position 32 on (the
    # argmax and argmin returned 31 and 32 for 47 and 0).
    x = torch.arange(768, dtype=torch.float32).reshape(2, 384)[:, 128:320:4]
    kernel = helion.kernel(_row_arg_extrema, index_dtype=torch.int8, **_BIND_ONLY)
    with cpu_render_target():
        bound = cpu_bind(kernel, (x,))
        code = bound.to_code(
            helion.Config(block_sizes=[2], reduction_loops=[reduction_loop])
        )
    if reduction_loop is None:
        assert "indices_1 = tl.arange(0, _RDIM_SIZE_1).to(tl.int32)" in code
    else:
        assert (
            "rindex_1 = roffset_1 + tl.arange(0, _REDUCTION_BLOCK_1).to(tl.int32)"
            in code
        )
    maxes, mins = interpret_triton_selection(
        code, (x,), tmp_path / "kernel.py", monkeypatch
    )
    torch.testing.assert_close(maxes, x.argmax(-1), rtol=0, atol=0)
    torch.testing.assert_close(mins, x.argmin(-1), rtol=0, atol=0)
