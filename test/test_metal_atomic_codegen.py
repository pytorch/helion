"""CPU rendering tests for Metal's relaxed float32 scatter-add."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

import helion
from helion import exc
from helion._compiler.metal import metal_jit
from helion._compiler.metal.export import capture_metal_launches
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


_SCATTER = helion.Config(block_sizes=[32], num_warps=4, reduction_loops=[None])
_POINTWISE = helion.Config(block_sizes=[32], num_threads=[32])


@helion.kernel(backend="metal", static_shapes=True)
def _scatter(x: torch.Tensor, indices: torch.Tensor, out: torch.Tensor) -> None:
    for cols in hl.tile(x.size(1)):
        index = indices[cols]
        hl.atomic_add(out, [index], x[:, cols].to(torch.float32).sum(0))


@helion.kernel(backend="metal", static_shapes=True)
def _expanded(out: torch.Tensor, sem: hl.constexpr) -> None:
    for cols in hl.tile(out.numel()):
        hl.atomic_add(out, [cols], 1.0, sem=sem)


@helion.kernel(backend="metal", static_shapes=True)
def _fetch(out: torch.Tensor, previous: torch.Tensor) -> None:
    for cols in hl.tile(out.numel()):
        previous[cols] = hl.atomic_add(out, [cols], 1.0)


@helion.kernel(backend="metal", static_shapes=True)
def _scalar_index(out: torch.Tensor, idx: torch.Tensor) -> None:
    for _ in hl.grid(2):
        hl.atomic_add(out, [idx], 1.0)


@helion.kernel(backend="metal", static_shapes=True)
def _literal_lanes(out: torch.Tensor) -> None:
    for _ in hl.grid(1):
        hl.atomic_add(out, [hl.full([3], 0, dtype=torch.int32)], 1.0)


@helion.kernel(backend="metal", static_shapes=True)
def _repeated_slice_atomic(out: torch.Tensor) -> None:
    for tile in hl.tile(out.size(0)):
        hl.atomic_add(out, [tile, slice(None), slice(None)], 1.0)


@helion.kernel(backend="metal", static_shapes=True)
def _inner_loop_replica(x: torch.Tensor, out: torch.Tensor) -> None:
    for tm in hl.tile(x.size(0)):
        for _tk in hl.tile(x.size(1)):
            hl.atomic_add(out, [tm], 1.0)


@helion.kernel(backend="metal", static_shapes=True)
def _free_arange_index(side: torch.Tensor, out: torch.Tensor) -> None:
    bs = hl.register_block_size(8, 8)
    for _ in hl.grid(1):
        i = hl.arange(bs)
        side[i] = i
        hl.atomic_add(out, [hl.full([bs], 0, dtype=torch.int32)], 1.0)


@helion.kernel(backend="metal", static_shapes=True)
def _unwalked_block(out: torch.Tensor) -> None:
    bs = hl.register_block_size(8, 8)
    for _ in hl.grid(1):
        hl.atomic_add(out, [hl.full([bs], 0, dtype=torch.int32)], 1.0)


@helion.kernel(backend="metal", static_shapes=True)
def _exited_block(side: torch.Tensor, out: torch.Tensor) -> None:
    bs = hl.register_block_size(8, 8)
    for _ in hl.grid(1):
        for t in hl.tile(8, block_size=bs):
            side[t] = 1.0
        hl.atomic_add(out, [hl.full([bs], 0, dtype=torch.int32)], 1.0)


@helion.kernel(backend="metal", static_shapes=True)
def _symbolic_slice(out: torch.Tensor) -> None:
    for i in hl.grid(5):
        hl.atomic_add(out, [slice(i, i + 1)], 1.0)


@helion.kernel(backend="metal", static_shapes=True)
def _clipped_slice(out: torch.Tensor) -> None:
    for i in hl.grid(3):
        hl.atomic_add(out, [slice(i, 2)], 1.0)


@helion.kernel(backend="metal", static_shapes=False)
def _symbolic_step(out: torch.Tensor, x: torch.Tensor) -> None:
    for _ in hl.grid(1):
        hl.atomic_add(out, [slice(3, 3, -x.size(0))], 1.0)


@helion.kernel(backend="metal", static_shapes=True)
def _tile_offset(out: torch.Tensor) -> None:
    for tile in hl.tile(out.size(0)):
        hl.atomic_add(out, [tile.index + 1], 1.0)


@helion.kernel(backend="metal", static_shapes=True)
def _tile_negative_offset(out: torch.Tensor) -> None:
    for tile in hl.tile(out.size(0)):
        hl.atomic_add(out, [tile.index + (-1)], 1.0)


@helion.kernel(backend="metal", static_shapes=True)
def _tile_past_end(out: torch.Tensor) -> None:
    for tile in hl.tile(5):
        hl.atomic_add(out, [tile], 1.0)


@helion.kernel(backend="metal", static_shapes=True)
def _literal_past_end(out: torch.Tensor) -> None:
    for _ in hl.grid(1):
        hl.atomic_add(out, [5], 1.0)


@helion.kernel(backend="metal", static_shapes=True)
def _host_addend(out: torch.Tensor, delta: torch.Tensor) -> None:
    for _ in hl.grid(1):
        hl.atomic_add(out, [0], delta)


def _atomic_line(msl: str) -> str:
    (line,) = [line for line in msl.splitlines() if "atomic_fetch_add_explicit" in line]
    return line


def test_capture_scatter_add_masks_tile_tail_and_marks_rmw_access() -> None:
    x = torch.empty(8, 67, dtype=torch.bfloat16)
    indices = torch.empty(67, dtype=torch.int64)
    out = torch.zeros(3)
    (launch,) = capture_metal_launches(_scatter, (x, indices, out), _SCATTER)
    msl = launch.msl.render()
    line = next(
        line for line in msl.splitlines() if "atomic_fetch_add_explicit" in line
    )
    assert "if (" in line and "memory_order_relaxed" in line
    assert "tid[0] == 0" in line and "mask_0" in line
    assert "device ::metal::atomic<float>" in line
    (target,) = [arg for arg in launch.arguments if arg.value is out]
    assert target.read and target.written


def test_zero_stride_atomic_does_not_drop_logical_writers() -> None:
    out = torch.zeros(1).expand(67)
    (launch,) = capture_metal_launches(_expanded, (out, "relaxed"), _POINTWISE)
    line = next(
        line
        for line in launch.msl.render().splitlines()
        if "atomic_fetch_add_explicit" in line
    )
    assert "&out[" in line and "* 0" in line
    assert "tid[0] == 0" not in line


@pytest.mark.parametrize(
    "dtype,sem", [(torch.float16, "relaxed"), (torch.float32, "acquire")]
)
def test_unsupported_atomic_dtype_or_semantics(dtype: torch.dtype, sem: str) -> None:
    with pytest.raises(helion.exc.BackendUnsupported, match="only relaxed float32"):
        _expanded.bind((torch.zeros(32, dtype=dtype), sem)).to_code(_POINTWISE)


def test_atomic_target_cannot_alias_a_loaded_argument() -> None:
    x = torch.empty(8, 67)
    indices = torch.empty(67, dtype=torch.int64)
    with pytest.raises(helion.exc.BackendUnsupported, match="aliases an ordinary"):
        capture_metal_launches(_scatter, (x, indices, x.view(-1)[:3]), _SCATTER)


def test_atomic_target_may_share_a_storage_with_disjoint_loads() -> None:
    memory = torch.empty(8 * 67 + 3)
    x = memory[: 8 * 67].view(8, 67)
    out = memory[8 * 67 :]
    indices = torch.empty(67, dtype=torch.int64)
    (launch,) = capture_metal_launches(_scatter, (x, indices, out), _SCATTER)
    assert "atomic_fetch_add_explicit" in launch.source
    assert all(
        arg.shares_storage for arg in launch.arguments if arg.value is not indices
    )


def _shifted_scatter_args() -> tuple[torch.Tensor, ...]:
    size = 8 * 67 * 4
    memory = bytearray(size + 3 * 4)
    x = torch.frombuffer(memory, dtype=torch.float32, count=8 * 67).view(8, 67)
    disjoint = torch.frombuffer(memory, dtype=torch.float32, count=3, offset=size)
    alias = torch.frombuffer(memory, dtype=torch.float32, count=3, offset=4)
    assert alias.data_ptr() == x.data_ptr() + 4
    assert len({t.untyped_storage().data_ptr() for t in (x, disjoint, alias)}) == 3
    return x, torch.empty(67, dtype=torch.int64), disjoint, alias


def test_atomic_cold_capture_rejects_shifted_storage_alias() -> None:
    x, indices, disjoint, alias = _shifted_scatter_args()
    assert "atomic_fetch_add_explicit" in render_msl(
        _scatter, (x, indices, disjoint), _SCATTER
    )
    with pytest.raises(helion.exc.BackendUnsupported, match="aliases an ordinary"):
        render_msl(_scatter, (x, indices, alias), _SCATTER)


def test_atomic_plan_rechecks_shifted_storage_alias_after_warm_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x, indices, disjoint, alias = _shifted_scatter_args()
    compiled = _scatter.bind((x, indices, disjoint)).compile_config(_SCATTER)
    compiler = Mock()
    monkeypatch.setattr(torch.mps, "compile_shader", compiler)
    compiled(x, indices, disjoint)
    compiled(x, indices, disjoint)
    assert compiler.call_count == 1
    assert len(compiler.return_value.mock_calls) == 2
    with pytest.raises(helion.exc.BackendUnsupported, match="aliases an ordinary"):
        compiled(x, indices, alias)
    assert compiler.call_count == 1
    assert len(compiler.return_value.mock_calls) == 2


def test_direct_scalar_index_cannot_alias_atomic_target() -> None:
    out = torch.zeros(3)
    aliased = out.view(torch.int32)[0]
    config = helion.Config()
    (launch,) = capture_metal_launches(_scalar_index, (out, aliased.clone()), config)
    assert "idx[0]" in launch.source
    assert "atomic_fetch_add_explicit" in launch.source
    with pytest.raises(helion.exc.BackendUnsupported, match="aliases an ordinary"):
        capture_metal_launches(_scalar_index, (out, aliased), config)


def test_unresolved_literal_index_lanes_are_rejected() -> None:
    with pytest.raises(helion.exc.BackendUnsupported, match="without a tile block"):
        _literal_lanes.bind((torch.zeros(3),)).to_code(helion.Config())


def test_atomic_rejects_repeated_slice_positions() -> None:
    config = helion.Config(block_sizes=[2])
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match="repeats a block in dimensions 1 and 2",
    ):
        _repeated_slice_atomic.bind((torch.zeros(4, 8, 8),)).to_code(config)


def test_used_old_value_is_not_silently_dropped() -> None:
    with pytest.raises(helion.exc.BackendUnsupported, match="used old value"):
        _fetch.bind((torch.zeros(32), torch.empty(32))).to_code(_POINTWISE)


def test_writer_lanes_add_their_own_elements() -> None:
    out = torch.zeros(200)
    config = helion.Config(block_sizes=[64], num_threads=[32])
    (launch,) = capture_metal_launches(_expanded, (out, "relaxed"), config)
    msl = launch.msl.render()
    line = _atomic_line(msl)
    # Inside the tile's lane loop, with no election among its lanes, and no
    # bound: the tile's loop ends at the dim's end.
    assert msl.index("for (int lane_") < msl.index(line)
    assert "== 0" not in line
    assert ">= 0" not in line


def test_lanes_of_a_device_loop_the_index_lacks_are_refused() -> None:
    config = helion.Config(block_sizes=[32, 64], num_threads=[32, 32])
    with pytest.raises(helion.exc.BackendUnsupported, match="non-reduction lane"):
        _inner_loop_replica.bind((torch.empty(64, 256), torch.zeros(64))).to_code(
            config
        )


def test_index_blocks_outside_their_loop_are_refused() -> None:
    # A free hl.arange block, a registered block size no loop uses, and a
    # block whose loop has exited, with fewer threads than elements.
    for kernel, args, config in (
        (
            _free_arange_index,
            (torch.zeros(8, dtype=torch.int32), torch.zeros(1)),
            helion.Config(block_sizes=[8]),
        ),
        (_unwalked_block, (torch.zeros(1),), helion.Config(block_sizes=[8])),
        (
            _exited_block,
            (torch.zeros(8), torch.zeros(1)),
            helion.Config(block_sizes=[8], num_threads=[4]),
        ),
    ):
        with pytest.raises(helion.exc.BackendUnsupported, match="no active loop"):
            kernel.bind(args).to_code(config)


def test_runtime_indices_wrap_and_stay_inside_the_target() -> None:
    backing = torch.zeros(5)
    (launch,) = capture_metal_launches(
        _scalar_index, (backing[1:4], torch.tensor(-1)), helion.Config()
    )
    msl = launch.msl.render()
    assert "(index_0 < 0) ? (index_0 + 3) : index_0" in msl
    assert "(index_1 >= 0) && (index_1 < 3)" in _atomic_line(msl)
    # The subscript takes tile.index + 1 from the tile: bound that index.
    (launch,) = capture_metal_launches(
        _tile_offset, (torch.zeros(32),), helion.Config(block_sizes=[32])
    )
    assert "((indices_0 + 1) < 32)" in _atomic_line(launch.msl.render())
    (launch,) = capture_metal_launches(
        _literal_past_end, (torch.zeros(3),), helion.Config()
    )
    assert "(5 < 3)" in _atomic_line(launch.msl.render())
    # The tile's mask stops at the loop's end, 5, past the dim.
    (launch,) = capture_metal_launches(
        _tile_past_end, (torch.zeros(5)[1:4],), helion.Config(block_sizes=[2])
    )
    assert "(indices_0 < 3)" in _atomic_line(launch.msl.render())
    # normalize_slice raises slice(i, 2)'s stop to its clipped start, which
    # leaves two symbolic bounds: bounded, though inside already.
    (launch,) = capture_metal_launches(
        _clipped_slice, (torch.zeros(3),), helion.Config()
    )
    assert "((sym_max + rindex_1) < 3)" in _atomic_line(launch.msl.render())


def test_slices_normalize_slice_does_not_clip_are_refused() -> None:
    # It keeps slice(i, i + 1) as written, so i may be negative, and checks
    # only a literal step (this one is negative).
    with pytest.raises(helion.exc.BackendUnsupported, match="may be negative"):
        _symbolic_slice.bind((torch.zeros(3),)).to_code(helion.Config())
    args = (torch.zeros(6)[1:4], torch.zeros(3))
    with pytest.raises(helion.exc.BackendUnsupported, match="symbolic step"):
        _symbolic_step.bind(args).to_code(helion.Config())


def test_tile_index_plus_a_negative_offset_is_refused() -> None:
    # The subscript takes tile.index + offset from the tile, unwrapped.
    with pytest.raises(helion.exc.BackendUnsupported, match="may be negative"):
        _tile_negative_offset.bind((torch.zeros(32),)).to_code(
            helion.Config(block_sizes=[32])
        )


def test_rank_zero_host_addend_is_read_at_the_atomic() -> None:
    args = (torch.zeros(1), torch.tensor(2.0))
    (launch,) = capture_metal_launches(_host_addend, args, helion.Config())
    assert "static_cast<float>(delta[0])" in _atomic_line(launch.msl.render())


def test_unproven_pairs_are_refused_where_torch_checks_mps_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A pair lane_arg_relations cannot prove apart: a foreign MTLBuffer where
    # torch checks ownership, any two distinct buffers where it cannot.
    args = (torch.empty(4), torch.empty(4), torch.empty(4))
    monkeypatch.setattr(metal_jit, "lane_arg_relations", lambda _: ((0, 2, False),))
    monkeypatch.setattr(
        torch._C, "_mps_host_alias_storage", lambda storage: storage, raising=False
    )
    assert metal_jit._atomic_overlaps(args) == ((0, 2),)
    monkeypatch.delattr(torch._C, "_mps_host_alias_storage")
    assert metal_jit._atomic_overlaps(args) == ()


@helion.kernel(backend="metal", static_shapes=True)
def _tile_2d_add(out: torch.Tensor) -> None:
    for tile_m, tile_n in hl.tile([out.size(0), out.size(1)]):
        hl.atomic_add(out, [tile_m, tile_n], 1.0)


@helion.kernel(backend="metal", static_shapes=False)
def _bucket_add_dynamic(out: torch.Tensor, indices: torch.Tensor) -> None:
    hl.specialize(out.size(0))
    for tile in hl.tile(indices.size(0)):
        hl.atomic_add(out, [indices[tile]], 1.0)


@helion.kernel(backend="metal", static_shapes=True)
def _named_cmb(_cmb_lead: torch.Tensor, indices: torch.Tensor) -> None:
    for tile in hl.tile(indices.size(0)):
        hl.atomic_add(_cmb_lead, [indices[tile]], 1.0)


@helion.kernel(backend="metal", static_shapes=True)
def _no_atomic(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + 1
    return out


@helion.kernel(backend="metal", static_shapes=True)
def _bucket_add(out: torch.Tensor, indices: torch.Tensor) -> None:
    for tile in hl.tile(indices.size(0)):
        hl.atomic_add(out, [indices[tile]], 1.0)


def test_atomic_combine_is_searched_and_its_default_follows_collisions() -> None:
    # Gathered adds, and adds into an expanded view, may give many lanes one
    # address; adds at a tile's own index into a contiguous target give each
    # lane its own.
    indices = torch.empty(4096, dtype=torch.int64)
    few = _bucket_add.bind((torch.zeros(37), indices)).config_spec
    shared = _expanded.bind((torch.zeros(1).expand(67), "relaxed")).config_spec
    own = _tile_past_end.bind((torch.zeros(8),)).config_spec
    # Sliding windows: [0, 1] and [1, 0] name one element.  A dim of size 1
    # and stride 0 names none twice.
    windows = _tile_2d_add.bind((torch.zeros(8).as_strided((4, 5), (1, 1)),))
    row = _tile_2d_add.bind((torch.zeros(5).as_strided((1, 5), (0, 1)),))
    cases = (
        (few, True),
        (shared, True),
        (windows.config_spec, True),
        (own, False),
        (row.config_spec, False),
    )
    for spec, on in cases:
        field = spec._flat_fields()["metal_atomic_combine"]
        assert isinstance(field, EnumFragment)
        assert field.choices == (on, not on)
        assert spec.default_config().config.get("metal_atomic_combine", False) is on
    with pytest.raises(exc.InvalidConfig, match="must be a bool"):
        few.normalize(helion.Config(block_sizes=[32], metal_atomic_combine=1))
    # A config without the key adds lane by lane, as before the key, also as
    # the search takes it in (a seed, a cached config).
    generation = ConfigGeneration(few)
    _, seed = generation.transfer_seed(helion.Config(block_sizes=[32], num_warps=4))
    assert seed.config.get("metal_atomic_combine", False) is False
    # A kernel without atomic adds has no such key to search.
    x = torch.empty(64)
    assert (
        "metal_atomic_combine" not in _no_atomic.bind((x,)).config_spec._flat_fields()
    )
    # Nor a target whose element offsets pass an int, or whose strides a
    # later call may change: its lanes add alone.
    wide = torch.empty_strided((2,), (2**31,), device=torch.device("meta"))
    spec = _expanded.bind((wide, "relaxed")).config_spec
    assert "metal_atomic_combine" not in spec._flat_fields()
    msl = render_msl(
        _expanded,
        (wide, "relaxed"),
        helion.Config(**_POINTWISE.config, metal_atomic_combine=True),
    )
    assert "simd_broadcast_first" not in msl
    args = (torch.zeros(37), indices)
    spec = _bucket_add_dynamic.bind(args).config_spec
    assert "metal_atomic_combine" not in spec._flat_fields()
    msl = render_msl(
        _bucket_add_dynamic,
        args,
        helion.Config(block_sizes=[256], num_warps=8, metal_atomic_combine=True),
    )
    assert "simd_broadcast_first" not in msl


def test_atomic_combine_sums_each_address_per_simd_group() -> None:
    args = (torch.zeros(37), torch.empty(4096, dtype=torch.int64))
    base = {"block_sizes": [256], "num_warps": 8}
    combined = render_msl(
        _bucket_add, args, helion.Config(**base, metal_atomic_combine=True)
    )
    plain = render_msl(
        _bucket_add, args, helion.Config(**base, metal_atomic_combine=False)
    )
    rounds = "_cmb_mine = _cmb_at == ::metal::simd_broadcast_first(_cmb_at);"
    assert combined.count(rounds) == 2
    assert combined.count("simd_sum(_cmb_mine ? _cmb_add : -0.0f)") == 2
    assert "&out[_cmb_at], _cmb_amount," in combined
    assert combined.count("atomic_fetch_add_explicit") == 1
    assert "simd_broadcast_first" not in plain
    assert "atomic_fetch_add_explicit" in _atomic_line(plain)
    # Under a lane fold too; its names keep clear of the kernel's own.
    x = torch.empty(8, 67, dtype=torch.bfloat16)
    folded = render_msl(
        _scatter,
        (x, torch.empty(67, dtype=torch.int64), torch.zeros(3)),
        helion.Config(**_SCATTER.config, metal_atomic_combine=True),
    )
    assert "simd_broadcast_first(_cmb_at)" in folded
    clash = render_msl(
        _named_cmb, args, helion.Config(**base, metal_atomic_combine=True)
    )
    assert "&_cmb_lead[_cmb___at]" in clash
