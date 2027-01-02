"""Pointwise seeds keep the inputs that fit in L2 resident and walk the grid in memory order."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute import (
    _resident_input_eviction_policies,
)
from helion._compiler.cute.autotune.heuristics.cute import _reversed_root_loop_orders
from helion._compiler.cute.target_facts import FALLBACK_L2_BYTES
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.sink_softmax_kernels import sink_normalize
import helion.language as hl

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel


@pytest.fixture(autouse=True)
def _cpu_only() -> Iterator[None]:
    with cpu_render_target():
        yield


def _rope_like(
    grad_q_out: torch.Tensor, grad_k_out: torch.Tensor, cos: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A large stream, a small stream and a broadcast table (rope backward)."""
    batch, _, seq_len, head_dim = grad_q_out.size()
    half = head_dim // 2
    grad_q = torch.empty_like(grad_q_out)
    grad_k = torch.empty_like(grad_k_out)
    cos = cos.expand(batch, seq_len, head_dim).unsqueeze(1)
    for tile_b, tile_t in hl.tile([batch, seq_len]):
        c = cos[tile_b, :, tile_t, :half].float()
        q = grad_q_out[tile_b, :, tile_t, :half].float()
        k = grad_k_out[tile_b, :, tile_t, :half].float()
        grad_q[tile_b, :, tile_t, :half] = (q * c).to(grad_q.dtype)
        grad_k[tile_b, :, tile_t, :half] = (k * c).to(grad_k.dtype)
    return grad_q, grad_k


def _two_streams(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + y[tile]
    return out


def _bind(fn: Callable[..., Any], *args: torch.Tensor) -> BoundKernel:
    kernel = helion.kernel(
        fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="full",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    return cpu_bind(kernel, args)


def _rope_args(k_heads: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # 67 MB query gradient, k_heads * 2.1 MB key gradient, 2 MB table.
    return (
        torch.empty((4, 32, 2048, 128), dtype=torch.bfloat16),
        torch.empty((4, k_heads, 2048, 128), dtype=torch.bfloat16),
        torch.empty((1, 2048, 128), dtype=torch.bfloat16).expand(4, 2048, 128),
    )


def _slots(bound: BoundKernel, tensor: str) -> set[int]:
    return {
        fact.eviction_index
        for fact in bound.config_spec.memory_op_facts
        if fact.kind == "load" and fact.tensor_name == tensor
        if fact.eviction_index is not None
    }


def test_small_inputs_get_l2_last_and_the_large_stream_stays_default() -> None:
    bound = _bind(_rope_like, *_rope_args(k_heads=4))
    with bound.env:
        policies = _resident_input_eviction_policies(
            bound.env, bound.config_spec.memory_op_facts
        )
    assert policies is not None
    spec = bound.config_spec
    assert len(policies) == spec.load_eviction_policies.length
    small = _slots(bound, "grad_k_out") | _slots(bound, "cos")
    large = _slots(bound, "grad_q_out")
    assert small and large
    assert {policies[slot] for slot in small} == {"l2_last"}
    assert {policies[slot] for slot in large} == {""}


def test_inputs_beyond_a_quarter_of_l2_are_not_kept() -> None:
    # 32 key heads: the "small" stream is as large as the query gradient and
    # exceeds a quarter of the fallback L2; only the table stays resident.
    bound = _bind(_rope_like, *_rope_args(k_heads=32))
    with bound.env:
        policies = _resident_input_eviction_policies(
            bound.env, bound.config_spec.memory_op_facts
        )
    assert policies is not None
    assert {policies[slot] for slot in _slots(bound, "cos")} == {"l2_last"}
    assert {policies[slot] for slot in _slots(bound, "grad_k_out")} == {""}
    assert FALLBACK_L2_BYTES // 4 < (4 * 32 * 2048 * 128 * 2)


def test_equal_streams_have_no_resident_variant() -> None:
    bound = _bind(_two_streams, torch.empty((4096, 4096)), torch.empty((4096, 4096)))
    with bound.env:
        assert (
            _resident_input_eviction_policies(
                bound.env, bound.config_spec.memory_op_facts
            )
            is None
        )


def test_sm107_streamed_binary_default_keeps_the_reference_scalar() -> None:
    args = tuple(torch.empty((16384, 8192), dtype=torch.bfloat16) for _ in range(2))
    kernel = helion.kernel(_two_streams, backend="cute", static_shapes=True)
    bound = cpu_bind(kernel, args, capability=(10, 7))
    spec = bound.config_spec
    default = spec.default_config()
    assert spec.compiler_default_config in spec.compiler_seed_configs
    assert _geometry(default) == ((32, 256), (32, 8))
    assert default.config["cute_vector_widths"] == [1, 8]
    assert default.config["loop_orders"] == [[1, 0]]
    assert default.config["load_eviction_policies"] == ["l1_l2_last"] * 2
    assert spec.autotune_reference_config().config["cute_vector_widths"] == [1, 1]
    code = bound.to_code(default)
    assert code.count("_cute_load_l1_l2_evict_last(") == 2
    assert "_cute_store_u16_vec(" in code


@pytest.mark.parametrize(
    "case", ["dynamic", "small", "ragged", "broadcast", "unaligned"]
)
def test_streamed_binary_default_requires_aligned_full_tiles_on_sm107(
    case: str,
) -> None:
    rows, cols = (64, 512) if case == "small" else (16384, 8192)
    if case == "ragged":
        cols += 8
    x = torch.empty((rows, cols), dtype=torch.bfloat16)
    if case == "broadcast":
        y = torch.empty((1, cols), dtype=x.dtype).expand_as(x)
    elif case == "unaligned":
        y = torch.empty(x.numel() + 1, dtype=x.dtype)[1:].view_as(x)
    else:
        y = torch.empty_like(x)
    kernel = helion.kernel(
        _two_streams, backend="cute", static_shapes=case != "dynamic"
    )
    spec = cpu_bind(kernel, (x, y), capability=(10, 7)).config_spec
    assert spec.compiler_default_config is None


def test_reversed_root_loop_order_lists_the_last_axis_first() -> None:
    bound = _bind(_rope_like, *_rope_args(k_heads=4))
    with bound.env:
        assert _reversed_root_loop_orders(bound.env) == [[1, 0]]
    one_axis = _bind(_two_streams, torch.empty((65536,)), torch.empty((65536,)))
    with one_axis.env:
        assert _reversed_root_loop_orders(one_axis.env) is None


def test_persistent_pointwise_seeds_carry_the_resident_and_reversed_siblings() -> None:
    bound = _bind(_rope_like, *_rope_args(k_heads=4))
    seeds = bound.config_spec.compiler_seed_configs
    assert seeds
    with bound.env:
        resident = _resident_input_eviction_policies(
            bound.env, bound.config_spec.memory_op_facts
        )
    plain = [s for s in seeds if not s.config.get("load_eviction_policies")]
    kept = [s for s in seeds if s.config.get("load_eviction_policies") == resident]
    reversed_order = [s for s in kept if s.config.get("loop_orders") == [[1, 0]]]
    assert plain and kept and reversed_order
    # Every geometry gets both siblings and keeps the persistent vector lane.
    assert len(kept) == 2 * len(plain)
    for seed in seeds:
        assert seed.config["cute_vloop_sink"] is True
    # The sibling only changes the eviction list (and the order): same geometry.
    assert {_geometry(s) for s in kept} == {_geometry(s) for s in plain}


def _geometry(seed: helion.Config) -> tuple[tuple[int, ...], tuple[int, ...]]:
    return tuple(seed.config["block_sizes"]), tuple(seed.config["num_threads"])  # pyrefly: ignore[bad-argument-type]


def _gather_rows(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """embedding: rows gathered from a table, a two-axis pointwise tile."""
    out = torch.empty(
        [x.size(0), weight.size(1)], dtype=weight.dtype, device=weight.device
    )
    for tile_b, tile_e in hl.tile([x.size(0), weight.size(1)]):
        out[tile_b, tile_e] = weight[x[tile_b], tile_e]
    return out


def test_two_axis_pointwise_seeds_carry_wide_row_packets() -> None:
    bound = _bind(
        _gather_rows,
        torch.randint(32768, (8192,), dtype=torch.int32),
        torch.empty((32768, 512)),
    )
    seeds = bound.config_spec.compiler_seed_configs
    wide = [s for s in seeds if s.config.get("cute_min_blocks_per_mp") == 1]
    # One seed with the register hint alone and its programmatic-dependent twin
    # (plus their proven-bounds counterparts).
    assert len(wide) >= 2
    for seed in wide:
        blocks = cast("list[int]", seed.config["block_sizes"])
        threads = cast("list[int]", seed.config["num_threads"])
        widths = cast("list[int]", seed.config["cute_vector_widths"])
        layouts = cast("list[str]", seed.config["cute_lane_layouts"])
        # 32-byte fp32 packets: eight lanes across the contiguous axis cover a
        # 256-byte row segment per load, four loads per thread, 32 rows per CTA.
        assert widths[-1] == 8
        assert threads[-1] == 8 and threads[0] == 32
        assert blocks == [32, 256]
        assert layouts[-1] == "strided"
        assert seed.config["loop_orders"] == [[1, 0]]
    assert {bool(s.config.get("cute_pdl")) for s in wide} == {False, True}
    # A one-axis kernel has no row axis to batch: no such seed.
    flat = _bind(_two_streams, torch.empty((65536,)), torch.empty((65536,)))
    assert not [
        s
        for s in flat.config_spec.compiler_seed_configs
        if s.config.get("cute_min_blocks_per_mp") == 1
    ]


@pytest.mark.parametrize(
    ("width", "block_sizes", "num_threads"),
    [
        # 24 packets take eight lanes either way; the tile rounds from 384.
        pytest.param(384, [32, 256], [32, 8], id="384"),
        # 6 packets: the lanes round from six (42 rows) to four (64 rows)
        # and the tile from 96.
        pytest.param(96, [64, 64], [64, 4], id="96"),
    ],
)
def test_wide_row_packets_round_a_row_down_to_a_power_of_two_tile(
    width: int, block_sizes: list[int], num_threads: list[int]
) -> None:
    """A bf16 row of 16-element packets that is not a power of two wide
    rounds the tile and the lanes down to powers of two: the config spec
    rejects other block sizes and thread counts, which would drop the seed
    before the search sees it."""
    bound = _bind(
        _gather_rows,
        torch.randint(32768, (8192,), dtype=torch.int32),
        torch.empty((32768, width), dtype=torch.bfloat16),
    )
    spec = bound.config_spec
    wide = [
        s
        for s in spec.compiler_seed_configs
        if s.config.get("cute_min_blocks_per_mp") == 1
    ]
    assert wide
    for seed in wide:
        assert seed.config["block_sizes"] == block_sizes
        assert seed.config["num_threads"] == num_threads
        assert cast("list[int]", seed.config["cute_vector_widths"])[-1] == 16
        spec.normalized_config(seed)


@pytest.mark.parametrize(
    ("width", "seeded"),
    [(1000, True), (1024, False), (600, False)],
    ids=["ragged", "power of two", "under 7/8 of its tile"],
)
def test_narrow_rows_seed_a_whole_row_tile(width: int, seeded: bool) -> None:
    """Where the pointwise seed flattens a row too narrow for a CTA of
    packets, a row whose length is no power of two also gets a tile of its
    own: a packet per thread across the row, a row per thread row and the
    lanes' math paired.  Its kernel splits no flat offset by the row length
    and loads the broadcast mask as packets.  A power-of-two row, whose flat
    split is shifts and masks, and a row that would leave more than an
    eighth of its tile masked keep the flattened seeds alone."""
    bound = _bind(
        sink_normalize,
        torch.empty((8, 64, width), dtype=torch.bfloat16),
        torch.empty((64, width), dtype=torch.bfloat16),
        torch.empty((8, 64)),
    )
    seeds = bound.config_spec.compiler_seed_configs
    assert seeds[0].config["flatten_loops"] == [True]
    paired = [s for s in seeds if s.config.get("cute_pair_lane_math")]
    if not seeded:
        assert paired == []
        return
    # One row a tile, and four rows of the heads (which the mask does not
    # index) a thread under opt2: each with its proven-bounds counterpart,
    # and the second, whose threads hold four packets, with the strided
    # prefetch twins of a multi-packet tile.
    rows = [s for s in paired if "cute_compiler_pipeline" not in s.config]
    shared = [s for s in paired if s.config.get("cute_compiler_pipeline") == "opt2"]
    assert len(rows) + len(shared) == len(paired)
    assert [bool(s.config.get("cute_proven_bounds")) for s in rows] == [False, True]
    assert [bool(s.config.get("cute_proven_bounds")) for s in shared[:2]] == [
        False,
        True,
    ]
    assert [s.config.get("cute_packet_prefetch") for s in shared[2:]] == [None, 2]
    for family, blocks in ((rows, (1, 1, 1024)), (shared, (4, 1, 1024))):
        for seed in family:
            assert _geometry(seed) == (blocks, (1, 1, 128))
            assert seed.config["cute_vector_widths"] == [1, 1, 8]
            assert not any(cast("list[bool]", seed.config.get("flatten_loops", [])))
            # The search space holds the seed as it is planted.
            normalized = bound.config_spec.normalized_config(seed)
            assert _geometry(normalized) == (blocks, (1, 1, 128))
            assert normalized.config.get(
                "cute_compiler_pipeline", "default"
            ) == seed.config.get("cute_compiler_pipeline", "default")
    code = bound.to_code(rows[0])
    assert f"% {width}" not in code and f"// {width}" not in code
    assert code.count("ir.VectorType.get([8], cutlass.Uint16.mlir_type)") == 2
    assert "_cute_exp_f32x2_parts(" in code


def _rolled_windows(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A window shift: out's [z, y] row is x's row ((z + 3) % Z) * Y + y, a row
    index that reads tile_z.index and tile_y.index (Swin's window roll)."""
    z_size, y_size = out.size(0), out.size(1)
    for tile_z, tile_y, tile_x in hl.tile(out.size()):
        rows = ((tile_z.index[:, None] + 3) % z_size) * y_size + tile_y.index[None, :]
        out[tile_z, tile_y, tile_x] = x[rows, tile_x] * 2
    return out


def test_narrow_tiles_kept_whole_seed_a_cta_of_rows() -> None:
    """A kernel that reads its tile indices keeps its tile axes, which the
    pointwise seed then sizes to the 128-wide contiguous axis alone: 16
    threads per CTA.  The row tile fills a 128-thread CTA with eight rows of
    16 packets, from the innermost outer axis whose extent eight divides (z,
    past a y of 7, which would leave an eighth of the CTA masked off), and
    walks the contiguous axis fastest: its 16 lanes are thread x, so a warp
    reads two whole rows."""
    bound = _bind(
        _rolled_windows,
        torch.empty((64 * 7, 128), dtype=torch.bfloat16),
        torch.empty((64, 7, 128), dtype=torch.bfloat16),
    )
    seeds = bound.config_spec.compiler_seed_configs
    assert _geometry(seeds[0]) == ((1, 1, 128), (0, 0, 16))
    assert not any(cast("list[bool]", seeds[0].config.get("flatten_loops", [])))
    rows = [s for s in seeds if _geometry(s) == ((8, 1, 128), (8, 1, 16))]
    # The seed and its proven-bounds counterpart.
    assert sorted(bool(s.config.get("cute_proven_bounds")) for s in rows) == [
        False,
        True,
    ]
    for seed in rows:
        assert seed.config["cute_vector_widths"] == [1, 1, 8]
        assert seed.config["loop_orders"] == [[2, 1, 0]]
        bound.config_spec.normalized_config(seed)
    code = bound.to_code(rows[0])
    assert code.count("ir.VectorType.get([8], cutlass.Uint16.mlir_type)") >= 1
    assert "block=(16, 8, 1)" in code


def _rolled_partition(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Swin's shifted window partition: out's row (z, y) is x's row ((z + 3)
    % Z, y), scaled per channel, stored at the window's position ((z % 4) *
    Z / 4 + z // 4, y): a store into another layout, which no packet tile
    seed plants."""
    rows_total, channels = x.shape
    z_size = rows_total // 7
    for tile_z, tile_y, tile_x in hl.tile([z_size, 7, channels]):
        z = tile_z.index[:, None]
        rows = ((z + 3) % z_size) * 7 + tile_y.index[None, :]
        dest = ((z % 4) * (z_size // 4) + z // 4) * 7 + tile_y.index[None, :]
        scaled = x[rows, tile_x].to(torch.float32) * w[tile_x].to(torch.float32)
        out[dest, tile_x] = scaled.to(out.dtype)
    return out


@pytest.mark.parametrize(
    ("channels", "planted"), [(128, True), (256, False), (512, False)]
)
def test_a_cta_of_rows_only_where_a_row_leaves_its_warp_idle(
    channels: int, planted: bool
) -> None:
    """At 128 channels a row is 16 packets of eight, half a warp: the row tile
    puts eight rows in a 128-thread CTA.  At 256 a row is 32 packets, a whole
    warp (at 512 two): the primary's CTA fills its warps, and no CTA of rows
    is planted."""
    bound = _bind(
        _rolled_partition,
        torch.empty((448 * 7, channels), dtype=torch.bfloat16),
        torch.empty(channels, dtype=torch.bfloat16),
        torch.empty((448 * 7, channels), dtype=torch.bfloat16),
    )
    seeds = bound.config_spec.compiler_seed_configs
    lanes = channels // 8
    assert _geometry(seeds[0]) == ((1, 1, channels), (0, 0, lanes))
    rows = [
        s
        for s in seeds
        if _geometry(s) == ((128 // lanes, 1, channels), (128 // lanes, 1, lanes))
    ]
    assert bool(rows) == planted


@pytest.mark.usefixtures("seeds_by_structure")
def test_a_row_tile_another_family_plants_is_not_planted_twice() -> None:
    """With a y of 8 the rows go to y, whose tile of 8 rows of 16 packets
    the packet tile family already plants, its lanes on thread x too: the
    row tile adds no second copy of it."""
    bound = _bind(
        _rolled_windows,
        torch.empty((64 * 8, 128), dtype=torch.bfloat16),
        torch.empty((64, 8, 128), dtype=torch.bfloat16),
    )
    tiles = [
        s
        for s in bound.config_spec.compiler_seed_configs
        if _geometry(s) == ((1, 8, 128), (1, 8, 16))
    ]
    # Only the packet tile family's, which carries its guarded lanes.
    assert tiles
    assert all(s.config.get("cute_guarded_lanes") for s in tiles)


@pytest.mark.parametrize(
    ("queries", "geometry", "shared_blocks"),
    [
        (64, ((1, 2, 512), (1, 2, 64)), (4, 2, 512)),
        (1, ((2, 1, 512), (2, 1, 64)), None),
    ],
    ids=["queries", "heads"],
)
def test_a_row_tile_takes_its_rows_from_an_outer_axis_long_enough(
    queries: int,
    geometry: tuple[tuple[int, ...], tuple[int, ...]],
    shared_blocks: tuple[int, ...] | None,
) -> None:
    """A 504-wide row spans 64 lanes of eight, so a 128-thread CTA takes two
    rows: from the queries' axis, or from the heads when it holds one.  The
    second seed's threads walk four heads each beside the queries' rows; the
    heads that already hold the CTA's rows get no second seed."""
    bound = _bind(
        sink_normalize,
        torch.empty((8, queries, 504), dtype=torch.bfloat16),
        torch.empty((queries, 504), dtype=torch.bfloat16),
        torch.empty((8, queries)),
    )
    paired = [
        s
        for s in bound.config_spec.compiler_seed_configs
        if s.config.get("cute_pair_lane_math")
    ]
    rows = [s for s in paired if "cute_compiler_pipeline" not in s.config]
    shared = [s for s in paired if s.config.get("cute_compiler_pipeline") == "opt2"]
    assert rows and len(rows) + len(shared) == len(paired)
    for seed in rows:
        assert _geometry(seed) == geometry
    assert bool(shared) is (shared_blocks is not None)
    for seed in shared:
        assert _geometry(seed) == (shared_blocks, geometry[1])


def _unmasked_normalize(x: torch.Tensor, total: torch.Tensor) -> torch.Tensor:
    """``sink_normalize`` without its mask: every packet operand indexes
    every axis."""
    out = torch.empty_like(x)
    for tile_h, tile_q, tile_k in hl.tile(x.size()):
        e = torch.exp(x[tile_h, tile_q, tile_k].float())
        out[tile_h, tile_q, tile_k] = (e / total[tile_h, tile_q][:, :, None]).to(
            out.dtype
        )
    return out


@pytest.mark.parametrize("case", ["no shared operand", "two heads"])
def test_a_row_tile_without_rows_to_share_keeps_the_one_seed(case: str) -> None:
    """The second row tile walks four rows of an axis that a packet operand
    does not index: a kernel whose packet operands all index every axis has
    none, and neither has one whose shared axis is shorter than four rows."""
    if case == "two heads":
        bound = _bind(
            sink_normalize,
            torch.empty((2, 64, 1000), dtype=torch.bfloat16),
            torch.empty((64, 1000), dtype=torch.bfloat16),
            torch.empty((2, 64)),
        )
    else:
        bound = _bind(
            _unmasked_normalize,
            torch.empty((8, 64, 1000), dtype=torch.bfloat16),
            torch.empty((8, 64)),
        )
    paired = [
        s
        for s in bound.config_spec.compiler_seed_configs
        if s.config.get("cute_pair_lane_math")
    ]
    assert paired
    for seed in paired:
        assert "cute_compiler_pipeline" not in seed.config
        assert _geometry(seed)[0] == (1, 1, 1024)


def test_resident_policy_skips_a_pruned_load() -> None:
    def branchy(x: torch.Tensor, b: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        m, n = x.shape
        out = torch.empty_like(x)
        for tm, tn in hl.tile([m, n]):
            scale = b[tn]
            if tn.block_size > 2048:
                scale = scale + s[tn]
            out[tm, tn] = x[tm, tn] * scale[None, :] + b[tn][None, :]
        return out

    bound = _bind(
        branchy, torch.empty(4096, 4096), torch.empty(4096), torch.empty(4096)
    )
    policies = [
        s.get("load_eviction_policies")
        for s in bound.config_spec.compiler_seed_configs
        if s.block_sizes == [1, 2048]
    ]
    assert ["l2_last", "", "l2_last", ""] in policies
    assert ["l2_last", "l2_last", "", "l2_last"] not in policies
