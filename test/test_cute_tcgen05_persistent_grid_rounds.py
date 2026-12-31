"""``tcgen05_persistent_grid_rounds``: the clusters a static-persistent launch
of several rounds takes (``TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY``)."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.mma_support import get_cute_mma_support
from helion._compiler.cute.strategies import TCGEN05_PERSISTENT_GRID_ROUNDS_CHOICES
from helion._compiler.cute.strategies import TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY
from helion._compiler.cute.strategies import even_round_grid
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import surface
from helion._compiler.cute.tcgen05_constants import tcgen05_last_wave_idle_sms
from helion._testing import DEVICE
from helion._testing import import_example
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import batched_gemm
from helion._testing.cute_dense_tcgen05 import bf16_mm_args
from helion._testing.cute_dense_tcgen05 import cpu_codegen_target
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion._testing.cute_operand_prologue_kernels import k_gelu_a
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_generation import ConfigGeneration
from helion.exc import InvalidConfig

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

ROUNDS = TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY

# Persistent CTA pairs, the 2x2 cluster of pairs on the co-resident clusters,
# and one-CTA tiles.
PAIR = {
    "block_sizes": [256, 256, 64],
    "pid_type": "persistent_interleaved",
    "tcgen05_cta_group": "two",
    "tcgen05_cluster_m": 2,
    "tcgen05_cluster_n": 1,
    "tcgen05_ab_stages": 6,
    "tcgen05_acc_stages": 2,
    "tcgen05_c_stages": 2,
}
CLUSTER = {
    **PAIR,
    "pid_type": "persistent_blocked",
    "tcgen05_cluster_n": 2,
    "tcgen05_persistent_grid_cap": "resident_clusters",
}
ONE_CTA = {
    "block_sizes": [64, 64, 64],
    "pid_type": "persistent_interleaved",
    "tcgen05_ab_stages": 12,
    "tcgen05_acc_stages": 1,
    "tcgen05_c_stages": 2,
}


@pytest.fixture
def cpu_codegen() -> Iterator[None]:
    with cpu_codegen_target((10, 3)), forbid_cuda_work():
        yield


def _bind(m: int, n: int, k: int) -> BoundKernel:
    """``plain_mm`` over bf16 operands with an N-major B."""
    return plain_mm._bind_isolated(
        (
            torch.empty((m, k), dtype=torch.bfloat16),
            torch.empty((k, n), dtype=torch.bfloat16),
        )
    )


def _launch_clusters(source: str, **host: int) -> int:
    """The z extent of the launch grid in ``source`` under the host values
    ``host`` (``_NUM_SM``, ``_MAX_ACTIVE_CLUSTERS``, the block sizes)."""
    launches = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_launcher"
    ]
    assert len(launches) == 1
    grid = launches[0].args[1]
    assert isinstance(grid, ast.Tuple) and len(grid.elts) == 3
    return eval(compile(ast.Expression(grid.elts[2]), "<grid>", "eval"), dict(host))


def test_the_even_grid_takes_the_caps_rounds_on_the_fewest_clusters() -> None:
    for cap in (1, 2, 33, 37, 76, 152):
        for tiles in (0, 1, cap - 1, cap, cap + 1, 2 * cap, 2 * cap + 1, 64, 512, 999):
            grid = even_round_grid(tiles, cap)
            if tiles <= cap:
                # one round: a cluster per tile, as the cap grid
                assert grid == tiles
                continue
            rounds = -(-tiles // cap)
            assert grid <= cap
            assert -(-tiles // grid) == rounds
            assert grid == 1 or -(-tiles // (grid - 1)) > rounds
    assert even_round_grid(64, 37) == 32
    assert even_round_grid(512, 76) == 74
    assert even_round_grid(96, 37) == 32


@pytest.mark.usefixtures("cpu_codegen")
def test_the_even_grid_renders_in_the_launch_and_nowhere_else() -> None:
    # bf16 256x32768x4096 on 256x256 pairs in 2x2 clusters: 64 clusters.
    bound = _bind(256, 32768, 4096)
    cap = bound.to_code(helion.Config(**CLUSTER))
    even = bound.to_code(helion.Config(**CLUSTER, **{ROUNDS: "even"}))
    assert bound.to_code(helion.Config(**CLUSTER, **{ROUNDS: "cap"})) == cap
    changed = [
        (old, new)
        for old, new in zip(cap.splitlines(), even.splitlines(), strict=True)
        if old != new
    ]
    assert len(changed) == 1
    assert changed[0][0].lstrip().startswith("_launcher(")
    host = {"_BLOCK_SIZE_0": 256, "_BLOCK_SIZE_1": 256, "_NUM_SM": 152}
    for resident, cap_grid, even_grid in (
        (37, 37, 32),  # two rounds, 27 clusters in the second
        (33, 33, 32),
        (20, 20, 16),  # four rounds
        (64, 64, 64),  # one round: a cluster per tile either way
        (100, 64, 64),
    ):
        assert _launch_clusters(cap, **host, _MAX_ACTIVE_CLUSTERS=resident) == cap_grid
        assert (
            _launch_clusters(even, **host, _MAX_ACTIVE_CLUSTERS=resident) == even_grid
        )
    # pairs take one per two SMs: 512 tiles in seven rounds, on 74 of the 76
    pairs = _bind(512, 65536, 512)
    even = pairs.to_code(helion.Config(**PAIR, **{ROUNDS: "even"}))
    assert _launch_clusters(even, **host) == 74
    assert _launch_clusters(pairs.to_code(helion.Config(**PAIR)), **host) == 76
    # one-CTA tiles one per SM: 256 tiles in two rounds
    ones = _bind(64, 16384, 1024)
    host = {"_BLOCK_SIZE_0": 64, "_BLOCK_SIZE_1": 64, "_NUM_SM": 152}
    even = ones.to_code(helion.Config(**ONE_CTA, **{ROUNDS: "even"}))
    assert _launch_clusters(even, **host) == 128
    assert _launch_clusters(ones.to_code(helion.Config(**ONE_CTA)), **host) == 152


@pytest.mark.usefixtures("cpu_codegen")
def test_the_cap_grid_is_the_implicit_default_and_other_launches_refuse_even() -> None:
    bound = _bind(256, 32768, 4096)
    spec = bound.config_spec
    for config in (dict(CLUSTER), {**CLUSTER, ROUNDS: "cap"}):
        spec.normalize(config)
        assert config.get(ROUNDS, "cap") == "cap"
    assert spec.default_config().config.get(ROUNDS, "cap") == "cap"
    for override in (
        {"pid_type": "flat"},
        {"tcgen05_persistence_model": "clc_persistent"},
    ):
        config = {**PAIR, ROUNDS: "even", **override}
        with pytest.raises(InvalidConfig, match=ROUNDS):
            spec.normalize(dict(config))
        spec.normalize(config, _fix_invalid=True)
        assert config.get(ROUNDS, "cap") == "cap"
    with pytest.raises(InvalidConfig, match=ROUNDS):
        spec.normalize({**PAIR, ROUNDS: "odd"})


@pytest.mark.usefixtures("cpu_codegen")
def test_the_search_keeps_even_where_the_launch_walks_several_rounds() -> None:
    bound = _bind(256, 32768, 4096)
    spec = bound.config_spec
    fragment = spec._flat_fields()[ROUNDS]
    assert isinstance(fragment, EnumFragment)
    assert fragment.choices == TCGEN05_PERSISTENT_GRID_ROUNDS_CHOICES
    assert fragment.search_choices is None
    state = spec.tcgen05
    # 64 clusters on at most 152 // 4 co-resident ones (two rounds, on 32),
    # 128 pairs on 76 (two rounds, on 64)
    assert repair.even_grid_differs(state, CLUSTER) is True
    assert repair.even_grid_differs(state, PAIR) is True
    # Two CTAs an SM (``num_sm_multiplier``) do not raise the cap of a 2x2
    # launch, the driver's count of co-resident clusters; they double the
    # pairs', and 128 pair tiles on 152 pairs are one round.
    assert repair.even_grid_differs(state, {**CLUSTER, "num_sm_multiplier": 2}) is True
    assert repair.even_grid_differs(state, {**PAIR, "num_sm_multiplier": 2}) is False
    # the 64 clusters under the pair cap (one per two SMs) are one round
    one_round = {**CLUSTER, "tcgen05_persistent_grid_cap": "sm_pairs"}
    assert repair.even_grid_differs(state, one_round) is False
    # a swizzle that divides the 128 N tiles pads no slot
    assert repair.even_grid_differs(state, {**PAIR, "tcgen05_l2_swizzle_size": 8})
    assert repair.even_grid_differs(state, {**PAIR, "pid_type": "flat"}) is False
    fallback = {**CLUSTER, "tcgen05_fallback_cluster": True}
    assert repair.even_grid_differs(state, fallback) is False
    pair_fallback = {**PAIR, "tcgen05_fallback_cluster": True, ROUNDS: "even"}
    with bound.env:
        generator = ConfigGeneration(spec)

        def canonical(values: dict[str, object]) -> dict[str, object]:
            flat = generator.flatten(helion.Config(**values))
            return generator.canonicalize_flat(flat)[1].config

        assert canonical({**CLUSTER, ROUNDS: "even"})[ROUNDS] == "even"
        assert canonical({**PAIR, ROUNDS: "even"})[ROUNDS] == "even"
        # one round: both grids launch a cluster per tile, one kernel
        assert canonical({**one_round, ROUNDS: "even"})[ROUNDS] == "cap"
        assert canonical({**PAIR, "pid_type": "flat", ROUNDS: "even"})[ROUNDS] == "cap"
        # a sampled fallback that a pair cannot take is dropped, and the
        # pair's grid stays the sample's
        repaired = canonical(pair_fallback)
        assert repaired.get("tcgen05_fallback_cluster", False) is False
        assert repaired[ROUNDS] == "even"
    # The repair judges the swizzle the sample ends up with: bf16
    # 8192x1024x512 sampled on 256x128 pairs at a swizzle of 8 is projected
    # onto 256x256 pairs (4 N tiles), where the swizzle is clamped to 4 and
    # pads nothing: 128 pair tiles in two rounds, on 64 pairs.
    clamped = _bind(8192, 1024, 512)
    sample = {
        **PAIR,
        "block_sizes": [256, 128, 64],
        "tcgen05_cta_group": "auto",
        "tcgen05_l2_swizzle_size": 8,
        "tcgen05_tvm_ffi_launch": False,
        ROUNDS: "even",
    }
    with clamped.env:
        generator = ConfigGeneration(clamped.config_spec)
        flat = generator.flatten(helion.Config(**sample))
        repaired = generator.canonicalize_flat(flat)[1].config
    assert repaired["block_sizes"] == [256, 256, 64]
    assert repaired["tcgen05_l2_swizzle_size"] == 4
    assert repaired[ROUNDS] == "even"
    # tiles that fill the cap's rounds launch the cap's clusters either way:
    # 152 pair tiles on 76 pairs
    full = _bind(256, 38912, 512)
    assert repair.even_grid_differs(full.config_spec.tcgen05, PAIR) is False
    # the same tiles in 2x2 clusters are 76 clusters on the device's
    # co-resident ones, which the config bounds by 38 and does not count:
    # two full rounds of 38 are three rounds of 37, so the value is kept
    assert repair.even_grid_differs(full.config_spec.tcgen05, CLUSTER) is None
    with full.env:
        generator = ConfigGeneration(full.config_spec)
        flat = generator.flatten(helion.Config(**CLUSTER, **{ROUNDS: "even"}))
        assert generator.canonicalize_flat(flat)[1].config[ROUNDS] == "even"
        flat = generator.flatten(helion.Config(**PAIR, **{ROUNDS: "even"}))
        assert generator.canonicalize_flat(flat)[1].config[ROUNDS] == "cap"


@pytest.mark.usefixtures("cpu_codegen")
def test_the_seeds_of_a_launch_of_several_rounds_carry_the_even_grid() -> None:
    bound = _bind(256, 32768, 4096)
    spec = bound.config_spec
    seeds = [*spec.compiler_seed_configs, *spec.autotune_seed_configs()]
    default = spec.compiler_default_config
    several = 0
    for seed in seeds:
        differs = repair.even_grid_differs(spec.tcgen05, seed.config)
        if seed.config.get(ROUNDS, "cap") == "even":
            assert differs is True
            several += 1
        elif differs is True:
            # only the kernel's own default keeps the cap grid
            assert seed == default
    assert several
    # the kernel that runs without autotuning keeps the cap grid
    assert spec.default_config().config.get(ROUNDS, "cap") == "cap"
    # a launch of one round seeds no even grid
    small = _bind(1024, 1024, 1024).config_spec
    for seed in (*small.compiler_seed_configs, *small.autotune_seed_configs()):
        assert seed.config.get(ROUNDS, "cap") == "cap" or (
            repair.even_grid_differs(small.tcgen05, seed.config) is True
        )


@pytest.mark.usefixtures("cpu_codegen")
def test_the_direct_entry_projection_keeps_the_even_grid() -> None:
    # A sample that asks for the FFI direct entry is projected onto that
    # family's one validated seed (128 pair tiles on 76 pairs here); the
    # grid it drew survives, and the entry's launch takes it.
    bound = _bind(256, 32768, 4096)
    spec = bound.config_spec
    (entry,) = [
        seed
        for seed in spec.compiler_seed_configs
        if seed.config.get("tcgen05_tvm_ffi_launch") is True
    ]
    assert entry.config[ROUNDS] == "even"
    with bound.env:
        generator = ConfigGeneration(spec)
        _flat, canonical = generator.canonicalize_flat(generator.flatten(entry))
        cap = helion.Config.from_dict({**entry.config, ROUNDS: "cap"})
        _flat, capped = generator.canonicalize_flat(generator.flatten(cap))
    assert canonical.config["tcgen05_tvm_ffi_launch"] is True
    assert canonical.config[ROUNDS] == "even"
    assert capped.config[ROUNDS] == "cap"
    host = {"_BLOCK_SIZE_0": 256, "_BLOCK_SIZE_1": 256, "_NUM_SM": 152}
    assert _launch_clusters(bound.to_code(canonical), **host) == 64
    assert _launch_clusters(bound.to_code(capped), **host) == 76


@pytest.mark.usefixtures("cpu_codegen")
def test_a_fallback_cluster_and_a_padding_swizzle_keep_the_cap_grid() -> None:
    bound = _bind(256, 32768, 4096)
    spec = bound.config_spec
    # a fallback cluster fills every SM: the knob is refused beside it
    fallback = {**CLUSTER, "tcgen05_fallback_cluster": True, ROUNDS: "even"}
    with pytest.raises(InvalidConfig, match=ROUNDS):
        spec.normalize(dict(fallback))
    spec.normalize(fallback, _fix_invalid=True)
    assert fallback.get(ROUNDS, "cap") == "cap"
    # bf16 256x25600x512 on 256x256 pairs at a swizzle of 8: 100 N tiles in
    # 104 slots on 76 pairs. The walk over padding slots has no round count
    # to keep (50 pairs would walk three slots each), so the launch is the
    # cap grid's whatever the knob, and the search returns it to "cap".
    padded_bound = _bind(256, 25600, 512)
    padded = {**PAIR, "tcgen05_l2_swizzle_size": 8}
    state = padded_bound.config_spec.tcgen05
    assert repair.even_grid_differs(state, PAIR) is True
    assert repair.even_grid_differs(state, padded) is False
    cap = padded_bound.to_code(helion.Config(**padded))
    assert padded_bound.to_code(helion.Config(**padded, **{ROUNDS: "even"})) == cap
    host = {"_BLOCK_SIZE_0": 256, "_BLOCK_SIZE_1": 256, "_NUM_SM": 152}
    assert _launch_clusters(cap, **host) == 76
    even = padded_bound.to_code(helion.Config(**PAIR, **{ROUNDS: "even"}))
    assert _launch_clusters(even, **host) == 50
    with padded_bound.env:
        generator = ConfigGeneration(padded_bound.config_spec)
        flat = generator.flatten(helion.Config(**padded, **{ROUNDS: "even"}))
        assert generator.canonicalize_flat(flat)[1].config[ROUNDS] == "cap"


def test_the_warm_up_counts_the_idle_sms_of_the_grid_the_launch_takes() -> None:
    # A K-major pair grid takes the dependent-launch warm-up by the SMs its
    # last wave leaves idle. bf16 2000x4608x768 on 256x256 pairs is 144 tiles
    # on the GB300 target's 74 pairs: the cap grid's second wave runs 70
    # pairs (8 idle SMs: the warm-up), the even grid's 72 (4: none). (The M
    # edge keeps the grid on the warm-up: a grid of whole tiles with this
    # ring takes the bulk TMA prefetch under either grid,
    # ``tcgen05_tma_l2_prefetch_kblocks``.)
    def code(**overrides: object) -> str:
        with gb300_target(), forbid_cuda_work():
            bound = plain_mm_into._bind_isolated(bf16_mm_args(2000, 4608, 768))
            return bound.to_code(helion.Config(**PAIR, cute_pdl=True, **overrides))

    host = {"_BLOCK_SIZE_0": 256, "_BLOCK_SIZE_1": 256, "_NUM_SM": 148}
    warm = "tcgen05_l2_warm_release"
    cap, even = code(), code(**{ROUNDS: "even"})
    assert warm in cap and warm not in even
    assert _launch_clusters(cap, **host) == 74
    assert _launch_clusters(even, **host) == 72
    # A swizzle of 4 pads the 18 N tiles: the launch keeps the cap grid
    # under either value, and so does the warm-up's count.
    padded = code(tcgen05_l2_swizzle_size=4)
    assert warm in padded
    assert code(tcgen05_l2_swizzle_size=4, **{ROUNDS: "even"}) == padded
    assert _launch_clusters(padded, **host) == 74


@pytest.mark.usefixtures("cpu_codegen")
def test_a_swapped_tile_counts_its_tiles_on_the_kernels_axes() -> None:
    # fp16 2048x4096x2048 into an argument: the swapped seeds
    # (``tcgen05_swap_ab``) tile the program's M by their aligned width of
    # 240 and its N by a block, as the kernel's N and M. On 256 x 240 tiles
    # 16 x 9 pairs are two rounds of the 76 pairs (72 with the even grid);
    # on 512 x 240 tiles 8 x 9 pairs are one round, where the program's axes
    # would count 8 x 18 and name an even grid that is the cap's.
    operands = (
        torch.empty((2048, 2048), dtype=torch.float16),
        torch.empty((2048, 4096), dtype=torch.float16),
        torch.empty((2048, 4096), dtype=torch.float16),
    )
    bound = plain_mm_into._bind_isolated(operands)
    spec = bound.config_spec
    launches: dict[int, tuple[int, int]] = {}
    for seed in (*spec.compiler_seed_configs, *spec.autotune_seed_configs()):
        config = dict(seed.config)
        if (
            config.get("tcgen05_swap_ab") is not True
            or config.get("tcgen05_tile_n") != 240
            or config.get("tcgen05_cluster_m") != 2
        ):
            continue
        marked = config.pop(ROUNDS, "cap")
        differs = repair.even_grid_differs(spec.tcgen05, config)
        host = {
            "_BLOCK_SIZE_0": 240,
            "_BLOCK_SIZE_1": config["block_sizes"][1],
            "_NUM_SM": 152,
        }
        cap = _launch_clusters(bound.to_code(helion.Config(**config)), **host)
        even = _launch_clusters(
            bound.to_code(helion.Config(**config, **{ROUNDS: "even"})), **host
        )
        assert differs is (cap != even)
        assert marked == ("even" if differs else "cap")
        launches[config["block_sizes"][1]] = (cap, even)
    assert launches == {256: (76, 72), 512: (72, 72)}


@pytest.mark.usefixtures("cpu_codegen")
def test_a_reordered_walk_keeps_a_value_the_config_cannot_count() -> None:
    # bf16 1536x704x512 on 64x64 one-CTA tiles: 24 M by 11 N tiles. At a
    # swizzle of 4 the walk pads its dim 1 where that carries the N tiles
    # (the tile order) and not where it carries the M tiles (the reversed
    # loop order). The config places dim 1 only for the tile order.
    bound = _bind(1536, 704, 512)
    state = bound.config_spec.tcgen05
    host = {"_BLOCK_SIZE_0": 64, "_BLOCK_SIZE_1": 64, "_NUM_SM": 152}
    swizzled = {**ONE_CTA, "tcgen05_ab_stages": 8, "tcgen05_l2_swizzle_size": 4}
    assert repair.even_grid_differs(state, swizzled) is False
    cap = bound.to_code(helion.Config(**swizzled))
    assert bound.to_code(helion.Config(**swizzled, **{ROUNDS: "even"})) == cap
    assert _launch_clusters(cap, **host) == 152
    reordered = {**swizzled, "loop_orders": [[1, 0]]}
    assert repair.even_grid_differs(state, reordered) is None
    even = bound.to_code(helion.Config(**reordered, **{ROUNDS: "even"}))
    # 264 tiles in two rounds, on 132 SMs
    assert _launch_clusters(even, **host) == 132
    assert _launch_clusters(bound.to_code(helion.Config(**reordered)), **host) == 152
    with bound.env:
        generator = ConfigGeneration(bound.config_spec)
        flat = generator.flatten(helion.Config(**reordered, **{ROUNDS: "even"}))
        assert generator.canonicalize_flat(flat)[1].config[ROUNDS] == "even"


@pytest.mark.usefixtures("cpu_codegen")
def test_a_batched_walk_may_carry_its_batch_on_the_swizzled_dim() -> None:
    # bf16 8 x 768x768x512 on 64x64 one-CTA tiles, batch fastest: 8 batches
    # by 12 M by 12 N tiles, 1152 in all, at a swizzle of 8. The walk pads
    # its dim 1 where that carries the M tiles (the tile order) and not where
    # it carries the batch (a reordered loop); the config places neither, so
    # it keeps the value, and the launch decides.
    kernel = helion.kernel(
        batched_gemm, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = kernel._bind_isolated(
        (
            torch.empty((8, 768, 512), dtype=torch.bfloat16),
            torch.empty((8, 512, 768), dtype=torch.bfloat16),
        )
    )
    state = bound.config_spec.tcgen05
    host = {
        "_BLOCK_SIZE_0": 1,
        "_BLOCK_SIZE_1": 64,
        "_BLOCK_SIZE_2": 64,
        "_NUM_SM": 152,
    }
    base = {
        "block_sizes": [1, 64, 64, 64],
        "pid_type": "persistent_interleaved",
        "tcgen05_ab_stages": 8,
        "tcgen05_acc_stages": 1,
        "tcgen05_c_stages": 2,
        "tcgen05_batch_raster": "batch_fastest",
    }
    assert repair.even_grid_differs(state, base) is True
    swizzled = {**base, "tcgen05_l2_swizzle_size": 8}
    assert repair.even_grid_differs(state, swizzled) is None
    cap = bound.to_code(helion.Config(**swizzled))
    assert bound.to_code(helion.Config(**swizzled, **{ROUNDS: "even"})) == cap
    assert _launch_clusters(cap, **host) == 152
    reordered = {**swizzled, "loop_orders": [[1, 0, 2]]}
    assert repair.even_grid_differs(state, reordered) is None
    even = bound.to_code(helion.Config(**reordered, **{ROUNDS: "even"}))
    # eight rounds, on 144 SMs
    assert _launch_clusters(even, **host) == 144
    assert _launch_clusters(bound.to_code(helion.Config(**reordered)), **host) == 152
    # A batch that is not static is not counted: the state then holds one
    # batch's tiles (144 here, one round for a batch known to be one), and
    # the config cannot say.
    multiplier = state.matmul_leading_work_multiplier
    state.matmul_leading_work_multiplier = 1
    try:
        assert repair.even_grid_differs(state, base) is False
        state.matmul_leading_extent_static = False
        assert repair.even_grid_differs(state, base) is None
    finally:
        state.matmul_leading_extent_static = True
        state.matmul_leading_work_multiplier = multiplier
    # a swizzle that divides none of the three counts pads whatever the walk:
    # 12 batches of the same tiles at a swizzle of 8
    twelve = kernel._bind_isolated(
        (
            torch.empty((12, 768, 512), dtype=torch.bfloat16),
            torch.empty((12, 512, 768), dtype=torch.bfloat16),
        )
    )
    assert repair.even_grid_differs(twelve.config_spec.tcgen05, base) is True
    assert repair.even_grid_differs(twelve.config_spec.tcgen05, swizzled) is False


@pytest.mark.usefixtures("cpu_codegen")
def test_a_grouped_gemm_has_no_such_coordinate() -> None:
    grouped = import_example("grouped_gemm").grouped_gemm_jagged
    kernel = helion.kernel(
        grouped.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        cute_segmented_matmul_tiling=True,
    )
    bound = kernel._bind_isolated(
        (
            torch.empty(640, 256, dtype=torch.bfloat16),
            torch.empty(256, 128, dtype=torch.bfloat16),
            torch.tensor([0, 64, 192, 384, 640], dtype=torch.int32),
        )
    )
    spec = bound.config_spec
    assert spec.tcgen05.grouped_worklist_smem_facts is not None
    assert ROUNDS not in spec._flat_fields()
    for seed in (*spec.compiler_seed_configs, *spec.autotune_seed_configs()):
        assert seed.config.get(ROUNDS, "cap") == "cap"


@pytest.mark.usefixtures("cpu_codegen")
def test_a_kernel_with_an_operand_prologue_keeps_the_cap_grid() -> None:
    # A persistent launch behind an operand prologue, a TMEM-A ring or a
    # side K-reduction (``prologue_active``) was never run on the even grid:
    # the knob is no coordinate of such a kernel, none of its seeds names
    # it, and a config that does is refused, also where the launch walks its
    # tiles in several rounds (128 pair tiles on 76 pairs).
    bound = cpu_bind(
        k_gelu_a,
        (
            torch.empty((2048, 3072), dtype=torch.bfloat16),
            torch.empty((3072, 4096), dtype=torch.bfloat16),
        ),
    )
    spec = bound.config_spec
    state = spec.tcgen05
    assert state.prologue_active and state.search_enabled
    assert not surface.persistent_grid_rounds_search_enabled(state)
    assert ROUNDS not in spec._flat_fields()
    seeds = spec.compiler_seed_configs
    assert seeds and {seed.config.get(ROUNDS, "cap") for seed in seeds} == {"cap"}
    pair = next(
        seed.config
        for seed in seeds
        if seed.config["block_sizes"] == [256, 256, 64]
        and seed.config["tcgen05_cluster_m"] == 2
    )
    assert repair.even_grid_differs(state, pair) is False
    with pytest.raises(InvalidConfig, match="an operand prologue"):
        spec.normalize({**pair, ROUNDS: "even"})
    config = {**pair, ROUNDS: "even"}
    spec.normalize(config, _fix_invalid=True)
    assert config.get(ROUNDS, "cap") == "cap"
    state.prologue_active = False
    assert repair.even_grid_differs(state, pair) is True


def test_the_last_wave_of_an_even_grid_leaves_the_pairs_it_never_launched() -> None:
    # bf16 1000x9216x2304 on the 256x256 pair: 144 tiles over 76 pairs, 68 in
    # the second wave (16 idle SMs); the even grid runs 72 pairs in both.
    assert tcgen05_last_wave_idle_sms(288, num_sm=152) == 16
    assert tcgen05_last_wave_idle_sms(288, num_sm=152, even_rounds=True) == 8
    # one wave: the same grid
    assert tcgen05_last_wave_idle_sms(100, num_sm=152, even_rounds=True) == 52
    assert tcgen05_last_wave_idle_sms(100, num_sm=152) == 52
    # 512 tiles on 74 pairs: 68 in the seventh wave
    assert tcgen05_last_wave_idle_sms(1024, num_sm=152, even_rounds=True) == 16


def _require_tcgen05_bf16() -> None:
    if not get_cute_mma_support().tcgen05_f16bf16:
        pytest.skip("tcgen05 F16/BF16 MMA is not supported on this machine")


def _run(
    bound: BoundKernel, args: tuple[torch.Tensor, ...], **values: object
) -> torch.Tensor:
    config = helion.Config(**values)
    bound.config_spec.normalize(config)
    out = bound.compile_config(config, allow_print=False)(*args)
    torch.cuda.synchronize()
    return out


def _skip_unless_the_grids_differ(bound: BoundKernel, base: dict[str, object]) -> None:
    """The shapes of the device tests walk several rounds on a B200 and a
    GB300; on a device whose SMs make both grids the same one there is
    nothing to compare."""
    if repair.even_grid_differs(bound.config_spec.tcgen05, base) is not True:
        pytest.skip("the even grid is the cap grid on this device")


@skipIfNotCUDA()
@pytest.mark.cuda
@pytest.mark.parametrize(
    "shape,base",
    [
        # 320 pair tiles on 76 pairs: five rounds, on 64 pairs
        ((512, 40960, 512), PAIR),
        # 80 clusters on the co-resident 2x2 clusters: three rounds
        ((256, 40960, 512), CLUSTER),
        # 256 one-CTA tiles on the SMs: two rounds
        ((64, 16384, 1024), ONE_CTA),
    ],
    ids=["pair", "cluster", "one_cta"],
)
def test_the_even_grid_stores_the_bits_of_the_cap_grid(
    shape: tuple[int, int, int], base: dict[str, object]
) -> None:
    _require_tcgen05_bf16()
    m, n, k = shape
    generator = torch.Generator().manual_seed(20261207)
    a = torch.randn((m, k), generator=generator, dtype=torch.bfloat16).to(DEVICE)
    b = torch.randn((k, n), generator=generator, dtype=torch.bfloat16).to(DEVICE)
    kernel = helion.kernel(
        plain_mm.fn, backend="cute", static_shapes=True, autotune_effort="full"
    )
    bound = kernel._bind_isolated((a, b))
    _skip_unless_the_grids_differ(bound, base)
    cap = _run(bound, (a, b), **base)
    reference = (a.float() @ b.float()).to(torch.bfloat16)
    torch.testing.assert_close(cap, reference, rtol=1e-2, atol=1e-1)
    assert torch.equal(_run(bound, (a, b), **base, **{ROUNDS: "even"}), cap)


@skipIfNotCUDA()
@pytest.mark.cuda
def test_the_even_grid_of_a_batched_gemm_stores_the_bits_of_the_cap_grid() -> None:
    _require_tcgen05_bf16()
    generator = torch.Generator().manual_seed(20261207)
    a = torch.randn((16, 512, 256), generator=generator, dtype=torch.bfloat16)
    b = torch.randn((16, 256, 768), generator=generator, dtype=torch.bfloat16)
    a, b = a.to(DEVICE), b.to(DEVICE)
    kernel = helion.kernel(
        batched_gemm, backend="cute", static_shapes=True, autotune_effort="full"
    )
    bound = kernel._bind_isolated((a, b))
    # 16 x 2 x 3 pair tiles on the pairs: two rounds
    base: dict[str, object] = {
        "block_sizes": [1, 256, 256, 64],
        "pid_type": "persistent_blocked",
        "tcgen05_cta_group": "two",
        "tcgen05_cluster_m": 2,
        "tcgen05_ab_stages": 4,
    }
    _skip_unless_the_grids_differ(bound, base)
    cap = _run(bound, (a, b), **base)
    reference = torch.bmm(a.float(), b.float()).to(torch.bfloat16)
    torch.testing.assert_close(cap, reference, rtol=1e-2, atol=1e-1)
    assert torch.equal(_run(bound, (a, b), **base, **{ROUNDS: "even"}), cap)


@pytest.mark.usefixtures("cpu_codegen")
def test_a_launch_that_keeps_the_cap_grid_has_no_even_rounds() -> None:
    # A persistent K split, a 4x1 cluster and a merged launch keep the cap
    # grid whatever the knob (``tcgen05_launches_even_grid``): the config
    # counts no other grid for them, and an explicit "even" is refused.
    bound = _bind(256, 32768, 4096)
    spec = bound.config_spec
    state = spec.tcgen05
    assert repair.even_grid_differs(state, PAIR) is True
    for hold in (
        {"tcgen05_split_k": 2},
        {"tcgen05_cluster_m": 4},
        {"tcgen05_merge_roots": True},
    ):
        assert repair.even_grid_differs(state, {**PAIR, **hold}) is False
    with pytest.raises(InvalidConfig, match=ROUNDS):
        spec.normalize({**PAIR, ROUNDS: "even", "tcgen05_split_k": 2})
    # (a members loop's launch units are not this count's)
    state.member_count = 2
    assert repair.even_grid_differs(state, PAIR) is None
