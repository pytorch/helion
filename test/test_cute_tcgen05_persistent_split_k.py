"""CPU checks of the persistent tcgen05 split-K (``tcgen05_split_k`` on a
persistent pid type).

Each (output tile, split) is a unit of the persistent scheduler: its dim 2
carries the splits, every role decodes the unit's split index and K range
from its work tile, the TMA-load and MMA roles walk that range, and the
epilogue role exchanges the partials ahead of the store: every split but the
last publishes its slab, and the last split, the designated reducer, waits
for them and adds them in its store, which only it runs.  These tests render
the kernel for a 152-SM GB300 stand-in and check those pieces, the config
envelope the normalizer admits, and the seeds the search starts from.
"""

from __future__ import annotations

import ast

import pytest
import torch

import helion
from helion._compiler.cute.split_k_exchange import SPLIT_K_ADDEND_FRAGMENT
from helion._compiler.cute.split_k_exchange import SPLIT_K_ADDEND_SUBTILE
from helion._compiler.cute.split_k_exchange import render_split_k_exchange_persistent
from helion._compiler.cute.split_k_exchange import render_split_k_store_addend
from helion._compiler.cute.tcgen05_config.repair import _persistent_split_k_refusal
from helion._compiler.cute.tcgen05_config.seeds import persistent_split_k_choice
from helion._testing import patch_target_facts
from helion._testing import skipUnlessBackends
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion.autotuner.config_generation import ConfigGeneration
from helion.exc import InvalidConfig
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(backend="cute", static_shapes=True)
def _gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _gemm_with_counter(
    a: torch.Tensor, b: torch.Tensor, counter: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
        hl.atomic_add(counter, [0], 1)
    return out


def _config(
    bm: int, bn: int, split: int, *, pair: bool = False, **overrides: object
) -> helion.Config:
    return helion.Config(
        **{
            "block_sizes": [bm, bn, 64],
            "pid_type": "persistent_blocked",
            "tcgen05_cluster_m": 2 if pair else 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 4,
            "tcgen05_acc_stages": 2,
            "l2_groupings": [1],
            "indexing": ["tensor_descriptor"] * 3,
            "tcgen05_split_k": split,
            **overrides,
        }
    )


def _args(m: int, n: int, k: int, *, a_mn_major: bool = False):
    a = (
        torch.empty(k, m, dtype=torch.bfloat16).T
        if a_mn_major
        else torch.empty(m, k, dtype=torch.bfloat16)
    )
    return a, torch.empty(k, n, dtype=torch.bfloat16)


# Rendered once per module: (shape, config) -> generated source.
_CODE: dict[tuple[object, ...], str] = {}


def _code(m: int, n: int, k: int, config: helion.Config, **kw: bool) -> str:
    key = (m, n, k, repr(config), tuple(sorted(kw.items())))
    if key not in _CODE:
        with gb300_target(), patch_target_facts(num_sm=152):
            _CODE[key] = _gemm.bind(_args(m, n, k, **kw)).to_code(config)
    return _CODE[key]


def _role_blocks(code: str) -> list[ast.If]:
    """The kernel's warp-role blocks (``if <warp predicate>:`` at top level)."""
    kernel = next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    return [
        node
        for node in kernel.body
        if isinstance(node, ast.If) and "warp_idx()" in ast.unparse(node.test)
    ]


def test_one_cta_units_walk_their_k_range() -> None:
    """1024x768x16384 on 128x128 tiles in three splits: 48 tiles, 144 units
    (one wave on 152 SMs)."""
    code = _code(1024, 768, 16384, _config(128, 128, 3))
    # The scheduler's dim 2 carries the splits; the grid covers the units.
    assert code.count("(768 + _BLOCK_SIZE_1 - 1) // _BLOCK_SIZE_1, 1 * 3)") == 3
    assert "* (1 * 3), _NUM_SM)" in code
    roles = _role_blocks(code)
    assert len(roles) == 3
    for role in roles:
        source = ast.unparse(role)
        # every role decodes its unit's split and balanced K range
        # (256 K tiles in three splits: 86, 85, 85)
        assert ".tile_idx[2])" in source
        assert "tcgen05_split_k_idx * cutlass.Int32(85) + cutlass.min(" in source
    tma, mma, epi = (ast.unparse(role) for role in roles)
    for source in (tma, mma):
        assert (
            "for tile_offset_2 in range(tcgen05_split_k_begin, tcgen05_split_k_end"
            in source
        )
    # the producer's prefill starts at the split's first K tile
    assert "tma_gA[None, tcgen05_split_k_tile_begin + cutlass.Int32(0)]" in tma
    # the epilogue role exchanges the partials, then only the last split
    # (split 2, the reducer) stores
    assert "cute.arch.red(tcgen05_sk_counter, cutlass.Int32(1)" in epi
    assert "cute.arch.store(tcgen05_sk_counter, cutlass.Int32(0)" in epi
    assert "tcgen05_split_k_last = tcgen05_split_k_idx == cutlass.Int32(2)" in epi
    assert "if tcgen05_split_k_last:" in epi
    assert "sync_threads" not in epi
    (plan,) = [
        p for p in wrapper_plans(code) if p.get("kind") == "helion_tcgen05_split_k"
    ]
    assert plan["splits"] == 3
    assert plan["tiles"] == 48
    assert plan["tile_elems"] == 128 * 128
    assert plan["persistent"] is True


def test_pair_tiles_exchange_per_cta() -> None:
    """2304x768x16384 (a wgrad's MN-major A) on 256x128 pairs in two splits:
    each CTA of a pair exchanges its own 128 rows."""
    code = _code(2304, 768, 16384, _config(256, 128, 2, pair=True), a_mn_major=True)
    epi = ast.unparse(_role_blocks(code)[-1])
    assert "cute.arch.block_idx_in_cluster()" in epi
    (plan,) = [
        p for p in wrapper_plans(code) if p.get("kind") == "helion_tcgen05_split_k"
    ]
    # 54 pair tiles, two CTA slots each, 128 x 128 fp32 slabs per CTA
    assert plan["tiles"] == 54 * 2
    assert plan["tile_elems"] == 128 * 128


def test_only_stored_units_advance_the_c_ring() -> None:
    """4096x768x8192 on 128x64 tiles in two splits with four C stages: a
    tile's two (128, 32) subtiles take stages (counter * 2 + s) % 4, so the
    counter counts the units that store, inside the last split's branch."""
    code = _code(4096, 768, 8192, _config(128, 64, 2, tcgen05_c_stages=4))
    epi = _role_blocks(code)[-1]
    increment = "tcgen05_tma_store_role_tile = tcgen05_tma_store_role_tile + "
    assert ast.unparse(epi).count(increment) == 1
    last_stores = [
        node
        for node in ast.walk(epi)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "tcgen05_split_k_last"
        and increment in ast.unparse(node)
    ]
    assert len(last_stores) == 1
    assert "% cutlass.Int32(4)" in ast.unparse(last_stores[0])


def test_pair128_exchanges_its_64_rows() -> None:
    """The 128-row CtaGroup.TWO pair holds 64 rows per CTA: 64 x 128 fp32
    slabs (``pair128-s3`` in the GPU module checks the values)."""
    code = _code(
        1024,
        512,
        8192,
        _config(128, 128, 3, pair=True, tcgen05_cta_group="two"),
        a_mn_major=True,
    )
    (plan,) = [
        p for p in wrapper_plans(code) if p.get("kind") == "helion_tcgen05_split_k"
    ]
    assert plan["tiles"] == 8 * 4 * 2
    assert plan["tile_elems"] == 64 * 128


def test_more_units_than_sms_keep_the_persistent_loop() -> None:
    """4096x768x8192 on 128x128 tiles in two splits: 384 units over 152 SMs,
    so the roles walk their units in the persistent ``while``."""
    code = _code(4096, 768, 8192, _config(128, 128, 2))
    epi = ast.unparse(_role_blocks(code)[-1])
    assert "while " in epi
    assert "tcgen05_split_k_idx = cutlass.Int32(" in epi


def test_producers_copy_tmem_through_the_store_partition() -> None:
    """The producers' slabs hold the store's own T2R fragments: the exchange
    partitions the accumulator with the store's call (its kernel descriptor,
    so its atom follows the output dtype, and its epilogue tile), over the
    slab's tile.  The 64-row one-CTA tile reads TMEM on 16 datapaths, where
    a bf16 output takes another atom than fp32 (``bm64-s2`` in the GPU
    module checks the values)."""
    code = _code(1024, 768, 8192, _config(64, 128, 2))
    epi = ast.unparse(_role_blocks(code)[-1])
    assert (
        "tcgen05_sk_t2r, tcgen05_sk_tTR_tAcc_all, tcgen05_sk_tTR_rAcc = "
        "cutlass.utils.gemm.sm100.epilogue_tmem_copy_and_partition("
        "tcgen05_kernel_desc, tcgen05_epi_tidx, tcgen05_tAcc, "
        "tcgen05_sk_tCgC_planned, tcgen05_store_epi_tile, False)"
    ) in epi
    # and the store's own partition, the reducer's, is the same call
    assert (
        "cutlass.utils.gemm.sm100.epilogue_tmem_copy_and_partition("
        "tcgen05_kernel_desc, tcgen05_epi_tidx, tcgen05_tAcc, "
        "tcgen05_tCgC_planned, tcgen05_store_epi_tile, False)"
    ) in epi


def _exchange(splits: int) -> str:
    return render_split_k_exchange_persistent(
        splits=splits,
        tiles=12,
        cta_slots=1,
        cta_rank="cutlass.Int32(0)",
        mma_m=128,
        bn=128,
        epi_threads=128,
        barrier_id=7,
        workspace="ws",
        idx="idx",
        tile="tile",
        tile_expr="t",
        last="last",
        epi_tidx="tid",
        thr_mma="thr",
        epilogue_rest_mode="rest",
        acc_pipeline="accp",
        acc_consumer_state="accs",
    )


def test_producers_publish_through_one_release() -> None:
    src = _exchange(3)
    tree = ast.parse(src)
    # split 2 of three reduces; the others produce
    assert "last = idx == cutlass.Int32(2)" in src
    produce = next(
        node
        for node in tree.body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "not last"
    )
    body = [ast.unparse(stmt) for stmt in produce.body]
    barrier = body.index("tcgen05_sk_bar.arrive_and_wait()")
    (publish,) = [i for i, stmt in enumerate(body) if "cute.arch.red(" in stmt]
    # every thread's slab stores, then the barrier, then one thread's
    # release; no thread fences at GPU scope
    assert barrier < publish
    assert body[publish].startswith("if tid == cutlass.Int32(0):")
    assert "sem='release', scope='gpu'" in body[publish]
    assert "fence_acq_rel" not in src
    # the producer's stage is free once its partials are out of TMEM
    release = body.index("with cute.arch.elect_one():\n    accp.consumer_release(accs)")
    assert body.index("cute.arch.fence_view_async_tmem_load()") < release
    assert body[-1] == "accs.advance()"


def test_any_split_count_has_one_reducer() -> None:
    # six splits: the reducer (split 5) waits for the five producers
    src = _exchange(6)
    assert "last = idx == cutlass.Int32(5)" in src
    assert "!= cutlass.Int32(5):" in src


def test_the_reducer_reads_after_one_acquire() -> None:
    tree = ast.parse(_exchange(3))
    produce = next(
        node
        for node in tree.body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "not last"
    )
    reduce = [ast.unparse(stmt) for stmt in produce.orelse]
    assert reduce[0] == (
        "if tid == cutlass.Int32(0):\n"
        "    while cute.arch.load(tcgen05_sk_counter, cutlass.Int32, "
        "sem='acquire', scope='gpu') != cutlass.Int32(2):\n"
        "        pass\n"
        "    cute.arch.store(tcgen05_sk_counter, cutlass.Int32(0), "
        "sem='relaxed', scope='gpu')"
    )
    assert reduce[1] == "tcgen05_sk_bar.arrive_and_wait()"
    # the reducer keeps its stage for its store, which releases it
    assert "consumer_release" not in "\n".join(reduce)


def test_the_store_adds_every_other_split_in_split_order() -> None:
    src = render_split_k_store_addend(
        splits=3,
        cta_slots=1,
        cta_rank="cutlass.Int32(0)",
        epi_threads=128,
        epi_tidx="tid",
        workspace="ws",
        idx="idx",
        tile="tile",
    )
    # slabs 0 and 1, then this split's own TMEM values (split 2)
    for split in (0, 1):
        assert f"cutlass.Int32(3) + cutlass.Int32({split})) * tile_elems" in src
    assert "cutlass.Int32(2)) * tile_elems" not in src
    assert src.rstrip().endswith(
        "tcgen05_sk_view.store(tcgen05_sk_part0.load() + "
        "tcgen05_sk_part1.load() + tcgen05_sk_view.load())"
    )
    assert SPLIT_K_ADDEND_SUBTILE in src and SPLIT_K_ADDEND_FRAGMENT in src


def _persistent_split_seeds(spec) -> dict[int, dict[str, object]]:
    """The spec's persistent split-K seeds, one per CTA group (1: one-CTA
    tiles, 2: CtaGroup.TWO pairs): canonical configs to vary."""
    seeds: dict[int, dict[str, object]] = {}
    for seed in spec.compiler_seed_configs:
        if (
            seed.get("pid_type") == "persistent_blocked"
            and seed.get("tcgen05_split_k", 1) > 1
        ):
            seeds.setdefault(int(seed.get("tcgen05_cluster_m", 1)), dict(seed.config))
    return seeds


def test_normalizer_keeps_the_envelope() -> None:
    with gb300_target(), patch_target_facts(num_sm=152):
        spec = _gemm.bind(_args(2304, 768, 16384, a_mn_major=True)).config_spec
        seeds = _persistent_split_seeds(spec)
        assert set(seeds) == {1, 2}
        # admitted: one-CTA and pair tiles on the static persistent
        # scheduler, any split
        for seed, split in ((seeds[1], 3), (seeds[2], 6)):
            config = {**seed, "tcgen05_split_k": split}
            spec.normalize(dict(config))
            repaired = dict(config)
            spec.normalize(repaired, _fix_invalid=True)
            assert repaired["tcgen05_split_k"] == split
        # refused: a scheduler warp, a grid past the co-resident CTAs (a
        # reducer would wait on producers of a second hardware wave), a
        # store mode other than the TMA store (the producers copy TMEM out
        # through its partition), two A/B-load warps, a 4-CTA cluster's
        # pairs taking two N tiles and a clustered one-CTA 128-row tile
        for config in (
            {
                **seeds[1],
                "tcgen05_split_k": 3,
                "tcgen05_strategy": "role_local_with_scheduler",
                "tcgen05_warp_spec_scheduler_warps": 1,
            },
            {**seeds[1], "tcgen05_split_k": 3, "num_sm_multiplier": 2},
            {
                **seeds[1],
                "tcgen05_split_k": 3,
                "tcgen05_c_store_mode": "skip_epilogue_store",
                "tcgen05_diagnostic_invalid_output": True,
            },
            {**seeds[2], "tcgen05_split_k": 3, "tcgen05_warp_spec_ab_load_warps": 2},
            {**seeds[2], "tcgen05_split_k": 3, "tcgen05_cluster_n": 2},
            {
                **seeds[2],
                "tcgen05_split_k": 3,
                "tcgen05_cta_group": "auto",
                "block_sizes": [128, *seeds[2]["block_sizes"][1:]],
            },
        ):
            with pytest.raises(InvalidConfig, match="tcgen05_split_k=3"):
                spec.normalize(dict(config))
            # the search's repair lands on a config the strict rules accept
            # (one split, or a split on the one-CTA tile it falls back to)
            repaired = dict(config)
            spec.normalize(repaired, _fix_invalid=True)
            spec.normalize(dict(repaired))
        # an M-paired 512-row pair tile drains two accumulators per unit
        # (3072 rows: whole 512-row tiles; other rules refuse the config
        # first in the full normalizer)
        wide = _gemm.bind(_args(3072, 1024, 16384, a_mn_major=True)).config_spec
        pair = _persistent_split_seeds(wide)[2]
        assert "one accumulator per tile" in str(
            _persistent_split_k_refusal(
                wide._cute_tcgen05_config,
                {**pair, "block_sizes": [512, *pair["block_sizes"][1:]]},
                3,
            )
        )
        # the flat grid's exchange takes powers of two only
        with pytest.raises(InvalidConfig, match="power-of-two"):
            spec.normalize(
                {
                    **seeds[1],
                    "tcgen05_split_k": 3,
                    "pid_type": "flat",
                    "tcgen05_persistence_model": "non_persistent",
                }
            )


def test_a_second_side_effect_keeps_one_split() -> None:
    with gb300_target(), patch_target_facts(num_sm=152):
        a, b = _args(2304, 768, 16384, a_mn_major=True)
        seed = _persistent_split_seeds(_gemm.bind((a, b)).config_spec)[1]
        counter = torch.zeros(1, dtype=torch.int32)
        spec = _gemm_with_counter.bind((a, b, counter)).config_spec
        assert not _persistent_split_seeds(spec)
        with pytest.raises(InvalidConfig, match="only effect is the tile store"):
            spec.normalize({**seed, "tcgen05_split_k": 3})


def test_split_choice_fills_the_waves() -> None:
    # bf16 2304 x 768 on 256x128 pairs: 54 tiles over 76 SM pairs; four
    # splits make 216 units (three waves at 95%), two or three 71%
    assert persistent_split_k_choice(
        tiles=54, capacity=76, k_tiles=256, choices=(2, 3, 4, 6, 8, 16)
    ) == [4, 8]
    # 24 pair tiles in three splits: 72 units, one wave at 95%
    assert (
        persistent_split_k_choice(
            tiles=24, capacity=76, k_tiles=256, choices=(2, 3, 4, 6, 8, 16)
        )[0]
        == 3
    )
    # every split keeps at least four K tiles
    assert persistent_split_k_choice(
        tiles=8, capacity=152, k_tiles=32, choices=(2, 3, 4, 6, 8, 16)
    ) == [8]


def test_seeds_survive_normalization_and_stop_at_full_grids() -> None:
    with gb300_target(), patch_target_facts(num_sm=152):
        for m, n, k, expect in (
            (2304, 768, 16384, True),
            (128, 512, 32768, True),
            # 32 x 32 = 1024 tiles of 128x128: no split surface
            (4096, 4096, 4096, False),
        ):
            spec = _gemm.bind(_args(m, n, k, a_mn_major=True)).config_spec
            gen = ConfigGeneration(spec)
            seeds = [
                seed
                for seed in spec.compiler_seed_configs
                if seed.get("pid_type") == "persistent_blocked"
                and seed.get("tcgen05_split_k", 1) > 1
            ]
            assert bool(seeds) == expect
            for seed in seeds:
                _flat, normalized = gen.strict_config_pair(seed)
                assert normalized.config["tcgen05_split_k"] == seed.get(
                    "tcgen05_split_k"
                )
