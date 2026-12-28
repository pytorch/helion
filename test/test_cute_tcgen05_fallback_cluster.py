"""The 4-CTA pair cluster launched with its pair as the fallback
(``tcgen05_fallback_cluster``).

GB300 co-schedules 36 4-CTA clusters (144 of its 152 SMs); with a fallback
cluster the GPU forms pairs on the SMs left over.  The kernel outlines its
body into a ``@cute.jit`` function with a ``cutlass.Constexpr`` flag and calls
it once per cluster shape; the statements that depend on the physical cluster
select on the flag, both bodies walk the 2x2 schedule, and the two share their
shared memory through ``SmemAllocator`` allocations.  The source checks render
on the GB300 target; the CUDA checks compare against ``torch.mm``, on grids
with more 4-CTA slots than co-resident clusters and with every cluster forced
onto the fallback body.
"""

from __future__ import annotations

from dataclasses import replace
import functools
import linecache
import random
import re
import tempfile

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_fake_stream
from cutlass.cute.runtime import make_ptr
import pytest
import torch
from torch._inductor.codecache import PyCodeCache

import helion
from helion._compiler.cute.tcgen05_config import facts
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import seeds as tcgen05_seeds
from helion._compiler.cute.tcgen05_config import smem
from helion._compiler.cute.tcgen05_config import surface
from helion._compiler.cute.tcgen05_constants import tcgen05_fallback_cluster_shape
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import bf16_mm_args
from helion._testing.cute_dense_tcgen05 import bias_mm_into
from helion._testing.cute_dense_tcgen05 import bias_residual_mm_into
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion.autotuner.config_generation import ConfigGeneration
from helion.exc import InvalidConfig
import helion.language as hl
from helion.runtime.cute.launcher import _create_cute_wrapper

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

_PAIR_2X2 = {
    "block_sizes": [256, 256, 64],
    "l2_groupings": [8],
    "pid_type": "persistent_interleaved",
    "tcgen05_cluster_m": 2,
    "tcgen05_cluster_n": 2,
    "tcgen05_ab_stages": 6,
}
_SCHEDULES = {
    "static": {
        "tcgen05_persistence_model": "static_persistent",
        "tcgen05_strategy": "role_local_monolithic",
        "tcgen05_warp_spec_ab_load_warps": 2,
    },
    "clc": {
        "tcgen05_persistence_model": "clc_persistent",
        "tcgen05_strategy": "role_local_with_scheduler",
        "tcgen05_warp_spec_scheduler_warps": 1,
    },
}
_FALLBACK = {"tcgen05_fallback_cluster": True}


def _config(schedule: str, **overrides: object) -> helion.Config:
    return helion.Config.from_dict(_PAIR_2X2 | _SCHEDULES[schedule] | overrides)


def _rr_args(
    m: int, n: int, k: int, device: object = "cpu"
) -> tuple[torch.Tensor, ...]:
    # (A K-major, B N-major: the RR layout of the 4096x50264x2048 target)
    return bf16_mm_args(m, n, k, rhs_k_major=False, device=device)


@functools.cache
def _code(schedule: str, fallback: bool = True, shape=(4096, 8192, 2048)) -> str:
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(_rr_args(*shape))
        return bound.to_code(_config(schedule, **(_FALLBACK if fallback else {})))


def test_the_knob_names_the_pair_of_a_4_cta_cluster() -> None:
    pair = {"tcgen05_cluster_m": 2, "tcgen05_cluster_n": 2}
    assert tcgen05_fallback_cluster_shape(pair | _FALLBACK) == (2, 1, 1)
    assert tcgen05_fallback_cluster_shape(pair) is None
    # a pair cluster has no smaller cluster to fall back to, and a K-split
    # cluster's pairs exchange partials through each other's shared memory
    assert tcgen05_fallback_cluster_shape({"tcgen05_cluster_m": 2} | _FALLBACK) is None
    assert (
        tcgen05_fallback_cluster_shape(pair | _FALLBACK | {"tcgen05_split_k": 2})
        is None
    )


@pytest.mark.parametrize("schedule", ["static", "clc"])
def test_one_body_per_cluster_shape(schedule: str) -> None:
    code = _code(schedule)
    params = (
        "a, b, out, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, "
        "tcgen05_tma_store_atom, tcgen05_tma_store_tensor"
    )
    fallback_params = (
        "a, b, out, tma_atom_a_fb, tma_tensor_a_fb, tma_atom_b_fb, tma_tensor_b_fb, "
        "tcgen05_tma_store_atom, tcgen05_tma_store_tensor"
    )
    # The kernel's body, outlined with the physical cluster as a Constexpr,
    # and the kernel dispatching on the cluster the GPU formed.
    assert (
        "@cute.jit\ndef _helion_plain_mm_into_body("
        f"{params}, tcgen05_fallback_cluster: cutlass.Constexpr):"
    ) in code
    assert (
        "    if cute.experimental.is_preferred_cluster((2, 2, 1)):\n"
        f"        _helion_plain_mm_into_body({params}, False)\n"
        "    else:\n"
        f"        _helion_plain_mm_into_body({fallback_params}, True)\n"
    ) in code
    assert re.search(
        r"@cute.kernel\ndef _helion_plain_mm_into\(a, b, out, tma_atom_a, tma_tensor_a, "
        r"tma_atom_b, tma_tensor_b, tma_atom_a_fb, tma_tensor_a_fb, tma_atom_b_fb, "
        r"tma_tensor_b_fb, ",
        code,
    )
    # The physical cluster behind the pipelines and multicast masks, the CTA
    # rank mask and the A/B ring's release count: a fallback pair's MMA alone
    # releases its stages (no A multicast from a second N lane).
    for line in (
        (
            "tcgen05_cluster_layout_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1) "
            "if tcgen05_fallback_cluster else (2, 2, 1)), (tiled_mma.thr_id.shape,))"
        ),
        (
            "tcgen05_cta_rank_in_cluster = cute.arch.make_warp_uniform("
            "cute.arch.block_idx_in_cluster()) & cutlass.Int32(1 if "
            "tcgen05_fallback_cluster else 3)"
        ),
        (
            "tcgen05_ab_pipeline_consumer_group = cutlass.pipeline.CooperativeGroup("
            "cutlass.pipeline.Agent.Thread, cutlass.Int32(1 if tcgen05_fallback_cluster "
            "else 2))"
        ),
    ):
        assert line in code
    # Both bodies keep the 2x2 schedule.
    assert "(2, 2, 1))" in code.split("PersistentTileSchedulerParams(")[1]
    # One shared memory for both bodies: allocator allocations only, the
    # static Int32 counts unwrapped.
    assert "cute.arch.alloc_smem(" not in code
    assert (
        "tcgen05_ab_pipeline_mbars = cutlass.utils.SmemAllocator()."
        "allocate_array(cutlass.Int64, 12)"
    ) in code
    assert (
        "smem_a = cutlass.utils.SmemAllocator().allocate_array(cutlass.BFloat16, "
        "cute.cosize(sA_layout.outer), byte_alignment=128)"
    ) in code
    assert "_helion_plain_mm_into._helion_cute_cluster_shape = (2, 2, 1)" in code
    assert (
        "_helion_plain_mm_into._helion_cute_fallback_cluster_shape = (2, 1, 1)" in code
    )
    # The fallback body's A/B atoms: no A multicast across the N lanes.
    ab_plans = [
        plan for plan in wrapper_plans(code) if plan["kind"] == "tcgen05_ab_tma"
    ]
    assert [(plan["cluster_n"], plan["kernel_args"]) for plan in ab_plans] == [
        (2, ["tma_atom_a", "tma_tensor_a", "tma_atom_b", "tma_tensor_b"]),
        (1, ["tma_atom_a_fb", "tma_tensor_a_fb", "tma_atom_b_fb", "tma_tensor_b_fb"]),
    ]


def test_the_static_grid_fills_every_sm() -> None:
    # 36 co-resident 4-CTA clusters cover 144 SMs; a slot per four SMs (38 on
    # GB300) puts pairs on the rest.
    assert "max(1, _NUM_SM // 4)" in _code("static")
    # (without the fallback: a slot per SM pair, two hardware waves of 4-CTA
    # clusters)
    assert "max(1, _NUM_SM // 2)" in _code("static", fallback=False)


def test_a_fallback_clc_leader_feeds_its_pair() -> None:
    code = _code("clc")
    # Direct Tile-0 multicast CLC (`PipelineClcFetchAsync`): each consumer warp
    # releases via `elect_one()`, so empty-barrier arrivals span the physical
    # cluster's consumer warps (6 * 2 = 12 fallback, 6 * 4 = 24 preferred).
    assert (
        "tcgen05_sched_pipeline_consumer_group = cutlass.pipeline.CooperativeGroup("
        "cutlass.pipeline.Agent.Thread, cutlass.Int32(12 if tcgen05_fallback_cluster "
        "else 24))"
    ) in code
    assert "cutlass.pipeline.PipelineClcFetchAsync.create(" in code
    assert "cute.arch.issue_clc_query(" in code
    assert "multicast=True)" in code
    assert "_cute_store_shared_remote_x4" not in code
    # A cancelled pair-sized unit decodes its own N lane of the 2x2 slot in
    # both TMA and epilogue consumer roles.
    assert code.count("if tcgen05_fallback_cluster:") >= 2
    assert ".cta_id_in_cluster = (" in code
    assert "% cutlass.Int32(2), cutlass.Int32(0))" in code


def test_a_fallback_pair_splits_the_l2_prefetch_by_its_n_lane() -> None:
    # A one-wave grid's operand L2 prefetch (``cute_pdl``; a K-major A and an
    # N-major B: 1024x1024 on 32 CTAs): a 4-CTA cluster's two pairs split
    # the A rows that the multicast shares at the pair's rank in the cluster,
    # and a fallback body's pair at the N lane of its 2x2 slot, so the slot's
    # two pairs, each loading the A tile itself, still prefetch each row once.
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(_rr_args(1024, 1024, 256))
        code = bound.to_code(
            _config("static", cute_pdl=True, tcgen05_ab_stages=4, **_FALLBACK)
        )
    assert (
        "tcgen05_l2_pf_rank_n = cutlass.Int32(cute.arch.block_idx()[1]) & "
        "cutlass.Int32(1) if tcgen05_fallback_cluster else "
        "cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) >> "
        "cutlass.Int32(1) & cutlass.Int32(1)"
    ) in code
    assert "tcgen05_l2_pf_rank_n * cutlass.Int32(64)" in code


@pytest.mark.parametrize("schedule", ["static", "clc"])
def test_off_by_default(schedule: str) -> None:
    code = _code(schedule, fallback=False)
    assert "_body(" not in code
    assert "tcgen05_fallback_cluster" not in code
    assert "cute.arch.alloc_smem(" in code
    assert "SmemAllocator" not in code


@pytest.mark.parametrize(
    "schedule,overrides",
    [
        ("clc", {"tcgen05_cluster_n": 1}),
        (
            "static",
            {
                "tcgen05_split_k": 2,
                "block_sizes": [128, 128, 64],
                "tcgen05_warp_spec_ab_load_warps": 1,
            },
        ),
        # 128-row pair tile on the paired pipeline (only 256- and 512-row
        # pair tiles admit fallback)
        (
            "static",
            {
                "block_sizes": [128, 256, 64],
                "tcgen05_cta_group": "two",
                "tcgen05_ab_stages": 6,
                "tcgen05_warp_spec_ab_load_warps": 1,
            },
        ),
    ],
    ids=["pair-cluster", "k-split-cluster", "pair128-tile"],
)
def test_refused_off_the_4_cta_pair_cluster(
    schedule: str, overrides: dict[str, object]
) -> None:
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(_rr_args(4096, 8192, 2048))
        spec = bound.config_spec
        config = dict(_config(schedule, **_FALLBACK, **overrides).config)
        with pytest.raises(InvalidConfig, match="tcgen05_fallback_cluster=True needs"):
            spec.normalize(dict(config))
        # the search's repair turns a sampled knob off instead
        spec.normalize(config, _fix_invalid=True)
        assert config.get("tcgen05_fallback_cluster", False) is False


def test_the_search_offers_the_knob_beside_the_2x2_cluster() -> None:
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(_rr_args(4096, 8192, 2048))
        spec = bound.config_spec
        assert surface.fallback_cluster_search_enabled(spec._cute_tcgen05_config)
        gen = ConfigGeneration(spec)
        # About one sample in 75 turns the knob on. The sampler draws from the
        # process-wide ``random``: a fixed seed keeps the sample set from
        # depending on what earlier tests of this worker drew, and the state
        # is handed back afterwards.
        state = random.getstate()
        try:
            random.seed(0)
            samples = [
                dict(gen.unflatten(gen.random_flat()).config) for _ in range(400)
            ]
        finally:
            random.setstate(state)
        on = [s for s in samples if s.get("tcgen05_fallback_cluster") is True]
        assert on
        assert all(tcgen05_fallback_cluster_shape(s) == (2, 1, 1) for s in on)


def test_the_grid_cap_is_inert_under_the_fallback() -> None:
    # A fallback launch takes a slot per four SMs whatever
    # tcgen05_persistent_grid_cap: the search repair keeps one of the two
    # identical kernels, and an explicit cap beside the fallback still
    # validates.
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(_rr_args(4096, 8192, 2048))
        spec = bound.config_spec
        state = spec._cute_tcgen05_config
        explicit = dict(
            _config(
                "static", **_FALLBACK, tcgen05_persistent_grid_cap="resident_clusters"
            ).config
        )
        spec.normalize(dict(explicit))
        sampled = dict(explicit)
        repair.fix_search_config(state, sampled)
        assert sampled["tcgen05_fallback_cluster"] is True
        assert sampled.get("tcgen05_persistent_grid_cap", "sm_pairs") == "sm_pairs"
        # (without the fallback the cap stays a live choice)
        live = dict(explicit, tcgen05_fallback_cluster=False)
        repair.fix_search_config(state, live)
        assert live["tcgen05_persistent_grid_cap"] == "resident_clusters"


def _seeds(m: int, n: int, k: int) -> list[dict[str, object]]:
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(_rr_args(m, n, k))
        with bound.env:
            gen = ConfigGeneration(bound.config_spec)
            return [dict(config.config) for _, config in gen.seed_flat_config_pairs()]


def test_the_clc_2x2_seeds_take_the_fallback_on_a_grid_past_the_clusters() -> None:
    # 50264x4096 (the transposed lowering of the 4096x50264x2048 RR target)
    # on 256x256 pairs: 197 x 8 = 1576 2x2 slots, past the 38 a slot per four
    # of GB300's 152 SMs gives: each CLC 2x2 seed gains a twin with the
    # fallback.
    seeds = _seeds(50264, 4096, 2048)
    clc_2x2 = [
        seed
        for seed in seeds
        if seed.get("tcgen05_persistence_model") == "clc_persistent"
        and (seed.get("tcgen05_cluster_m"), seed.get("tcgen05_cluster_n")) == (2, 2)
    ]
    fallback = [seed for seed in clc_2x2 if seed.get("tcgen05_fallback_cluster")]
    assert fallback
    for seed in fallback:
        twin = {**seed}
        twin.pop("tcgen05_fallback_cluster")
        assert twin in clc_2x2 or {**twin, "tcgen05_fallback_cluster": False} in clc_2x2
    # (above 8 waves of 2x2 slots, a static schedule hands the pairs a slot's
    # share: only CLC fallback twins are seeded)
    assert not any(
        seed.get("tcgen05_fallback_cluster")
        and seed.get("tcgen05_persistence_model") != "clc_persistent"
        for seed in seeds
    )

    # On a moderate grid (1000x28672x4096: 4 x 56 = 224 2x2 slots = 5.89 waves
    # on GB300's 38 slots, within TCGEN05_FALLBACK_CLUSTER_STATIC_MAX_WAVES),
    # static_persistent 2x2 seeds also gain fallback-cluster twins without the
    # inert resident_clusters cap.
    moderate_seeds = _seeds(1000, 28672, 4096)
    static_fb = [
        seed
        for seed in moderate_seeds
        if seed.get("tcgen05_fallback_cluster") is True
        and seed.get("tcgen05_persistence_model") != "clc_persistent"
    ]
    assert any(
        seed.get("block_sizes") == [256, 256, 64]
        and seed.get("tcgen05_ab_stages") == 6
        and seed.get("tcgen05_persistent_grid_cap") != "resident_clusters"
        for seed in static_fb
    )
    # 1000x28672x4096 also seeds M-paired 512x256x64 (M % 512 == 488 > 256:
    # 2 M tiles x 56 N-pairs = 112 2x2 slots = 2.95 waves on GB300) at ab=4
    # c=2 l2=[4] with its fallback-cluster twin.
    assert any(
        seed.get("block_sizes") == [512, 256, 64]
        and seed.get("tcgen05_ab_stages") == 4
        and seed.get("tcgen05_c_stages") == 2
        and seed.get("l2_groupings") == [4]
        and seed.get("tcgen05_persistent_grid_cap") != "resident_clusters"
        for seed in static_fb
    )
    assert any(
        seed.get("block_sizes") == [512, 256, 64]
        and seed.get("tcgen05_ab_stages") == 4
        and seed.get("tcgen05_c_stages") == 2
        and seed.get("l2_groupings") == [4]
        and seed.get("tcgen05_persistence_model") == "clc_persistent"
        and seed.get("tcgen05_fallback_cluster") is True
        for seed in moderate_seeds
    )
    # 2048x2048: 8 x 4 = 32 slots, which the co-resident 4-CTA clusters run
    assert not any(
        seed.get("tcgen05_fallback_cluster") for seed in _seeds(2048, 2048, 4096)
    )


def test_m_pair_512x256_fallback_cluster_and_m_edge_render() -> None:
    # M-paired 512x256x64 with tcgen05_fallback_cluster=True over an M edge
    # (1000 = 2 x 512 - 24 rows, M % 512 == 488 > 256): both A rings use
    # SmemAllocator for branch-merged SMEM, fallback atoms are created, and
    # the epilogue drains both subtiles through _tcgen05_msub.
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(
            bf16_mm_args(1000, 28672, 4096, lhs_k_major=True, rhs_k_major=True)
        )
        cfg = _config(
            "static",
            **_FALLBACK,
            block_sizes=[512, 256, 64],
            tcgen05_ab_stages=4,
            tcgen05_c_stages=2,
            l2_groupings=[4],
            tcgen05_warp_spec_ab_load_warps=1,
        )
        code = bound.to_code(cfg)
        tcfg = bound.config_spec._cute_tcgen05_config
        # c_stages=2 on M-paired 512x256 keeps CuTe's default (128, 64)
        # subtile; c_stages=4 takes (128, 32) and stays on the TMA store.
        assert smem.epilogue_subtile(
            tcfg, bm=512, bn=256, cluster_m=2, stage_rows=False, c_stages=2
        ) == (128, 64)
        assert smem.epilogue_subtile(
            tcfg, bm=512, bn=256, cluster_m=2, stage_rows=False, c_stages=4
        ) == (128, 32)
        # default_layout_smem_bytes forwards c_stages=4 to epilogue_subtile,
        # pricing (128, 32) (224 KiB) rather than (128, 64) (256 KiB).
        assert smem.default_layout_smem_fits(
            tcfg,
            bm=512,
            bn=256,
            bk=64,
            cluster_m=2,
            ab_stages=4,
            c_stages=4,
            stage_rows=False,
        )
        code_c4 = bound.to_code(
            _config(
                "static",
                **_FALLBACK,
                block_sizes=[512, 256, 64],
                tcgen05_ab_stages=4,
                tcgen05_c_stages=4,
                l2_groupings=[4],
                tcgen05_warp_spec_ab_load_warps=1,
            )
        )
    assert "@cute.jit\ndef _helion_plain_mm_into_body(" in code
    assert "cute.arch.alloc_smem(" not in code
    assert "tcgen05_msub_smem_a = cutlass.utils.SmemAllocator().allocate_array(" in code
    assert "_tcgen05_msub" in code
    assert (
        "_helion_plain_mm_into._helion_cute_fallback_cluster_shape = (2, 1, 1)" in code
    )
    assert "(cute.make_layout(128), cute.make_layout(32))" not in code
    assert "compute_epilogue_tile_shape(" in code
    assert "tcgen05_tma_store_atom" in code_c4
    assert "(cute.make_layout(128), cute.make_layout(32))" in code_c4

    # Column-major odd-M (1001x512, unaligned -> SIMT store) advances m_index
    # per subtile so tcgen05_full_tile checks subtile 1's rows (tile_offset_0 + 256).
    with gb300_target(), forbid_cuda_work():
        a = torch.empty(1001, 256, dtype=torch.bfloat16)
        b = torch.empty(512, 256, dtype=torch.bfloat16).t()
        out = torch.empty(512, 1001, dtype=torch.bfloat16).t()
        bound_odd = plain_mm_into._bind_isolated((a, b, out))
        code_odd = bound_odd.to_code(
            helion.Config(
                block_sizes=[512, 256, 64],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=2,
                tcgen05_cluster_n=1,
                tcgen05_ab_stages=3,
                tcgen05_acc_stages=2,
                tcgen05_c_stages=2,
            )
        )
    assert (
        "tile_offset_0 + cutlass.Int32(_tcgen05_msub) * cutlass.Int32(256)" in code_odd
    )

    # Single partial M tile (M < 512), small M tail (M % 512 <= 256), and
    # M-edge + K-tail stay on 256-row tiles even when the grid clears the
    # cluster_m=2 wave gate (non-one-wave-only).
    with gb300_target(), forbid_cuda_work():
        for shape in (
            (320, 28672, 4096),
            (600, 28672, 4096),
            (1000, 28672, 4096 + 24),
        ):
            bound_no = plain_mm_into._bind_isolated(
                bf16_mm_args(*shape, lhs_k_major=True, rhs_k_major=True)
            )
            tcfg = bound_no.config_spec._cute_tcgen05_config
            constraints = tcfg.cluster_m2_search_constraints
            assert constraints is not None and not constraints.one_wave_only
            assert not repair._m_pair_block_m_is_valid(tcfg)


def _offline_ptx(code: str) -> str:
    """PTX of a rendered static 2x2 kernel compiled offline through the launcher."""
    namespace: dict[str, object] = {}
    path = f"<fallback_cluster_{hash(code)}>"
    linecache.cache[path] = (len(code), None, code.splitlines(keepends=True), path)
    exec(compile(code, path, "exec"), namespace)
    kernel = namespace["_helion_plain_mm_into"]
    m, n, k = 4096, 8192, 2048
    schema = (
        ("tensor", torch.bfloat16, 2, (m, k), (k, 1)),
        ("tensor", torch.bfloat16, 2, (k, n), (n, 1)),
        ("tensor", torch.bfloat16, 2, (m, n), (n, 1)),
    )
    with cpu_target(forbid_native=False):
        launch = _create_cute_wrapper(kernel, schema, (32, 7, 1), num_sm=152)
        pointers = [
            make_ptr(
                cutlass.BFloat16,
                0x100000 * (i + 1),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            for i in range(3)
        ]
        with tempfile.TemporaryDirectory(prefix="fallback_cluster_") as directory:
            ptx = cute.compile(
                launch,
                *pointers,
                cutlass.Int32(2),
                cutlass.Int32(2),
                cutlass.Int32(38),
                make_fake_stream(),
                options=f"--dump-dir {directory} --keep-ptx",
            ).__ptx__
    assert ptx is not None
    return ptx


_TMA_LOAD = re.compile(r"cp\.async\.bulk\.tensor\.2d\.shared::cluster\.global\.[^\s]*")


def test_the_two_bodies_compile_into_one_shared_memory() -> None:
    # Two static copies of the 6-stage 256x256 ring (2 x 192 KiB) do not fit
    # (libNVVM fails); the allocator's allocations overlap.
    ptx = _offline_ptx(_code("static"))
    single = _offline_ptx(_code("static", fallback=False))
    loads = _TMA_LOAD.findall(ptx)
    single_loads = _TMA_LOAD.findall(single)
    multicast = [form for form in loads if "multicast::cluster" in form]
    single_multicast = [form for form in single_loads if "multicast::cluster" in form]
    # The preferred body keeps the A multicast of the one-body kernel; the
    # fallback body adds its loads, A included, without a multicast.
    assert multicast and len(multicast) == len(single_multicast)
    assert len(loads) - len(multicast) > len(single_loads) - len(single_multicast)
    assert not torch.cuda.is_initialized()


def _sm100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("schedule", ["static", "clc"])
def test_matches_torch_mm_with_more_slots_than_4_cta_clusters(schedule: str) -> None:
    if not _sm100():
        pytest.skip("tcgen05 needs an SM100-family GPU")
    # 4096x8192 on 256x256 pairs: 256 2x2 slots, more than the co-resident
    # 4-CTA clusters (36 on GB300), so pairs run some of them.
    num_sm = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    if helion.runtime.get_max_active_clusters(torch.device(DEVICE), 4) * 4 >= num_sm:
        pytest.skip("the co-resident 4-CTA clusters cover every SM: no pair forms")
    a, b, out = _rr_args(4096, 8192, 1024, device=DEVICE)
    bound = plain_mm_into.bind((a, b, out))
    bound.set_config(_config(schedule, **_FALLBACK))
    out.fill_(float("nan"))
    bound(a, b, out)
    torch.testing.assert_close(out, torch.mm(a, b), atol=2e-2, rtol=2e-2)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("schedule", ["static", "clc"])
def test_the_fallback_body_alone_matches_torch_mm(schedule: str) -> None:
    if not _sm100():
        pytest.skip("tcgen05 needs an SM100-family GPU")
    # Launched with the pair as its only cluster shape, every CTA runs the
    # fallback body: each 2x2 slot's two lanes as two pair clusters.  The
    # pair-only launch runs a module of its own (the rendered source with the
    # pair as the kernel's cluster): PyCodeCache keys modules by source text,
    # and the rendered source's kernel, which every binding of this config
    # shares, keeps its 2x2 launch and its launch caches.
    a, b, out = _rr_args(2048, 4096, 1024, device=DEVICE)
    code = plain_mm_into._bind_isolated((a, b, out)).to_code(
        _config(schedule, **_FALLBACK)
    )
    preferred = "_helion_plain_mm_into._helion_cute_cluster_shape = (2, 2, 1)\n"
    assert code.count(preferred) == 1
    assert (
        "_helion_plain_mm_into._helion_cute_fallback_cluster_shape = (2, 1, 1)\n"
    ) in code
    module = PyCodeCache.load(
        code.replace(preferred, preferred.replace("(2, 2, 1)", "(2, 1, 1)"))
    )
    out.fill_(float("nan"))
    module.plain_mm_into(a, b, out)
    torch.testing.assert_close(out, torch.mm(a, b), atol=2e-2, rtol=2e-2)


def _row_bias_args(
    m: int, n: int, k: int, device: object = "cpu"
) -> tuple[torch.Tensor, ...]:
    a, b, out = _rr_args(m, n, k, device=device)
    # (a bias that dominates the product: a tile that added another tile's
    # columns is far outside the tolerance)
    bias = (torch.arange(n, device=device, dtype=torch.float32) / 4.0 - n / 8.0).to(
        torch.bfloat16
    )
    return a, b, bias, out


def test_a_row_bias_gemm_takes_the_fallback_cluster() -> None:
    # The epilogue loads a row bias itself, by its tile's coordinates, which
    # the two bodies share: the knob, the CLC 2x2 seed's fallback twin and
    # both bodies are there as for a plain GEMM.  bf16 8192^3 + bias + relu on
    # GB300, of Quack's dynamic-persistent GEMM, interleaved: the CLC pair a
    # cold search selected without the knob 0.987 (seven runs), the static
    # 2x2 with the fallback cluster it selects with the knob 1.009 (seven
    # runs, 1.003 to 1.022); bf16 4096x4096x512 + bias 1.001 and 1.056.
    with gb300_target(), forbid_cuda_work():
        bound = bias_mm_into._bind_isolated(_row_bias_args(4096, 8192, 2048))
        spec = bound.config_spec
        assert spec._cute_tcgen05_config.aux_kernel_detected
        assert surface.fallback_cluster_search_enabled(spec._cute_tcgen05_config)
        twins = [
            seed.config
            for seed in spec.compiler_seed_configs
            if seed.config.get("tcgen05_fallback_cluster")
        ]
        # (among the twins of the static and the M-paired 2x2 seeds:
        # ``test_the_clc_2x2_seeds_take_the_fallback_on_a_grid_past_the_clusters``)
        assert any(
            seed.get("tcgen05_persistence_model") == "clc_persistent"
            and seed["tcgen05_cluster_n"] == 2
            and seed["block_sizes"][:2] == [256, 256]
            for seed in twins
        )
        for schedule in _SCHEDULES:
            code = bound.to_code(_config(schedule, **_FALLBACK))
            assert (
                "_helion_bias_mm_into._helion_cute_fallback_cluster_shape = (2, 1, 1)"
            ) in code


def test_a_one_wave_row_bias_gemm_takes_the_knob_without_the_clc_schedule() -> None:
    # bf16 1024^3 on GB300 has 16 pair tiles, fewer than a quarter of the SMs
    # (``one_wave_only``): the CLC schedule is not offered to it; the
    # fallback cluster, which is a property of the launch, is (GPU:
    # ``test_a_row_bias_gemm_matches_eager_on_both_bodies``).
    with gb300_target(), forbid_cuda_work():
        spec = bias_mm_into._bind_isolated(_row_bias_args(1024, 1024, 1024)).config_spec
        state = spec._cute_tcgen05_config
        constraints = state.cluster_m2_search_constraints
        assert constraints is not None and constraints.one_wave_only
        assert not surface._plain_clc_persistence_search_enabled(state)
        assert surface.fallback_cluster_search_enabled(state)
        keys = {key for key, _count, _is_sequence in spec.flat_key_layout()}
        assert "tcgen05_fallback_cluster" in keys
        assert "tcgen05_persistence_model" not in keys


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("schedule", ["static", "clc"])
def test_a_row_bias_gemm_matches_eager_on_both_bodies(schedule: str) -> None:
    if not _sm100():
        pytest.skip("tcgen05 needs an SM100-family GPU")
    # More 2x2 slots than co-resident 4-CTA clusters (pairs run some of them
    # where the device leaves SMs over), then every cluster on the fallback
    # body (``test_the_fallback_body_alone_matches_torch_mm``).
    a, b, bias, out = _row_bias_args(4096, 8192, 256, device=DEVICE)
    bound = bias_mm_into.bind((a, b, bias, out))
    bound.set_config(_config(schedule, **_FALLBACK))
    out.fill_(float("nan"))
    bound(a, b, bias, out)
    expected = torch.mm(a.float(), b.float()) + bias.float()
    torch.testing.assert_close(out.float(), expected, atol=0.5, rtol=2e-2)

    a, b, bias, out = _row_bias_args(2048, 4096, 256, device=DEVICE)
    code = bias_mm_into._bind_isolated((a, b, bias, out)).to_code(
        _config(schedule, **_FALLBACK)
    )
    preferred = "_helion_bias_mm_into._helion_cute_cluster_shape = (2, 2, 1)\n"
    assert code.count(preferred) == 1
    module = PyCodeCache.load(
        code.replace(preferred, preferred.replace("(2, 2, 1)", "(2, 1, 1)"))
    )
    out.fill_(float("nan"))
    module.bias_mm_into(a, b, bias, out)
    expected = torch.mm(a.float(), b.float()) + bias.float()
    torch.testing.assert_close(out.float(), expected, atol=0.5, rtol=2e-2)

    if schedule != "static":
        return
    # A kernel of 16 pair tiles (``one_wave_only``: the CLC schedule is not
    # searched there, the fallback cluster is): the launch as configured,
    # then every cluster on the fallback body.
    a, b, bias, out = _row_bias_args(1024, 1024, 256, device=DEVICE)
    bound = bias_mm_into._bind_isolated((a, b, bias, out))
    code = bound.to_code(_config(schedule, **_FALLBACK))
    assert code.count(preferred) == 1
    expected = torch.mm(a.float(), b.float()) + bias.float()
    for source in (
        code,
        code.replace(preferred, preferred.replace("(2, 2, 1)", "(2, 1, 1)")),
    ):
        module = PyCodeCache.load(source)
        out.fill_(float("nan"))
        module.bias_mm_into(a, b, bias, out)
        torch.testing.assert_close(out.float(), expected, atol=0.5, rtol=2e-2)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("m", "n", "k", "bk", "ab", "c_stages", "cluster_n", "schedule", "fallback"),
    [
        (1000, 2048, 512, 64, 4, 2, 2, "static", False),
        (1000, 2048, 512, 64, 4, 2, 2, "static", True),
        (1000, 2048, 512, 64, 4, 2, 2, "clc", True),
        (1000, 2048, 512, 64, 4, 4, 2, "static", True),
        (776, 1024, 512, 64, 4, 2, 2, "static", True),
        (1008, 1024, 512, 64, 4, 2, 1, "static", False),
        (1000, 2048, 512, 128, 2, 2, 1, "clc", False),
        (1000, 2048, 512, 128, 2, 2, 2, "clc", True),
    ],
    ids=[
        "m1000-c22",
        "m1000-c22-fb",
        "m1000-bk64-clc-c22-fb",
        "m1000-bk64-c4-c22-fb",
        "m776-c22-fb",
        "m1008-c21",
        "m1000-bk128-clc-c21",
        "m1000-bk128-clc-c22-fb",
    ],
)
def test_m_pair_512x256_m_edge_matches_torch_mm(
    m: int,
    n: int,
    k: int,
    bk: int,
    ab: int,
    c_stages: int,
    cluster_n: int,
    schedule: str,
    fallback: bool,
) -> None:
    if not _sm100():
        pytest.skip("tcgen05 needs an SM100-family GPU")
    a, b, out = bf16_mm_args(m, n, k, lhs_k_major=True, rhs_k_major=True, device=DEVICE)
    sched_knobs = (
        {
            "tcgen05_persistence_model": "clc_persistent",
            "tcgen05_strategy": "role_local_with_scheduler",
            "tcgen05_warp_spec_scheduler_warps": 1,
        }
        if schedule == "clc"
        else {
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_strategy": "role_local_monolithic",
        }
    )
    cfg = helion.Config(
        block_sizes=[512, 256, bk],
        l2_groupings=[4],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=cluster_n,
        tcgen05_ab_stages=ab,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=c_stages,
        tcgen05_fallback_cluster=fallback,
        **sched_knobs,
    )
    bound = plain_mm_into._bind_isolated((a, b, out))
    out.fill_(float("nan"))
    bound.compile_config(cfg, allow_print=False)(a, b, out)
    torch.testing.assert_close(out, torch.mm(a, b), atol=2e-2, rtol=2e-2)
    if fallback and m == 1000:
        # Also force every cluster onto the fallback body (2, 1, 1).
        code = bound.to_code(cfg)
        preferred = "_helion_plain_mm_into._helion_cute_cluster_shape = (2, 2, 1)\n"
        assert code.count(preferred) == 1
        module = PyCodeCache.load(
            code.replace(preferred, preferred.replace("(2, 2, 1)", "(2, 1, 1)"))
        )
        out.fill_(float("nan"))
        module.plain_mm_into(a, b, out)
        torch.testing.assert_close(out, torch.mm(a, b), atol=2e-2, rtol=2e-2)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_m_pair_512x256_full_tile_clc_fallback_matches_torch_mm() -> None:
    if not _sm100():
        pytest.skip("tcgen05 needs an SM100-family GPU")
    # Whole-tile (M % 512 == 0) M-paired 512x256x64 CLC fallback: covers both
    # the preferred (2, 2, 1) and forced (2, 1, 1) fallback bodies on the
    # static_full_tiles path.
    a, b, out = bf16_mm_args(
        1024, 2048, 512, lhs_k_major=True, rhs_k_major=True, device=DEVICE
    )
    cfg = helion.Config(
        block_sizes=[512, 256, 64],
        l2_groupings=[4],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=2,
        tcgen05_ab_stages=4,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        tcgen05_persistence_model="clc_persistent",
        tcgen05_strategy="role_local_with_scheduler",
        tcgen05_warp_spec_scheduler_warps=1,
        tcgen05_fallback_cluster=True,
    )
    bound = plain_mm_into._bind_isolated((a, b, out))
    out.fill_(float("nan"))
    bound.compile_config(cfg, allow_print=False)(a, b, out)
    torch.testing.assert_close(out, torch.mm(a, b), atol=2e-2, rtol=2e-2)
    code = bound.to_code(cfg)
    preferred = "_helion_plain_mm_into._helion_cute_cluster_shape = (2, 2, 1)\n"
    assert code.count(preferred) == 1
    module = PyCodeCache.load(
        code.replace(preferred, preferred.replace("(2, 2, 1)", "(2, 1, 1)"))
    )
    out.fill_(float("nan"))
    module.plain_mm_into(a, b, out)
    torch.testing.assert_close(out, torch.mm(a, b), atol=2e-2, rtol=2e-2)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_m_pair_512x256_m_edge_simt_store_matches_torch_mm() -> None:
    if not _sm100():
        pytest.skip("tcgen05 needs an SM100-family GPU")
    # Column-major odd-M (1001x512): unaligned output stride forces the SIMT
    # store path, verifying per-subtile m_index / tile_coord_m bounds checks.
    gen = torch.Generator(device=DEVICE).manual_seed(7)
    a = (
        torch.randn((1001, 256), generator=gen, device=DEVICE, dtype=torch.bfloat16)
        / 16.0
    )
    b = torch.randn((512, 256), generator=gen, device=DEVICE, dtype=torch.bfloat16).t()
    out = torch.empty((512, 1001), device=DEVICE, dtype=torch.bfloat16).t()
    out.fill_(float("nan"))
    cfg = helion.Config(
        block_sizes=[512, 256, 64],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=3,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
    )
    bound = plain_mm_into._bind_isolated((a, b, out))
    bound.compile_config(cfg, allow_print=False)(a, b, out)
    torch.testing.assert_close(out, torch.mm(a, b), atol=2e-2, rtol=2e-2)


def _bias_args(
    m: int, n: int, k: int, *, device: str | torch.device = "cpu"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    a, b, out = bf16_mm_args(m, n, k, lhs_k_major=True, rhs_k_major=True, device=device)
    bias = (
        torch.randn(n, dtype=torch.bfloat16, device=device) * 0.1
        if device != "cpu"
        else torch.empty(n, dtype=torch.bfloat16)
    )
    return a, b, bias, out


def test_aligned_n_bias_admits_fallback_clc_and_l2_warmup() -> None:
    # 1000x5120x2880 + 1-D bias on GB300 (152 SMs): 256x144 runs 4x36 = 144
    # pairs (72 even 2x2 slots, 16 idle SMs in wave 2). Fallback clusters,
    # double-edge aligned-N cluster_n=2, CLC persistent, and multi-wave
    # fallback L2 warm-up are all admitted and seeded, while an exact-shape
    # 2-D residual kernel still refuses fallback clusters.
    with gb300_target(), forbid_cuda_work():
        a, b, bias, out = _bias_args(1000, 5120, 2880)
        bound = bias_mm_into._bind_isolated((a, b, bias, out))
        spec = bound.config_spec
        assert surface.fallback_cluster_search_enabled(spec._cute_tcgen05_config)
        clc_seeds = [
            s
            for s in spec.compiler_seed_configs
            if s.config.get("tcgen05_tile_n") == 144
            and s.config.get("tcgen05_cluster_n") == 2
            and s.config.get("tcgen05_fallback_cluster") is True
            and s.config.get("tcgen05_persistence_model") == "clc_persistent"
        ]
        assert len(clc_seeds) == 1
        assert clc_seeds[0].config.get("tcgen05_ab_stages") == 8
        code_clc = bound.to_code(clc_seeds[0])
        assert "(cute.make_layout(128), cute.make_layout(48))" in code_clc
        assert "tcgen05_fallback_cluster" in code_clc
        assert "PipelineClcFetchAsync" in code_clc
        assert "tcgen05_l2_warm_release" in code_clc
        # Without cute_pdl, direct-multicast CLC does not emit PDL L2 warm-up.
        code_clc_nopdl = bound.to_code(
            helion.Config(**(dict(clc_seeds[0].config) | {"cute_pdl": False}))
        )
        assert "PipelineClcFetchAsync" in code_clc_nopdl
        assert "tcgen05_l2_warm_release" not in code_clc_nopdl
        stat_seeds = [
            s
            for s in spec.compiler_seed_configs
            if s.config.get("tcgen05_tile_n") == 144
            and s.config.get("tcgen05_cluster_n") == 2
            and s.config.get("tcgen05_fallback_cluster") is True
            and s.config.get("tcgen05_persistence_model") == "static_persistent"
        ]
        assert len(stat_seeds) == 1
        assert stat_seeds[0].config.get("tcgen05_ab_stages") == 8
        stat_cfg = dict(stat_seeds[0].config)
        code_stat = bound.to_code(stat_seeds[0])
        assert "tcgen05_fallback_cluster" in code_stat
        assert "tcgen05_l2_warm_release" in code_stat
        # Normalize preserves CLC + fallback on the seed and stays idempotent,
        # and the seed reaches the search's initial population.
        for cfg, expect_clc in ((dict(clc_seeds[0].config), True), (stat_cfg, False)):
            n1 = dict(cfg)
            spec.normalize(n1, _fix_invalid=True)
            if expect_clc:
                assert n1.get("tcgen05_persistence_model") == "clc_persistent"
                assert n1.get("tcgen05_strategy") == "role_local_with_scheduler"
                assert n1.get("tcgen05_warp_spec_scheduler_warps") == 1
                assert n1.get("tcgen05_fallback_cluster") is True
            n2 = dict(n1)
            spec.normalize(n2, _fix_invalid=True)
            assert n1 == n2
        gen_seeds = [c for _flat, c in ConfigGeneration(spec).seed_flat_config_pairs()]
        assert any(
            c.config.get("tcgen05_tile_n") == 144
            and c.config.get("tcgen05_fallback_cluster") is True
            and c.config.get("tcgen05_persistence_model") == "clc_persistent"
            for c in gen_seeds
        )
        # Pure N-edge with an even N-tile count (M=1024, N=5120 -> 36 tiles at
        # width 144) admits aligned-N CLC/cluster_n=2 cleanly; an odd N-tile
        # count (N=4352 = 17 * 256 -> 31 tiles at width 144, where 2x1 static
        # is admitted) refuses whole-M 2x2 and CLC, while K-major double-edge
        # (M=1000, N=4352) keeps 2x1 CLC (cluster_n=1).
        a2, b2, bias2, out2 = _bias_args(1024, 5120, 2880)
        b_pure = bias_mm_into._bind_isolated((a2, b2, bias2, out2))
        rep = dict(clc_seeds[0].config)
        b_pure.config_spec.normalize(rep, _fix_invalid=True)
        assert rep.get("tcgen05_cluster_n") == 2
        assert rep.get("tcgen05_fallback_cluster") is True
        assert rep.get("tcgen05_persistence_model") == "clc_persistent"
        a3, b3, bias3, out3 = _bias_args(1024, 4352, 2880)
        b_odd = bias_mm_into._bind_isolated((a3, b3, bias3, out3))
        rep_odd = dict(clc_seeds[0].config)
        b_odd.config_spec.normalize(rep_odd, _fix_invalid=True)
        assert rep_odd.get("tcgen05_cluster_n") == 1
        assert rep_odd.get("tcgen05_fallback_cluster", False) is False
        assert rep_odd.get("tcgen05_persistence_model") == "static_persistent"
        assert (
            facts._dense_aligned_n_plan(b_odd.config_spec._cute_tcgen05_config, rep_odd)
            is not None
        )
        a4, b4, bias4, out4 = _bias_args(1000, 4352, 2880)
        b_de_odd = bias_mm_into._bind_isolated((a4, b4, bias4, out4))
        de_odd_clc = dict(clc_seeds[0].config) | {
            "tcgen05_cluster_n": 1,
            "tcgen05_fallback_cluster": False,
        }
        assert (
            facts._dense_aligned_n_plan(
                b_de_odd.config_spec._cute_tcgen05_config, de_odd_clc
            )
            is not None
        )
        # Oversized grids (> 65,535 CLC clusters) refuse aligned-N CLC (plan +
        # seed) and standalone CLC through full normalize (fallback on and off,
        # cluster_n=2 and cluster_n=1), while a swizzle-8 M-first 2x2 grid
        # whose real dim-1 padded cluster count fits (33280x256512 -> 130 *
        # round_up(501, 8) = 65,520 <= 65,535) passes full normalize.
        st_big = spec._cute_tcgen05_config
        orig_extents = st_big.matmul_compile_time_static_extents
        orig_dense = st_big.dense_gemm_facts
        assert orig_dense is not None
        try:
            st_big.matmul_compile_time_static_extents = (524288, 9216, 64)
            st_big.dense_gemm_facts = replace(orig_dense, shape=(524288, 9216, 64))
            assert not any(
                s.config.get("tcgen05_tile_n") == 144
                and s.config.get("tcgen05_persistence_model") == "clc_persistent"
                for s in tcgen05_seeds.dense_aligned_n_search_seed_configs(st_big)
            )
            over_clc = dict(clc_seeds[0].config) | {"tcgen05_ab_stages": 1}
            assert facts._dense_aligned_n_plan(st_big, over_clc) is None
            st_big.matmul_compile_time_static_extents = (524288, 16384, 1024)
            st_big.dense_gemm_facts = replace(orig_dense, shape=(524288, 16384, 1024))
            for overrides in (
                {**_FALLBACK, "tcgen05_aux_load_placement": "pre_acc_wait"},
                {"tcgen05_fallback_cluster": False},
                {"tcgen05_cluster_n": 1, "tcgen05_fallback_cluster": False},
            ):
                over_pot = dict(_config("clc", **overrides).config)
                with pytest.raises(InvalidConfig, match="65535"):
                    spec.normalize(dict(over_pot), _fix_invalid=False)
                repaired_pot = dict(over_pot)
                spec.normalize(repaired_pot, _fix_invalid=True)
                assert repaired_pot.get("tcgen05_persistence_model") == (
                    "static_persistent"
                )
                assert repaired_pot.get("tcgen05_warp_spec_scheduler_warps") == 0
                # Repaired config is a fixed point of strict normalization.
                spec.normalize(dict(repaired_pot), _fix_invalid=False)
            # Swizzle-8 boundary: 33280x256512 -> 130 * round_up(501, 8) =
            # 65,520 <= 65,535 (dim 0 is NOT swizzle-padded by scheduler_pids).
            st_big.matmul_compile_time_static_extents = (33280, 256512, 1024)
            st_big.dense_gemm_facts = replace(orig_dense, shape=(33280, 256512, 1024))
            fit_swz = dict(
                _config(
                    "clc",
                    **_FALLBACK,
                    tcgen05_l2_swizzle_size=8,
                ).config
            )
            spec.normalize(fit_swz, _fix_invalid=False)
            assert fit_swz.get("tcgen05_persistence_model") == "clc_persistent"
            assert fit_swz.get("tcgen05_fallback_cluster") is True
            # Reversed loop_orders on 1-CTA (1, 1) CLC pads dim 1 (M = 130 ->
            # 136 * 501 = 68,136 > 65,535), while [0, 1] pads N (130 * 504 =
            # 65,520 <= 65,535).
            st_big.matmul_compile_time_static_extents = (16640, 128256, 1024)
            st_big.dense_gemm_facts = replace(orig_dense, shape=(16640, 128256, 1024))
            one_cta_clc = dict(spec.default_config().config) | {
                "block_sizes": [128, 256, 16],
                "pid_type": "persistent_interleaved",
                "tcgen05_cluster_m": 1,
                "tcgen05_cluster_n": 1,
                "tcgen05_cta_group": "auto",
                "tcgen05_persistence_model": "clc_persistent",
                "tcgen05_strategy": "role_local_with_scheduler",
                "tcgen05_warp_spec_scheduler_warps": 1,
                "tcgen05_l2_swizzle_size": 8,
            }
            assert (
                repair._standalone_clc_launched_clusters(
                    st_big, one_cta_clc | {"loop_orders": [[0, 1]]}
                )
                == 65520
            )
            assert (
                repair._standalone_clc_launched_clusters(
                    st_big, one_cta_clc | {"loop_orders": [[1, 0]]}
                )
                == 68136
            )
            with pytest.raises(InvalidConfig, match="65535"):
                spec.normalize(
                    dict(one_cta_clc | {"loop_orders": [[1, 0]]}), _fix_invalid=False
                )
        finally:
            st_big.matmul_compile_time_static_extents = orig_extents
            st_big.dense_gemm_facts = orig_dense
        # Oversized aux CLC with c_input_warps=1 repairs to static_persistent
        # while keeping role_local_with_scheduler + c_input_warps=1 as a strict
        # fixed point, and oversized batched CLC (32x4096x32768 -> 65,536) is
        # refused/repaired through full normalize too.
        r = torch.empty(1000, 5120, dtype=torch.bfloat16)
        b_res = bias_residual_mm_into._bind_isolated((a, b, bias, r, out))
        st_res = b_res.config_spec._cute_tcgen05_config
        # Exact-shape 2-D residual kernels with epi_tma support admit fallback
        # clusters (c_input_warps=0), while c_input_warps=1 (producer-warp TMA)
        # is still refused by ``_fallback_cluster_refusal``.
        assert surface.fallback_cluster_search_enabled(st_res)
        assert (
            repair._fallback_cluster_refusal(
                st_res,
                {
                    "block_sizes": [256, 256, 64],
                    "pid_type": "persistent_interleaved",
                    "tcgen05_cluster_m": 2,
                    "tcgen05_cluster_n": 2,
                    "tcgen05_warp_spec_c_input_warps": 1,
                },
            )
            is not None
        )
        orig_res_ext = st_res.matmul_compile_time_static_extents
        try:
            st_res.matmul_compile_time_static_extents = (524288, 16384, 1024)
            aux_clc = dict(b_res.config_spec.default_config().config) | {
                "block_sizes": [256, 256, 64],
                "pid_type": "persistent_interleaved",
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": 1,
                "tcgen05_cta_group": "auto",
                "tcgen05_ab_stages": 3,
                "tcgen05_persistence_model": "clc_persistent",
                "tcgen05_strategy": "role_local_with_scheduler",
                "tcgen05_warp_spec_scheduler_warps": 1,
                "tcgen05_warp_spec_c_input_warps": 1,
                "tcgen05_aux_load_mode": "tma",
            }
            with pytest.raises(InvalidConfig, match="65535"):
                b_res.config_spec.normalize(dict(aux_clc), _fix_invalid=False)
            rep_aux = dict(aux_clc)
            b_res.config_spec.normalize(rep_aux, _fix_invalid=True)
            assert rep_aux.get("tcgen05_persistence_model") == "static_persistent"
            assert rep_aux.get("tcgen05_strategy") == "role_local_with_scheduler"
            assert rep_aux.get("tcgen05_warp_spec_c_input_warps") == 1
            b_res.config_spec.normalize(dict(rep_aux), _fix_invalid=False)
        finally:
            st_res.matmul_compile_time_static_extents = orig_res_ext

        @helion.kernel(backend="cute")
        def _batched_mm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            bs, m_dim, k_dim = x.size()
            _, _, n_dim = y.size()
            o = torch.empty([bs, m_dim, n_dim], dtype=x.dtype, device=x.device)
            for tb, tm, tn in hl.tile([bs, m_dim, n_dim]):
                acc = hl.zeros([tb, tm, tn], dtype=torch.float32)
                for tk in hl.tile(k_dim):
                    acc = torch.baddbmm(acc, x[tb, tm, tk], y[tb, tk, tn])
                o[tb, tm, tn] = acc.to(x.dtype)
            return o

        ba = torch.empty(32, 512, 128, dtype=torch.bfloat16)
        bb = torch.empty(32, 128, 512, dtype=torch.bfloat16)
        b_bat = _batched_mm._bind_isolated((ba, bb))
        st_bat = b_bat.config_spec._cute_tcgen05_config
        orig_bat_ext = st_bat.matmul_compile_time_static_extents
        try:
            st_bat.matmul_compile_time_static_extents = (4096, 32768, 128)
            bat_clc = dict(b_bat.config_spec.default_config().config) | {
                "block_sizes": [1, 256, 256, 64],
                "pid_type": "persistent_interleaved",
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": 1,
                "tcgen05_cta_group": "auto",
                "tcgen05_ab_stages": 3,
                "tcgen05_persistence_model": "clc_persistent",
                "tcgen05_strategy": "role_local_with_scheduler",
                "tcgen05_warp_spec_scheduler_warps": 1,
            }
            assert repair._standalone_clc_launched_clusters(st_bat, bat_clc) == 65536
            with pytest.raises(InvalidConfig, match="65535"):
                b_bat.config_spec.normalize(dict(bat_clc), _fix_invalid=False)
            rep_bat = dict(bat_clc)
            b_bat.config_spec.normalize(rep_bat, _fix_invalid=True)
            assert rep_bat.get("tcgen05_persistence_model") == "static_persistent"
            b_bat.config_spec.normalize(dict(rep_bat), _fix_invalid=False)
            # Reordered batched root: batch=2, (64128, 16640, 1024), blocks
            # [1, 128, 256, 16], 1-CTA CLC, batch_fastest, swizzle=8:
            # loop_orders=[[0, 1, 2]] -> 2 * round_up(501, 8) * 65 = 65,520,
            # loop_orders=[[0, 2, 1]] -> 2 * round_up(65, 8) * 501 = 72,144.
            orig_bat_mult = st_bat.matmul_leading_work_multiplier
            try:
                st_bat.matmul_leading_work_multiplier = 2
                st_bat.matmul_compile_time_static_extents = (64128, 16640, 1024)
                bat_1cta = dict(b_bat.config_spec.default_config().config) | {
                    "block_sizes": [1, 128, 256, 16],
                    "pid_type": "persistent_interleaved",
                    "tcgen05_cluster_m": 1,
                    "tcgen05_cluster_n": 1,
                    "tcgen05_cta_group": "auto",
                    "tcgen05_persistence_model": "clc_persistent",
                    "tcgen05_strategy": "role_local_with_scheduler",
                    "tcgen05_warp_spec_scheduler_warps": 1,
                    "tcgen05_batch_raster": "batch_fastest",
                    "tcgen05_l2_swizzle_size": 8,
                }
                assert (
                    repair._standalone_clc_launched_clusters(
                        st_bat, bat_1cta | {"loop_orders": [[0, 1, 2]]}
                    )
                    == 65520
                )
                assert (
                    repair._standalone_clc_launched_clusters(
                        st_bat, bat_1cta | {"loop_orders": [[0, 2, 1]]}
                    )
                    == 72144
                )
                with pytest.raises(InvalidConfig, match="65535"):
                    b_bat.config_spec.normalize(
                        dict(bat_1cta | {"loop_orders": [[0, 2, 1]]}),
                        _fix_invalid=False,
                    )
            finally:
                st_bat.matmul_leading_work_multiplier = orig_bat_mult
        finally:
            st_bat.matmul_compile_time_static_extents = orig_bat_ext

        # N-first unbatched root (lo_spec.block_ids=[0, 1] with m_id=1, n_id=0):
        # default loop_orders=[[0, 1]] puts M on dim 1 -> 501 * round_up(130, 8)
        # = 68,136 > 65,535 (refused), while [1, 0] puts N on dim 1 -> 65,520.
        orig_nf_ids = st_big.matmul_block_ids
        try:
            st_big.matmul_block_ids = (1, 0, 2)
            st_big.matmul_compile_time_static_extents = (16640, 128256, 1024)
            nf_clc = dict(spec.default_config().config) | {
                "block_sizes": [256, 128, 16],
                "pid_type": "persistent_interleaved",
                "tcgen05_cluster_m": 1,
                "tcgen05_cluster_n": 1,
                "tcgen05_cta_group": "auto",
                "tcgen05_persistence_model": "clc_persistent",
                "tcgen05_strategy": "role_local_with_scheduler",
                "tcgen05_warp_spec_scheduler_warps": 1,
                "tcgen05_l2_swizzle_size": 8,
            }
            assert (
                repair._standalone_clc_launched_clusters(
                    st_big, nf_clc | {"loop_orders": [[0, 1]]}
                )
                == 68136
            )
            assert (
                repair._standalone_clc_launched_clusters(
                    st_big, nf_clc | {"loop_orders": [[1, 0]]}
                )
                == 65520
            )
            with pytest.raises(InvalidConfig, match="65535"):
                spec.normalize(
                    dict(nf_clc | {"loop_orders": [[0, 1]]}), _fix_invalid=False
                )
        finally:
            st_big.matmul_block_ids = orig_nf_ids
            st_big.matmul_compile_time_static_extents = orig_extents

        @helion.kernel
        def _residual_fanout(
            x: torch.Tensor, y: torch.Tensor, res: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m_dim, k_dim = x.size()
            _, n_dim = y.size()
            o1 = torch.empty([m_dim, n_dim], dtype=x.dtype, device=x.device)
            o2 = torch.empty([m_dim, n_dim], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m_dim, n_dim]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k_dim):
                    acc = torch.addmm(acc, x[tm, tk], y[tk, tn])
                rv = res[tm, tn].to(torch.float32)
                o1[tm, tn] = (acc + rv).to(x.dtype)
                o2[tm, tn] = (acc - rv).to(x.dtype)
            return o1, o2

        @helion.kernel
        def _adopted_aux_only(
            x: torch.Tensor, y: torch.Tensor, res: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m_dim, k_dim = x.size()
            _, n_dim = y.size()
            o1 = torch.empty([m_dim, n_dim], dtype=x.dtype, device=x.device)
            o2 = torch.empty([m_dim, n_dim], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m_dim, n_dim]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k_dim):
                    acc = torch.addmm(acc, x[tm, tk], y[tk, tn])
                o1[tm, tn] = acc.to(x.dtype)
                o2[tm, tn] = res[tm, tn] + 1
            return o1, o2

        a_sq, b_sq, _ = _rr_args(512, 512, 256)
        r_sq = torch.empty(512, 512, dtype=torch.bfloat16)
        for kern in (_residual_fanout, _adopted_aux_only):
            bk = kern._bind_isolated((a_sq, b_sq, r_sq))
            tc = bk.config_spec._cute_tcgen05_config
            assert tc.aux_kernel_detected and not tc.exact_shape_aux_kernel_detected
            assert not surface.fallback_cluster_search_enabled(tc)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("schedule", ["static", "clc"])
def test_aligned_n_bias_fallback_cluster_matches_addmm(schedule: str) -> None:
    if not _sm100():
        pytest.skip("tcgen05 needs an SM100-family GPU")
    a, b, bias, out = _bias_args(1000, 5120, 1024, device=DEVICE)
    bound = bias_mm_into._bind_isolated((a, b, bias, out))
    cfg = helion.Config(
        block_sizes=[256, 256, 64],
        tcgen05_tile_n=144,
        tcgen05_ab_stages=8,
        tcgen05_c_stages=2,
        tcgen05_acc_stages=2,
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=2,
        tcgen05_cta_group="two",
        tcgen05_fallback_cluster=True,
        tcgen05_persistence_model=(
            "clc_persistent" if schedule == "clc" else "static_persistent"
        ),
        tcgen05_strategy=(
            "role_local_with_scheduler"
            if schedule == "clc"
            else "role_local_monolithic"
        ),
        tcgen05_warp_spec_scheduler_warps=1 if schedule == "clc" else 0,
        pid_type="persistent_interleaved",
        l2_groupings=[1],
        cute_pdl=True,
    )
    ref = (a.float() @ b.float() + bias.float()).to(torch.bfloat16)
    out.fill_(float("nan"))
    bound.compile_config(cfg)(a, b, bias, out)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    # Also verify the forced (2, 1, 1) fallback body alone.
    code = bound.to_code(cfg)
    preferred = "_helion_bias_mm_into._helion_cute_cluster_shape = (2, 2, 1)\n"
    assert code.count(preferred) == 1
    module = PyCodeCache.load(
        code.replace(preferred, preferred.replace("(2, 2, 1)", "(2, 1, 1)"))
    )
    out.fill_(float("nan"))
    module.bias_mm_into(a, b, bias, out)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_aligned_n_clc_cluster_n1_and_simt_residual_match_ref() -> None:
    if not _sm100():
        pytest.skip("tcgen05 needs an SM100-family GPU")
    a, b, bias, out = _bias_args(1000, 5120, 1024, device=DEVICE)
    clc_cn1 = helion.Config(
        block_sizes=[256, 256, 64],
        tcgen05_tile_n=144,
        tcgen05_ab_stages=7,
        tcgen05_c_stages=2,
        tcgen05_acc_stages=2,
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_cta_group="two",
        tcgen05_persistence_model="clc_persistent",
        tcgen05_strategy="role_local_with_scheduler",
        tcgen05_warp_spec_scheduler_warps=1,
        pid_type="persistent_interleaved",
        l2_groupings=[1],
        cute_pdl=True,
    )
    ref_bias = (a.float() @ b.float() + bias.float()).to(torch.bfloat16)
    out.fill_(float("nan"))
    bias_mm_into._bind_isolated((a, b, bias, out)).compile_config(clc_cn1)(
        a, b, bias, out
    )
    torch.testing.assert_close(out, ref_bias, atol=2e-2, rtol=2e-2)
    residual = torch.randn(1000, 5120, dtype=torch.bfloat16, device=DEVICE) * 0.1
    ref_res = (a.float() @ b.float() + bias.float() + residual.float()).to(
        torch.bfloat16
    )
    out.fill_(float("nan"))
    bias_residual_mm_into._bind_isolated((a, b, bias, residual, out)).compile_config(
        clc_cn1
    )(a, b, bias, residual, out)
    torch.testing.assert_close(out, ref_res, atol=2e-2, rtol=2e-2)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_power_of_two_bias_pre_acc_wait_fallback_matches_addmm() -> None:
    if not _sm100():
        pytest.skip("tcgen05 needs an SM100-family GPU")
    # Power-of-two 2x2 bias seeds use pre_acc_wait row staging and now get
    # fallback-cluster twins via _fallback_cluster_seed_configs; verify both
    # preferred (2, 2, 1) and forced (2, 1, 1) fallback bodies.
    a, b, bias, out = _bias_args(4096, 8192, 1024, device=DEVICE)
    bound = bias_mm_into._bind_isolated((a, b, bias, out))
    cfg = _config(
        "clc",
        **_FALLBACK,
        tcgen05_aux_load_placement="pre_acc_wait",
    )
    ref = (a.float() @ b.float() + bias.float()).to(torch.bfloat16)
    out.fill_(float("nan"))
    bound.compile_config(cfg)(a, b, bias, out)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    code = bound.to_code(cfg)
    assert "tcgen05_aux_rowvec_smem_ptr_" in code
    preferred = "_helion_bias_mm_into._helion_cute_cluster_shape = (2, 2, 1)\n"
    assert code.count(preferred) == 1
    module = PyCodeCache.load(
        code.replace(preferred, preferred.replace("(2, 2, 1)", "(2, 1, 1)"))
    )
    out.fill_(float("nan"))
    module.bias_mm_into(a, b, bias, out)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.cpu_only
def test_clipped_even_n_tiles_aligned_n_fallback_seeds_both_b_layouts() -> None:
    """Whole-M clipped even-n_tiles aligned-N GEMMs (K-major B at width 144 and
    N-major B at width 192) admit and seed 2x2 fallback-cluster static and CLC
    configs, while odd n_tiles still refuses cluster_n=2."""
    with gb300_target(), forbid_cuda_work():
        # K-major B: 2048x2560x2560 -> width 144 has 18 (even) N tiles.
        a1 = torch.empty(2048, 2560, dtype=torch.bfloat16)
        b1 = torch.empty(2560, 2560, dtype=torch.bfloat16).t()
        out1 = torch.empty(2048, 2560, dtype=torch.bfloat16)
        b_nk = plain_mm_into._bind_isolated((a1, b1, out1))
        nk_seeds = tcgen05_seeds.dense_aligned_n_search_seed_configs(
            b_nk.config_spec._cute_tcgen05_config
        )
        nk_clc = [
            s
            for s in nk_seeds
            if s.config.get("tcgen05_tile_n") == 144
            and s.config.get("tcgen05_cluster_n") == 2
            and s.config.get("tcgen05_fallback_cluster") is True
            and s.config.get("tcgen05_persistence_model") == "clc_persistent"
        ]
        nk_stat = [
            s
            for s in nk_seeds
            if s.config.get("tcgen05_tile_n") == 144
            and s.config.get("tcgen05_cluster_n") == 2
            and s.config.get("tcgen05_fallback_cluster") is True
            and s.config.get("tcgen05_persistence_model") == "static_persistent"
        ]
        assert len(nk_clc) == 1 and nk_clc[0].config.get("tcgen05_ab_stages") == 8
        assert len(nk_stat) == 1 and nk_stat[0].config.get("tcgen05_ab_stages") == 8
        assert "tcgen05_fallback_cluster" in b_nk.to_code(nk_clc[0])

        # N-major B (wgrad): 2560x2560x2048 -> width 192 has 14 (even) N tiles.
        a2 = torch.empty(2048, 2560, dtype=torch.bfloat16).t()
        b2 = torch.empty(2048, 2560, dtype=torch.bfloat16)
        out2 = torch.empty(2560, 2560, dtype=torch.bfloat16)
        b_tn = plain_mm_into._bind_isolated((a2, b2, out2))
        tn_seeds = tcgen05_seeds.dense_aligned_n_search_seed_configs(
            b_tn.config_spec._cute_tcgen05_config
        )
        tn_clc = [
            s
            for s in tn_seeds
            if s.config.get("tcgen05_tile_n") == 192
            and s.config.get("tcgen05_cluster_n") == 2
            and s.config.get("tcgen05_fallback_cluster") is True
            and s.config.get("tcgen05_persistence_model") == "clc_persistent"
        ]
        assert len(tn_clc) == 1 and tn_clc[0].config.get("tcgen05_ab_stages") == 7
        assert "tcgen05_fallback_cluster" in b_tn.to_code(tn_clc[0])

        # N not divisible by the 256-wide power-of-two carrier (2624 % 256 = 64,
        # ceil(2624 / 192) = 14 even physical N tiles): search repair must keep
        # tcgen05_cluster_n=2, fallback_cluster, and clc_persistent intact, and
        # the 512-row M-paired tile must still refuse clipped-N cluster_n=2.
        a3 = torch.empty(2048, 2560, dtype=torch.bfloat16).t()
        b3 = torch.empty(2048, 2624, dtype=torch.bfloat16)
        out3 = torch.empty(2560, 2624, dtype=torch.bfloat16)
        b_nc = plain_mm_into._bind_isolated((a3, b3, out3))
        nc_cfg = dict(tn_clc[0].config)
        b_nc.config_spec.normalize(nc_cfg, _fix_invalid=True)
        assert nc_cfg.get("tcgen05_tile_n") == 192
        assert nc_cfg.get("tcgen05_cluster_n") == 2
        assert nc_cfg.get("tcgen05_fallback_cluster") is True
        assert nc_cfg.get("tcgen05_persistence_model") == "clc_persistent"

        mpair_base = dict(nk_stat[0].config) | {
            "block_sizes": [512, 256, 64],
            "tcgen05_cluster_n": 1,
            "tcgen05_fallback_cluster": False,
            "tcgen05_ab_stages": 4,
        }
        assert (
            facts._dense_aligned_n_plan(
                b_nk.config_spec._cute_tcgen05_config, mpair_base
            )
            is not None
        )
        mpair_cfg = mpair_base | {"tcgen05_cluster_n": 2}
        assert (
            facts._dense_aligned_n_plan(
                b_nk.config_spec._cute_tcgen05_config, mpair_cfg
            )
            is None
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_clipped_even_n_tiles_aligned_n_fallback_matches_mm() -> None:
    if not _sm100():
        pytest.skip("tcgen05 needs an SM100-family GPU")
    # K-major B (2048x2560x2560, width 144 -> 18 N tiles, 2x2f CLC ab=8) and
    # N-major B (2560x2560x2048, width 192 -> 14 N tiles, 2x2f CLC ab=7).
    torch.manual_seed(23)
    a1 = torch.randn(2048, 2560, device=DEVICE, dtype=torch.bfloat16) * 0.125
    b1 = torch.randn(2560, 2560, device=DEVICE, dtype=torch.bfloat16).t() * 0.125
    out1 = torch.empty(2048, 2560, device=DEVICE, dtype=torch.bfloat16)
    ref1 = (a1.float() @ b1.float()).to(torch.bfloat16)
    cfg1 = helion.Config(
        block_sizes=[256, 256, 64],
        pid_type="persistent_interleaved",
        tcgen05_persistence_model="clc_persistent",
        tcgen05_strategy="role_local_with_scheduler",
        tcgen05_warp_spec_scheduler_warps=1,
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=2,
        tcgen05_fallback_cluster=True,
        tcgen05_cta_group="two",
        tcgen05_ab_stages=8,
        tcgen05_c_stages=2,
        tcgen05_acc_stages=2,
        tcgen05_tile_n=144,
        l2_groupings=[1],
        cute_pdl=True,
    )
    out1.fill_(float("nan"))
    plain_mm_into._bind_isolated((a1, b1, out1)).compile_config(cfg1)(a1, b1, out1)
    torch.testing.assert_close(out1, ref1, atol=5e-2, rtol=2e-2)

    a2 = torch.randn(2048, 2560, device=DEVICE, dtype=torch.bfloat16).t() * 0.125
    b2 = torch.randn(2048, 2560, device=DEVICE, dtype=torch.bfloat16) * 0.125
    out2 = torch.empty(2560, 2560, device=DEVICE, dtype=torch.bfloat16)
    ref2 = (a2.float() @ b2.float()).to(torch.bfloat16)
    cfg2 = helion.Config(
        block_sizes=[256, 256, 64],
        pid_type="persistent_interleaved",
        tcgen05_persistence_model="clc_persistent",
        tcgen05_strategy="role_local_with_scheduler",
        tcgen05_warp_spec_scheduler_warps=1,
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=2,
        tcgen05_fallback_cluster=True,
        tcgen05_cta_group="two",
        tcgen05_ab_stages=7,
        tcgen05_c_stages=2,
        tcgen05_acc_stages=2,
        tcgen05_tile_n=192,
        l2_groupings=[1],
        cute_pdl=True,
    )
    out2.fill_(float("nan"))
    plain_mm_into._bind_isolated((a2, b2, out2)).compile_config(cfg2)(a2, b2, out2)
    torch.testing.assert_close(out2, ref2, atol=5e-2, rtol=2e-2)
