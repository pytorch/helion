"""CPU proof, config, seed, alias-guard, and codegen tests for the SM100
persistent ragged-K grouped GEMM lowering (dense and K-gathered A^T)."""

from __future__ import annotations

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import helion
from helion._compiler.cute.autotune.heuristics.cute_ragged_k_gemm import (
    CuteRaggedKGemmHeuristic,
)
from helion._compiler.cute.ragged_k_gemm import RaggedKGemmProof
from helion._compiler.cute.ragged_k_gemm import prove_ragged_k_gemm
from helion._compiler.cute.ragged_k_gemm_config import RAGGED_K_SM100_MODE_KEY
from helion._compiler.cute.ragged_k_gemm_config import RAGGED_K_SM100_RASTER_M_KEY
from helion._compiler.cute.ragged_k_gemm_config import RAGGED_K_SM100_SCHEDULER_KEY
from helion._compiler.cute.ragged_k_gemm_config import RAGGED_K_SM100_SWIZZLE_KEY
from helion._compiler.cute.ragged_k_gemm_config import RAGGED_K_SM100_TILE_KEY
from helion._compiler.cute.ragged_k_gemm_config import normalize_ragged_k_sm100_config
from helion._compiler.cute.ragged_k_gemm_config import ragged_k_sm100_facts_of
from helion._compiler.cute.ragged_k_sm100_codegen import _clamp_clc_geometry
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner.config_generation import ConfigGeneration
from helion.exc import BackendUnsupported
from helion.exc import InvalidConfig
import helion.language as hl
from helion.runtime.cute.host_wrappers.mma_dag import mma_dag_alias_guard
from helion.runtime.cute.host_wrappers.ragged_k_sm100 import (
    validate_ragged_k_sm100_launch_args,
)

pytestmark = pytest.mark.cpu_only


@helion.kernel(static_shapes=True)
def _grouped_wgrad_direct(
    x: torch.Tensor, dy: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    groups = offsets.size(0) - 1
    hidden = x.size(1)
    columns = dy.size(1)
    out = torch.empty([groups, hidden, columns], dtype=x.dtype, device=x.device)
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, m_tile, n_tile in hl.tile(
        [groups, hidden, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        end = offsets[group + 1]
        acc = hl.zeros([m_tile, n_tile], dtype=torch.float32)
        for slot_tile in hl.tile(start, end, block_size=block_k):
            acc = torch.addmm(acc, x[slot_tile, m_tile].T, dy[slot_tile, n_tile])
        out[group, m_tile, n_tile] = acc.to(x.dtype)
    return out


@helion.kernel(static_shapes=True)
def _gather_wgrad_direct(
    x: torch.Tensor, idx: torch.Tensor, dy: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    groups = offsets.size(0) - 1
    hidden = x.size(1)
    columns = dy.size(1)
    out = torch.empty([groups, hidden, columns], dtype=x.dtype, device=x.device)
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, m_tile, n_tile in hl.tile(
        [groups, hidden, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        end = offsets[group + 1]
        acc = hl.zeros([m_tile, n_tile], dtype=torch.float32)
        for slot_tile in hl.tile(start, end, block_size=block_k):
            token = idx[slot_tile]
            left = x[token, m_tile]
            acc = torch.addmm(acc, left.T, dy[slot_tile, n_tile])
        out[group, m_tile, n_tile] = acc.to(x.dtype)
    return out


@helion.kernel(static_shapes=True)
def _grouped_wgrad_nozero(
    x: torch.Tensor, dy: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    groups = offsets.size(0)
    hidden = x.size(1)
    columns = dy.size(1)
    out = torch.empty([groups, hidden, columns], dtype=x.dtype, device=x.device)
    for group_tile, m_tile, n_tile in hl.tile(
        [groups, hidden, columns], block_size=[1, 128, 128]
    ):
        group = group_tile.index.sum()
        start = torch.where(group > 0, offsets[group - 1], 0)
        end = offsets[group]
        acc = hl.zeros([m_tile, n_tile], dtype=torch.float32)
        for slot_tile in hl.tile(start, end, block_size=64):
            acc = torch.addmm(acc, x[slot_tile, m_tile].T, dy[slot_tile, n_tile])
        out[group, m_tile, n_tile] = acc.to(x.dtype)
    return out


@helion.kernel(static_shapes=True)
def _gather_wgrad_inplace(
    x: torch.Tensor,
    idx: torch.Tensor,
    dy: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    groups, hidden, columns = out.size()
    for group_tile, m_tile, n_tile in hl.tile(
        [groups, hidden, columns], block_size=[1, 128, 128]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        end = offsets[group + 1]
        acc = hl.zeros([m_tile, n_tile], dtype=torch.float32)
        for slot_tile in hl.tile(start, end, block_size=64):
            token = idx[slot_tile]
            acc = torch.addmm(acc, x[token, m_tile].T, dy[slot_tile, n_tile])
        out[group, m_tile, n_tile] = acc.to(out.dtype)
    return out


def _proof(bound: object) -> RaggedKGemmProof | None:
    host = bound.host_function  # type: ignore[attr-defined]
    env = bound.env  # type: ignore[attr-defined]
    with host:
        res = prove_ragged_k_gemm(env, host.device_ir)
    return res if isinstance(res, RaggedKGemmProof) else None


def test_direct_k_range_and_gathered_a_are_proved_and_seeded() -> None:
    """Both unfused direct-range grouped wgrad (with or without leading-zero
    offsets) and K-gathered A^T wgrad are proved, including partial M/N edge
    shapes, with ``default_config()`` promoting the leading SM100 schedule."""
    x = torch.empty(512, 2880, dtype=torch.bfloat16)
    xg = torch.empty(1024, 2880, dtype=torch.bfloat16)
    idx = torch.empty(1024, dtype=torch.int32)
    dy = torch.empty(1024, 5760, dtype=torch.bfloat16)
    offs = torch.empty(33, dtype=torch.int32)
    offs_nz = torch.empty(32, dtype=torch.int32)

    bk_dense = cpu_bind(_grouped_wgrad_direct, (xg, dy, offs), capability=(10, 0))
    proof_dense = _proof(bk_dense)
    assert proof_dense is not None
    assert proof_dense.direct_k_range is True
    assert proof_dense.output_is_allocated is True
    assert proof_dense.offsets_has_zero is True
    assert proof_dense.gather_indices is None
    facts_dense = ragged_k_sm100_facts_of(bk_dense.config_spec)
    assert facts_dense is not None
    assert facts_dense.modes == ("off", "tma")
    assert not any(
        k.startswith("cute_ragged_k")
        for k in bk_dense.config_spec._base_default_config().config
    )
    assert (
        bk_dense.config_spec.default_config().config.get(RAGGED_K_SM100_MODE_KEY)
        == "tma"
    )
    seeds_dense = CuteRaggedKGemmHeuristic.get_seed_configs(
        bk_dense.env, bk_dense.host_function.device_ir
    )
    assert seeds_dense
    assert all(s.config[RAGGED_K_SM100_MODE_KEY] == "tma" for s in seeds_dense)
    code_dense = bk_dense.to_triton_code(seeds_dense[0])
    assert "'kind': 'ragged_k_sm100'" in code_dense
    assert "'a_mode': 'tma'" in code_dense
    assert (
        "def _helion__grouped_wgrad_direct(mat_a, mat_b, out, offsets):" in code_dense
    )
    # Freshly allocated outputs need no alias launch guard.
    assert "'helion_mma_dag_alias'" not in code_dense

    bk_gather = cpu_bind(_gather_wgrad_direct, (x, idx, dy, offs), capability=(10, 0))
    proof_gather = _proof(bk_gather)
    assert proof_gather is not None
    assert proof_gather.gather_indices is not None
    assert proof_gather.gather_indices_expression == "idx"
    facts_gather = ragged_k_sm100_facts_of(bk_gather.config_spec)
    assert facts_gather is not None
    assert facts_gather.modes == ("off", "cpasync", "tma_gather4")
    seeds_gather = CuteRaggedKGemmHeuristic.get_seed_configs(
        bk_gather.env, bk_gather.host_function.device_ir
    )
    modes = {s.config[RAGGED_K_SM100_MODE_KEY] for s in seeds_gather}
    tiles = {s.config[RAGGED_K_SM100_TILE_KEY] for s in seeds_gather}
    assert modes == {"cpasync", "tma_gather4"}
    assert {"256x256", "256x512"} <= tiles
    code_gather = bk_gather.to_triton_code(seeds_gather[0])
    assert "'kind': 'ragged_k_sm100'" in code_gather
    assert (
        "def _helion__gather_wgrad_direct(mat_a, idx, mat_b, out, offsets):"
        in code_gather
    )

    bk_nz = cpu_bind(_grouped_wgrad_nozero, (xg, dy, offs_nz), capability=(10, 0))
    proof_nz = _proof(bk_nz)
    assert proof_nz is not None
    assert proof_nz.offsets_has_zero is False
    seeds_nz = CuteRaggedKGemmHeuristic.get_seed_configs(
        bk_nz.env, bk_nz.host_function.device_ir
    )
    code_nz = bk_nz.to_triton_code(seeds_nz[0])
    assert "'offsets_has_zero': False" in code_nz


def test_small_edge_shape_fp16_and_128kib_fetch_window_gate() -> None:
    """Wrapped operands under the 128 KiB TensorMap large-allocation fetch
    window are refused cleanly; once operands span >= 128 KiB, small M/N edge
    shapes (e.g. 64x48) and fp16 seed 1-CTA 128x128 tiles."""
    # Below 128 KiB (64 * 48 * 2 = 6,144 B): refused for SM100 wrapped TMA.
    x_tiny = torch.empty(32, 64, dtype=torch.float16)
    idx_tiny = torch.empty(64, dtype=torch.int32)
    dy_tiny = torch.empty(64, 48, dtype=torch.float16)
    offs = torch.empty(3, dtype=torch.int32)

    bk_tiny = cpu_bind(
        _gather_wgrad_direct, (x_tiny, idx_tiny, dy_tiny, offs), capability=(10, 0)
    )
    assert ragged_k_sm100_facts_of(bk_tiny.config_spec) is None
    base_tiny = bk_tiny.config_spec.default_config().config
    with pytest.raises(InvalidConfig, match="128 KiB"):
        bk_tiny.config_spec.normalized_config(
            helion.Config.from_dict(base_tiny | {RAGGED_K_SM100_MODE_KEY: "cpasync"})
        )

    # Above 128 KiB (1536 * 48 * 2 = 147,456 B): proved and seeds 128x128.
    idx_ok = torch.empty(1536, dtype=torch.int32)
    dy_ok = torch.empty(1536, 48, dtype=torch.float16)
    bk_ok = cpu_bind(
        _gather_wgrad_direct, (x_tiny, idx_ok, dy_ok, offs), capability=(10, 0)
    )
    facts = ragged_k_sm100_facts_of(bk_ok.config_spec)
    assert facts is not None
    assert facts.dtype_name == "float16"
    seeds = CuteRaggedKGemmHeuristic.get_seed_configs(
        bk_ok.env, bk_ok.host_function.device_ir
    )
    tiles = {s.config[RAGGED_K_SM100_TILE_KEY] for s in seeds}
    assert "128x128" in tiles
    code = bk_ok.to_triton_code(seeds[0])
    assert "'dtype_name': 'float16'" in code


def test_caller_provided_output_emits_and_enforces_alias_guard() -> None:
    """When ``out`` is passed by the caller rather than freshly allocated,
    ``ragged_k_sm100`` emits a ``helion_mma_dag_alias`` plan and rejects any
    launch where ``out`` overlaps ``x``, ``idx``, ``dy``, or ``offsets``."""
    x = torch.empty(256, 256, dtype=torch.bfloat16)
    idx = torch.empty(512, dtype=torch.int32)
    dy = torch.empty(512, 256, dtype=torch.bfloat16)
    offs = torch.empty(5, dtype=torch.int32)
    out = torch.empty(4, 256, 256, dtype=torch.bfloat16)

    bk = cpu_bind(_gather_wgrad_inplace, (x, idx, dy, offs, out), capability=(10, 0))
    proof = _proof(bk)
    assert proof is not None
    assert proof.output_is_allocated is False
    seeds = CuteRaggedKGemmHeuristic.get_seed_configs(
        bk.env, bk.host_function.device_ir
    )
    assert seeds
    code = bk.to_triton_code(seeds[0])
    assert "'kind': 'helion_mma_dag_alias'" in code

    # Build the alias guard from the emitted stub kernel and verify overlap check.
    ns: dict[str, object] = {}
    exec(code, ns)
    kernels = ns["_gather_wgrad_inplace"]._helion_cute_kernels  # type: ignore[attr-defined]
    guard = mma_dag_alias_guard(kernels[0], (x, idx, dy, out, offs))
    assert guard is not None
    guard.check((x, idx, dy, out, offs))
    # Overlapping output and input storage is refused.
    shared = torch.empty(4 * 256 * 256, dtype=torch.bfloat16)
    aliased_out = shared.view(4, 256, 256)
    aliased_dy = shared[: 512 * 256].view(512, 256)
    with pytest.raises(BackendUnsupported, match="alias"):
        guard.check((x, idx, aliased_dy, aliased_out, offs))


def test_invalid_modes_unaligned_operands_and_static_canonicalization() -> None:
    """Mode/operand mismatches and unaligned inputs raise InvalidConfig cleanly,
    and inert swizzle/raster knobs canonicalize under static scheduling."""
    x = torch.empty(256, 256, dtype=torch.bfloat16)
    idx = torch.empty(512, dtype=torch.int32)
    dy = torch.empty(512, 256, dtype=torch.bfloat16)
    offs = torch.empty(5, dtype=torch.int32)

    bk_g = cpu_bind(_gather_wgrad_direct, (x, idx, dy, offs), capability=(10, 0))
    base_g = bk_g.config_spec.default_config().config
    with pytest.raises(InvalidConfig, match=RAGGED_K_SM100_MODE_KEY):
        bk_g.config_spec.normalized_config(
            helion.Config.from_dict(base_g | {RAGGED_K_SM100_MODE_KEY: "tma"})
        )

    bk_d = cpu_bind(
        _grouped_wgrad_direct,
        (torch.empty(512, 256, dtype=torch.bfloat16), dy, offs),
        capability=(10, 0),
    )
    base_d = bk_d.config_spec.default_config().config
    with pytest.raises(InvalidConfig, match=RAGGED_K_SM100_MODE_KEY):
        bk_d.config_spec.normalized_config(
            helion.Config.from_dict(base_d | {RAGGED_K_SM100_MODE_KEY: "cpasync"})
        )

    # Unaligned base pointer on x is refused by name.
    x_unaligned = torch.empty(256 * 256 + 1, dtype=torch.bfloat16)[1:].view(256, 256)
    bk_un = cpu_bind(
        _gather_wgrad_direct, (x_unaligned, idx, dy, offs), capability=(10, 0)
    )
    assert ragged_k_sm100_facts_of(bk_un.config_spec) is None
    base_un = bk_un.config_spec.default_config().config
    with pytest.raises(InvalidConfig, match="x has no TensorMap alignment proof"):
        bk_un.config_spec.normalized_config(
            helion.Config.from_dict(base_un | {RAGGED_K_SM100_MODE_KEY: "cpasync"})
        )

    # Inert swizzle/raster knobs canonicalize under fix_invalid=True for static.
    facts_g = ragged_k_sm100_facts_of(bk_g.config_spec)
    assert facts_g is not None
    raw = dict(
        base_g
        | {
            RAGGED_K_SM100_MODE_KEY: "tma_gather4",
            RAGGED_K_SM100_TILE_KEY: "256x512",
            RAGGED_K_SM100_SCHEDULER_KEY: "static",
            RAGGED_K_SM100_SWIZZLE_KEY: 8,
            RAGGED_K_SM100_RASTER_M_KEY: False,
        }
    )
    normalize_ragged_k_sm100_config(raw, facts=facts_g, fix_invalid=True)
    assert raw[RAGGED_K_SM100_SWIZZLE_KEY] == 1
    assert raw[RAGGED_K_SM100_RASTER_M_KEY] is True


def test_launch_time_validator_enforces_128kib_and_compiled_shape() -> None:
    """Calling a compiled ``ragged_k_sm100`` kernel with shorter tensors or
    changed ``(groups, m, n)`` must refuse wrapped operands under 128 KiB and
    refuse shapes that differ from the compiled CLC geometry."""
    dense_plan: dict[str, object] = {
        "kind": "ragged_k_sm100",
        "dtype_name": "bfloat16",
        "groups": 2,
        "m": 512,
        "n": 512,
        "a_mode": "tma",
        "offsets_has_zero": True,
        "rk_a_idx": 0,
        "rk_b_idx": 1,
        "rk_out_idx": 2,
        "rk_offsets_idx": 3,
    }
    a_ok = torch.empty(256, 512, dtype=torch.bfloat16)
    b_ok = torch.empty(256, 512, dtype=torch.bfloat16)
    out = torch.empty(2, 512, 512, dtype=torch.bfloat16)
    offs = torch.tensor([0, 128, 256], dtype=torch.int32)
    validate_ragged_k_sm100_launch_args(dense_plan, (a_ok, b_ok, out, offs))

    a_short = torch.empty(32, 512, dtype=torch.bfloat16)
    with pytest.raises(BackendUnsupported, match="128 KiB"):
        validate_ragged_k_sm100_launch_args(dense_plan, (a_short, b_ok, out, offs))
    with pytest.raises(BackendUnsupported, match="128 KiB"):
        validate_ragged_k_sm100_launch_args(dense_plan, (a_ok, a_short, out, offs))

    # Changed M, N, or group count must be refused so swizzled CLC launches
    # cannot skip output tiles or exceed CUDA's grid limit.
    a_m384 = torch.empty(256, 384, dtype=torch.bfloat16)
    out_m384 = torch.empty(2, 384, 512, dtype=torch.bfloat16)
    with pytest.raises(BackendUnsupported, match="compiled width 512"):
        validate_ragged_k_sm100_launch_args(dense_plan, (a_m384, b_ok, out_m384, offs))
    out_g3 = torch.empty(3, 512, 512, dtype=torch.bfloat16)
    offs_g3 = torch.tensor([0, 64, 128, 256], dtype=torch.int32)
    with pytest.raises(BackendUnsupported, match="compiled shape"):
        validate_ragged_k_sm100_launch_args(dense_plan, (a_ok, b_ok, out_g3, offs_g3))

    # Gathered mode enforces contiguous 1-D idx with length in [rhs rows, 2**30).
    gather_plan: dict[str, object] = {
        "kind": "ragged_k_sm100",
        "dtype_name": "bfloat16",
        "groups": 2,
        "m": 512,
        "n": 512,
        "a_mode": "cpasync",
        "offsets_has_zero": True,
        "rk_a_idx": 0,
        "rk_idx_idx": 1,
        "rk_b_idx": 2,
        "rk_out_idx": 3,
        "rk_offsets_idx": 4,
    }
    idx_ok = torch.zeros(256, dtype=torch.int32)
    validate_ragged_k_sm100_launch_args(gather_plan, (a_ok, idx_ok, b_ok, out, offs))
    idx_short = torch.zeros(128, dtype=torch.int32)
    with pytest.raises(BackendUnsupported, match="rhs rows"):
        validate_ragged_k_sm100_launch_args(
            gather_plan, (a_ok, idx_short, b_ok, out, offs)
        )
    idx_noncontig = torch.zeros(512, dtype=torch.int32)[::2]
    with pytest.raises(BackendUnsupported, match="contiguous"):
        validate_ragged_k_sm100_launch_args(
            gather_plan, (a_ok, idx_noncontig, b_ok, out, offs)
        )
    with FakeTensorMode():
        idx_huge = torch.empty((1 << 30,), dtype=torch.int32)
    with pytest.raises(BackendUnsupported, match=r"2\*\*30"):
        validate_ragged_k_sm100_launch_args(
            gather_plan, (a_ok, idx_huge, b_ok, out, offs)
        )


def test_clamp_clc_geometry_respects_cuda_grid_limits() -> None:
    """CLC grid geometry clamps swizzle to a divisor of the outer tile count
    and falls back cleanly when swizzled total clusters or group count exceeds
    CUDA's 65535 grid.y/grid.z ceiling."""
    assert _clamp_clc_geometry(
        groups=32,
        m=2880,
        n=5760,
        tile_m=256,
        tile_n=256,
        use_clc=True,
        swizzle_size=8,
        raster_along_m=False,
    ) == (True, 4, False)
    assert _clamp_clc_geometry(
        groups=128,
        m=2048,
        n=1536,
        tile_m=256,
        tile_n=256,
        use_clc=True,
        swizzle_size=8,
        raster_along_m=False,
    ) == (True, 8, False)
    assert _clamp_clc_geometry(
        groups=4096,
        m=2048,
        n=2048,
        tile_m=256,
        tile_n=256,
        use_clc=True,
        swizzle_size=8,
        raster_along_m=True,
    ) == (True, 1, True)
    assert _clamp_clc_geometry(
        groups=70000,
        m=256,
        n=256,
        tile_m=256,
        tile_n=256,
        use_clc=True,
        swizzle_size=1,
        raster_along_m=True,
    ) == (False, 1, True)
    assert _clamp_clc_geometry(
        groups=4,
        m=256,
        n=256,
        tile_m=256,
        tile_n=256,
        use_clc=False,
        swizzle_size=8,
        raster_along_m=False,
    ) == (False, 1, True)


def test_direct_k_range_sm100_suppresses_collective_scalar_seeds() -> None:
    """Direct-K-range SM100 ragged-K binds (e.g. MoE gather wgrad) suppress
    ``CuteCollectiveMatmulHeuristic`` so ``ConfigGeneration`` opens at index 0
    with the SM100 ragged-K seeds instead of burying them behind 100+ slow
    scalar collective seeds."""
    T, E, S, K, N = 1024, 32, 4096, 1024, 1024
    x = torch.empty((T, K), dtype=torch.bfloat16)
    idx = torch.empty((S,), dtype=torch.int32)
    dy = torch.empty((S, N), dtype=torch.bfloat16)
    offs = torch.empty((E + 1,), dtype=torch.int32)
    bk = cpu_bind(_gather_wgrad_direct, (x, idx, dy, offs))
    seeds = [
        cfg for _, cfg in ConfigGeneration(bk.config_spec).seed_flat_config_pairs()
    ]
    assert seeds
    assert all(
        cfg.config.get(RAGGED_K_SM100_MODE_KEY) not in (None, "off") for cfg in seeds
    )
    # SM100-only binds promote seed 0 as default_config() and lock
    # search_choices to active SM100 modes (excluding "off" from random search
    # and mutations), while explicit "off" configs still normalize cleanly.
    assert bk.config_spec.default_config().config.get(RAGGED_K_SM100_MODE_KEY) not in (
        None,
        "off",
    )
    mode_frag = bk.config_spec._flat_fields()[RAGGED_K_SM100_MODE_KEY]
    assert mode_frag.search_choices is not None
    assert "off" not in mode_frag.search_choices
    assert "off" in mode_frag.choices
    off_cfg = dict(bk.config_spec.default_config().config)
    off_cfg[RAGGED_K_SM100_MODE_KEY] = "off"
    bk.config_spec.normalize(off_cfg, _fix_invalid=False)
