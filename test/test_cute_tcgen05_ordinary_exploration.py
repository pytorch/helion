from __future__ import annotations

import copy
import re
from typing import TYPE_CHECKING
from typing import Literal
from unittest.mock import patch

import pytest
import torch

from test.cute_population_contracts import tcgen05_mma_support

import helion
from helion._compiler.cute import target_facts
from helion._compiler.cute.tcgen05_config import seeds
from helion._compiler.cute.tcgen05_config import surface
from helion._testing import cpu_render_target
from helion._testing.cute_mma_dag import _ordinary_gemm
from helion.autotuner.aot_compile import _standalone_call_key
from helion.autotuner.aot_compile import generate_standalone_file
from helion.autotuner.config_fragment import BooleanFragment
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_generation import ConfigGeneration
from helion.exc import InvalidConfig
import helion.language as hl

pytestmark = pytest.mark.cpu_only

CPU_DEVICE = "cpu"


if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel


def _reshape_view_lhs_gemm(x3: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    b, m, k = x3.shape
    _, n = w.shape
    # Host-side view: neither an input nor a fresh allocation. It inherits its
    # input's recorded base alignment, so codegen proves its TMA descriptor.
    x2 = x3.reshape([b * m, k])
    out = torch.empty((b * m, n), dtype=x3.dtype, device=x3.device)
    for tile_m, tile_n in hl.tile((b * m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x2[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out.view(b, m, n)


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("HELION_BACKEND", "cute")
    monkeypatch.setenv("HELION_AUTOTUNE_EFFORT", "full")
    # The B200 model with tcgen05 MMA support, CUDA hidden, the inputs traced
    # as ``cuda:0`` tensors of a 148-SM device, and the reduction SMEM budget.
    with cpu_render_target(
        mma_support=tcgen05_mma_support(),
        forbid_native=False,
        fake_device_sm_count=148,
        reduction_smem_budget_bytes=232448,
    ):
        yield


def _bind(dtype: torch.dtype, shape: tuple[int, int, int]) -> BoundKernel:
    m, n, k = shape
    args = (
        torch.empty((m, k), dtype=dtype, device=CPU_DEVICE),
        torch.empty((k, n), dtype=dtype, device=CPU_DEVICE),
    )
    kernel = helion.kernel(_ordinary_gemm, backend="cute", static_shapes=True)
    return kernel.bind(args)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(2048, 4096, 1024), (4096, 2048, 2048)])
def test_ordinary_search_and_validated_ffi_default(
    dtype: torch.dtype, shape: tuple[int, int, int]
) -> None:
    bound = _bind(dtype, shape)
    with bound.env:
        tc = bound.config_spec._cute_tcgen05_config
        assert seeds.full_tile_direct_entry_seed_eligible(tc)
        optional = surface.optional_fragments(tc, for_search=True)
        ffi = optional["tcgen05_tvm_ffi_launch"]
        assert isinstance(ffi, EnumFragment)
        assert ffi.default() is True
        assert ffi.search_values() == [False]
        assert set(ffi.choices) == {False, True}
        assert optional["tcgen05_flat_role_coordinates"].search_values() == [False]
        for key in (
            "tcgen05_layout_overrides_epi_tile_m",
            "tcgen05_layout_overrides_epi_tile_n",
            "tcgen05_layout_overrides_d_store_box_n",
        ):
            assert optional[key].search_values() == [None]
        layout = surface.strategy_autotune_fragments(tc)["tcgen05_layout_strategy"]
        assert isinstance(layout, EnumFragment)
        assert layout.default() == "default"
        assert layout.search_values() == ["default"]
        assert set(layout.choices) == {"default", "explicit_epi_tile"}

        generator = ConfigGeneration(bound.config_spec)
        default = generator.unflatten(generator.default_flat())
        seed = seeds.full_tile_direct_entry_seed_config(tc)
        assert seed is not None
        seed_flat, transferred = generator.canonicalize_flat(generator.flatten(seed))
        assert generator.unflatten(seed_flat) == transferred
        assert default.config["tcgen05_tvm_ffi_launch"] is True
        assert default.config["tcgen05_flat_role_coordinates"] is True
        assert default.config["tcgen05_layout_strategy"] == "explicit_epi_tile"
        assert default == transferred

        # User validation keeps its original two Boolean controls. The
        # random-search restrictions must not narrow explicit configuration.
        validation = surface.optional_fragments(tc)
        assert isinstance(validation["tcgen05_tvm_ffi_launch"], BooleanFragment)
        assert isinstance(validation["tcgen05_flat_role_coordinates"], BooleanFragment)


@pytest.mark.parametrize(
    ("dtype", "shape"),
    [
        (torch.bfloat16, (128, 128, 128)),
        (torch.bfloat16, (4096, 4080, 4096)),
        (torch.float16, (1024, 1024, 1024)),
        (torch.float32, (2048, 4096, 1024)),
    ],
)
def test_ineligible_bind_has_no_ordinary_ffi_search_coordinate(
    dtype: torch.dtype, shape: tuple[int, int, int]
) -> None:
    bound = _bind(dtype, shape)
    with bound.env:
        tc = bound.config_spec._cute_tcgen05_config
        assert not seeds.full_tile_direct_entry_seed_eligible(tc)
        assert seeds.full_tile_direct_entry_seed_config(tc) is None
        assert "tcgen05_tvm_ffi_launch" not in surface.optional_fragments(
            tc, for_search=True
        )


def _assert_ffi_seed_declined(bound: BoundKernel) -> None:
    with bound.env:
        tc = bound.config_spec._cute_tcgen05_config
        assert tc.matmul_operands_tma_provable is False
        assert not seeds.full_tile_direct_entry_seed_eligible(tc)
        assert seeds.full_tile_direct_entry_seed_config(tc) is None
        assert "tcgen05_tvm_ffi_launch" not in surface.optional_fragments(
            tc, for_search=True
        )
        # The fact is decided before the seed heuristics run, so the FFI
        # population seed is withheld as well, not just the default projection.
        assert all(
            seed.config.get("tcgen05_tvm_ffi_launch") is not True
            for seed in bound.config_spec.compiler_seed_configs
        )
        generator = ConfigGeneration(bound.config_spec)
        default = generator.unflatten(generator.default_flat())
        assert default.config.get("tcgen05_tvm_ffi_launch") is not True
        assert default.config.get("tcgen05_flat_role_coordinates") is not True
        assert default.config["tcgen05_layout_strategy"] == "default"
        assert default.config["tcgen05_cluster_m"] == 1


def test_reshape_view_lhs_keeps_ffi_seed() -> None:
    # examples/broadcast_matmul.py at (16, 512, 768, 1024): the flattened
    # 8192x768x1024 GEMM is shape-eligible for the direct-entry seed and its
    # LHS is a pointer-preserving view of one aligned input. The bind-time
    # proof must agree with codegen, which proves such views through the
    # input's recorded base alignment, so the validated FFI default stays.
    args = (
        torch.empty((16, 512, 768), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((768, 1024), dtype=torch.bfloat16, device=CPU_DEVICE),
    )
    kernel = helion.kernel(_reshape_view_lhs_gemm, backend="cute", static_shapes=True)
    bound = kernel.bind(args)
    with bound.env:
        tc = bound.config_spec._cute_tcgen05_config
        assert tc.matmul_operands_tma_provable is True
        assert seeds.full_tile_direct_entry_seed_eligible(tc)
        assert "tcgen05_tvm_ffi_launch" in surface.optional_fragments(
            tc, for_search=True
        )


@pytest.mark.parametrize("misalignment", ["stride", "base"])
def test_unaligned_input_declines_ffi_seed(misalignment: str) -> None:
    # A 772-element bf16 row stride is 1544 bytes and a 4-element storage
    # offset is 8 bytes: neither satisfies plain TensorMap alignment, so with
    # staging disabled the ordinary direct-entry FFI seed is declined. A
    # misaligned-base K-major A beside N-major B enters the boundary-masked
    # ``tma_shifted`` prologue (still declining the ordinary FFI seed), while a
    # misaligned-base B or an unaligned non-contiguous stride declines
    # ``matmul_operands_tma_provable`` completely and projects the cluster_m=1
    # default.
    if misalignment == "stride":
        lhs = torch.empty((8192, 772), dtype=torch.bfloat16, device=CPU_DEVICE)[:, :768]
        rhs = torch.empty((768, 1024), dtype=torch.bfloat16, device=CPU_DEVICE)
    else:
        # Misaligned-base A uses tma_shifted and still declines the FFI seed.
        lhs_mis = torch.empty(8192 * 768 + 4, dtype=torch.bfloat16, device=CPU_DEVICE)[
            4:
        ].view(8192, 768)
        rhs_aligned = torch.empty((768, 1024), dtype=torch.bfloat16, device=CPU_DEVICE)
        shifted = helion.kernel(
            _ordinary_gemm, backend="cute", static_shapes=True
        ).bind((lhs_mis, rhs_aligned))
        with shifted.env:
            stc = shifted.config_spec._cute_tcgen05_config
            assert stc.prologue_raw_mode == "tma_shifted"
            assert not seeds.full_tile_direct_entry_seed_eligible(stc)
        # Misaligned-base B has no shifted-TMA path and declines TMA completely.
        lhs = torch.empty((8192, 768), dtype=torch.bfloat16, device=CPU_DEVICE)
        rhs = torch.empty(768 * 1024 + 4, dtype=torch.bfloat16, device=CPU_DEVICE)[
            4:
        ].view(768, 1024)
    args = (lhs, rhs)
    kernel = helion.kernel(_ordinary_gemm, backend="cute", static_shapes=True)
    # Both an under-aligned stride and a misaligned bound base are relaid out by
    # the staging pass (``stage_aligned_operands.py``: the host pads the operand
    # into a 128-byte-stride copy), so the TMA proof and the FFI seed hold; the
    # classifier declines only with the pass disabled.
    staged = kernel.bind(args)
    with staged.env:
        assert staged.config_spec._cute_tcgen05_config.matmul_operands_tma_provable
    assert staged.host_function.backend_rewrote_ast
    kernel = helion.kernel(
        _ordinary_gemm,
        backend="cute",
        static_shapes=True,
        cute_stage_unaligned_operands=False,
    )
    _assert_ffi_seed_declined(kernel.bind(args))
    # The identical GEMM over aligned inputs keeps the validated FFI default.
    bound = _bind(torch.bfloat16, (8192, 1024, 768))
    with bound.env:
        tc = bound.config_spec._cute_tcgen05_config
        assert tc.matmul_operands_tma_provable is True
        assert seeds.full_tile_direct_entry_seed_eligible(tc)


def test_missing_ab_budget_retains_ffi_decline() -> None:
    with patch.object(target_facts, "per_cta_ab_smem_budget_bytes", return_value=0):
        bound = _bind(torch.bfloat16, (2048, 4096, 1024))
        with bound.env:
            assert not seeds.full_tile_direct_entry_seed_eligible(
                bound.config_spec._cute_tcgen05_config
            )


@pytest.mark.parametrize("grouping", [1, 8, 16, 32])
def test_non_ffi_sibling_survives_flat_transfer(grouping: int) -> None:
    bound = _bind(torch.bfloat16, (2048, 4096, 1024))
    with bound.env:
        config = helion.Config(
            block_sizes=[256, 256, 128],
            loop_orders=[[0, 1]],
            indexing=["tensor_descriptor"] * 3,
            pid_type="persistent_interleaved",
            l2_groupings=[grouping],
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=3,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_tvm_ffi_launch=False,
            cute_compiler_pipeline="default",
        )
        normalized = bound.config_spec.normalized_config(config)
        generator = ConfigGeneration(bound.config_spec)
        roundtrip = generator.unflatten(generator.flatten(normalized))
        assert roundtrip == normalized
        assert roundtrip.config["tcgen05_tvm_ffi_launch"] is False
        assert roundtrip.l2_groupings == [grouping]


@pytest.mark.parametrize("pid_type", ["flat", "persistent_interleaved"])
def test_one_cta_n_multicast_repairs_only_search(
    pid_type: Literal["flat", "persistent_interleaved"],
) -> None:
    bound = _bind(torch.bfloat16, (2048, 4096, 1024))
    with bound.env:
        requested = helion.Config(
            block_sizes=[128, 64, 64],
            loop_orders=[[0, 1]],
            indexing=["tensor_descriptor"] * 3,
            pid_type=pid_type,
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=2,
            tcgen05_ab_stages=2,
            tcgen05_tvm_ffi_launch=False,
        )
        with pytest.raises(InvalidConfig, match="tcgen05_cluster_n=2 requires"):
            bound.config_spec.normalized_config(requested)
        fixed = helion.Config.from_dict(copy.deepcopy(requested.config))
        bound.config_spec.normalize(fixed, _fix_invalid=True)
        assert fixed.config["tcgen05_cluster_m"] == 1
        assert fixed.config["tcgen05_cluster_n"] == 1
        assert fixed.block_sizes == requested.block_sizes
        bound.config_spec.normalize(fixed)


@pytest.mark.parametrize(
    "invalid",
    [
        # The seed's 64-deep tiles cannot hold eight AB stages.
        {"tcgen05_ab_stages": 8, "tcgen05_c_stages": 4},
        {"tcgen05_cta_group": "two"},
        {"tcgen05_num_epi_warps": 2},
        {"tcgen05_tvm_ffi_launch": 1},
    ],
)
def test_ffi_validation_rejects_existing_illegal_combinations(
    invalid: dict[str, object],
) -> None:
    bound = _bind(torch.bfloat16, (2048, 4096, 1024))
    with bound.env:
        seed = seeds.full_tile_direct_entry_seed_config(
            bound.config_spec._cute_tcgen05_config
        )
        assert seed is not None
        values = copy.deepcopy(seed.config)
        values.update(invalid)
        with pytest.raises(InvalidConfig):
            bound.config_spec.normalized_config(values)


_PREFETCH = "cute.nvgpu.cpasync.prefetch_descriptor("
_PREFETCH_RE = re.escape(_PREFETCH)


@pytest.mark.parametrize(
    ("pid_type", "two_cta"),
    [
        ("flat", False),
        ("persistent_interleaved", False),
        ("persistent_interleaved", True),
    ],
)
def test_plain_gemm_prefetches_every_tma_descriptor_once(
    pid_type: Literal["flat", "persistent_interleaved"], two_cta: bool
) -> None:
    bound = _bind(torch.bfloat16, (2048, 4096, 1024))
    if two_cta:
        requested = helion.Config(
            block_sizes=[256, 256, 128],
            loop_orders=[[0, 1]],
            indexing=["tensor_descriptor"] * 3,
            pid_type=pid_type,
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=3,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_tvm_ffi_launch=False,
        )
    else:
        requested = helion.Config(
            block_sizes=[128, 64, 64],
            loop_orders=[[0, 1]],
            indexing=["tensor_descriptor"] * 3,
            pid_type=pid_type,
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=2,
            tcgen05_tvm_ffi_launch=False,
        )
    with bound.env:
        config = bound.config_spec.normalized_config(requested)
    source = bound.to_code(config)
    # The native tcgen05 TMA mainloop and the TMA-store epilogue are active.
    assert "cute.nvgpu.cpasync.tma_partition(tma_atom_a" in source
    assert "cute.copy(tcgen05_tma_store_atom" in source
    # Every descriptor the kernel receives as an argument is prefetched exactly
    # once at kernel entry: A/B by the TMA-load warp, D by epilogue warp 0.
    assert source.count(_PREFETCH) == 3
    for atom in ("tma_atom_a", "tma_atom_b", "tcgen05_tma_store_atom"):
        assert source.count(f"{_PREFETCH}{atom}") == 1, atom
    assert re.search(
        rf"if tcgen05_tma_warp:\n\s+{_PREFETCH_RE}tma_atom_a\w*\)\n"
        rf"\s+{_PREFETCH_RE}tma_atom_b\w*\)",
        source,
    )
    assert re.search(
        rf"if tcgen05_warp_idx == cutlass\.Int32\(0\):\n"
        rf"\s+{_PREFETCH_RE}tcgen05_tma_store_atom\w*\)",
        source,
    )
    ab_prefetch = source.index(f"{_PREFETCH}tma_atom_a")
    assert ab_prefetch < source.index("cute.copy(tma_atom_a")
    d_prefetch = source.index(f"{_PREFETCH}tcgen05_tma_store_atom")
    assert d_prefetch < source.index("cute.copy(tcgen05_tma_store_atom")


def test_a_split_k_config_is_exported_with_its_exchanges_store_atom(
    tmp_path: Path,
) -> None:
    """A starting config of bf16 ``[8, 4096] @ [4096, 4096]`` splits K
    across four CTAs of a flat grid, and the last CTA of their exchange
    writes the reduced total back into TMEM through
    ``_cute_tmem_store_atom``.  An exact static export keeps that import
    beside the launcher's, as it keeps the prologue runtime's
    (``CuteBackend.aot_runtime_imports``): it was refused as an unsupported
    Helion import, so this config could not be exported.  A dynamic
    dispatcher keeps its helper restrictions and refuses the atom."""
    m, k, n = 8, 4096, 4096
    bound = _bind(torch.bfloat16, (m, n, k))
    with bound.env:
        base = bound.config_spec.autotune_reference_config().config
    seed = next(
        seed.config
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("tcgen05_split_k") == 4
        and seed.config.get("pid_type") == "flat"
    )
    code = bound.to_code(helion.Config.from_dict(base | seed))
    (atom,) = (
        line
        for line in code.splitlines()
        if line.startswith("from ") and line.endswith(" as _cute_tmem_store_atom")
    )
    args = (
        torch.empty((m, k), dtype=torch.bfloat16),
        torch.empty((k, n), dtype=torch.bfloat16),
    )
    exported = generate_standalone_file(
        "_ordinary_gemm",
        [code],
        "",
        tmp_path / "exact",
        dispatch_keys=[_standalone_call_key(args)],
    )
    assert atom in exported.read_text().splitlines()
    with pytest.raises(ValueError, match="_cute_tmem_store_atom"):
        generate_standalone_file("_ordinary_gemm", [code], "", tmp_path / "dynamic")
