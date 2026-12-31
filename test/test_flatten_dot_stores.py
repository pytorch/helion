"""``Config.flatten_dot_stores``: the flat store of matmul results on AMD CDNA,
bound on CPU against a modelled AMD CDNA target (the GPU check of the results
is ``test_amd_cdna.TestFlattenDotStores``)."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion import _compat
from helion._compiler.triton.backend import TritonBackend
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner.config_fragment import BooleanFragment
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.config_spec import BlockSizeSpec
from helion.autotuner.config_spec import ConfigSpec
import helion.language as hl
from helion.runtime.settings import default_dot_precision

if TYPE_CHECKING:
    from collections.abc import Generator

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("checks generated Triton code"),
    skipUnlessBackends(["triton"]),
]


@contextlib.contextmanager
def _amd_cdna(enabled: bool = True) -> Generator[None, None, None]:
    with (
        cpu_render_target(),
        patch("helion._compat.supports_amd_cdna_tunables", return_value=enabled),
        patch(
            "helion.autotuner.config_spec.supports_amd_cdna_tunables",
            return_value=enabled,
        ),
        # flatten_dot_stores follows the compile device (here the CPU).
        patch("helion._compat._is_hip", return_value=enabled),
        patch("helion.autotuner.config_spec.is_amd_cdna_device", return_value=enabled),
        # Avoid caching simulated device properties for later tests.
        patch("helion._compat._amd_base_arch", return_value=None),
        patch("helion._compat._is_amd_cdna", return_value=enabled),
    ):
        yield


@helion.kernel(backend="triton", static_shapes=True)
def _matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _dot_bias_and_sum(
    x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    row_sum = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, :], acc=acc)
        out[tile_m, :] = torch.relu(acc + bias[None, :])
        row_sum[tile_m] = acc.sum(-1)
    return out, row_sum


@helion.kernel(backend="triton", static_shapes=True)
def _matmul_and_row_sum(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    rows = torch.empty([z.size(0)], dtype=torch.float32, device=z.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    for tile_r in hl.tile(z.size(0)):
        rows[tile_r] = z[tile_r, :].to(torch.float32).sum(-1)
    return out, rows


@helion.kernel(backend="triton", static_shapes=True)
def _matmul_column_mask(
    x: torch.Tensor, y: torch.Tensor, keep: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.zeros([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        hl.store(out, [tile_m, tile_n], acc, extra_mask=keep[tile_n])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _matmul_masked_by_one_element(
    x: torch.Tensor, y: torch.Tensor, keep: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.zeros([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        hl.store(out, [tile_m, tile_n], acc, extra_mask=hl.load(keep, [slice(1, 2)]))
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _matmul_masked_by_a_tunable(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.zeros([m, n], dtype=x.dtype, device=x.device)
    keep = hl.register_tunable("keep", BooleanFragment())
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        hl.store(out, [tile_m, tile_n], acc, extra_mask=keep)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _matmul_masked_by_outer_tile(
    x: torch.Tensor, y: torch.Tensor, keep: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.zeros([m, n], dtype=x.dtype, device=x.device)
    for t0, t1 in hl.tile(keep.shape):
        for tile_m, tile_n in hl.tile([m, n]):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
            hl.store(out, [tile_m, tile_n], acc, extra_mask=keep[t0, t1])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _matmul_into_batches(
    x: torch.Tensor, y: torch.Tensor, keep: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    b0, b1, m, n = out.size()
    k = x.size(1)
    for t0, t1 in hl.tile([b0, b1]):
        for tile_m, tile_n in hl.tile([m, n]):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
            hl.store(out, [t0, t1, tile_m, tile_n], acc, extra_mask=keep[tile_n])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    batch, m, k = a.size()
    _, _, n = b.size()
    out = torch.empty([batch, m, n], dtype=a.dtype, device=a.device)
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = acc
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + y[tile]
    return out


_CONFIG = {"block_sizes": [64, 64, 32], "num_warps": 4, "num_stages": 2}
_PLAIN_STORE = (
    "tl.store(out + (indices_0[:, None] * 256 + indices_1[None, :] * 1), v_0, None)"
)
_FLAT_STORE = (
    "tl.store(tl.reshape(out + (indices_0[:, None] * 256 + indices_1[None, :] * 1),"
    " [_BLOCK_SIZE_0 * _BLOCK_SIZE_1]),"
    " tl.reshape(v_0, [_BLOCK_SIZE_0 * _BLOCK_SIZE_1]), None"
)


def _stores(code: str) -> list[str]:
    return [line.strip() for line in code.splitlines() if "tl.store(" in line]


def _matmul_args(m: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(m, 64, dtype=torch.float16),
        torch.empty(64, 256, dtype=torch.float16),
    )


def test_flat_store_of_a_dot_result() -> None:
    with _amd_cdna():
        bound = cpu_bind(_matmul, _matmul_args(), is_hip=True)
        assert bound.config_spec.has_dot_stores
        assert isinstance(
            bound.config_spec._flat_fields()["flatten_dot_stores"], BooleanFragment
        )
        flat = bound.to_code(helion.Config(**_CONFIG, flatten_dot_stores=True))
        flat_cs = bound.to_code(
            helion.Config(
                **_CONFIG, flatten_dot_stores=True, store_cache_modifiers=[".cs"]
            )
        )
    assert _stores(flat) == [f"{_FLAT_STORE})"]
    assert _stores(flat_cs) == [f"{_FLAT_STORE}, cache_modifier='.cs')"]


def test_config_without_the_option_keeps_the_mfma_layout_store() -> None:
    # A config saved before the option existed lowers as it did then.
    with _amd_cdna():
        bound = cpu_bind(_matmul, _matmul_args(), is_hip=True)
        old = helion.Config(**_CONFIG, store_cache_modifiers=[""])
        assert bound.config_spec.normalized_config(old).flatten_dot_stores is False
        code = bound.to_code(old)
        explicit_off = bound.to_code(
            helion.Config(
                **_CONFIG, store_cache_modifiers=[""], flatten_dot_stores=False
            )
        )
    assert _stores(code) == [_PLAIN_STORE]
    assert code == explicit_off


def test_flat_store_expands_a_partial_tile_mask() -> None:
    with _amd_cdna():
        bound = cpu_bind(_matmul, _matmul_args(m=100), is_hip=True)
        code = bound.to_code(helion.Config(**_CONFIG, flatten_dot_stores=True))
    flat = "[_BLOCK_SIZE_0 * _BLOCK_SIZE_1]"
    mask = "tl.broadcast_to(mask_0[:, None], [_BLOCK_SIZE_0, _BLOCK_SIZE_1])"
    assert _stores(code) == [
        f"{_FLAT_STORE.removesuffix(', None')}, tl.reshape({mask}, {flat}))"
    ]


def test_flat_store_pads_a_lower_rank_extra_mask() -> None:
    # Full tiles leave the column mask as the store's only mask; tl.store
    # would broadcast it, but tl.broadcast_to needs the tile's rank.
    args = (*_matmul_args(), torch.empty(256, dtype=torch.bool))
    with _amd_cdna():
        bound = cpu_bind(_matmul_column_mask, args, is_hip=True)
        code = bound.to_code(helion.Config(**_CONFIG, flatten_dot_stores=True))
    flat = "[_BLOCK_SIZE_0 * _BLOCK_SIZE_1]"
    mask = "tl.broadcast_to(load_2[None, :], [_BLOCK_SIZE_0, _BLOCK_SIZE_1])"
    assert _stores(code) == [
        f"{_FLAT_STORE.removesuffix(', None')}, tl.reshape({mask}, {flat}))"
    ]


def test_flat_store_pads_a_mask_of_a_flattened_tile() -> None:
    # The flattened outer tile loads the 2-D mask as one dimension, which
    # tl.store would broadcast as [1, N].
    args = (
        torch.empty(64, 32, dtype=torch.float16),
        torch.empty(32, 32, dtype=torch.float16),
        torch.empty(2, 32, dtype=torch.bool),
    )
    config = {"block_sizes": [1, 32, 32, 32, 16], "flatten_loops": [True]}
    with _amd_cdna():
        bound = cpu_bind(_matmul_masked_by_outer_tile, args, is_hip=True)
        code = bound.to_code(helion.Config(**config, flatten_dot_stores=True))
    (store,) = _stores(code)
    assert store.startswith("tl.store(tl.reshape(out + ")
    assert "tl.broadcast_to(load_2[None, :], [_BLOCK_SIZE_2, _BLOCK_SIZE_3])" in store


def test_mask_of_a_one_element_slice_keeps_the_plain_store() -> None:
    # keep[1:2] has the shape [1] and loads as a scalar, which the flat
    # store's padding (load_2[None, :]) cannot index: the store stays plain,
    # and tl.store broadcasts the scalar.
    args = (*_matmul_args(), torch.empty(4, dtype=torch.bool))
    with _amd_cdna():
        bound = cpu_bind(_matmul_masked_by_one_element, args, is_hip=True)
        flat = bound.to_code(helion.Config(**_CONFIG, flatten_dot_stores=True))
        plain = bound.to_code(helion.Config(**_CONFIG))
    (store,) = _stores(flat)
    assert store == _PLAIN_STORE.replace(", None)", ", load_2)")
    assert flat == plain


def test_constexpr_mask_keeps_the_plain_store() -> None:
    # A Boolean tunable is a tl.constexpr in the kernel, which tl.store takes
    # as its mask and tl.broadcast_to rejects ("'constexpr_type' object has
    # no attribute 'is_block'"): the store stays plain.
    with _amd_cdna():
        bound = cpu_bind(_matmul_masked_by_a_tunable, _matmul_args(), is_hip=True)
        flat = bound.to_code(
            helion.Config(**_CONFIG, keep=True, flatten_dot_stores=True)
        )
        plain = bound.to_code(helion.Config(**_CONFIG, keep=True))
    (store,) = _stores(flat)
    assert store == _PLAIN_STORE.replace(", None)", ", keep)")
    assert flat == plain


def test_broadcast_store_keeps_its_extra_mask() -> None:
    # The flattened outer tile gives the pointer 3 physical dims for 4
    # logical ones, and the value is broadcast: the store stays plain, with
    # the mask tl.store broadcasts itself.
    args = (
        torch.empty(64, 32, dtype=torch.float16),
        torch.empty(32, 64, dtype=torch.float16),
        torch.empty(64, dtype=torch.bool),
        torch.empty(2, 4, 64, 64, dtype=torch.float16),
    )
    config = {"block_sizes": [2, 4, 32, 32, 16], "flatten_loops": [True]}
    with _amd_cdna():
        bound = cpu_bind(_matmul_into_batches, args, is_hip=True)
        flat = bound.to_code(helion.Config(**config, flatten_dot_stores=True))
        plain = bound.to_code(helion.Config(**config))
    (store,) = _stores(flat)
    assert store.endswith(", v_0, load_2)")
    assert flat == plain


def test_flat_store_of_a_3d_tile() -> None:
    args = (
        torch.empty(4, 64, 32, dtype=torch.float16),
        torch.empty(4, 32, 64, dtype=torch.float16),
    )
    with _amd_cdna():
        bound = cpu_bind(_bmm, args, is_hip=True)
        code = bound.to_code(
            helion.Config(block_sizes=[2, 32, 32, 16], flatten_dot_stores=True)
        )
    flat = "[_BLOCK_SIZE_0 * _BLOCK_SIZE_1 * _BLOCK_SIZE_2]"
    offset = (
        "indices_0[:, None, None] * 4096 + indices_1[None, :, None] * 64"
        " + indices_2[None, None, :] * 1"
    )
    assert _stores(code) == [
        f"tl.store(tl.reshape(out + ({offset}), {flat}), tl.reshape(v_0, {flat}), None)"
    ]


def test_only_stores_of_dot_results_are_flattened() -> None:
    # The bias-add epilogue stays a dot result; the row sum does not.
    args = (
        torch.empty(128, 64, dtype=torch.float16),
        torch.empty(64, 128, dtype=torch.float16),
        torch.empty(128, dtype=torch.float16),
    )
    with _amd_cdna():
        bound = cpu_bind(_dot_bias_and_sum, args, is_hip=True)
        code = bound.to_code(
            helion.Config(block_sizes=[64, 32], num_warps=4, flatten_dot_stores=True)
        )
    out_store, sum_store = _stores(code)
    assert out_store.startswith("tl.store(tl.reshape(out + ")
    assert "[_BLOCK_SIZE_0 * _RDIM_SIZE_2]" in out_store
    assert "tl.reshape" not in sum_store


def test_flat_store_beside_a_rolled_reduction() -> None:
    # Rolling the reduction adds a loop graph that only the codegen copies
    # of the graphs hold; every store's walk must read those.
    args = (*_matmul_args(), torch.empty(64, 1024, dtype=torch.float16))
    with _amd_cdna():
        bound = cpu_bind(_matmul_and_row_sum, args, is_hip=True)
        code = bound.to_code(
            helion.Config(
                block_sizes=[64, 64, 32, 16],
                num_warps=4,
                num_stages=2,
                reduction_loops=[256],
                flatten_dot_stores=True,
            )
        )
    assert "for roffset_4 in tl.range(0, 1024, _REDUCTION_BLOCK_4):" in code
    assert _stores(code) == [
        f"{_FLAT_STORE})",
        "tl.store(rows + indices_3 * 1, sum_1, None)",
    ]


def test_kernel_without_dot_stores_ignores_the_option() -> None:
    args = (torch.empty(64, 64), torch.empty(64, 64))
    with _amd_cdna():
        bound = cpu_bind(_add, args, is_hip=True)
        spec = bound.config_spec
        assert not spec.has_dot_stores
        assert "flatten_dot_stores" not in spec._flat_fields()
        config = helion.Config(block_sizes=[32, 32], flatten_dot_stores=True)
        assert "flatten_dot_stores" not in spec.normalized_config(config).config
        assert "tl.reshape" not in bound.to_code(config)


def test_option_follows_the_compile_device() -> None:
    # The dot store gate independently checks the kernel's target.
    with (
        _amd_cdna(),
        patch("helion._compat.supports_amd_cdna_tunables", return_value=False),
        patch(
            "helion.autotuner.config_spec.supports_amd_cdna_tunables",
            return_value=False,
        ),
    ):
        spec = cpu_bind(_matmul, _matmul_args(), is_hip=True).config_spec
        assert "flatten_dot_stores" in spec._flat_fields()
        config = helion.Config(**_CONFIG, flatten_dot_stores=True)
        assert spec.normalized_config(config).flatten_dot_stores


def test_is_amd_cdna_device_reads_that_device() -> None:
    arches = {0: "gfx1100", 1: "gfx942:sramecc+:xnack-", 2: "gfx90c:xnack-"}
    _compat._amd_base_arch_for_index.cache_clear()
    try:
        with (
            patch("helion._compat._is_hip", return_value=True),
            patch(
                "torch.cuda.get_device_properties",
                side_effect=lambda i: SimpleNamespace(gcnArchName=arches[i]),
            ),
        ):
            assert not _compat.is_amd_cdna_device(torch.device("cuda", 0))
            assert _compat.is_amd_cdna_device(torch.device("cuda", 1))
            # A GCN 5 APU, though its number is above gfx908.
            assert not _compat.is_amd_cdna_device(torch.device("cuda", 2))
            assert not _compat.is_amd_cdna_device(torch.device("cpu"))
            assert not _compat.is_amd_cdna_device(None)
    finally:
        _compat._amd_base_arch_for_index.cache_clear()


@pytest.mark.parametrize("start", [0, 1])
def test_cdna_tunables_follow_the_spec_device(start: int) -> None:
    arches = ("gfx1100", "gfx942:sramecc+:xnack-")
    backend = TritonBackend()

    def props(index):
        if isinstance(index, torch.device):
            index = index.index
        return SimpleNamespace(gcnArchName=arches[index], multi_processor_count=304)

    def spec(index: int | None) -> ConfigSpec:
        return ConfigSpec(
            backend=backend,
            device=torch.device("cuda", index),
            target_device_capability=None,
            num_sm=304,
        )

    _compat._amd_base_arch_for_index.cache_clear()
    try:
        with (
            cpu_render_target(),
            patch("helion._compat._is_hip", return_value=True),
            patch("torch.cuda.current_device", return_value=start) as current,
            patch("torch.cuda.get_device_properties", side_effect=props),
        ):
            assert _compat.supports_amd_cdna_tunables() is bool(start)
            # Even where the CUDA-style capability doesn't distinguish
            # the two architectures, a kernel needs separate bindings.
            with (
                patch(
                    "helion.runtime.kernel.target_device_capability",
                    return_value=(9, 0),
                ),
                patch.object(torch.version, "hip", "7.0"),
            ):
                with patch(
                    "helion._argument_device._current_device_index", return_value=0
                ):
                    first = _matmul._base_specialization_key(
                        (torch.device("cuda"), torch.empty(1))
                    )
                with patch(
                    "helion._argument_device._current_device_index", return_value=1
                ):
                    second = _matmul._base_specialization_key(
                        (torch.device("cuda"), torch.empty(1))
                    )
                assert first != second
            mixed = (spec(0), spec(1))
            implicit = spec(None)
            current.return_value = 1 - start
            assert _compat.supports_amd_cdna_tunables() is not bool(start)
            assert backend.supports_config_key("matrix_instr_nonkdim") is not bool(
                start
            )
            for target, cdna in (
                (mixed[0], False),
                (mixed[1], True),
                (implicit, bool(start)),
            ):
                assert target.supports_config_key("matrix_instr_nonkdim") is cdna
                assert target.supports_config_key("xcd_remap") is cdna
                fields = target._flat_fields()
                assert ("matrix_instr_nonkdim" in fields) is cdna
                assert fields["num_warps"].high == (16 if cdna else 32)
                assert fields["num_stages"].high == (4 if cdna else 8)
                assert (".cg" in target.load_cache_modifiers.inner.choices) is cdna
                assert (".wt" in target.store_cache_modifiers.inner.choices) is cdna
                assert (
                    "first" in target.load_eviction_policies.inner.choices
                ) is not cdna
            assert (
                mixed[1]
                .normalized_config({"matrix_instr_nonkdim": 16})
                .config["matrix_instr_nonkdim"]
                == 16
            )
            # A process that probed CDNA first searched these on RDNA.
            for n in (0, 16, 32):
                saved = {
                    "matrix_instr_nonkdim": n,
                    "xcd_remap": n != 0,
                    "load_cache_modifiers": [".cg", ""],
                    "store_cache_modifiers": [".cs", ".wt"],
                }
                old = mixed[0].normalized_config(saved)
                assert not set(saved).intersection(old.config)
    finally:
        _compat._amd_base_arch_for_index.cache_clear()


def test_grid_floors_follow_the_bound_nvidia_gpu() -> None:
    def props(device):
        idx = device.index if isinstance(device, torch.device) else device
        return SimpleNamespace(multi_processor_count=(128, 148, 148)[idx])

    with (
        cpu_render_target(),
        patch.object(torch.version, "hip", None),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "device_count", return_value=3),
        patch.object(torch.cuda, "current_device", return_value=0) as current,
        patch.object(torch.cuda, "get_device_properties", side_effect=props),
        patch("helion.autotuner.config_spec.device_num_sm", _compat.device_num_sm),
        patch("helion.runtime.kernel.target_device_capability", return_value=(10, 0)),
    ):
        implicit = torch.device("cuda")
        for target, minimum in ((implicit, 32), (torch.device("cuda", 1), 16)):
            current.return_value = 0
            spec = ConfigSpec(
                backend=TritonBackend(),
                device=target,
                target_device_capability=(10, 0),
                num_sm=120,
            )
            current.return_value = 1 if minimum == 32 else 0
            grid = BlockSizeSpec(block_id=0, size_hint=262145)
            spec.grid_block_ids.append(0)
            spec.block_sizes.append(grid)
            spec.raise_grid_block_minimums()
            assert grid.autotuner_min == minimum
            assert spec.grid_needs_device_key()
            with patch("helion.autotuner.config_spec.device_num_sm", return_value=148):
                assert not spec.grid_needs_device_key()


@pytest.mark.parametrize("implicit", [False, True])
def test_same_arch_partitions_and_indexless_spec(implicit: bool) -> None:
    def props(device):
        i = device.index if isinstance(device, torch.device) else device
        return SimpleNamespace(
            gcnArchName=("gfx942", "gfx942", "gfx1100")[i],
            multi_processor_count=(38, 304, 96)[i],
            warp_size=(64, 64, 32)[i],
        )

    _compat._amd_base_arch_for_index.cache_clear()
    try:
        with (
            cpu_render_target(),
            patch.object(torch.version, "hip", "7.0"),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=1) as current,
            patch.object(torch.cuda, "get_device_properties", side_effect=props),
            patch.object(_compat, "_is_hip", return_value=True),
            patch(
                "helion.runtime.kernel.target_device_capability", return_value=(9, 4)
            ),
        ):
            target = torch.device("cuda")
            with patch("helion._argument_device._current_device_index", return_value=0):
                first = _matmul._base_specialization_key((target, torch.empty(1)))
            with patch("helion._argument_device._current_device_index", return_value=1):
                assert (
                    _matmul._base_specialization_key((target, torch.empty(1))) != first
                )
            spec = ConfigSpec(
                backend=TritonBackend(),
                device=None if implicit else target,
                target_device_capability=None,
                num_sm=304,
            )
            current.return_value = 2
            assert spec.device == torch.device("cuda", 1)
            assert spec.supports_config_key("flatten_dot_stores")
            assert spec.supports_config_key("matrix_instr_nonkdim")
            assert spec.num_xcd == 8
            grid = BlockSizeSpec(block_id=0, size_hint=262145)
            spec.grid_block_ids.append(0)
            spec.block_sizes.append(grid)
            # Use the modeled devices instead of cpu_render_target's fixed SM count.
            with (
                patch.object(torch.cuda, "device_count", return_value=3),
                patch(
                    "helion.autotuner.config_spec.device_num_sm", _compat.device_num_sm
                ),
            ):
                spec.raise_grid_block_minimums()
            # The 304-CU target gives floor 8, versus 32 on 96 CUs.
            assert grid.autotuner_min == 8
            # At four 64-lane waves this fits exactly. A current-device
            # probe on the RDNA board would shrink it to 128 elements.
            generation = object.__new__(ConfigGeneration)
            generation.config_spec = spec
            generation.num_warps_index = 1
            generation.block_size_indices = [0]
            flat = [256, 4]
            with patch.object(_compat.DeviceProperties, "create", side_effect=props):
                generation._shrink_for_num_warps(flat, 1)
            assert flat == [256, 4]
    finally:
        _compat._amd_base_arch_for_index.cache_clear()


def test_missing_ordinal_uses_available_wave_size() -> None:
    missing = torch.device("cuda", 1)
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "device_count", return_value=1),
        patch.object(torch.cuda, "current_device", return_value=0),
        patch.object(
            _compat.DeviceProperties,
            "create",
            side_effect=[
                AssertionError("Invalid device id"),
                SimpleNamespace(warp_size=64),
            ],
        ) as create,
    ):
        assert _compat.warps_to_threads(4, missing) == 256
        assert create.call_args.args == (torch.device("cuda", 0),)
        create.side_effect = AssertionError("unrelated error")
        with pytest.raises(AssertionError, match="unrelated error"):
            _compat.warps_to_threads(4, missing)


def test_tunable_queries_do_not_change_the_dot_precision_default() -> None:
    _compat._amd_base_arch.cache_clear()
    try:
        with (
            patch("helion._compat._is_hip", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=0) as current,
            patch.object(
                _compat,
                "_amd_base_arch_for_index",
                side_effect=lambda i: ("gfx950", "gfx942")[i],
            ),
        ):
            assert default_dot_precision("triton") == "ieee"
            current.return_value = 1
            assert _compat.amd_tunable_arch(None) == "gfx942"
            assert default_dot_precision("triton") == "ieee"
            assert default_dot_precision("triton", torch.device("cuda", 1)) == "tf32"
    finally:
        _compat._amd_base_arch.cache_clear()


@pytest.mark.parametrize("arch", ["gfx90c:xnack-", "gfx909"])
def test_saved_amd_tunables_keep_loading_on_a_gcn5_apu(arch: str) -> None:
    # Old saved configs included matrix_instr_nonkdim by default even
    # though these GPUs have no MFMA instructions.
    props = SimpleNamespace(gcnArchName=arch)
    _compat._amd_base_arch_for_index.cache_clear()
    try:
        with (
            cpu_render_target(),
            patch("helion._compat._is_hip", return_value=True),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.get_device_properties", return_value=props),
        ):
            spec = cpu_bind(_matmul, _matmul_args(), is_hip=True).config_spec
            assert not _compat.supports_amd_cdna_tunables()
            assert not spec.supports_config_key("matrix_instr_nonkdim")
            assert "matrix_instr_nonkdim" not in spec._flat_fields()
            assert spec._flat_fields()["num_warps"].high == 16
            assert spec.load_cache_modifiers.length == 0
            assert spec.store_cache_modifiers.length == 0
            saved = {
                "matrix_instr_nonkdim": 16,
                "xcd_remap": True,
                "load_cache_modifiers": [".cg", ""],
                "store_cache_modifiers": [".wt"],
            }
            config = helion.Config(**_CONFIG, **saved)
            normalized = spec.normalized_config(config)
            assert not set(saved).intersection(normalized.config)
            assert config.config["matrix_instr_nonkdim"] == 16
            assert not _compat.is_amd_cdna_device(torch.device("cuda", 0))
    finally:
        _compat._amd_base_arch_for_index.cache_clear()


def test_option_is_amd_cdna_only() -> None:
    with _amd_cdna(enabled=False):
        bound = cpu_bind(_matmul, _matmul_args())
        assert "flatten_dot_stores" not in bound.config_spec._flat_fields()
        with pytest.raises(
            helion.exc.InvalidConfig,
            match=r"Unsupported config keys.*flatten_dot_stores",
        ):
            bound.config_spec.normalized_config(
                helion.Config(**_CONFIG, flatten_dot_stores=True)
            )
