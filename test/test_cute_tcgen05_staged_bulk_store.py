"""The staged store of a tile whose rows the destination keeps contiguous as
one bulk copy (``store_epilogue._staged_simt_store_lines``' ``bulk``), and the
staged store on persistent one-CTA kernels: an output whose rows are not
16-byte multiples (a detection head's 85 columns, 170-byte rows), which no TMA
store addresses."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.cute.tcgen05_config import seeds as tcgen05_seeds
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def matmul_out(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


_PERSISTENT = {
    "pid_type": "persistent_interleaved",
    "tcgen05_persistence_model": "static_persistent",
    "tcgen05_strategy": "role_local_monolithic",
    "tcgen05_cta_group": "auto",
    "tcgen05_cluster_m": 1,
    "tcgen05_cluster_n": 1,
    "tcgen05_layout_strategy": "default",
    "tcgen05_split_k": 1,
}


def _config(bound, **values: object) -> helion.Config:
    """The default config, or ``values`` over the fields of no product's tile."""
    spec = bound.config_spec
    base = spec.autotune_reference_config() if values else spec.default_config()
    config = dict(base.config) | values
    spec.normalize(config)
    return helion.Config(**config)


def _render(m: int, n: int, *, out: bool = False, **values: object) -> str:
    """The generated code of ``matmul`` (or ``matmul_out``) over bf16
    ``m`` x 256 into ``n`` columns, bound for GB300 on CPU."""
    with gb300_target(), forbid_cuda_work():
        args = [
            torch.empty(m, 256, dtype=torch.bfloat16),
            torch.empty(n, 256, dtype=torch.bfloat16).t(),
        ]
        kernel = matmul_out if out else matmul
        if out:
            args.append(torch.empty(m, n, dtype=torch.bfloat16))
        bound = kernel._bind_isolated(tuple(args))
        return bound.to_triton_code(_config(bound, **values))


def test_a_persistent_tile_of_odd_rows_stores_as_one_bulk_copy() -> None:
    # 51200 x 85 on the persistent 128x128x64 tile: the 128 rows of 170
    # bytes are one contiguous 21760-byte run.
    code = _render(
        51200, 85, block_sizes=[128, 128, 64], tcgen05_ab_stages=4, **_PERSISTENT
    )
    assert "CopyBulkS2GOp" in code
    assert "num_bits_per_copy=10880" in code
    assert "cute.make_layout((128, 128), stride=(85, 1))" in code


def test_a_persistent_tile_into_an_argument_stages_row_by_row() -> None:
    # A destination the kernel did not allocate: the persistent tile stages
    # on the padded tile and stores it row by row.
    code = _render(
        51200,
        85,
        out=True,
        block_sizes=[128, 128, 64],
        tcgen05_ab_stages=4,
        **_PERSISTENT,
    )
    assert "tcgen05_staged_tile" in code
    assert "CopyBulkS2GOp" not in code
    assert "cute.make_layout((128, 128), stride=(136, 1))" in code


def test_a_tile_off_the_bulk_copy_stages_row_by_row() -> None:
    # Row by row on the padded tile: an N wider than the tile (a 64-wide
    # tile over 85 columns), M off the tiles (51000 rows: the copy's size is
    # static), and a destination the kernel did not allocate.
    for m, n, bn, out in (
        (51200, 85, 64, False),
        (51000, 85, 128, False),
        (51200, 85, 128, True),
    ):
        code = _render(
            m,
            n,
            out=out,
            block_sizes=[128, bn, 64],
            tcgen05_ab_stages=2,
            pid_type="flat",
            tcgen05_persistence_model="non_persistent",
            tcgen05_split_k=1,
        )
        assert "tcgen05_staged_tile" in code
        assert "CopyBulkS2GOp" not in code


def _cpu_spec(m: int, k: int, n: int):
    """``matmul``'s config spec over a weight [n, k] (``b = w.t()``), bound
    for GB300 on CPU."""
    return matmul._bind_isolated(
        (
            torch.empty(m, k, dtype=torch.bfloat16),
            torch.empty(n, k, dtype=torch.bfloat16).t(),
        )
    ).config_spec


def test_a_tall_gemm_of_odd_rows_seeds_and_defaults_the_bulk_tile() -> None:
    # bf16 51200x85x256: the carrier's 128-wide N tile on one CTA, at each K
    # packet with the deepest ring beside the 21760-byte packed tile (six
    # stages of 128x128x64, three of 128x128x128), which repair keeps
    # persistent; the default takes the first. (The tiles of 64 rows are those
    # of ``cute_product_tile``.)
    with gb300_target(), forbid_cuda_work():
        spec = _cpu_spec(51200, 256, 85)
        seeds = [
            dict(seed.config)
            for seed in spec.compiler_seed_configs
            if seed.config.get("pid_type") == "persistent_interleaved"
        ]
        for seed in seeds:
            fixed = dict(seed)
            spec.normalize(fixed, _fix_invalid=True)
            assert fixed["pid_type"] == "persistent_interleaved"
            assert fixed["tcgen05_ab_stages"] == seed["tcgen05_ab_stages"]
        default = dict(spec.default_config().config)
    assert {
        (tuple(seed["block_sizes"]), seed["tcgen05_ab_stages"]) for seed in seeds
    } == {
        ((128, 128, 64), 6),
        ((128, 128, 128), 3),
        ((64, 128, 64), 8),
        ((64, 128, 128), 4),
    }
    assert default["block_sizes"] == [128, 128, 64]
    assert default["pid_type"] == "persistent_interleaved"
    assert default["tcgen05_ab_stages"] == 6
    # (codegen's own fit check keeps the default on the bulk copy)
    assert "CopyBulkS2GOp" in _render(51200, 85)


def test_odd_rows_into_an_argument_size_the_ring_for_the_padded_tile() -> None:
    # A destination the kernel did not allocate stages row by row on the
    # padded tile (34816 bytes), so the default's ring is five stages, not
    # six, and the tile stays staged.
    with gb300_target(), forbid_cuda_work():
        bound = matmul_out._bind_isolated(
            (
                torch.empty(51200, 256, dtype=torch.bfloat16),
                torch.empty(85, 256, dtype=torch.bfloat16).t(),
                torch.empty(51200, 85, dtype=torch.bfloat16),
            )
        )
        default = bound.config_spec.default_config()
        code = bound.to_triton_code(default)
    assert default.config["pid_type"] == "persistent_interleaved"
    assert default.config["tcgen05_ab_stages"] == 5
    assert "tcgen05_staged_tile" in code
    assert "CopyBulkS2GOp" not in code


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def matmul_if(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    out = torch.zeros([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        if tile_m.begin < m // 2:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def matmul_two_out(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = a.size()
    n = b.size(1)
    out0 = torch.empty([m, n], dtype=a.dtype, device=a.device)
    out1 = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        val = acc.to(out0.dtype)
        out0[tile_m, tile_n] = val
        out1[tile_m, tile_n] = val
    return out0, out1


def test_unstaged_outputs_keep_the_base_default() -> None:
    # Outputs codegen does not stage (a strided or column-major argument
    # destination, and a two-output fanout kernel) get no odd-row seed and
    # keep the flat base default rather than landing on the predicated SIMT
    # store. The padded 128x128 tile of an fp32 argument destination exceeds
    # 64 KiB, and that of 64 rows does not.
    a = torch.empty(51200, 256, dtype=torch.bfloat16)
    b = torch.empty(85, 256, dtype=torch.bfloat16).t()
    with gb300_target(), forbid_cuda_work():
        wide = matmul_out._bind_isolated(
            (a, b, torch.empty(51200, 85, dtype=torch.float32))
        )
        config = wide.config_spec.default_config()
        assert config.block_sizes == [64, 128, 64]
        assert "tcgen05_staged_tile" in wide.to_code(config)
        assert [128, 128, 64] not in [
            seed.block_sizes for seed in wide.config_spec.compiler_seed_configs
        ]
        specs = [
            matmul_out._bind_isolated(
                (a, b, torch.empty(51200, 170, dtype=torch.bfloat16)[:, ::2])
            ).config_spec,
            matmul_out._bind_isolated(
                (
                    a,
                    b,
                    torch.empty_strided((51200, 85), (1, 51201), dtype=torch.bfloat16),
                )
            ).config_spec,
            matmul_two_out._bind_isolated((a, b)).config_spec,
        ]
        for spec in specs:
            assert not [
                seed
                for seed in spec.compiler_seed_configs
                if seed.config.get("pid_type") == "persistent_interleaved"
                and seed.config.get("block_sizes", [0, 0])[1] == 128
            ]
            assert spec.default_config().config.get("pid_type", "flat") == "flat"


def test_odd_rows_off_the_bulk_tile_get_no_seed() -> None:
    # M off the 128-row tiles (51000), a short GEMM (2048 rows), 4 columns
    # (no carrier tile), and a contraction under a device ``if`` get no
    # such seed (and the device-``if`` kernel keeps the flat base default,
    # where ``cute_product_tile`` has tiles for the others).
    with gb300_target(), forbid_cuda_work():
        specs = [_cpu_spec(m, 256, n) for m, n in ((51000, 85), (2048, 85), (51200, 4))]
        if_spec = matmul_if._bind_isolated(
            (
                torch.empty(51200, 256, dtype=torch.bfloat16),
                torch.empty(85, 256, dtype=torch.bfloat16).t(),
            )
        ).config_spec
        specs.append(if_spec)
        for spec in specs:
            state = spec._cute_tcgen05_config
            assert tcgen05_seeds.odd_row_tall_seed_configs(state) == []
        assert not [
            seed
            for seed in if_spec.compiler_seed_configs
            if seed.config.get("pid_type") == "persistent_interleaved"
        ]
        assert if_spec.default_config().config.get("pid_type", "flat") == "flat"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("m", "n", "values"),
    [
        # the persistent bulk copy, 85- and 91-column rows, and the default
        (
            19456,
            85,
            {"block_sizes": [128, 128, 64], "tcgen05_ab_stages": 4, **_PERSISTENT},
        ),
        (19456, 85, {}),
        (
            19456,
            91,
            {"block_sizes": [64, 128, 64], "tcgen05_ab_stages": 8, **_PERSISTENT},
        ),
        # the flat staged store row by row over an M edge
        (
            1000,
            85,
            {
                "block_sizes": [128, 128, 64],
                "tcgen05_ab_stages": 2,
                "pid_type": "flat",
                "tcgen05_persistence_model": "non_persistent",
                "tcgen05_split_k": 1,
            },
        ),
        # 4- and 1-column rows (8 and 2 bytes) over an M edge
        (
            1000,
            4,
            {
                "block_sizes": [128, 8, 64],
                "tcgen05_ab_stages": 2,
                "pid_type": "flat",
                "tcgen05_persistence_model": "non_persistent",
                "tcgen05_split_k": 1,
            },
        ),
        (
            1000,
            1,
            {
                "block_sizes": [128, 8, 64],
                "tcgen05_ab_stages": 2,
                "pid_type": "flat",
                "tcgen05_persistence_model": "non_persistent",
                "tcgen05_split_k": 1,
            },
        ),
    ],
)
def test_odd_rows_match_torch(m: int, n: int, values: dict[str, object]) -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("tcgen05 needs an SM100-family GPU")
    a = torch.randn(m, 256, device=DEVICE, dtype=torch.bfloat16)
    w = (torch.randn(n, 256, device=DEVICE) / 16).to(torch.bfloat16)
    bound = matmul.bind((a, w.t()))
    out = bound.compile_config(_config(bound, **values))(a, w.t())
    expected = (a.float() @ w.float().T).to(torch.bfloat16)
    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_persistent_row_by_row_staged_store_matches_torch() -> None:
    # The persistent tile into an argument destination: the padded tile
    # staged and stored row by row, tile after tile in one CTA.
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("tcgen05 needs an SM100-family GPU")
    # 304 128-row tiles: two tiles per CTA on GB300 (152 SMs) and B200 (148).
    m, n = 38912, 85
    a = torch.randn(m, 256, device=DEVICE, dtype=torch.bfloat16)
    w = (torch.randn(n, 256, device=DEVICE) / 16).to(torch.bfloat16)
    out = torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16)
    bound = matmul_out.bind((a, w.t(), out))
    config = _config(
        bound, block_sizes=[128, 128, 64], tcgen05_ab_stages=4, **_PERSISTENT
    )
    bound.compile_config(config)(a, w.t(), out)
    expected = (a.float() @ w.float().T).to(torch.bfloat16)
    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    ("n", "bn", "expected_stages"), [(36, 64, [8, 4, 12, 6]), (20, 32, [9, 4, 12, 8])]
)
def test_narrower_odd_row_carriers_seed_both_row_heights(
    n: int, bn: int, expected_stages: list[int]
) -> None:
    # Non-power-of-two odd-length rows in (16, 64) (e.g. N=36 -> bn=64, N=20
    # -> bn=32) widen their one-CTA N ceiling to carrier_n(N) and seed both
    # 128- and 64-row persistent bulk-store tiles across bk in (64, 128).
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((44800, 2304), dtype=torch.bfloat16)
        w = torch.empty((n, 2304), dtype=torch.bfloat16)
        bound = matmul._bind_isolated((a, w.t()))
        state = bound.config_spec._cute_tcgen05_config
        odd_seeds = tcgen05_seeds.odd_row_tall_seed_configs(state)
        assert [
            (seed.config["block_sizes"], seed.config["tcgen05_ab_stages"])
            for seed in odd_seeds
        ] == [
            ([128, bn, 64], expected_stages[0]),
            ([128, bn, 128], expected_stages[1]),
            ([64, bn, 64], expected_stages[2]),
            ([64, bn, 128], expected_stages[3]),
        ]
        for seed in odd_seeds:
            bound.config_spec.normalize(helion.Config(**seed.config))
            fixed = helion.Config(**seed.config)
            bound.config_spec.normalize(fixed, _fix_invalid=True)
            assert fixed.config["pid_type"] == "persistent_interleaved"
            assert fixed.config["block_sizes"] == seed.config["block_sizes"]
        # Both row heights render the single bulk copy without SIMT fallback.
        for seed in (odd_seeds[0], odd_seeds[3]):
            code = bound.to_code(seed)
            assert "CopyBulkS2GOp" in code
        default_cfg = bound.config_spec.default_config().config
        for key, value in odd_seeds[0].config.items():
            assert default_cfg[key] == value


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("n", "values"),
    [
        # 64-row bulk-store seeds at K=128
        (36, {"block_sizes": [64, 64, 128], "tcgen05_ab_stages": 6, **_PERSISTENT}),
        (20, {"block_sizes": [64, 32, 128], "tcgen05_ab_stages": 8, **_PERSISTENT}),
        # autotune-off defaults (persistent 128-row bulk-store seeds at K=64)
        (36, {}),
        (20, {}),
    ],
)
def test_narrower_odd_row_bulk_store_matches_torch(
    n: int, values: dict[str, object]
) -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("tcgen05 needs an SM100-family GPU")
    torch.manual_seed(0)
    m, k = 19456, 256
    a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
    w = (torch.randn(n, k, device=DEVICE) / 16).to(torch.bfloat16)
    bound = matmul.bind((a, w.t()))
    config = _config(bound, **values) if values else bound.config_spec.default_config()
    out = bound.compile_config(config)(a, w.t())
    expected = (a.float() @ w.float().T).to(torch.bfloat16)
    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
