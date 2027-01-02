"""The CTA-pair seeds and AB ring of an fp32 GEMM computed as tf32.

CPU code-generation tests: the seeds depend only on the shape facts, the
operand width and the GB300 SMEM model, which the bind patches pin.
"""

from __future__ import annotations

import contextlib
import functools
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.tcgen05_config import seeds
from helion._compiler.cute.tcgen05_config import smem
from helion._testing import TestCase
from helion._testing import default_cute_mma_support
from helion._testing import onlyBackends
from helion._testing import patch_cute_mma_support
from helion._testing import patch_target_facts
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import tcgen05_target
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

# The tf32 MMA is off in the default test record: fp32 operands would take no
# tcgen05 MMA at all.
TF32_SUPPORT = default_cute_mma_support(tcgen05_tf32=True)


@contextlib.contextmanager
def _gb300() -> Iterator[None]:
    """Bind, seed and render on the GB300 stand-in: its SMEM model and SM
    count, and an MMA record with the tf32 MMA."""
    with (
        gb300_target(),
        patch_cute_mma_support(TF32_SUPPORT),
        patch_target_facts(num_sm=152),
        forbid_cuda_work(),
    ):
        yield


@helion.kernel(backend="cute", static_shapes=True, dot_precision="tf32")
def _gemm(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    m, k = x.size()
    _, n = y.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, dot_precision="tf32")
def _gemm_minus_tile_sum(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    m, k = x.size()
    _, n = y.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc - acc.sum(-1, keepdim=True)


@helion.kernel(backend="cute", static_shapes=True, dot_precision="tf32")
def _gemm_read_back(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    m, k = x.size()
    _, n = y.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
        out[tile_m, tile_n] = out[tile_m, tile_n] * 2


@helion.kernel(backend="cute", static_shapes=True, dot_precision="tf32")
def _gemm_then_scale(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    m, k = x.size()
    _, n = y.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    hl.barrier()
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = out[tile_m, tile_n] * 2


@helion.kernel(backend="cute", static_shapes=True, dot_precision="tf32")
def _gemm_of_functions(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    m, k = x.size()
    _, n = y.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            left = x[tile_m, tile_k]
            left = torch.fmax(torch.nn.functional.gelu(left), torch.erfc(left))
            acc = torch.addmm(acc, left, y[tile_k, tile_n])
        acc = torch.div(torch.expm1(acc), 3.0, rounding_mode="trunc")
        out[tile_m, tile_n] = torch.log1p(acc)


@helion.kernel(backend="cute", static_shapes=True, dot_precision="tf32")
def _two_gemms(
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    w: torch.Tensor,
    out: torch.Tensor,
    other: torch.Tensor,
) -> None:
    for tile_m, tile_n in hl.tile(out.shape):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(x.size(1)):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(z.size(1)):
            acc1 = torch.addmm(acc1, z[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = acc
        other[tile_m, tile_n] = acc1


@helion.kernel(backend="cute", static_shapes=True, dot_precision="tf32")
def _k64_gemm(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    """The same GEMM over a K block bounded to 64 elements."""
    m, k = x.size()
    _, n = y.size()
    block_k = hl.register_block_size(64, 64)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, dot_precision="tf32")
def _k128_gemm(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    """The same GEMM over a K block bounded to 128 elements."""
    m, k = x.size()
    _, n = y.size()
    block_k = hl.register_block_size(128, 128)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)


def _with_gaps(m: int, k: int) -> torch.Tensor:
    """An m x k matrix without an axis whose elements lie next to each other."""
    return torch.empty(k, m, 2)[..., 0].T


_KERNELS = {"gemm": _gemm, "k64": _k64_gemm, "k128": _k128_gemm}


@functools.cache
def _bound(
    dtype: torch.dtype, m: int, n: int, k: int, kernel: str = "gemm"
) -> BoundKernel:
    """One bind per problem for the module (the tests only read, seed and
    render): ``x`` row-major, ``y`` K-major (a Linear's weight), as
    ``x @ w.t()``."""
    with _gb300():
        return _KERNELS[kernel]._bind_isolated(
            (
                torch.empty((m, k), dtype=dtype),
                torch.empty((n, k), dtype=dtype).T,
                torch.empty((m, n), dtype=dtype),
            )
        )


def _bk_choices(bound: BoundKernel) -> tuple[int, ...]:
    with _gb300():
        return seeds.cluster_m2_seed_bk_choices(bound.config_spec.tcgen05)


def _pair_seeds(bound: BoundKernel) -> list[dict[str, object]]:
    """The kernel's normalized CTA-pair seeds (compiler and autotune)."""
    spec = bound.config_spec
    found = []
    with _gb300():
        for seed in [
            *spec.compiler_seed_configs,
            *seeds.autotune_seed_configs(spec.tcgen05),
        ]:
            fixed = helion.Config.from_dict(dict(seed.config))
            spec.normalize(fixed, _fix_invalid=True)
            if fixed.config.get("tcgen05_cluster_m") == 2:
                found.append(dict(fixed.config))
    return found


@onlyBackends(["cute"])
class TestCuteTcgen05Tf32Seeds(TestCase):
    def test_tf32_loads_the_columns_of_a(self) -> None:
        # TMA has the columns of both operands of x.T @ y for the tensor cores.
        x = torch.empty(384, 384).T
        out = torch.empty_like(x.T)
        with _gb300():
            for y in (torch.empty_like(x), torch.empty_like(out)):
                with self.subTest(stride=y.stride()):
                    bound = _gemm._bind_isolated((x, y, out))
                    self.assertTrue(bound.config_spec.tcgen05.search_enabled)
                    code = bound.to_code(bound.config_spec.default_config())
                    self.assertIn("tma_atom_a", code)
                    self.assertIn("TFloat32", code)

    def test_tf32_operands_with_gaps_keep_collective_mma(self) -> None:
        # No axis of x is contiguous, so TMA cannot load it, and the copy to
        # padded rows would be one more launch for so few elements. The search
        # is another one than that of x.T @ y.
        x = _with_gaps(384, 384)
        out = torch.empty(384, 384)
        with _gb300():
            for y in (torch.empty_like(out).T, torch.empty_like(out)):
                with self.subTest(stride=y.stride()):
                    bound = _gemm._bind_isolated((x, y, out))
                    spec = bound.config_spec
                    self.assertFalse(spec.tcgen05.search_enabled)
                    seed = next(
                        c
                        for c in spec.compiler_seed_configs
                        if c.get("cute_collective_mma")
                    )
                    self.assertIn("cute.gemm(", bound.to_code(seed))

    def test_tf32_operands_with_gaps_start_from_the_mma(self) -> None:
        # The first copied tile, 64 x 32, is the default where its grid
        # reaches each of the 152 SMs. The default on 128 x 1440 (90 tiles)
        # stays in 16-row tiles without tensor cores, which fill them. A K
        # block of 128 starts from tiles of 128 x 64, here 64 of them.
        with _gb300():
            for kernel, m, n, mma in (
                (_gemm, 1024, 1024, True),
                (_gemm, 128, 1440, False),
                (_gemm, 1024, 512, True),
                (_k128_gemm, 1024, 512, False),
            ):
                with self.subTest(kernel=kernel.name, m=m, n=n):
                    x, y = _with_gaps(m, 128), torch.empty(128, n)
                    bound = kernel._bind_isolated((x, y, torch.empty(m, n)))
                    code = bound.to_code(bound.config_spec.default_config())
                    (self.assertIn if mma else self.assertNotIn)("cute.gemm(", code)
            # Without TF32 the copied tile would have no MMA either.
            args = (
                _with_gaps(1024, 128),
                torch.empty(128, 1024),
                torch.empty(1024, 1024),
            )
            exact = helion.kernel(
                _gemm.fn, backend="cute", static_shapes=True, dot_precision="ieee"
            )
            for kernel, promoted in ((_gemm, True), (exact, False)):
                spec = kernel._bind_isolated(args).config_spec
                default = spec.seeds.compiler_default_config
                self.assertEqual(default is not None, promoted)

    def test_two_gemms_with_gaps_in_one_a_compile_untuned(self) -> None:
        # TMA loads x but not the other left operand. Code generation refused a default
        # for x @ y alone because of the second product. The larger grid copies the
        # operands of both for the MMA of one warp.
        y = torch.empty(1024, 2048).T
        for m, k, mma in ((36, 2048, False), (1024, 128, True)):
            x, gaps = torch.empty(m, k), _with_gaps(m, k)
            for a, b in ((x, gaps), (gaps, x)):
                with self.subTest(m=m, first=a.stride()), _gb300():
                    out, other = torch.empty(m, 1024), torch.empty(m, 1024)
                    args = a, y[:k], b, y[:k].clone(), out, other
                    bound = _two_gemms._bind_isolated(args)
                    self.assertFalse(bound.config_spec.tcgen05.search_enabled)
                    code = bound.to_code(bound.config_spec.default_config())
                    (self.assertIn if mma else self.assertNotIn)("cute.gemm(", code)

    def test_untuned_products_whose_threads_wait_compile(self) -> None:
        # To add up the rows of a tile, to read back what it stored and between
        # two loops, threads wait for each other. The collective MMA cannot
        # stage its operands across that:
        #     collective MMA: unclassified effects in the row-loop region
        #     collective MMA: enclosing control flow is not provably CTA-uniform
        y, out = torch.empty(128, 1024), torch.empty(1024, 1024)
        for kernel in (_gemm_minus_tile_sum, _gemm_read_back, _gemm_then_scale):
            with self.subTest(kernel=kernel.name), _gb300():
                bound = kernel._bind_isolated((_with_gaps(1024, 128), y, out))
                spec = bound.config_spec
                seed = spec.compiler_seed_configs[0]
                self.assertTrue(seed.get("cute_collective_mma"))
                self.assertIsNone(spec.seeds.compiler_default_config)
                bound.to_code(spec.default_config())
            # TMA loads these operands. But the tcgen05 pipeline has no store for
            # an FP32 product less the sum of its tile, nor for one read back.
            for x in (torch.empty(1024, 128), torch.empty(128, 1024).T):
                with self.subTest(kernel=kernel.name, stride=x.stride()), _gb300():
                    bound = kernel._bind_isolated((x, y, out))
                    spec = bound.config_spec
                    self.assertEqual(
                        spec.tcgen05.search_enabled, kernel is _gemm_then_scale
                    )
                    code = bound.to_code(spec.default_config())
                    self.assertEqual("tma_atom_a" in code, kernel is _gemm_then_scale)

    def test_untuned_product_of_functions_compiles(self) -> None:
        # The collective MMA evaluates the functions around the product in
        # other loops. It has to know that they are functions:
        #     collective MMA: operand is not a rematerializable scalar recipe
        args = torch.empty(512, 1024).T, torch.empty(512, 1024), torch.empty(1024, 1024)
        for target in (_gb300, tcgen05_target):
            with self.subTest(target=target.__name__), target():
                bound = _gemm_of_functions._bind_isolated(args)
                config = bound.config_spec.default_config()
                self.assertTrue(config.config["cute_collective_mma"])
                self.assertIn("cute.gemm(", bound.to_code(config))

    def test_fp32_ab_ring_is_sized_by_the_smem_budget(self) -> None:
        # A 32-deep fp32 K step stages the bytes of a 64-deep 16-bit one.
        self.assertEqual(smem._get_dtype_ab_stages_hard_cap(4), 12)
        self.assertEqual(
            smem._get_dtype_ab_stages_hard_cap(4), smem._get_dtype_ab_stages_hard_cap(2)
        )

    def test_tf32_pair_seeds_stage_the_16_bit_seeds_bytes(self) -> None:
        # 16384x3072x768: whole 256x256 tiles, an even count of N tiles (the
        # 2x2 seeds keep their cluster).
        # (``cute_product_tile`` has a seed of 128 columns too.)
        pairs = [
            seed
            for seed in _pair_seeds(_bound(torch.float32, 16384, 3072, 768))
            if seed["block_sizes"][1] == 256
        ]
        self.assertTrue(pairs)
        rings = {(seed["block_sizes"][2], seed["tcgen05_ab_stages"]) for seed in pairs}
        # Three 64-deep and six 32-deep stages: 192 KiB of ring either way,
        # the bytes of the 16-bit seeds' three 128-deep and six 64-deep ones.
        self.assertEqual(rings, {(64, 3), (32, 6)})
        for seed in pairs:
            self.assertEqual(seed["block_sizes"][:2], [256, 256])
        # cuBLAS's tf32 2-CTA tile, 256x256x32 x 6, as the 2x1 and the 2x2
        # cluster, static and CLC-persistent.
        deep = {
            (seed["tcgen05_cluster_n"], seed["tcgen05_persistence_model"])
            for seed in pairs
            if seed["block_sizes"][2] == 32
        }
        self.assertLessEqual(
            {(1, "static_persistent"), (2, "static_persistent"), (1, "clc_persistent")},
            deep,
        )

    def test_one_cta_runs_an_fp32_product_shorter_than_its_tile_flat(self) -> None:
        # Its persistent program takes a part of a step of K after a whole one, as at
        # K = 24, but issues no load where K does not fill the first.
        for k, pid_type in (
            (8, "flat"),
            (24, "persistent_interleaved"),
            (32, "persistent_interleaved"),
        ):
            with self.subTest(k=k):
                spec = _bound(torch.float32, 256, 192, k).config_spec
                config = helion.Config(
                    block_sizes=[64, 32, 16], pid_type="persistent_interleaved"
                )
                with _gb300():
                    spec.normalize(config, _fix_invalid=True)
                self.assertEqual(config.config["pid_type"], pid_type)

    def test_tf32_seeds_lower_to_the_tcgen05_pair(self) -> None:
        bound = _bound(torch.float32, 16384, 3072, 768)
        for seed in _pair_seeds(bound):
            if seed["block_sizes"][1:] != [256, 32] or seed["tcgen05_cluster_n"] != 1:
                continue
            with _gb300():
                code = bound.to_code(helion.Config.from_dict(seed))
            # The six-stage TF32 ring, not the SIMT fallback a 256 KiB ring
            # lowers to.
            self.assertIn("make_tma_umma_pipeline(num_stages=6", code)
            self.assertIn("'input_dtype': 'cutlass.TFloat32'", code)

    def test_a_pair_takes_no_tile_of_32_columns(self) -> None:
        # CtaGroup.TWO stored zeros from a TF32 tile of 256 x 32.
        bound = _bound(torch.float32, 1024, 1024, 1024)
        spec = bound.config_spec
        for ctas, columns in ((2, 32), (2, 64), (1, 32)):
            with _gb300():
                config = spec.normalized_config(
                    {
                        **spec.default_config().config,
                        "block_sizes": [128 * ctas, columns, 64],
                        "pid_type": "persistent_interleaved",
                        "tcgen05_persistence_model": "static_persistent",
                        "tcgen05_cluster_m": ctas,
                        "tcgen05_ab_stages": 2,
                    }
                )
                code = bound.to_code(config)
            tensor_cores = (ctas, columns) != (2, 32)
            self.assertEqual("cutlass.TFloat32" in code, tensor_cores)
            self.assertEqual("CtaGroup.TWO" in code, tensor_cores and ctas == 2)

    def test_tf32_clc_2x2_seed_takes_the_deep_ring(self) -> None:
        # The deep CLC seed's 2x2 twin and its fallback-cluster twin, beside
        # the 2x2 seed on the 64-deep ring (an even count of N tiles: 12).
        clc_2x2 = {
            (
                seed["block_sizes"][2],
                seed["tcgen05_ab_stages"],
                seed["l2_groupings"][0],
                seed["tcgen05_fallback_cluster"],
            )
            for seed in _pair_seeds(_bound(torch.float32, 16384, 3072, 768))
            if seed["tcgen05_cluster_n"] == 2
            and seed["tcgen05_persistence_model"] == "clc_persistent"
        }
        self.assertLessEqual(
            {(32, 6, 4, False), (32, 6, 4, True), (64, 3, 8, False), (64, 3, 8, True)},
            clc_2x2,
        )
        # An odd count of N tiles (3) pairs no N tiles: no 2x2 seed.
        self.assertFalse(
            [
                seed
                for seed in _pair_seeds(_bound(torch.float32, 16384, 768, 768))
                if seed["tcgen05_cluster_n"] == 2
            ]
        )

    def test_tf32_one_wave_seeds_take_a_half_k_twin(self) -> None:
        # tf32 1024^3: a 64-deep stage of 4-byte operands is 48 KiB on the
        # one-CTA 128x64 tile, so its ring holds four of the sixteen k-blocks;
        # the twin stages the same bytes 32 deep in eight stages (the
        # deepest ring that fits there)
        # (``_one_wave_seed_configs``: 8.4 -> 7.9 us on GB300, cuBLAS 8.1),
        # and so do the 256x64 two-CTA cluster's seeds.
        bound = _bound(torch.float32, 1024, 1024, 1024)
        with _gb300():
            one_wave = [
                dict(seed.config)
                for seed in seeds._one_wave_seed_configs(bound.config_spec.tcgen05)
            ]
        rings = {
            (
                *seed["block_sizes"],
                seed["tcgen05_cluster_m"],
                seed["tcgen05_cluster_n"],
            ): seed["tcgen05_ab_stages"]
            for seed in one_wave
        }
        self.assertEqual(rings[(128, 64, 64, 1, 1)], 4)
        self.assertEqual(rings[(128, 64, 32, 1, 1)], 8)
        for cluster_n in (1, 2):
            deep = rings[(256, 64, 64, 2, cluster_n)]
            twin = rings[(256, 64, 32, 2, cluster_n)]
            self.assertGreaterEqual(twin, 2 * deep)
        # The search gets the twin as seeded: its repair keeps the K step and
        # the ring.
        spec = bound.config_spec
        twin_seed = next(
            seed for seed in one_wave if seed["block_sizes"] == [128, 64, 32]
        )
        with _gb300():
            fixed = helion.Config.from_dict(dict(twin_seed))
            spec.normalize(fixed, _fix_invalid=True)
            code = bound.to_code(fixed)
        self.assertEqual(fixed.config["block_sizes"], [128, 64, 32])
        self.assertEqual(fixed.config["tcgen05_ab_stages"], 8)
        self.assertIn("PipelineTmaUmma.create(num_stages=8", code)
        self.assertIn("'input_dtype': 'cutlass.TFloat32'", code)

    def test_tf32_pair_seeds_stay_within_the_k_block(self) -> None:
        # The pair seeds' K tile stages the 16-bit seeds' 128-deep step in
        # fp32 bytes, 64 elements, within the K block's bounds: a K block
        # bounded to 64 takes it whole, and one bounded to 128, above it,
        # keeps its own floor rather than losing every pair seed.
        for kernel, block_k in (("k64", 64), ("k128", 128)):
            bound = _bound(torch.float32, 16384, 3072, 768, kernel)
            self.assertEqual(_bk_choices(bound), (block_k,), kernel)
        # A K of one 64-deep step takes it whole, three stages deep (the bytes
        # of the 16-bit seeds' three 128-deep stages).
        bound = _bound(torch.float32, 16384, 3072, 64)
        self.assertEqual(_bk_choices(bound), (64,))
        rings = {
            (seed["block_sizes"][2], seed["tcgen05_ab_stages"])
            for seed in _pair_seeds(bound)
        }
        self.assertIn((64, 3), rings)

    def test_tf32_edge_seeds_take_the_64_deep_tile(self) -> None:
        # The edge + K-tail family (M and N ragged, a K tail): its 128-deep
        # seed would be a 256 KiB ring at the family's stages, the SIMT
        # fallback; the 64-deep tile is one the family admits.
        bound = _bound(torch.float32, 3000, 3000, 1000)
        self.assertEqual(_bk_choices(bound), (64,))
        pairs = _pair_seeds(bound)
        self.assertTrue(pairs)
        self.assertNotIn(128, {seed["block_sizes"][2] for seed in pairs})

    def test_16_bit_seeds_keep_their_k_tiles(self) -> None:
        bound = _bound(torch.bfloat16, 16384, 3072, 768)
        with _gb300():
            self.assertEqual(seeds.seed_block_k(bound.config_spec.tcgen05, 128), 128)
        self.assertEqual(_bk_choices(bound)[0], 128)
        # The 256-row CLC 2x2 seeds keep the 128-deep ring (no deep 256x256
        # CLC 2x2 twin; the M-paired 512x256 tile adds a bk=64 CLC fallback
        # seed of its own).
        self.assertFalse(
            [
                seed
                for seed in _pair_seeds(bound)
                if seed["block_sizes"][0] == 256
                and seed["tcgen05_cluster_n"] == 2
                and seed["tcgen05_persistence_model"] == "clc_persistent"
                and seed["block_sizes"][2] != 128
            ]
        )

    def test_tf32_tma_fallback_keeps_edge_lanes(self) -> None:
        # A 33-column edge needs a mask. A shifted first row of B prevents
        # TMA, as does an unaligned row stride where no copy of B replaces it,
        # so the fallback still needs the lanes that define the mask.
        x = torch.empty(65, 64, dtype=torch.float32)
        out = torch.empty(65, 33, dtype=torch.float32)
        with _gb300():
            for stride, offset in ((33, 0), (36, 1), (36, 0)):
                with self.subTest(stride=stride, offset=offset):
                    y = torch.empty(64, stride, dtype=torch.float32)
                    y = y[:, offset : offset + 33]
                    bound = _gemm._bind_isolated((x, y, out))
                    config = bound.config_spec.default_config()
                    if stride == 33:
                        self.assertTrue(config.config["tcgen05_prologue_precopy"])
                        self.assertIn("tcgen05.Field.ACCUMULATE", bound.to_code(config))
                        config = helion.Config(
                            block_sizes=config.block_sizes,
                            tcgen05_prologue_precopy=False,
                        )
                    code = bound.to_code(config)
                    if stride == 36 and offset == 0:
                        self.assertIn("tcgen05.Field.ACCUMULATE", code)
                    else:
                        self.assertIn("MmaUniversalOp", code)
                        for axis in (0, 1):
                            self.assertIn(f"for lane_{axis} in ", code)
                            self.assertIn(f"mask_{axis} = indices_{axis} <", code)

    def test_declined_tcgen05_fallback_preserves_reduction_launch_dims(self) -> None:
        """When a tcgen05-predicted config declines tcgen05 and falls back to
        universal lowering with a root reduction, the launcher must preserve
        the reduction thread axis instead of replacing it with root_static_dims."""

        @helion.kernel(backend="cute", static_shapes=True, dot_precision="tf32")
        def _fp32_mm_plus_f16_red(
            d: torch.Tensor, wt: torch.Tensor, part: torch.Tensor
        ) -> torch.Tensor:
            m, hd = d.size()
            _, n = wt.size()
            out = torch.empty([m, n], dtype=d.dtype, device=d.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(hd):
                    acc = torch.addmm(acc, d[tm, tk], wt[tk, tn])
                s = torch.sum(part[tm, :].to(torch.float32), dim=-1)
                out[tm, tn] = acc + s[:, None]
            return out

        with _gb300():
            bound = cpu_bind(
                _fp32_mm_plus_f16_red,
                (
                    torch.empty(256, 256, dtype=torch.float32),
                    torch.empty(256, 256, dtype=torch.float32).T,
                    torch.empty(256, 16, dtype=torch.float16),
                ),
            )
            nt_map = {0: 8, 1: 8, 2: 1, 3: 0}
            cfg = helion.Config(
                block_sizes=[128, 128, 64],
                reduction_loops=[None],
                num_threads=[
                    nt_map[sp.block_id] for sp in bound.config_spec.num_threads
                ],
            )
            src = bound.to_code(cfg)
        self.assertIn("warp_reduction_sum", src)
        self.assertIn("block=(16, 8, 8)", src)
