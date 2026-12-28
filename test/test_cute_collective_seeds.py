from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute import CuteCollectiveMatmulHeuristic
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.cute.collective_matmul import _is_direct_zero_seed
from helion._compiler.cute.collective_matmul import fact_admits_collective_site
from helion._compiler.cute.collective_matmul import has_collective_native_seed_candidate
from helion._compiler.cute.matmul_utils import cute_matmul_root_placements
from helion._testing import TestCase
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import default_cute_mma_support
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import patch_cute_mma_support
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.config_spec import KernelGridFact
from helion.autotuner.config_spec import MatmulFact
from helion.autotuner.config_spec import RootGridFact
import helion.language as hl

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from helion._compiler.compile_environment import CompileEnvironment
    from helion._compiler.device_ir import DeviceIR
    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _independent_matmuls(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    first = torch.empty((a.size(0), b.size(1)), device=a.device, dtype=a.dtype)
    second = torch.empty((c.size(0), d.size(1)), device=c.device, dtype=c.dtype)
    for row, column in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([row, column], dtype=torch.float32)
        for contraction in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[row, contraction] * 0.5, b[contraction, column])
        first[row, column] = acc.to(first.dtype)
    for row2, column2 in hl.tile([c.size(0), d.size(1)]):
        acc2 = hl.zeros([row2, column2], dtype=torch.float32)
        for contraction2 in hl.tile(c.size(1)):
            acc2 = torch.addmm(
                acc2, c[row2, contraction2] * 0.5, d[contraction2, column2]
            )
        second[row2, column2] = acc2.to(second.dtype)
    return first, second


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _with_bias(a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    out = torch.empty((a.size(0), b.size(1)), device=a.device, dtype=a.dtype)
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        out[i, j] = (acc + bias[j].float()).to(a.dtype)
    return out


@pytest.mark.parametrize("k", [16, 128])
def test_warp_seeds_beside_scalar_copy_tcgen05(k: int) -> None:
    a = torch.empty((67, k), dtype=torch.float16)
    bias = torch.empty((129,), dtype=a.dtype)
    with gb300_target(), forbid_cuda_work():
        for b in (
            torch.empty((k, 258), dtype=a.dtype)[:, ::2],
            torch.empty((129, k), dtype=a.dtype).T,
        ):
            bound = _with_bias._bind_isolated((a, b, bias))
            spec = bound.config_spec
            assert spec.tcgen05.search_enabled
            assert (
                spec.default_config().block_sizes[0]
                >= spec.tcgen05.tcgen05_min_search_m
            )
            seeds = [
                c for c in spec.compiler_seed_configs if c.get("cute_collective_mma")
            ]
            if b.stride(1) == 2:
                assert seeds
                gen = ConfigGeneration(spec)
                for _ in range(16):
                    draw = gen.unflatten(gen.random_flat())
                    assert not any(draw.get("num_threads") or ())
                    assert not draw.get("cute_collective_mma")
                sample = gen.unflatten(gen.flatten(seeds[0]))
                assert "cute.gemm(collective_mma," in bound.to_code(sample)
                native = helion.Config(block_sizes=sample.block_sizes)
                repaired = gen.unflatten(gen.flatten(native))
                assert repaired.block_sizes[0] >= spec.tcgen05.tcgen05_min_search_m
            else:
                assert not seeds


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shared_blocks(
    a: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    bias: torch.Tensor,
    conditional: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    y = torch.empty((256, 256), device=a.device, dtype=a.dtype)
    z = torch.empty_like(y)
    m = hl.register_block_size(256)
    n = hl.register_block_size(256)
    k = hl.register_block_size(512)
    for i, j in hl.tile([256, 256], block_size=[m, n]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for r in hl.tile(512, block_size=k):
            acc = torch.addmm(acc, a[i, r], left[r, j])
        y[i, j] = (acc + bias[j].float()).to(a.dtype)
    for i, j in hl.tile([256, 256], block_size=[m, n]):
        acc2 = hl.zeros([i, j], dtype=torch.float32)
        if conditional:
            if j.begin == 0:
                for r in hl.tile(512, block_size=k):
                    acc2 = torch.addmm(acc2, a[i, r], right[r, j])
        else:
            for r in hl.tile(512, block_size=k):
                acc2 = torch.addmm(acc2, a[i, r], right[r, j])
        z[i, j] = (acc2 + bias[j].float()).to(a.dtype)
    return y, z


def test_collectives_on_roots_sharing_registered_blocks() -> None:
    a = torch.empty((256, 512), dtype=torch.float16)
    b = torch.empty((512, 1024), dtype=a.dtype)[:, ::2]
    bias = torch.empty(256, dtype=a.dtype)
    with gb300_target(), forbid_cuda_work():
        args = (a, b[:, :256], b[:, 256:], bias)
        bound = _shared_blocks._bind_isolated((*args, False))
        spec = bound.config_spec
        gen = ConfigGeneration(spec)
        sample = next(
            c for c in spec.compiler_seed_configs if c.get("cute_collective_mma")
        )
        code = bound.to_code(gen.unflatten(gen.flatten(sample)))
        assert code.count("cute.gemm(collective") == 2

        # The second loop has identical block ids, extents and dtypes.
        # The first loop's proof cannot justify an MMA under a branch.
        guarded = _shared_blocks._bind_isolated((*args, True))
        assert guarded.host_function is not None
        spec = guarded.config_spec
        grid, dots = spec.kernel_grid_fact, spec.kernel_matmul_fact
        assert grid is not None and dots is not None
        first, second = dots.matmuls
        assert first.fact == second.fact
        with guarded.env:
            for dot, expected in ((first, True), (second, False)):
                assert dot.fact.k_block_id is not None
                assert (
                    fact_admits_collective_site(
                        guarded.env,
                        guarded.host_function.device_ir,
                        dot.fact,
                        root=grid.group_for_graph(dot.site.graph_id),
                        k_block_id=dot.fact.k_block_id,
                        k_factor=1,
                        graph_id=dot.site.graph_id,
                    )
                    == expected
                )


def test_collective_seed_alignment_only_widens_the_unaligned_search() -> None:
    a = torch.empty((67, 128), dtype=torch.float16)
    b = torch.empty((128, 136), dtype=a.dtype)
    bias = torch.empty((129,), dtype=a.dtype)
    with gb300_target(), forbid_cuda_work():
        args = [(a, w, bias) for w in (b[:, :129], b[:, 1:130])]
        kernel = helion.kernel(_with_bias.fn, backend="cute", static_shapes=True)
        bounds = [kernel.bind(arg) for arg in args]
        aligned, shifted = (bound.config_spec for bound in bounds)
        assert "num_threads" not in aligned._flat_fields()
        assert "cute_collective_mma" not in aligned._flat_fields()
        assert not any(
            c.get("cute_collective_mma") for c in aligned.compiler_seed_configs
        )
        assert "num_threads" in shifted._flat_fields()
        warp = next(
            c for c in shifted.compiler_seed_configs if c.get("cute_collective_mma")
        )
        assert "cute.gemm(" in bounds[0].to_code(warp)
        assert "cute.gemm(" in bounds[1].to_code(aligned.default_config())

        _check_both_anchor_orders(kernel, args)


def _product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty((a.size(0), b.size(1)), device=a.device, dtype=a.dtype)
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        out[i, j] = acc
    return out


@pytest.mark.parametrize("precision", ("tf32", "ieee"))
def test_tf32_rows_off_a_tma_boundary_reach_an_mma(precision: str) -> None:
    """A row of 154 fp32 values has 616 bytes, so TMA cannot read the rows of b."""
    kernel = helion.kernel(
        _product, backend="cute", static_shapes=True, dot_precision=precision
    )
    support = default_cute_mma_support(tcgen05_tf32=True)
    with gb300_target(), forbid_cuda_work(), patch_cute_mma_support(support):
        for n, reads in ((152, False), (154, precision == "tf32")):
            args = torch.empty((768, 320)), torch.empty((320, n))
            bound = kernel._bind_isolated(args)
            seeds = [
                config
                for config in bound.config_spec.compiler_seed_configs
                if config.get("cute_collective_mma")
            ]
            assert bool(seeds) == reads
            for config in seeds[:4]:
                code = bound.to_code(config)
                assert "cute.gemm(collective" in code
                assert "cutlass.TFloat32" in code


@pytest.mark.parametrize("n", [2, 8])
def test_narrow_unaligned_weight_admits_a_k_threaded_dot(n: int) -> None:
    a = torch.empty((67, 1024), dtype=torch.float16)
    b = torch.empty((1024, 16), dtype=a.dtype)
    bias = torch.empty((n,), dtype=a.dtype)
    with gb300_target(), forbid_cuda_work():
        args = [(a, w, bias) for w in (b[:, :n], b[:, : 2 * n : 2])]
        kernel = helion.kernel(_with_bias.fn, backend="cute", static_shapes=True)
        aligned, shifted = (kernel.bind(arg) for arg in args)
        assert "num_threads" not in aligned.config_spec._flat_fields()
        spec = shifted.config_spec
        assert spec.default_config().block_sizes == [64, n, 16]
        assert spec.normalized_config(
            helion.Config(block_sizes=[16, n, 32])
        ).block_sizes == [64, n, 32]

        gen = ConfigGeneration(spec)
        seeds = [c for c in spec.compiler_seed_configs if c.get("num_threads")]
        for seed, width in zip(seeds, (8, 16), strict=True):
            sample = gen.unflatten(gen.flatten(seed))
            assert sample.block_sizes == [1, n, 1024]
            assert sample.num_threads == [0, 0, 1024 // width]
            assert sample.get("cute_vector_widths") == [1, 1, width]
            assert "_cute_grouped_reduce_shared" in shifted.to_code(sample)
        # Every family sees the same K range. Only M and N are repaired
        # for a config without K threads.
        assert spec.normalized_config(
            helion.Config(block_sizes=[1, n, 1024])
        ).block_sizes == [64, n, 1024]
        for layout in ((0, 0, 128), [[0, 0], [128]]):
            authored = helion.Config.from_dict(
                {"block_sizes": [1, n, 1024], "num_threads": layout}
            )
            assert spec.normalized_config(authored).block_sizes == [1, n, 1024]
        _check_both_anchor_orders(kernel, args)


def _check_both_anchor_orders(
    kernel: Kernel[torch.Tensor],
    args: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> None:
    class ReachedSearch(Exception):
        pass

    # Only the anchor needs its flat search fields. Exercise both
    # anchor orders without running a benchmark on a CPU tensor.
    for order in ((0, 1), (1, 0)):
        with (
            patch(
                "helion.runtime.kernel._canonicalize_multi_shape_device",
                return_value=torch.device("cuda", 0),
            ),
            patch("helion.runtime.kernel._current_device_index", return_value=0),
            patch(
                "helion.runtime.kernel.target_device_capability",
                return_value=(10, 3),
            ),
            patch.object(CuteBackend, "autotune", side_effect=ReachedSearch),
            pytest.raises(ReachedSearch),
        ):
            kernel.autotune_multi([args[i] for i in order])


def _admitted_inputs() -> tuple[torch.Tensor, ...]:
    return tuple(
        torch.empty(shape, dtype=torch.float16)
        for shape in ((128, 256), (256, 64), (96, 64), (64, 256))
    )


def test_independent_contractions_receive_complete_collective_seeds() -> None:
    bound = cpu_bind(_independent_matmuls, _admitted_inputs())
    assert bound.host_function is not None
    with bound.env:
        seeds = CuteCollectiveMatmulHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    assert seeds
    assert bound.to_code(seeds[0]).count("cute.gemm(") == 2
    assert "input_tensor_metadata" in bound.env.compiler_fact_specialization_facts
    spec = bound.config_spec
    assert len(spec.matmul_facts) == 2
    for seed in seeds:
        assert len(seed.block_sizes) == len(spec.block_sizes) == 6
        assert len(seed.num_threads) == len(spec.num_threads)
        widths = seed["cute_vector_widths"]
        assert isinstance(widths, list)
        assert len(widths) == len(spec.cute_vector_widths)
        assert seed["cute_collective_mma"]
        for fact in spec.matmul_facts:
            n = fact.n_block_id
            m = fact.m_block_id
            k = fact.k_block_id
            assert m is not None and n is not None and k is not None
            bn = spec.block_sizes.config_get(seed.block_sizes, n)
            assert bn is not None
            assert spec.num_threads.config_get(seed.num_threads, m) == 128 // bn
            assert spec.num_threads.config_get(seed.num_threads, n) == bn
            assert spec.num_threads.config_get(seed.num_threads, k) == 1


def test_incomplete_attribution_does_not_seed_independent_roots() -> None:
    # Attribution is a correctness fact; a same-length list of unpaired dots
    # must never be guessed to correspond to root grids in source order.
    env = SimpleNamespace(
        config_spec=SimpleNamespace(
            matmul_facts=[object(), object()],
            kernel_matmul_fact=SimpleNamespace(attribution_complete=False),
            kernel_grid_fact=object(),
        )
    )
    ir = SimpleNamespace(grid_block_ids=[[0, 1], [3, 4]])
    assert (
        CuteCollectiveMatmulHeuristic._axes(
            cast("CompileEnvironment", env), cast("DeviceIR", ir)
        )
        == ()
    )


def _placement_env() -> CompileEnvironment:
    first = MatmulFact(2, 2, 0, 1, 2, 128, 64, 256, torch.float16, torch.float16)
    second = MatmulFact(2, 2, 3, 4, 5, 96, 256, 64, torch.float16, torch.float16)
    # Reverse the resolved list: placement must follow graph attribution.
    return cast(
        "CompileEnvironment",
        SimpleNamespace(
            config_spec=SimpleNamespace(
                matmul_facts=[first, second],
                kernel_matmul_fact=SimpleNamespace(
                    attribution_complete=True,
                    matmuls=(
                        SimpleNamespace(fact=second, site=SimpleNamespace(graph_id=20)),
                        SimpleNamespace(fact=first, site=SimpleNamespace(graph_id=10)),
                    ),
                ),
                kernel_grid_fact=KernelGridFact(
                    (RootGridFact(1, (0, 1)), RootGridFact(2, (3, 4))),
                    ((10, 1), (20, 2)),
                ),
            )
        ),
    )


@pytest.mark.parametrize("active", [[[0, 1], [3, 4]], [[0, 1]], [[3, 4]]])
def test_matmul_placement_uses_graph_attribution_and_active_roots(
    active: list[list[int]],
) -> None:
    env = _placement_env()
    ir = cast("DeviceIR", SimpleNamespace(grid_block_ids=active))
    placed = cute_matmul_root_placements(env, ir)
    assert len(placed) == len(active)
    for fact, root in placed:
        assert list(root) in active
        assert root == (fact.m_block_id, fact.n_block_id)


@pytest.mark.parametrize("unknown", ["graph", "active_root"])
def test_matmul_placement_rejects_missing_attribution(unknown: str) -> None:
    env = _placement_env()
    if unknown == "graph":
        env.config_spec.kernel_grid_fact = KernelGridFact(
            (RootGridFact(1, (0, 1)), RootGridFact(2, (3, 4))), ((10, 1),)
        )
        active = [[0, 1], [3, 4]]
    else:
        active = [[0, 1], [6, 7]]
    ir = cast("DeviceIR", SimpleNamespace(grid_block_ids=active))
    assert cute_matmul_root_placements(env, ir) == ()


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _serial_state_recurrence(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    bh, n, _c, d = k.shape
    dv = v.size(3)
    h_all = torch.empty((bh, n, d, dv), dtype=k.dtype, device=k.device)
    for tile_bh, tile_d, tile_dv in hl.tile([bh, d, dv], block_size=[1, None, None]):
        idx = tile_bh.id
        h_acc = hl.zeros([tile_d, tile_dv], dtype=torch.float32)
        for i in hl.grid(n):
            h_all[idx, i, tile_d, tile_dv] = h_acc.to(h_all.dtype)
            h_acc = hl.dot(
                k[idx, i, :, tile_d].transpose(-2, -1), v[idx, i, :, tile_dv], acc=h_acc
            )
    return h_all


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _serial_fresh_zero(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    bh, n, _c, d = k.shape
    dv = v.size(3)
    h_all = torch.empty((bh, n, d, dv), dtype=k.dtype, device=k.device)
    for tile_bh, tile_d, tile_dv in hl.tile([bh, d, dv], block_size=[1, None, None]):
        idx = tile_bh.id
        for i in hl.grid(n):
            h_acc = hl.zeros([tile_d, tile_dv], dtype=torch.float32)
            h_acc = hl.dot(
                k[idx, i, :, tile_d].transpose(-2, -1), v[idx, i, :, tile_dv], acc=h_acc
            )
            h_all[idx, i, tile_d, tile_dv] = h_acc.to(h_all.dtype)
    return h_all


def _state_inputs() -> tuple[torch.Tensor, ...]:
    return tuple(torch.empty((4, 8, 64, 64), dtype=torch.bfloat16) for _ in range(2))


def _assert_geometry_without_seeds(bound: BoundKernel) -> None:
    # Only the seeds are withheld. The geometry still exposes the
    # proven-bounds knob and registers the stride facts, so an explicit
    # (or previously autotuned) config keeps normalizing and compiling.
    spec = bound.config_spec
    assert not any(
        seed.get("cute_collective_mma", False) for seed in spec.compiler_seed_configs
    )
    assert spec.cute_proven_bounds_enabled
    assert "input_tensor_metadata" in bound.env.compiler_fact_specialization_facts
    default = spec.default_config()
    assert default["cute_proven_bounds"] is False
    explicit = helion.Config.from_dict(
        default.config | {"cute_proven_bounds": False, "cute_collective_mma": True}
    )
    assert "cute.gemm(" not in bound.to_code(explicit)


def test_serial_loop_carried_accumulator_receives_no_collective_seeds() -> None:
    # The full-slice K contraction accumulates the chunk loop's carry, so only
    # the first chunk starts from the captured zero. The lowering refuses such
    # a site under every config, so the heuristic must not seed the kernel.
    bound = cpu_bind(_serial_state_recurrence, _state_inputs())
    assert bound.host_function is not None
    ir = bound.host_function.device_ir
    (fact,) = bound.config_spec.matmul_facts
    assert fact.k_block_id is not None
    assert bound.env.block_sizes[fact.k_block_id].reduction
    with bound.env:
        (node,) = [
            node
            for graph in ir.graphs
            for node in graph.graph.nodes
            if node.target is hl.dot
        ]
        acc = node.args[2]
        assert isinstance(acc, torch.fx.Node)
        assert not _is_direct_zero_seed(ir.graphs, node, acc, fact.k_block_id)
        assert has_collective_native_seed_candidate(bound.env, ir)
        assert CuteCollectiveMatmulHeuristic._axes(bound.env, ir)
        assert CuteCollectiveMatmulHeuristic.get_seed_configs(bound.env, ir) == []
    _assert_geometry_without_seeds(bound)


def test_serial_loop_indexed_operands_receive_no_collective_seeds() -> None:
    # A zero created in every chunk passes the seed proof, but the operands
    # index the chunk loop's coordinate, which no scalar recipe can replay.
    bound = cpu_bind(_serial_fresh_zero, _state_inputs())
    assert bound.host_function is not None
    ir = bound.host_function.device_ir
    with bound.env:
        assert not has_collective_native_seed_candidate(bound.env, ir)
        assert CuteCollectiveMatmulHeuristic._axes(bound.env, ir)
        assert CuteCollectiveMatmulHeuristic.get_seed_configs(bound.env, ir) == []
    _assert_geometry_without_seeds(bound)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _branch_around_reduction(
    a: torch.Tensor, b: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros((a.size(0), b.size(1)), device=a.device, dtype=a.dtype)
    for row, col in hl.tile([a.size(0), b.size(1)]):
        if flag[0] > 0:
            acc = hl.zeros([row, col], dtype=torch.float32)
            for kk in hl.tile(a.size(1)):
                acc = torch.addmm(acc, a[row, kk] * 0.5, b[kk, col])
            out[row, col] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _block_size_scaled_operand(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty((4, a.size(0), b.size(1)), device=a.device, dtype=a.dtype)
    for row, col in hl.tile([a.size(0), b.size(1)]):
        for rep in hl.tile(4, block_size=1):
            acc = hl.zeros([row, col], dtype=torch.float32)
            for kk in hl.tile(a.size(1)):
                acc = torch.addmm(acc, a[row, kk] * rep.block_size, b[kk, col])
            out[rep.begin, row, col] = acc.to(out.dtype)
    return out


def test_branch_between_grid_rows_and_reduction_receives_no_collective_seeds() -> None:
    # The predicate is scalar, but the row lane of a grid M wraps the whole
    # root body, so the branch sits inside the row/reduction region the
    # lowering refuses under every config.
    inputs = (
        torch.empty((256, 256), dtype=torch.float16),
        torch.empty((256, 256), dtype=torch.float16),
        torch.empty((1,), dtype=torch.float32),
    )
    bound = cpu_bind(_branch_around_reduction, inputs)
    assert bound.host_function is not None
    ir = bound.host_function.device_ir
    with bound.env:
        assert CuteCollectiveMatmulHeuristic._axes(bound.env, ir)
        assert CuteCollectiveMatmulHeuristic.get_seed_configs(bound.env, ir) == []
    _assert_geometry_without_seeds(bound)


def test_enclosing_loop_block_size_keeps_collective_seeds() -> None:
    # The enclosing loop's block size is replayed as a constant; only its
    # position (grid index, tile begin, or the tile as a load coordinate)
    # would deny the operands a scalar recipe.
    inputs = tuple(torch.empty((256, 256), dtype=torch.float16) for _ in range(2))
    bound = cpu_bind(_block_size_scaled_operand, inputs)
    assert bound.host_function is not None
    with bound.env:
        seeds = CuteCollectiveMatmulHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    assert seeds
    assert bound.to_code(seeds[0]).count("cute.gemm(") == 1


class TestCollectiveSeedCodegen(TestCase):
    def test_admitted_contractions_keep_their_seeds_and_code(self) -> None:
        # The structural seed filter must leave an admitted kernel untouched:
        # pin the seed count and the first seed's generated code.
        bound = cpu_bind(_independent_matmuls, _admitted_inputs())
        assert bound.host_function is not None
        with bound.env:
            seeds = CuteCollectiveMatmulHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        self.assertEqual(len(seeds), 112)
        code = bound.to_code(seeds[0], output_origin_lines=False)
        self.assertEqual(code.count("cute.gemm("), 2)
        self.assertExpectedJournal(code)
