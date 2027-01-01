from __future__ import annotations

import ast
import unittest

import pytest
import torch

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import _get_backend
from helion._testing import code_and_output
from helion._testing import is_cuda
from helion._testing import is_rocm
from helion._testing import onlyBackends
from helion._testing import onlyOn
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfNotTriton
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessTensorDescriptor
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl


def _generated_function(code: str, name: str) -> ast.FunctionDef | None:
    """Return one generated top-level function without matching its signature."""
    return next(
        (
            node
            for node in ast.parse(code).body
            if isinstance(node, ast.FunctionDef) and node.name == name
        ),
        None,
    )


@helion.kernel(autotune_effort="none")
def tile_dependency_info_across_barrier(x: torch.Tensor) -> torch.Tensor:
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        tmp[tile] = x[tile] + 1
    hl.barrier()
    for tile in hl.tile(x.size(0)):
        out[tile] = tmp[tile] * 2
    return out


@helion.kernel(autotune_effort="none")
def implicit_tile_dependency_chain(x: torch.Tensor) -> torch.Tensor:
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        tmp[tile] = x[tile] + 1
    for tile in hl.tile(x.size(0)):
        out[tile] = tmp[tile] * 2
    return out


@helion.kernel(autotune_effort="none")
def single_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + 1
    return out


@helion.kernel(autotune_effort="none")
def independent_loops(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out0 = torch.empty_like(x)
    out1 = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out0[tile] = x[tile] + 1
    for tile in hl.tile(x.size(0)):
        out1[tile] = x[tile] * 2
    return out0, out1


dynamic_implicit_tile_dependency_chain = helion.kernel(
    static_shapes=False,
    autotune_effort="none",
    triton_do_not_specialize=True,
)(implicit_tile_dependency_chain.fn)


@helion.kernel(
    static_shapes=False,
    autotune_effort="none",
    triton_do_not_specialize=True,
)
def dynamic_exact_tile_dependency_chain(x: torch.Tensor) -> torch.Tensor:
    """Keep scratch layout static while the scheduled task domain varies."""
    tmp = torch.empty((8192,), dtype=x.dtype, device=x.device)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        tmp[tile] = x[tile] + 1
    for tile in hl.tile(x.size(0)):
        out[tile] = tmp[tile] * 2
    return out


@helion.kernel(
    static_shapes=False,
    autotune_effort="none",
    triton_do_not_specialize=True,
)
def fixed_capacity_runtime_metadata_chain(
    x: torch.Tensor,
    runtime_metadata: torch.Tensor,
) -> torch.Tensor:
    """Specialize physical capacity while leaving metadata values runtime."""
    capacity = hl.specialize(x.size(0))
    hl.specialize(x.stride(0))
    hl.specialize(runtime_metadata.size(0))
    hl.specialize(runtime_metadata.stride(0))
    torch._check(runtime_metadata.size(0) == capacity)
    tmp = torch.empty((capacity,), dtype=x.dtype, device=x.device)
    out = torch.empty_like(x)
    for tile in hl.tile(capacity):
        tmp[tile] = x[tile] + runtime_metadata[tile]
    for tile in hl.tile(capacity):
        out[tile] = tmp[tile] * 2
    return out


@helion.kernel(autotune_effort="none")
def implicit_atomic_dependency(x: torch.Tensor) -> torch.Tensor:
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        hl.atomic_xchg(tmp, [tile], x[tile])
    for tile in hl.tile(x.size(0)):
        out[tile] = tmp[tile] + 1
    return out


@helion.kernel(
    autotune_effort="none",
)
def invalid_cross_root_value(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for source_tile in hl.tile(x.size(0)):
        carry = x[source_tile] + 1
    for output_tile in hl.tile(x.size(0)):
        out[output_tile] = carry  # pyrefly: ignore [unbound-name]
    return out


@helion.kernel(
    autotune_effort="none",
)
def implicit_tile_dependency_fanout(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    tmp = torch.empty_like(x)
    out0 = torch.empty_like(x)
    out1 = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        tmp[tile] = x[tile] + 1
    for tile in hl.tile(x.size(0)):
        out0[tile] = tmp[tile] * 2
    for tile in hl.tile(x.size(0)):
        out1[tile] = tmp[tile] * 3
    return out0, out1


@helion.kernel(
    autotune_effort="none",
)
def implicit_tile_dependency_three_stage(x: torch.Tensor) -> torch.Tensor:
    tmp0 = torch.empty_like(x)
    tmp1 = torch.empty_like(x)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        tmp0[tile] = x[tile] + 1
    for tile in hl.tile(x.size(0)):
        tmp1[tile] = tmp0[tile] * 2
    for tile in hl.tile(x.size(0)):
        out[tile] = tmp1[tile] - 3
    return out


@helion.kernel(
    autotune_effort="none",
)
def implicit_tile_dependency_matmul_chain(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    _, p = c.size()
    tmp = torch.empty([m, n], device=a.device, dtype=a.dtype)
    out = torch.empty([m, p], device=a.device, dtype=a.dtype)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        tmp[tile_m, tile_n] = acc
    for tile_m, tile_p in hl.tile([m, p]):
        acc = hl.zeros([tile_m, tile_p], dtype=torch.float32)
        for tile_reduce_n in hl.tile(n):
            acc = torch.addmm(
                acc,
                tmp[tile_m, tile_reduce_n],
                c[tile_reduce_n, tile_p],
            )
        out[tile_m, tile_p] = acc
    return out


@helion.kernel(autotune_effort="none")
def grouped_store_flat_dense_load(x: torch.Tensor) -> torch.Tensor:
    """Read grouped producer tiles through a flattened contiguous view."""
    tmp = torch.empty_like(x)
    flat = tmp.view(2, 16)
    out = torch.empty((2, 4), dtype=x.dtype, device=x.device)
    producer_groups = hl.register_block_size(2, 2)
    consumer_groups = hl.register_block_size(4, 4)
    for slot, group in hl.tile([2, 8], block_size=[1, producer_groups]):
        tmp[slot, group, :] = x[slot, group, :] + 1
    for slot, column in hl.tile([2, 4], block_size=[1, 1]):
        accumulator = hl.zeros([slot, column], dtype=torch.float32)
        for reduce_group in hl.tile(8, block_size=consumer_groups):
            index = reduce_group.begin * 2 + hl.arange(consumer_groups * 2)
            accumulator += torch.sum(flat[slot.begin, index])
        out[slot, column] = accumulator
    return out


class TestTileDependencyAnalysis(TestCase):
    def test_tile_dependency_schedule_has_no_separate_public_object(self) -> None:
        self.assertFalse(hasattr(helion, "TileDependencySchedule"))
        self.assertNotIn("cross_loop_num_workers", helion.Config())

    @skipIfRefEager("compiled HostFunction metadata is unavailable in ref eager mode")
    def test_source_barrier_remains_distinct_from_implicit_lowering(self) -> None:
        x = torch.empty(8, device=DEVICE)
        bound = tile_dependency_info_across_barrier.bind((x,))
        host_function = bound.host_function
        assert host_function is not None
        dependency_graph = host_function.device_ir.tile_dependency_graph
        assert dependency_graph is not None
        self.assertTrue(dependency_graph.accesses)
        self.assertEqual(dependency_graph.edges, ())
        self.assertEqual(
            tuple(host_function.device_ir.phase_for_root(root) for root in range(2)),
            (0, 1),
        )
        self.assertEqual(
            host_function.device_ir.implicit_dependency_starts, frozenset()
        )
        self.assertNotIn("cross_loop_pipeline", bound.config_spec._flat_fields())

    @skipIfRefEager("compiled HostFunction metadata is unavailable in ref eager mode")
    def test_regular_kernels_do_not_expose_cross_loop_pipeline(self) -> None:
        x = torch.empty(8, device=DEVICE)
        for kernel in (single_loop, independent_loops):
            bound = kernel.bind((x,))
            self.assertNotIn(
                "cross_loop_pipeline",
                bound.config_spec._flat_fields(),
            )

    @skipIfRefEager("compiler validation is unavailable in ref eager mode")
    def test_cross_root_device_values_are_rejected(self) -> None:
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        with pytest.raises(
            exc.CrossRootDeviceValue,
            match="cannot be carried between top-level loops",
        ):
            invalid_cross_root_value.bind((x,))

    @skipIfRefEager("Loop dependency checks are not performed in ref eager mode")
    def test_top_level_statement_between_loops_is_rejected(self) -> None:
        @helion.kernel
        def kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(x.size()):
                x[tile] += x[tile]

            x.sum()

            for tile in hl.tile(y.size()):
                y[tile] += y[tile]

            return x + y

        x = torch.randn(4, device=DEVICE)
        y = torch.randn(4, device=DEVICE)

        with pytest.raises(
            expected_exception=exc.TopLevelStatementBetweenLoops,
            match="Statements cannot appear between top level loops.",
        ):
            kernel.bind((x, y))

    @skipIfRefEager("Loop dependency checks are not performed in ref eager mode")
    def test_implicit_dependency_lowering_is_rejected_when_unsupported(self) -> None:
        backend = _get_backend()
        if backend == "pallas":
            # Consecutive root grids run in separate launches. The
            # second grid must see the first one's completed writes.
            x = torch.arange(8, device=DEVICE, dtype=torch.float32)
            torch.testing.assert_close(implicit_tile_dependency_chain(x), (x + 1) * 2)
            return
        if (backend in ("triton", "cute") and is_cuda()) or (
            backend == "triton" and is_rocm()
        ):
            self.skipTest("implicit dependency lowering is supported")

        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        with pytest.raises(
            exc.LoopDependencyError,
            match="Loop dependency detected: 'tmp' was written in a previous loop.",
        ):
            implicit_tile_dependency_chain.bind((x,))


@onlyBackends(["triton", "cute"])
@skipIfTileIR("implicit tile-dependency lowering is unavailable on TileIR")
@onlyOn(["cuda", "rocm"])
@skipIfRefEager("tile-dependency lowering is unavailable in ref eager mode")
class TestTileDependencyBarrierLowering(TestCase):
    def assertGridBarrier(self, code: str) -> None:
        if _get_backend() == "cute":
            self.assertIn("_cute_grid_barrier(", code)
        else:
            self.assertIn("triton_helpers.x_grid_barrier(", code)
            self.assertIn("launch_cooperative_grid=True", code)
            self.assertNotIn("_minimum_resident_programs=", code)

    def test_implicit_dependency_exposes_cross_loop_pipeline(self) -> None:
        x = torch.empty(8, device=DEVICE)
        bound = implicit_tile_dependency_chain.bind((x,))
        fragment = bound.config_spec._flat_fields()["cross_loop_pipeline"]
        self.assertIsInstance(fragment, EnumFragment)
        assert isinstance(fragment, EnumFragment)
        # The dynamic pipeline is NVIDIA-only Triton codegen (PTX token
        # waits); ROCm Triton lowers the static pipeline's counter waits to
        # portable acquire-atomic polls; CuTe lowers only the grid barrier.
        if _get_backend() == "cute":
            choices = ("barrier",)
        elif is_rocm():
            choices = ("barrier", "static")
        else:
            choices = ("barrier", "static", "dynamic")
        self.assertEqual(fragment.choices, choices)
        self.assertEqual(
            bound.config_spec.default_config()["cross_loop_pipeline"],
            "barrier",
        )
        rejected = "static" if _get_backend() == "cute" else "dynamic"
        if _get_backend() == "cute" or is_rocm():
            with self.assertRaisesRegex(exc.InvalidConfig, rf"got '{rejected}'"):
                bound.to_code(
                    helion.Config(
                        block_sizes=[8, 8],
                        pid_type="persistent_blocked",
                        cross_loop_pipeline=rejected,
                    )
                )

    def test_implicit_dependency_defaults_to_grid_barrier(self) -> None:
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        code, output = code_and_output(
            implicit_tile_dependency_chain,
            (x,),
            block_sizes=[8, 8],
            pid_type="persistent_blocked",
        )
        torch.testing.assert_close(output, (x + 1) * 2)
        self.assertGridBarrier(code)

    def test_atomic_dependency_defaults_to_grid_barrier(self) -> None:
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        code, output = code_and_output(
            implicit_atomic_dependency,
            (x,),
            block_sizes=[8, 8],
            pid_type="persistent_blocked",
        )
        torch.testing.assert_close(output, x + 1)
        self.assertGridBarrier(code)

    def test_dynamic_shape_defaults_to_grid_barrier(self) -> None:
        x = torch.arange(65, device=DEVICE, dtype=torch.float32)
        bound = dynamic_implicit_tile_dependency_chain.bind((x,))
        host_function = bound.host_function
        assert host_function is not None
        dependency_graph = host_function.device_ir.tile_dependency_graph
        assert dependency_graph is not None
        self.assertTrue(dependency_graph.accesses)
        self.assertTrue(
            all(
                access.layout_is_symbolically_exact
                for access in dependency_graph.accesses
            )
        )
        code, output = code_and_output(
            dynamic_implicit_tile_dependency_chain,
            (x,),
            block_sizes=[16, 32],
            pid_type="persistent_blocked",
            num_warps=1,
        )
        torch.testing.assert_close(output, (x + 1) * 2)
        self.assertGridBarrier(code)

    def test_matmul_chain_defaults_to_grid_barrier(self) -> None:
        a = torch.arange(256, device=DEVICE, dtype=torch.float32).reshape(16, 16)
        b = torch.eye(16, device=DEVICE)
        c = torch.eye(16, device=DEVICE)
        code, output = code_and_output(
            implicit_tile_dependency_matmul_chain,
            (a, b, c),
            block_sizes=[16, 16, 16, 16, 16, 16],
            pid_type="persistent_blocked",
            num_warps=4,
        )
        torch.testing.assert_close(output, a, atol=0, rtol=0)
        self.assertGridBarrier(code)

    def test_fixed_capacity_specialization_reuses_existing_buckets(self) -> None:
        fixed_capacity_runtime_metadata_chain.reset()
        self.addCleanup(fixed_capacity_runtime_metadata_chain.reset)
        first_x = torch.arange(65, device=DEVICE, dtype=torch.float32)
        first_metadata = torch.zeros_like(first_x)
        first = fixed_capacity_runtime_metadata_chain.bind((first_x, first_metadata))

        same_capacity = fixed_capacity_runtime_metadata_chain.bind(
            (torch.ones_like(first_x), torch.ones_like(first_metadata))
        )
        self.assertIs(first, same_capacity)

        second_x = torch.arange(97, device=DEVICE, dtype=torch.float32)
        second_capacity = fixed_capacity_runtime_metadata_chain.bind(
            (second_x, torch.zeros_like(second_x))
        )
        self.assertIsNot(first, second_capacity)

        strided_storage = torch.arange(130, device=DEVICE, dtype=torch.float32)
        strided_x = strided_storage[::2]
        strided_metadata = torch.zeros_like(strided_storage)[::2]
        different_stride = fixed_capacity_runtime_metadata_chain.bind(
            (strided_x, strided_metadata)
        )
        self.assertIsNot(first, different_stride)
        self.assertNotIn(
            first, fixed_capacity_runtime_metadata_chain._bound_kernels.values()
        )
        self.assertNotIn(
            second_capacity,
            fixed_capacity_runtime_metadata_chain._bound_kernels.values(),
        )
        # The strided layout discovers another guard and invalidates bindings
        # created before that schema was complete. Repopulate each bucket once,
        # then check value-independent reuse under the final guard schema.
        buckets = (
            (first_x, first_metadata),
            (second_x, torch.zeros_like(second_x)),
            (strided_x, strided_metadata),
        )
        bounds = [fixed_capacity_runtime_metadata_chain.bind(args) for args in buckets]
        self.assertEqual(len({id(bound) for bound in bounds}), len(buckets))
        self.assertIsNot(bounds[0], first)
        self.assertIsNot(bounds[1], second_capacity)
        first = bounds[0]
        self.assertIs(
            first,
            fixed_capacity_runtime_metadata_chain.bind(
                (torch.full_like(first_x, 2), torch.full_like(first_metadata, 3))
            ),
        )
        for bound, args in zip(bounds, buckets, strict=True):
            self.assertIs(bound, fixed_capacity_runtime_metadata_chain.bind(args))


@skipIfNotTriton("static/dynamic cross-loop pipelines are Triton-only codegen")
@skipIfNotCUDA()
@skipIfRefEager("tile-dependency lowering is unavailable in ref eager mode")
class TestTritonTileDependencyLowering(TestCase):
    def test_flat_dense_load_preserves_grouped_readiness(self) -> None:
        x = torch.arange(32, device=DEVICE, dtype=torch.float32).reshape(2, 8, 2)
        code, output = code_and_output(
            grouped_store_flat_dense_load,
            (x,),
            block_sizes=[2, 4],
            pid_type="persistent_blocked",
            cross_loop_pipeline="dynamic",
            num_sm_multiplier=1,
            num_warps=1,
        )
        torch.testing.assert_close(
            output,
            (x + 1).sum(dim=(1, 2), keepdim=True).expand(2, 1, 4).reshape(2, 4),
        )
        self.assertIn("tile_dependency_nested_loop_wait", code)
        self.assertNotIn("tile_dependency_root_barrier_wait", code)

    def test_implicit_dependency_static_pipeline(self) -> None:
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        code, output = code_and_output(
            implicit_tile_dependency_chain,
            (x,),
            block_sizes=[8, 8],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
        )
        torch.testing.assert_close(output, (x + 1) * 2)
        self.assertIn("tile_dependency_root_barrier_wait", code)
        self.assertNotIn("triton_helpers.x_grid_barrier(", code)
        self.assertIn("_minimum_resident_programs=", code)

    def test_codegen_schedule_order_does_not_leak_barrier_state(self) -> None:
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        bound = implicit_tile_dependency_chain.bind((x,))
        common = {
            "block_sizes": [8, 8],
            "pid_type": "persistent_blocked",
        }
        static_config = helion.Config(
            **common,
            cross_loop_pipeline="static",
        )
        barrier_config = helion.Config(
            **common,
            cross_loop_pipeline="barrier",
        )

        static_before = bound.to_code(static_config)
        barrier = bound.to_code(barrier_config)
        static_after = bound.to_code(static_config)

        self.assertEqual(static_before, static_after)
        self.assertNotIn("launch_cooperative_grid=True", static_before)
        self.assertIn("launch_cooperative_grid=True", barrier)

    def test_one_task_event_synchronizes_multiple_consumers(self) -> None:
        x = torch.arange(64, device=DEVICE, dtype=torch.float32)
        code, outputs = code_and_output(
            implicit_tile_dependency_fanout,
            (x,),
            block_sizes=[8, 8, 8],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
        )
        out0, out1 = outputs
        torch.testing.assert_close(out0, (x + 1) * 2)
        torch.testing.assert_close(out1, (x + 1) * 3)
        self.assertEqual(code.count("sem='release'"), 1)
        self.assertGreaterEqual(code.count("tile_dependency_readiness_wait"), 2)
        self.assertIn("ld.acquire.gpu.global.u32", code)
        self.assertNotIn("triton_helpers.x_grid_barrier(", code)

    def test_three_stage_chain(self) -> None:
        x = torch.arange(64, device=DEVICE, dtype=torch.float32)
        code, output = code_and_output(
            implicit_tile_dependency_three_stage,
            (x,),
            block_sizes=[8, 8, 8],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_warps=1,
        )
        torch.testing.assert_close(output, (x + 1) * 2 - 3)
        self.assertNotIn("tl.atomic_", code)
        root_1 = _generated_function(code, "tile_dependency_root_1")
        root_2 = _generated_function(code, "tile_dependency_root_2")
        self.assertIsNotNone(root_1)
        self.assertIsNotNone(root_2)
        assert root_1 is not None and root_2 is not None
        self.assertTrue(
            {"tmp0", "tmp1"} <= {argument.arg for argument in root_1.args.args}
        )
        self.assertTrue(
            {"tmp1", "out"} <= {argument.arg for argument in root_2.args.args}
        )
        self.assertNotIn("tile_dependency_root_barrier", code)
        self.assertNotIn("triton_helpers.x_grid_barrier(", code)
        self.assertNotIn("launch_cooperative_grid=True", code)

    def test_static_pipeline_requires_fixed_task_capacity(self) -> None:
        exemplar = torch.arange(65, device=DEVICE, dtype=torch.float32)
        bound = dynamic_exact_tile_dependency_chain.bind((exemplar,))
        config = helion.Config(
            block_sizes=[16, 16],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_warps=1,
        )

        with self.assertRaisesRegex(exc.InvalidConfig, "fixed task capacity"):
            bound.to_code(config)

    def test_fixed_capacity_keeps_metadata_values_runtime(self) -> None:
        x = torch.arange(65, device=DEVICE, dtype=torch.float32)
        first_metadata = torch.zeros_like(x)
        second_metadata = torch.arange(65, device=DEVICE, dtype=torch.float32)
        bound = fixed_capacity_runtime_metadata_chain.bind((x, first_metadata))
        config = helion.Config(
            block_sizes=[16, 16],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_warps=1,
        )
        code = bound.to_code(config)
        compiled = bound.compile_config(config)

        first = compiled(x, first_metadata)
        triton_kernel = compiled.__globals__[f"_helion_{bound.kernel.name}"]
        first_hashes = {
            compiled_kernel.hash
            for cache_tuple in triton_kernel.device_caches.values()
            for compiled_kernel in cache_tuple[0].values()
            if getattr(compiled_kernel, "hash", None) is not None
        }
        second = compiled(x, second_metadata)
        second_hashes = {
            compiled_kernel.hash
            for cache_tuple in triton_kernel.device_caches.values()
            for compiled_kernel in cache_tuple[0].values()
            if getattr(compiled_kernel, "hash", None) is not None
        }

        torch.testing.assert_close(first, x * 2)
        torch.testing.assert_close(second, (x + second_metadata) * 2)
        self.assertEqual(first_hashes, second_hashes)
        self.assertEqual(len(first_hashes), 1)
        self.assertIn("runtime_metadata", code)

    def test_matmul_chain_allows_reused_accumulator_name(self) -> None:
        a = torch.arange(256, device=DEVICE, dtype=torch.float32).reshape(16, 16)
        b = torch.eye(16, device=DEVICE)
        c = torch.eye(16, device=DEVICE)
        code, output = code_and_output(
            implicit_tile_dependency_matmul_chain,
            (a, b, c),
            block_sizes=[16, 16, 16, 16, 16, 16],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_warps=4,
        )
        torch.testing.assert_close(output, a, atol=0, rtol=0)
        self.assertIn("ld.acquire.gpu.global.u32", code)
        self.assertNotIn("triton_helpers.x_grid_barrier(", code)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_outlined_matmul_root_threads_tensor_descriptor(self) -> None:
        a = torch.arange(256, device=DEVICE, dtype=torch.float32).reshape(16, 16)
        b = torch.eye(16, device=DEVICE)
        c = torch.eye(16, device=DEVICE)
        code, output = code_and_output(
            implicit_tile_dependency_matmul_chain,
            (a, b, c),
            block_sizes=[16, 16, 16, 16, 16, 16],
            indexing=[
                "pointer",
                "tensor_descriptor",
                "pointer",
                "pointer",
                "pointer",
                "pointer",
            ],
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_warps=4,
        )

        torch.testing.assert_close(output, a, atol=0, rtol=0)
        self.assertIn("b_desc = tl.make_tensor_descriptor", code)
        outlined_root = _generated_function(code, "tile_dependency_root_0")
        if torch.cuda.get_device_capability(DEVICE)[0] >= 10:
            # Blackwell tensor-memory allocation must remain kernel-scoped.
            self.assertIsNone(outlined_root)
        else:
            # Scheduler-owned arguments such as ``virtual_pid`` may also be
            # threaded through the outlined root.  This test only requires the
            # tensor descriptor itself to cross the outline boundary.
            self.assertIsNotNone(outlined_root)
            assert outlined_root is not None
            self.assertIn("b_desc", {arg.arg for arg in outlined_root.args.args})


if __name__ == "__main__":
    unittest.main()
