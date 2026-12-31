from __future__ import annotations

import ast
from types import SimpleNamespace
import unittest

import pytest
import torch

import helion
from helion._compat import get_tensor_descriptor_fn_name
from helion._testing import DEVICE
from helion._testing import RefEagerTestBase
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import onlyBackends
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfCute
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessTensorDescriptor
import helion.language as hl
from helion.runtime.settings import _get_backend

# CuTe walks virtual pids with a typed Python range() and takes _NUM_SM as a
# cutlass constexpr; everything else is shared persistent-kernel codegen.
if _get_backend() == "cute":
    _PID_LOOP = "for virtual_pid in range("
    _BLOCKED_PID_LOOP = (
        "for virtual_pid in range(cutlass.Int32(start_pid), cutlass.Int32(end_pid)):"
    )
    _NUM_SM_PARAM = "_NUM_SM: cutlass.Constexpr"
else:
    _PID_LOOP = "for virtual_pid in tl.range"
    _BLOCKED_PID_LOOP = "for virtual_pid in tl.range(start_pid, end_pid):"
    _NUM_SM_PARAM = "_NUM_SM: tl.constexpr"


def _blocked_pid_chunk(grid: str) -> str:
    """Return the per-worker chunk size of a blocked loop over ``grid`` workers."""
    if _get_backend() == "cute":
        divisor = grid if grid == "_NUM_SM" else f"({grid})"
        return f"(total_pids + {grid} - 1) // {divisor}"
    return f"tl.cdiv(total_pids, {grid})"


def _interleaved_pid_range(step: str, total: int) -> str:
    """Return the range header of an interleaved loop striding by ``step``."""
    if _get_backend() == "cute":
        return (
            "cutlass.Int32(cute.arch.block_idx()[0])), cutlass.Int32(total_pids), "
            f"cutlass.Int32(min({step}, {total}))"
        )
    return f"tl.range(tl.program_id(0), total_pids, {step}"


# Global kernel definitions to avoid duplication
@helion.kernel(autotune_effort="none")
def add_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    result = x.new_empty(x.size())
    for tile in hl.grid(x.size()):
        result[tile] = x[tile] + y[tile]
    return result


@helion.kernel(autotune_effort="none")
def matmul_kernel(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    M, K = A.size()
    K2, N = B.size()
    assert K == K2
    result = A.new_empty([M, N])

    for tile_m, tile_n in hl.tile([M, N]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(K):
            acc += A[tile_m, tile_k] @ B[tile_k, tile_n]
        result[tile_m, tile_n] = acc
    return result


@helion.kernel(autotune_effort="none")
def add_3d_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    result = x.new_empty(x.size())
    for tile in hl.grid(x.size()):
        result[tile] = x[tile] + y[tile]
    return result


@helion.kernel(autotune_effort="none")
def add1_kernel(x: torch.Tensor) -> torch.Tensor:
    result = x.new_empty(x.size())
    for tile in hl.tile(x.size(), block_size=[32, 16]):
        result[tile] = x[tile] + 1
    return result


@onlyBackends(["triton", "cute"])
class TestPersistentKernels(RefEagerTestBase, TestCase):
    """Test persistent kernel codegen with different PID strategies."""

    def test_persistent_blocked_simple_add(self):
        """Test persistent blocked kernel with simple addition."""

        args = (
            torch.randn([128, 256], device=DEVICE),
            torch.randn([128, 256], device=DEVICE),
        )

        # Test with persistent_blocked
        code, result = code_and_output(add_kernel, args, pid_type="persistent_blocked")

        # Check correctness
        expected = args[0] + args[1]
        torch.testing.assert_close(result, expected)

        # Check that code contains persistent kernel infrastructure
        self.assertIn("virtual_pid", code)
        self.assertIn("total_pids", code)

    def test_persistent_interleaved_simple_add(self):
        """Test persistent interleaved kernel with simple addition."""

        args = (
            torch.randn([128, 256], device=DEVICE),
            torch.randn([128, 256], device=DEVICE),
        )

        # Test with persistent_interleaved
        code, result = code_and_output(
            add_kernel, args, pid_type="persistent_interleaved"
        )

        # Check correctness
        expected = args[0] + args[1]
        torch.testing.assert_close(result, expected)

        # Check that code contains persistent kernel infrastructure
        self.assertIn("virtual_pid", code)
        self.assertIn("total_pids", code)

    def test_persistent_blocked_matmul(self):
        """Test persistent blocked kernel with matrix multiplication."""

        args = (
            torch.randn([64, 128], device=DEVICE),
            torch.randn([128, 96], device=DEVICE),
        )

        # Test with persistent_blocked
        code_persistent, result_persistent = code_and_output(
            matmul_kernel, args, pid_type="persistent_blocked", block_sizes=[32, 32, 32]
        )

        # Test with flat for comparison
        code_flat, result_flat = code_and_output(
            matmul_kernel, args, pid_type="flat", block_sizes=[32, 32, 32]
        )

        # Persistent and flat should produce identical results
        torch.testing.assert_close(result_persistent, result_flat, atol=0, rtol=0)

        # Check correctness against PyTorch
        expected = torch.matmul(args[0], args[1])
        torch.testing.assert_close(result_persistent, expected, atol=1e-1, rtol=1e-2)

        # Check that code contains persistent loop structure.  CuTe matmuls
        # walk their tiles with the tcgen05 static persistent tile scheduler.
        if _get_backend() == "cute":
            self.assertIn("StaticPersistentTileScheduler", code_persistent)
        else:
            self.assertIn(_PID_LOOP, code_persistent)
        self.assertIn("virtual_pid", code_persistent)

    def test_persistent_interleaved_matmul(self):
        """Test persistent interleaved kernel with matrix multiplication."""

        args = (
            torch.randn([64, 128], device=DEVICE),
            torch.randn([128, 96], device=DEVICE),
        )

        # Test with persistent_interleaved
        code_persistent, result_persistent = code_and_output(
            matmul_kernel,
            args,
            block_sizes=[16, 16, 32],
            pid_type="persistent_interleaved",
        )

        # Test with flat for comparison
        code_flat, result_flat = code_and_output(
            matmul_kernel,
            args,
            block_sizes=[16, 16, 32],
            pid_type="flat",
        )

        # Persistent and flat should produce identical results
        torch.testing.assert_close(result_persistent, result_flat, atol=0, rtol=0)

        # Check correctness against PyTorch
        expected = torch.matmul(args[0], args[1])
        torch.testing.assert_close(result_persistent, expected, atol=1e-1, rtol=1e-2)

        # Check that code contains persistent loop structure.  CuTe matmuls
        # walk their tiles with the tcgen05 static persistent tile scheduler.
        if _get_backend() == "cute":
            self.assertIn("StaticPersistentTileScheduler", code_persistent)
        else:
            self.assertIn(_PID_LOOP, code_persistent)
        self.assertIn("virtual_pid", code_persistent)

    def test_persistent_blocked_3d(self):
        """Test persistent blocked kernel with 3D tensor."""

        args = (
            torch.randn([32, 64, 48], device=DEVICE),
            torch.randn([32, 64, 48], device=DEVICE),
        )

        # Test with persistent_blocked
        code_persistent, result_persistent = code_and_output(
            add_3d_kernel, args, pid_type="persistent_blocked"
        )

        # Test with flat for comparison
        code_flat, result_flat = code_and_output(add_3d_kernel, args, pid_type="flat")

        # Persistent and flat should produce identical results
        torch.testing.assert_close(result_persistent, result_flat, atol=0, rtol=0)

        # Check correctness against expected
        expected = args[0] + args[1]
        torch.testing.assert_close(result_persistent, expected)

        # Check that code contains persistent kernel infrastructure with 3D decomposition
        self.assertIn("virtual_pid", code_persistent)
        self.assertIn("num_blocks_0", code_persistent)
        self.assertIn("num_blocks_1", code_persistent)

    def test_persistent_interleaved_3d(self):
        """Test persistent interleaved kernel with 3D tensor."""

        args = (
            torch.randn([32, 64, 48], device=DEVICE),
            torch.randn([32, 64, 48], device=DEVICE),
        )

        # Test with persistent_interleaved
        code_persistent, result_persistent = code_and_output(
            add_3d_kernel,
            args,
            pid_type="persistent_interleaved",
        )

        # Test with flat for comparison
        code_flat, result_flat = code_and_output(
            add_3d_kernel,
            args,
            pid_type="flat",
        )

        # Persistent and flat should produce identical results
        torch.testing.assert_close(result_persistent, result_flat, atol=0, rtol=0)

        # Check correctness against expected
        expected = args[0] + args[1]
        torch.testing.assert_close(result_persistent, expected)

        # Check that code contains persistent kernel infrastructure with 3D decomposition
        self.assertIn("virtual_pid", code_persistent)
        self.assertIn("num_blocks_0", code_persistent)
        self.assertIn("num_blocks_1", code_persistent)

    def test_flat_vs_persistent_blocked_equivalence(self):
        """Test that flat and persistent_blocked produce same results."""

        args = (
            torch.randn([64, 128], device=DEVICE),
            torch.randn([64, 128], device=DEVICE),
        )

        # Test with flat
        _, result_flat = code_and_output(add_kernel, args, pid_type="flat")

        # Test with persistent_blocked
        _, result_persistent = code_and_output(
            add_kernel, args, pid_type="persistent_blocked"
        )

        # Should produce identical results
        torch.testing.assert_close(result_flat, result_persistent)

    def test_xyz_vs_persistent_interleaved_equivalence(self):
        """Test that xyz and persistent_interleaved produce same results."""

        args = (
            torch.randn([64, 128], device=DEVICE),
            torch.randn([64, 128], device=DEVICE),
        )

        # Test with xyz
        _, result_xyz = code_and_output(add_kernel, args, pid_type="xyz")

        # Test with persistent_interleaved
        _, result_persistent = code_and_output(
            add_kernel, args, pid_type="persistent_interleaved"
        )

        # Should produce identical results
        torch.testing.assert_close(result_xyz, result_persistent)

    def test_persistent_kernels_with_shared_program_id(self):
        """Test persistent kernels with multiple top-level for loops to trigger ForEachProgramID.

        Note: In the current implementation, ForEachProgramID generates if statements at the top level,
        and persistent kernels work within each if branch. This is different from the ideal
        architecture where persistent kernels would generate while loops containing ForEachProgramID
        if statements, but it still provides the hierarchical functionality.
        """

        @helion.kernel(autotune_effort="none")
        def multi_loop_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            result1 = x.new_empty(x.size())
            result2 = y.new_empty(y.size())

            # First top-level loop - will get its own PID
            for tile1 in hl.grid(x.size()):
                result1[tile1] = x[tile1] * 2

            # Second top-level loop - will trigger ForEachProgramID
            for tile2 in hl.grid(y.size()):
                result2[tile2] = y[tile2] * 3

            return result1, result2

        torch.manual_seed(42)  # Set seed for reproducible results
        args = (
            torch.randn([8, 12], device=DEVICE),
            torch.randn([8, 12], device=DEVICE),
        )

        # Test with persistent_blocked
        code_blocked, results_blocked = code_and_output(
            multi_loop_kernel, args, pid_type="persistent_blocked"
        )

        # Test with persistent_interleaved
        code_interleaved, results_interleaved = code_and_output(
            multi_loop_kernel, args, pid_type="persistent_interleaved"
        )

        # Test with flat for comparison
        code_flat, results_flat = code_and_output(
            multi_loop_kernel, args, pid_type="flat"
        )

        # First verify all strategies produce identical results (most important check)
        torch.testing.assert_close(results_blocked[0], results_flat[0], atol=0, rtol=0)
        torch.testing.assert_close(results_blocked[1], results_flat[1], atol=0, rtol=0)
        torch.testing.assert_close(
            results_interleaved[0], results_flat[0], atol=0, rtol=0
        )
        torch.testing.assert_close(
            results_interleaved[1], results_flat[1], atol=0, rtol=0
        )

        # Calculate expected results
        expected1 = args[0] * 2
        expected2 = args[1] * 3

        # Check correctness against expected (using flat as reference since all should be identical)
        torch.testing.assert_close(results_flat[0], expected1)
        torch.testing.assert_close(results_flat[1], expected2)

        # Check that generated code contains ForEachProgramID patterns (not virtual_pid since ForEachProgramID disables persistent loops)
        self.assertIn("pid_shared", code_blocked)
        self.assertIn("if pid_shared <", code_blocked)
        self.assertIn("pid_shared", code_interleaved)
        self.assertIn("if pid_shared <", code_interleaved)
        self.assertIn("if pid_shared < 96:", code_flat)

    def test_persistent_shared_vs_flat_shared_equivalence(self):
        """Test that persistent+ForEachProgramID produces same results as flat+ForEachProgramID."""

        @helion.kernel(autotune_effort="none")
        def shared_loops_kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            output1 = a.new_empty(a.size())
            output2 = b.new_empty(b.size())

            # Two top-level loops that will use ForEachProgramID
            for tile_a in hl.grid(a.size()):
                output1[tile_a] = a[tile_a] + 1.0

            for tile_b in hl.grid(b.size()):
                output2[tile_b] = b[tile_b] * 2.0

            return output1, output2

        torch.manual_seed(42)  # Set seed for reproducible results
        args = (
            torch.randn([8, 12], device=DEVICE),
            torch.randn([8, 12], device=DEVICE),
        )

        # Test all strategies with ForEachProgramID
        _, results_flat = code_and_output(shared_loops_kernel, args, pid_type="flat")

        _, results_persistent_blocked = code_and_output(
            shared_loops_kernel, args, pid_type="persistent_blocked"
        )

        _, results_persistent_interleaved = code_and_output(
            shared_loops_kernel, args, pid_type="persistent_interleaved"
        )

        # All strategies should produce identical results
        torch.testing.assert_close(results_flat[0], results_persistent_blocked[0])
        torch.testing.assert_close(results_flat[1], results_persistent_blocked[1])
        torch.testing.assert_close(results_flat[0], results_persistent_interleaved[0])
        torch.testing.assert_close(results_flat[1], results_persistent_interleaved[1])
        torch.testing.assert_close(
            results_persistent_blocked[0], results_persistent_interleaved[0]
        )
        torch.testing.assert_close(
            results_persistent_blocked[1], results_persistent_interleaved[1]
        )

        # Verify expected computation
        expected1 = args[0] + 1.0
        expected2 = args[1] * 2.0
        torch.testing.assert_close(results_flat[0], expected1)
        torch.testing.assert_close(results_flat[1], expected2)

    def test_persistent_kernels_complex_shared_scenario(self):
        """Test persistent kernels with a more complex ForEachProgramID scenario."""

        @helion.kernel(autotune_effort="none")
        def complex_shared_kernel(
            x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            result1 = x.new_empty(x.size())
            result2 = y.new_empty(y.size())

            # First loop: process first input
            for tile1 in hl.grid(x.size()):
                result1[tile1] = x[tile1] + y[tile1]

            # Second loop: process second input (independent from first)
            for tile2 in hl.grid(y.size()):
                result2[tile2] = y[tile2] * z[tile2]

            return result1, result2

        torch.manual_seed(42)  # Set seed for reproducible results
        args = (
            torch.randn([6, 8], device=DEVICE),
            torch.randn([6, 8], device=DEVICE),
            torch.randn([6, 8], device=DEVICE),
        )

        # Test persistent strategies
        code_blocked, result_blocked = code_and_output(
            complex_shared_kernel, args, pid_type="persistent_blocked"
        )

        code_interleaved, result_interleaved = code_and_output(
            complex_shared_kernel, args, pid_type="persistent_interleaved"
        )

        # Test with flat for comparison
        code_flat, result_flat = code_and_output(
            complex_shared_kernel, args, pid_type="flat"
        )

        # All strategies should produce identical results
        torch.testing.assert_close(result_blocked, result_flat, atol=0, rtol=0)
        torch.testing.assert_close(result_interleaved, result_flat, atol=0, rtol=0)

        # Calculate expected results manually
        expected1 = args[0] + args[1]
        expected2 = args[1] * args[2]

        # Check correctness against PyTorch
        torch.testing.assert_close(result_blocked[0], expected1, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(result_blocked[1], expected2, atol=1e-6, rtol=1e-6)

        # Verify ForEachProgramID structure is working (not virtual_pid loop since ForEachProgramID disables it)
        self.assertIn("pid_shared", code_blocked)
        self.assertIn("if pid_shared <", code_blocked)
        self.assertIn("pid_shared", code_interleaved)
        self.assertIn("if pid_shared <", code_interleaved)

    def test_persistent_blocked_with_l2_grouping(self):
        """Test persistent blocked kernels work with L2 grouping."""

        args = (
            torch.randn([64, 128], device=DEVICE),
            torch.randn([64, 128], device=DEVICE),
        )

        # Test with persistent_blocked + l2_grouping=8
        code_persistent_l2, result_persistent_l2 = code_and_output(
            add_kernel, args, pid_type="persistent_blocked", l2_grouping=8
        )

        # Test with flat + l2_grouping=8 for comparison
        code_flat_l2, result_flat_l2 = code_and_output(
            add_kernel, args, pid_type="flat", l2_grouping=8
        )

        # Test with persistent_blocked alone for comparison
        code_persistent, result_persistent = code_and_output(
            add_kernel, args, pid_type="persistent_blocked", l2_grouping=1
        )

        # All should produce identical results
        torch.testing.assert_close(result_persistent_l2, result_flat_l2, atol=0, rtol=0)
        torch.testing.assert_close(
            result_persistent_l2, result_persistent, atol=0, rtol=0
        )

        # Check correctness against expected
        expected = args[0] + args[1]
        torch.testing.assert_close(result_persistent_l2, expected)

        # Check that persistent + L2 grouping code contains both features
        self.assertIn(_PID_LOOP, code_persistent_l2)
        self.assertIn("num_pid_in_group", code_persistent_l2)
        self.assertIn("group_id", code_persistent_l2)
        # Check that NUM_SM is used in device code and get_num_sm() in host code
        self.assertIn(_NUM_SM_PARAM, code_persistent_l2)
        self.assertIn("helion.runtime.get_num_sm(", code_persistent_l2)

    def test_shared_program_id_with_persistent_basic_functionality(self):
        """Test that ForEachProgramID + persistent kernels generate correct code structure."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def multi_add_kernel(
            x: torch.Tensor, y: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            result1 = x.new_empty(x.size())
            result2 = y.new_empty(y.size())

            # Two top-level loops to trigger ForEachProgramID
            for tile1 in hl.grid(x.size()):
                result1[tile1] = x[tile1] + 1.0

            for tile2 in hl.grid(y.size()):
                result2[tile2] = y[tile2] * 2.0

            return result1, result2

        torch.manual_seed(42)  # Set seed for reproducible results
        args = (
            torch.randn([2, 3], device=DEVICE),
            torch.randn([5, 7], device=DEVICE),
        )

        # Test persistent + ForEachProgramID
        code_persistent_shared, result_persistent_shared = code_and_output(
            multi_add_kernel, args, pid_type="persistent_blocked"
        )

        # Check correctness - both results should be correct
        expected1 = args[0] + 1.0
        expected2 = args[1] * 2.0

        # Note: When persistent kernels are used with ForEachProgramID (multiple loops),
        # the system correctly falls back to ForEachProgramID behavior for correctness.
        # Both results should be computed correctly.

        torch.testing.assert_close(result_persistent_shared[0], expected1)
        torch.testing.assert_close(result_persistent_shared[1], expected2)

        # Check that code contains persistent loop with ForEachProgramID structure
        # The new implementation correctly combines persistent kernels with ForEachProgramID
        self.assertIn("if pid_shared <", code_persistent_shared)
        if _get_backend() == "cute":
            self.assertIn("for program_iteration in range(", code_persistent_shared)
            self.assertIn(
                "virtual_pid = cutlass.Int64(start_pid) + program_iteration",
                code_persistent_shared,
            )
            self.assertIn(
                "pid_shared = cutlass.Int64(virtual_pid)", code_persistent_shared
            )
            total = next(
                node.value
                for node in ast.walk(ast.parse(code_persistent_shared))
                if isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "total_pids"
            )
            values = {
                "x_size_0": 2,
                "x_size_1": 3,
                "y_size_0": 5,
                "y_size_1": 7,
                "cutlass": SimpleNamespace(Int64=int),
            }
            self.assertEqual(
                eval(
                    compile(ast.Expression(total), "<emitted-count>", "eval"),
                    {"__builtins__": {}},
                    values,
                ),
                41,
            )
            self.assertEqual(
                {n.id for n in ast.walk(total) if isinstance(n, ast.Name)}
                - {"cutlass"},
                {"x_size_0", "x_size_1", "y_size_0", "y_size_1"},
            )
        else:
            self.assertRegex(
                code_persistent_shared,
                r"for virtual_pid in [^\n]*start_pid[^\n]*end_pid",
            )
            self.assertIn("pid_shared = virtual_pid", code_persistent_shared)
            # Each Cartesian root contributes its own area, with any casts needed
            # to keep large products and their sum representable.
            self.assertRegex(
                code_persistent_shared,
                r"total_pids = [^\n]*x_size_0[^\n]*\* x_size_1[^\n]*\+ "
                r"[^\n]*y_size_0[^\n]*\* y_size_1",
            )
        # Grid should use SM count for persistent kernels
        # Check that NUM_SM is used in device code and get_num_sm() in host code
        self.assertIn(_NUM_SM_PARAM, code_persistent_shared)
        self.assertIn("helion.runtime.get_num_sm(", code_persistent_shared)

    def test_simple_persistent_kernels_work(self):
        """Test that simple persistent kernels compile and run correctly."""

        @helion.kernel(autotune_effort="none")
        def simple_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            result = x.new_empty(x.size())
            for tile in hl.tile(x.size(), block_size=[32, 16]):
                result[tile] = x[tile] + y[tile]
            return result

        args = (
            torch.randn([8, 12], device=DEVICE),
            torch.randn([8, 12], device=DEVICE),
        )
        expected = args[0] + args[1]

        # Test persistent_blocked
        code_blocked, result_blocked = code_and_output(
            simple_add, args, pid_type="persistent_blocked"
        )
        torch.testing.assert_close(result_blocked, expected)

        # Verify correct grid size and loop structure
        # Check that NUM_SM is used in device code and get_num_sm() in host code
        self.assertIn(_NUM_SM_PARAM, code_blocked)
        self.assertIn("helion.runtime.get_num_sm(", code_blocked)
        self.assertIn(_PID_LOOP, code_blocked)

        # Test persistent_interleaved
        code_interleaved, result_interleaved = code_and_output(
            simple_add, args, pid_type="persistent_interleaved"
        )
        torch.testing.assert_close(result_interleaved, expected)

        # Verify correct grid size and loop structure
        # Check that NUM_SM is used in device code and get_num_sm() in host code
        self.assertIn(_NUM_SM_PARAM, code_interleaved)
        self.assertIn("helion.runtime.get_num_sm(", code_interleaved)
        self.assertIn(_PID_LOOP, code_interleaved)

    def test_persistent_reserved_sms_setting_applies(self):
        """Ensure persistent_reserved_sms is threaded into host code for persistent kernels."""

        @helion.kernel(autotune_effort="none", persistent_reserved_sms=3)
        def reserved_kernel(x: torch.Tensor) -> torch.Tensor:
            out = x.new_empty(x.size())
            for tile in hl.tile(x.size(), block_size=[32, 16]):
                out[tile] = x[tile]
            return out

        (x,) = (torch.randn([32, 32], device=DEVICE),)

        code_reserved, result_reserved = code_and_output(
            reserved_kernel,
            (x,),
            pid_type="persistent_blocked",
        )

        torch.testing.assert_close(result_reserved, x)
        self.assertIn("reserved_sms=3", code_reserved)

    def test_multi_loop_persistent_with_shared_program_id(self):
        """Test that multi-loop persistent kernels with ForEachProgramID work correctly.

        This is a regression test for the bug where multi-loop kernels with persistent
        strategies would generate incorrect code with variable scoping issues.
        """

        @helion.kernel(autotune_effort="none")
        def multi_loop_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            result1 = x.new_empty(x.size())
            result2 = y.new_empty(y.size())

            # First loop - will get its own PID
            for tile1 in hl.tile(x.size(), block_size=[16, 8]):
                result1[tile1] = x[tile1] * 2

            # Second loop - will trigger ForEachProgramID
            for tile2 in hl.tile(y.size(), block_size=[16, 8]):
                result2[tile2] = y[tile2] * 3

            return result1, result2

        args = (torch.randn([4, 6], device=DEVICE), torch.randn([4, 6], device=DEVICE))
        expected1 = args[0] * 2
        expected2 = args[1] * 3

        # Test with persistent_blocked - this was failing before the fix
        code_blocked, results_blocked = code_and_output(
            multi_loop_kernel, args, pid_type="persistent_blocked"
        )
        torch.testing.assert_close(results_blocked[0], expected1)
        torch.testing.assert_close(results_blocked[1], expected2)

        # Verify ForEachProgramID structure is present
        self.assertIn("pid_shared", code_blocked)
        self.assertIn("if pid_shared <", code_blocked)

        # Test with persistent_interleaved
        code_interleaved, results_interleaved = code_and_output(
            multi_loop_kernel, args, pid_type="persistent_interleaved"
        )
        torch.testing.assert_close(results_interleaved[0], expected1)
        torch.testing.assert_close(results_interleaved[1], expected2)

        # Verify ForEachProgramID structure is present
        self.assertIn("pid_shared", code_interleaved)
        self.assertIn("if pid_shared <", code_interleaved)

    @skipIfRefEager("Code pattern checking not applicable in ref eager mode")
    def test_persistent_grid_size_correctness(self):
        """Test that persistent kernels use NUM_SMS grid size, not full grid size."""

        @helion.kernel(autotune_effort="none")
        def test_kernel(x: torch.Tensor) -> torch.Tensor:
            result = x.new_empty(x.size())
            for tile in hl.tile(x.size(), block_size=[32, 16]):
                result[tile] = x[tile] + 1
            return result

        args = (torch.randn([64, 96], device=DEVICE),)

        # Get codes for different strategies
        code_flat, _ = code_and_output(test_kernel, args, pid_type="flat")
        code_persistent_blocked, _ = code_and_output(
            test_kernel, args, pid_type="persistent_blocked"
        )
        code_persistent_interleaved, _ = code_and_output(
            test_kernel, args, pid_type="persistent_interleaved"
        )

        # Extract grid sizes from kernel calls - look for the pattern _launcher(_kernel, grid, ...)
        import re

        # Look for _launcher(_kernel_name, (grid_size), ...) pattern
        # Use a pattern that handles nested parentheses in grid expressions
        grid_pattern = r"_launcher\([^,]+,\s*\((.+?)\)\s*,"
        flat_grid_match = re.search(grid_pattern, code_flat)
        persistent_blocked_grid_match = re.search(grid_pattern, code_persistent_blocked)
        persistent_interleaved_grid_match = re.search(
            grid_pattern, code_persistent_interleaved
        )

        self.assertIsNotNone(flat_grid_match, "Could not find grid size in flat code")
        self.assertIsNotNone(
            persistent_blocked_grid_match,
            "Could not find grid size in persistent blocked code",
        )
        self.assertIsNotNone(
            persistent_interleaved_grid_match,
            "Could not find grid size in persistent interleaved code",
        )

        flat_grid = flat_grid_match.group(1).rstrip(",")  # Remove trailing comma
        persistent_blocked_grid = persistent_blocked_grid_match.group(1).rstrip(",")
        persistent_interleaved_grid = persistent_interleaved_grid_match.group(1).rstrip(
            ","
        )

        # Flat should use the full grid size: (64 / 32) * (96 / 16) tiles
        self.assertEqual(flat_grid, "12")

        # Dynamic shapes can't be folded, so the flat grid keeps the cdiv (//) form
        @helion.kernel(autotune_effort="none", static_shapes=False)
        def test_kernel_dynamic(x: torch.Tensor) -> torch.Tensor:
            result = x.new_empty(x.size())
            for tile in hl.tile(x.size(), block_size=[32, 16]):
                result[tile] = x[tile] + 1
            return result

        code_flat_dynamic, _ = code_and_output(
            test_kernel_dynamic, args, pid_type="flat"
        )
        flat_grid_dynamic_match = re.search(grid_pattern, code_flat_dynamic)
        self.assertIsNotNone(
            flat_grid_dynamic_match, "Could not find grid size in dynamic flat code"
        )
        flat_grid_dynamic = flat_grid_dynamic_match.group(1).rstrip(",")
        self.assertIn("//", flat_grid_dynamic)

        # Persistent kernels should use NUM_SMS
        self.assertEqual(
            persistent_blocked_grid,
            "_NUM_SM",
        )
        self.assertEqual(
            persistent_interleaved_grid,
            "_NUM_SM",
        )

    def test_persistent_loop_variable_names(self):
        """Test that persistent kernels use correct virtual_pid variable names."""

        @helion.kernel(autotune_effort="none")
        def test_kernel(x: torch.Tensor) -> torch.Tensor:
            result = x.new_empty(x.size())
            for tile in hl.tile(x.size(), block_size=[32, 16]):
                result[tile] = x[tile] + 1
            return result

        args = (torch.randn([32, 48], device=DEVICE),)
        expected = args[0] + 1

        # Test blocked strategy
        code_blocked, result_blocked = code_and_output(
            test_kernel, args, pid_type="persistent_blocked"
        )
        torch.testing.assert_close(result_blocked, expected)

        # Should have the correct loop structure
        self.assertIn(_BLOCKED_PID_LOOP, code_blocked)
        self.assertIn("pid_0 = virtual_pid %", code_blocked)
        self.assertIn("pid_1 = virtual_pid //", code_blocked)

        # Test interleaved strategy
        code_interleaved, result_interleaved = code_and_output(
            test_kernel, args, pid_type="persistent_interleaved"
        )
        torch.testing.assert_close(result_interleaved, expected)

        # Should have the correct loop structure
        self.assertIn(f"{_interleaved_pid_range('_NUM_SM', 3)}):", code_interleaved)
        self.assertIn("pid_0 = virtual_pid %", code_interleaved)
        self.assertIn("pid_1 = virtual_pid //", code_interleaved)

    def test_persistent_1d_tiling(self):
        """Test persistent kernels with 1D tiling."""

        @helion.kernel(autotune_effort="none")
        def vector_add_1d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            result = x.new_empty(x.size())
            for tile in hl.tile(x.size(), block_size=[128]):
                result[tile] = x[tile] + y[tile]
            return result

        args = (
            torch.randn([1024], device=DEVICE),
            torch.randn([1024], device=DEVICE),
        )
        expected = args[0] + args[1]
        # CuTe's default config flattens the 1D tile, naming its pid pid_flat
        pid_assign = (
            "pid_flat = virtual_pid"
            if _get_backend() == "cute"
            else "pid_0 = virtual_pid"
        )

        # Test persistent_blocked with 1D
        code_blocked, result_blocked = code_and_output(
            vector_add_1d, args, pid_type="persistent_blocked"
        )
        torch.testing.assert_close(result_blocked, expected)

        # Verify 1D persistent loop structure
        self.assertIn(_PID_LOOP, code_blocked)
        self.assertIn(pid_assign, code_blocked)
        self.assertNotIn("pid_1", code_blocked)  # Should not have pid_1 for 1D

        # Test persistent_interleaved with 1D
        code_interleaved, result_interleaved = code_and_output(
            vector_add_1d, args, pid_type="persistent_interleaved"
        )
        torch.testing.assert_close(result_interleaved, expected)

        # Verify 1D persistent loop structure
        self.assertIn(_PID_LOOP, code_interleaved)
        self.assertIn(pid_assign, code_interleaved)
        self.assertNotIn("pid_1", code_interleaved)  # Should not have pid_1 for 1D

        # Test correctness vs flat
        code_flat, result_flat = code_and_output(vector_add_1d, args, pid_type="flat")
        torch.testing.assert_close(result_blocked, result_flat, atol=0, rtol=0)
        torch.testing.assert_close(result_interleaved, result_flat, atol=0, rtol=0)

    def test_persistent_interleaved_with_l2_grouping_single_loop(self):
        """Test persistent_interleaved with l2_grouping (2D iteration space) - single loop case."""

        @helion.kernel(autotune_effort="none")
        def single_loop_l2_kernel(x: torch.Tensor) -> torch.Tensor:
            result = x.new_empty(x.size())
            # Single top-level hl.tile loop with 2D iteration space
            for tile in hl.tile(x.size(), block_size=[16, 16]):
                result[tile] = x[tile] * 2.0
            return result

        args = (torch.randn([64, 128], device=DEVICE),)

        # Test with persistent_interleaved + l2_grouping=4 (requires 2D iteration space)
        code, result = code_and_output(
            single_loop_l2_kernel,
            args,
            pid_type="persistent_interleaved",
            l2_grouping=4,
        )

        # Check correctness
        expected = args[0] * 2.0
        torch.testing.assert_close(result, expected)

        # Verify code contains persistent_interleaved feature
        self.assertIn(_PID_LOOP, code)
        self.assertIn("_NUM_SM", code)

        # Verify L2 grouping features are present
        self.assertIn("num_pid_in_group", code)
        self.assertIn("group_id", code)

        # Verify 2D iteration space variables
        self.assertIn("pid_0 = ", code)
        self.assertIn("pid_1 = ", code)

        # Test against flat for correctness comparison
        code_flat, result_flat = code_and_output(
            single_loop_l2_kernel, args, pid_type="flat", l2_grouping=4
        )
        torch.testing.assert_close(result, result_flat, atol=0, rtol=0)

    def test_persistent_interleaved_multiple_loops_without_l2_grouping(self):
        """Test persistent_interleaved with multiple top-level hl.tile loops (without l2_grouping)."""

        @helion.kernel(autotune_effort="none")
        def multi_loop_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            result1 = x.new_empty(x.size())
            result2 = y.new_empty(y.size())

            # First top-level hl.tile loop
            for tile1 in hl.tile(x.size(), block_size=[16, 16]):
                result1[tile1] = x[tile1] * 2.0

            # Second top-level hl.tile loop - triggers ForEachProgramID
            for tile2 in hl.tile(y.size(), block_size=[16, 16]):
                result2[tile2] = y[tile2] + 1.0

            return result1, result2

        args = (
            torch.randn([32, 64], device=DEVICE),
            torch.randn([32, 64], device=DEVICE),
        )

        # Test with persistent_interleaved (no l2_grouping to avoid current limitations)
        code, result = code_and_output(
            multi_loop_kernel,
            args,
            pid_type="persistent_interleaved",
        )

        # Check correctness
        expected1 = args[0] * 2.0
        expected2 = args[1] + 1.0
        torch.testing.assert_close(result[0], expected1)
        torch.testing.assert_close(result[1], expected2)

        # Verify code contains persistent_interleaved features combined with ForEachProgramID
        self.assertIn(_PID_LOOP, code)

        # Verify ForEachProgramID features (multiple loops)
        self.assertIn("pid_shared", code)
        self.assertIn("if pid_shared <", code)

        # Test against flat for correctness comparison
        code_flat, result_flat = code_and_output(
            multi_loop_kernel, args, pid_type="flat"
        )
        torch.testing.assert_close(result[0], result_flat[0], atol=0, rtol=0)
        torch.testing.assert_close(result[1], result_flat[1], atol=0, rtol=0)

    def test_persistent_interleaved_multiple_loops_with_l2_grouping(self):
        """Test persistent_interleaved with multiple top-level hl.tile loops AND l2_grouping (all 3 features combined)."""

        @helion.kernel(autotune_effort="none")
        def multi_loop_l2_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            result1 = x.new_empty(x.size())
            result2 = y.new_empty(y.size())
            result3 = y.new_empty(y.size())
            for tile1 in hl.tile(x.size(), block_size=[16, 16]):
                result1[tile1] = x[tile1] * 2.0
            for tile2 in hl.tile(y.size(), block_size=[16, 16]):
                result2[tile2] = y[tile2] + 1.0
            for tile3 in hl.tile(y.size(), block_size=[16, 16]):
                result3[tile3] = y[tile3] + 2.0
            return result1, result2, result3

        args = (
            torch.randn([32, 64], device=DEVICE),
            torch.randn([32, 64], device=DEVICE),
        )

        # Test with persistent_interleaved + multiple loops + l2_grouping=4 (all 3 features)
        code, result = code_and_output(
            multi_loop_l2_kernel,
            args,
            pid_type="persistent_interleaved",
            l2_grouping=[2, 4, 2],
        )

        # Check correctness
        expected1 = args[0] * 2.0
        expected2 = args[1] + 1.0
        expected3 = args[1] + 2.0
        torch.testing.assert_close(result[0], expected1)
        torch.testing.assert_close(result[1], expected2)
        torch.testing.assert_close(result[2], expected3)

        # Verify code contains persistent_interleaved features
        self.assertIn(_PID_LOOP, code)
        self.assertIn("_NUM_SM", code)

        # Verify L2 grouping features are present
        self.assertIn("num_pid_in_group", code)
        self.assertIn("group_id", code)

        # Verify ForEachProgramID features (multiple loops)
        self.assertIn("pid_shared", code)
        self.assertIn("if pid_shared <", code)

        # Verify 2D iteration space variables
        self.assertIn("pid_0 = ", code)
        self.assertIn("pid_1 = ", code)

        # Test against flat for correctness comparison
        code_flat, result_flat = code_and_output(
            multi_loop_l2_kernel, args, pid_type="flat", l2_grouping=4
        )
        torch.testing.assert_close(result[0], result_flat[0])
        torch.testing.assert_close(result[1], result_flat[1])

    @skipUnlessTensorDescriptor("Tensor descriptors not supported on this device")
    def test_persistent_kernels_with_tensor_descriptor_indexing(self):
        """Test persistent kernels with indexing='tensor_descriptor'."""

        @helion.kernel(autotune_effort="none")
        def tensor_descriptor_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            result = x.new_empty(x.size())
            for tile in hl.tile(x.size(), block_size=[32, 32]):
                result[tile] = x[tile] + y[tile]
            return result

        args = (
            torch.randn([64, 128], device=DEVICE),
            torch.randn([64, 128], device=DEVICE),
        )

        # Test with tensor_descriptor indexing + persistent_blocked
        code_blocked, result_blocked = code_and_output(
            tensor_descriptor_kernel,
            args,
            pid_type="persistent_blocked",
            indexing="tensor_descriptor",
        )

        # Test with tensor_descriptor indexing + persistent_interleaved
        code_interleaved, result_interleaved = code_and_output(
            tensor_descriptor_kernel,
            args,
            pid_type="persistent_interleaved",
            indexing="tensor_descriptor",
        )

        # Check correctness
        expected = args[0] + args[1]
        torch.testing.assert_close(result_blocked, expected)
        torch.testing.assert_close(result_interleaved, expected)

        # Verify tensor descriptor features in code (a Triton indexing strategy;
        # CuTe only uses it to pick TMA for tcgen05 matmul operands)
        if _get_backend() != "cute":
            self.assertIn(get_tensor_descriptor_fn_name(), code_blocked)
            self.assertIn(get_tensor_descriptor_fn_name(), code_interleaved)

        # Verify persistent kernel features
        self.assertIn(_PID_LOOP, code_blocked)
        self.assertIn(_PID_LOOP, code_interleaved)

        # Verify both produce identical results
        torch.testing.assert_close(result_blocked, result_interleaved, atol=0, rtol=0)

    @skipIfTileIR("tileir backend will ignore `range_*` hints")
    @skipIfCute("range_* hints are tl.range kwargs; CuTe has no loop-hint equivalent")
    def test_persistent_kernels_with_range_config_options(self):
        """Test that range configuration options work with persistent kernels."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def test_kernel(x: torch.Tensor) -> torch.Tensor:
            result = x.new_empty(x.size())
            for tile in hl.tile(x.size(), block_size=[32, 16]):
                result[tile] = x[tile] + 1
            return result

        args = (torch.randn([64, 96], device=DEVICE),)
        expected = args[0] + 1

        # Test with persistent_blocked + range_unroll_factors
        code_unroll, result_unroll = code_and_output(
            test_kernel, args, pid_type="persistent_blocked", range_unroll_factors=[2]
        )
        torch.testing.assert_close(result_unroll, expected)
        self.assertIn("loop_unroll_factor=2", code_unroll)

        # Test with persistent_interleaved + range_num_stages
        code_stages, result_stages = code_and_output(
            test_kernel, args, pid_type="persistent_interleaved", range_num_stages=[3]
        )
        torch.testing.assert_close(result_stages, expected)
        self.assertIn("num_stages=3", code_stages)

        # Test with persistent_blocked + range_multi_buffers
        code_buffer, result_buffer = code_and_output(
            test_kernel,
            args,
            pid_type="persistent_blocked",
            range_multi_buffers=[False],
        )
        torch.testing.assert_close(result_buffer, expected)
        self.assertIn("disallow_acc_multi_buffer=True", code_buffer)

        # Test with persistent_interleaved + range_flatten
        code_flatten, result_flatten = code_and_output(
            test_kernel, args, pid_type="persistent_interleaved", range_flattens=[True]
        )
        torch.testing.assert_close(result_flatten, expected)
        self.assertIn("flatten=True", code_flatten)

        # Test combined range options with persistent kernel
        code_combined, result_combined = code_and_output(
            test_kernel,
            args,
            pid_type="persistent_blocked",
            range_unroll_factors=[2],
            range_num_stages=[3],
            range_multi_buffers=[True],
            range_flattens=[False],
        )
        torch.testing.assert_close(result_combined, expected)

        # Verify all options are present in the generated code
        self.assertIn("loop_unroll_factor=2", code_combined)
        self.assertIn("num_stages=3", code_combined)
        self.assertIn("disallow_acc_multi_buffer=False", code_combined)
        self.assertIn("flatten=False", code_combined)

    @pytest.mark.sm120
    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan(
        (12, 0), reason="Warp specialization requires CUDA capability >= 12.0"
    )
    def test_persistent_kernels_with_warp_specialize(self):
        """Test that range_warp_specialize works with persistent kernels."""

        @helion.kernel(autotune_effort="none")
        def test_kernel(x: torch.Tensor) -> torch.Tensor:
            result = x.new_empty(x.size())
            for tile in hl.tile(x.size(), block_size=[32, 16]):
                result[tile] = x[tile] + 1
            return result

        args = (torch.randn([64, 96], device=DEVICE),)
        expected = args[0] + 1

        # Test with persistent_blocked + range_warp_specialize
        code_warp, result_warp = code_and_output(
            test_kernel,
            args,
            pid_type="persistent_blocked",
            range_warp_specializes=[True],
        )
        torch.testing.assert_close(result_warp, expected)
        if _get_backend() == "cute":
            # CuTe accepts the hint but uses a typed range, not tl.range.
            self.assertIn(_BLOCKED_PID_LOOP, code_warp)
            self.assertNotIn("warp_specialize=", code_warp)
        else:
            self.assertIn("warp_specialize=True", code_warp)

    @skipIfRefEager("Code pattern checking not applicable in ref eager mode")
    def test_data_dependent_tile_bounds_forces_persistent(self):
        """Test that data-dependent tile bounds automatically force persistent kernels.

        When hl.tile has bounds that come from tensor values (data-dependent),
        the kernel must use persistent strategies because non-persistent kernels
        can't have data-dependent grid sizes (they're not cudagraphable).

        Note: This test verifies the config spec correctly disallows non-persistent
        strategies. Full codegen support for data-dependent bounds in persistent
        kernels is tracked separately.
        """

        @helion.kernel(autotune_effort="none")
        def data_dependent_kernel(
            x: torch.Tensor, num_elements: torch.Tensor
        ) -> torch.Tensor:
            result = x.new_zeros(x.size())
            # Data-dependent bound: num_elements is a tensor, not a SymInt
            for tile in hl.tile(num_elements, block_size=32):
                result[tile] = x[tile] + 1
            return result

        x = torch.randn([128], device=DEVICE)
        num_elements = torch.tensor(64, device=DEVICE)

        # Get the bound kernel to check what pid_types are allowed
        bound_kernel = data_dependent_kernel.bind((x, num_elements))
        config_spec = bound_kernel.config_spec

        # Verify that flat and xyz pid_types are disallowed (not in allowed list)
        self.assertNotIn("flat", config_spec.allowed_pid_types)
        self.assertNotIn("xyz", config_spec.allowed_pid_types)

        # Verify that persistent strategies are still allowed
        self.assertIn("persistent_blocked", config_spec.allowed_pid_types)
        self.assertIn("persistent_interleaved", config_spec.allowed_pid_types)

    @skipIfRefEager("Code pattern checking not applicable in ref eager mode")
    def test_data_dependent_grid_bounds_forces_persistent(self):
        """Test that data-dependent grid bounds automatically force persistent kernels.

        Note: This test verifies the config spec correctly disallows non-persistent
        strategies. Full codegen support for data-dependent bounds in persistent
        kernels is tracked separately.
        """

        @helion.kernel(autotune_effort="none")
        def data_dependent_grid_kernel(
            x: torch.Tensor, num_elements: torch.Tensor
        ) -> torch.Tensor:
            result = x.new_zeros(x.size())
            # Data-dependent bound with hl.grid
            for i in hl.grid(num_elements):
                result[i] = x[i] * 2
            return result

        x = torch.randn([128], device=DEVICE)
        num_elements = torch.tensor(64, device=DEVICE)

        # Get the bound kernel to check what pid_types are allowed
        bound_kernel = data_dependent_grid_kernel.bind((x, num_elements))
        config_spec = bound_kernel.config_spec

        # Verify that flat and xyz pid_types are disallowed (not in allowed list)
        self.assertNotIn("flat", config_spec.allowed_pid_types)
        self.assertNotIn("xyz", config_spec.allowed_pid_types)

        # Verify that persistent strategies are still allowed
        self.assertIn("persistent_blocked", config_spec.allowed_pid_types)
        self.assertIn("persistent_interleaved", config_spec.allowed_pid_types)

    @skipIfRefEager("Code pattern checking not applicable in ref eager mode")
    def test_data_dependent_tile_bounds_codegen(self):
        """Test that data-dependent tile bounds work with persistent kernels.

        This test verifies the full codegen and execution of a kernel with
        data-dependent bounds using hl.tile.
        """

        @helion.kernel(
            autotune_effort="none",
            config=helion.Config(pid_type="persistent_blocked"),
        )
        def data_dependent_kernel(
            x: torch.Tensor, num_elements: torch.Tensor
        ) -> torch.Tensor:
            result = x.new_zeros(x.size())
            # Data-dependent bound: num_elements is a tensor, not a SymInt
            for tile in hl.tile(num_elements, block_size=32):
                result[tile] = x[tile] + 1
            return result

        x = torch.randn([128], device=DEVICE)
        num_elements = torch.tensor(64, device=DEVICE)

        # Run the kernel
        code, result = code_and_output(data_dependent_kernel, (x, num_elements))

        # Verify the result - only the first 64 elements should be modified
        # Result starts as zeros, so elements beyond num_elements stay as zeros
        expected = torch.zeros_like(x)
        expected[:64] = x[:64] + 1
        torch.testing.assert_close(result, expected)

        # Verify that the code loads the data-dependent bound on device
        self.assertIn(
            "num_elements[0]" if _get_backend() == "cute" else "tl.load(num_elements)",
            code,
        )

        # Verify persistent kernel structure
        self.assertIn("total_pids", code)
        self.assertIn("virtual_pid", code)


@onlyBackends(["triton", "cute"])
class TestNumSmMultiplier(RefEagerTestBase, TestCase):
    """Test num_sm_multiplier for multi-occupancy in persistent kernels."""

    @skipIfNotCUDA()
    @skipIfRefEager("Compilation options are not used in ref eager mode")
    @skipIfCute("maxnreg is a Triton launch option; CuTe kernels do not take it")
    def test_explicit_intermediate_maxnreg(self):
        args = (
            torch.randn([128, 256], device=DEVICE),
            torch.randn([128, 256], device=DEVICE),
        )
        code, result = code_and_output(
            add_kernel,
            args,
            pid_type="persistent_blocked",
            num_sm_multiplier=3,
            maxnreg=100,
        )
        self.assertIn("maxnreg=100", code)
        torch.testing.assert_close(result, args[0] + args[1])

    @skipIfRefEager("Code pattern checking not applicable in ref eager mode")
    def test_num_sm_multiplier_blocked_grid_size(self):
        """Test that num_sm_multiplier affects grid size in blocked persistent kernels."""
        args = (
            torch.randn([128, 256], device=DEVICE),
            torch.randn([128, 256], device=DEVICE),
        )

        # Test with multiplier=1 (default)
        code_m1, result_m1 = code_and_output(
            add_kernel, args, pid_type="persistent_blocked", num_sm_multiplier=1
        )
        self.assertIn("(_NUM_SM,)", code_m1)
        self.assertIn(_blocked_pid_chunk("_NUM_SM"), code_m1)

        # Test with multiplier=2
        code_m2, result_m2 = code_and_output(
            add_kernel, args, pid_type="persistent_blocked", num_sm_multiplier=2
        )
        self.assertIn("(_NUM_SM * 2,)", code_m2)
        self.assertIn(_blocked_pid_chunk("_NUM_SM * 2"), code_m2)

        # Explicit configs may choose an intermediate occupancy point even
        # though the autotuner's default search grid remains powers of two.
        code_m3, result_m3 = code_and_output(
            add_kernel, args, pid_type="persistent_blocked", num_sm_multiplier=3
        )
        self.assertIn("(_NUM_SM * 3,)", code_m3)
        self.assertIn(_blocked_pid_chunk("_NUM_SM * 3"), code_m3)

        # Test with multiplier=4
        code_m4, result_m4 = code_and_output(
            add_kernel, args, pid_type="persistent_blocked", num_sm_multiplier=4
        )
        self.assertIn("(_NUM_SM * 4,)", code_m4)
        self.assertIn(_blocked_pid_chunk("_NUM_SM * 4"), code_m4)

        # All should produce the same result
        expected = args[0] + args[1]
        torch.testing.assert_close(result_m1, expected)
        torch.testing.assert_close(result_m2, expected)
        torch.testing.assert_close(result_m3, expected)
        torch.testing.assert_close(result_m4, expected)

    @skipIfRefEager("Code pattern checking not applicable in ref eager mode")
    def test_num_sm_multiplier_interleaved_step(self):
        """Test that num_sm_multiplier affects step in interleaved persistent kernels."""
        args = (
            torch.randn([128, 256], device=DEVICE),
            torch.randn([128, 256], device=DEVICE),
        )

        # Test with multiplier=1 (default)
        code_m1, result_m1 = code_and_output(
            add_kernel, args, pid_type="persistent_interleaved", num_sm_multiplier=1
        )
        self.assertIn("(_NUM_SM,)", code_m1)
        self.assertIn(_interleaved_pid_range("_NUM_SM", 32768), code_m1)

        # Test with multiplier=2
        code_m2, result_m2 = code_and_output(
            add_kernel, args, pid_type="persistent_interleaved", num_sm_multiplier=2
        )
        self.assertIn("(_NUM_SM * 2,)", code_m2)
        self.assertIn(_interleaved_pid_range("_NUM_SM * 2", 32768), code_m2)

        # Test with multiplier=8
        code_m8, result_m8 = code_and_output(
            add_kernel, args, pid_type="persistent_interleaved", num_sm_multiplier=8
        )
        self.assertIn("(_NUM_SM * 8,)", code_m8)
        self.assertIn(_interleaved_pid_range("_NUM_SM * 8", 32768), code_m8)

        # All should produce the same result
        expected = args[0] + args[1]
        torch.testing.assert_close(result_m1, expected)
        torch.testing.assert_close(result_m2, expected)
        torch.testing.assert_close(result_m8, expected)

    @skipIfRefEager("Code pattern checking not applicable in ref eager mode")
    def test_num_sm_multiplier_matmul_correctness(self):
        """Test that matmul works correctly with different num_sm_multiplier values."""
        args = (
            torch.randn([64, 128], device=DEVICE),
            torch.randn([128, 96], device=DEVICE),
        )
        expected = torch.matmul(args[0], args[1])

        for multiplier in [1, 2, 4, 8]:
            for pid_type in ["persistent_blocked", "persistent_interleaved"]:
                _, result = code_and_output(
                    matmul_kernel,
                    args,
                    block_sizes=[32, 32, 32],
                    pid_type=pid_type,
                    num_sm_multiplier=multiplier,
                )
                torch.testing.assert_close(
                    result,
                    expected,
                    atol=1e-1,
                    rtol=1e-2,
                    msg=f"Failed with pid_type={pid_type}, num_sm_multiplier={multiplier}",
                )

    @skipIfRefEager("num_sm_multiplier validation is only enforced in compiled mode")
    def test_num_sm_multiplier_rejects_non_persistent(self):
        """Test that num_sm_multiplier raises error with non-persistent pid_type."""
        args = (
            torch.randn([128, 256], device=DEVICE),
            torch.randn([128, 256], device=DEVICE),
        )

        # Test that flat + num_sm_multiplier > 1 raises error
        with self.assertRaises(helion.exc.InvalidConfig) as ctx:
            code_and_output(add_kernel, args, pid_type="flat", num_sm_multiplier=2)
        self.assertIn("num_sm_multiplier=2", str(ctx.exception))
        self.assertIn("persistent", str(ctx.exception))

        # Test that xyz + num_sm_multiplier > 1 raises error
        with self.assertRaises(helion.exc.InvalidConfig) as ctx:
            code_and_output(add_kernel, args, pid_type="xyz", num_sm_multiplier=4)
        self.assertIn("num_sm_multiplier=4", str(ctx.exception))
        self.assertIn("persistent", str(ctx.exception))

        # Test that flat + num_sm_multiplier=1 is allowed (default)
        code, result = code_and_output(
            add_kernel, args, pid_type="flat", num_sm_multiplier=1
        )
        expected = args[0] + args[1]
        torch.testing.assert_close(result, expected)


if __name__ == "__main__":
    unittest.main()
