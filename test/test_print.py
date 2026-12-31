from __future__ import annotations

import math
import os
from pathlib import Path
import unittest

import pytest
import torch

from helion.runtime.settings import _get_backend

if _get_backend() in ("triton", "tileir"):
    import triton.runtime.interpreter as triton_interpreter

import helion
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfTileIR
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl


@pytest.fixture(autouse=True)
def _store_capfd_on_class(request, capfd):
    """
    Expose pytest's capfd fixture as `self._capfd` inside the TestPrint class
    (works for unittest.TestCase-style tests).
    """
    if request.cls is not None:
        request.cls._capfd = capfd


@onlyBackends(["triton", "cute"])
class TestPrint(RefEagerTestDisabled, TestCase):
    def assert_print_in_code(self, code: str, prefix: str, num_values: int = 0) -> None:
        """Assert that print codegen for the given prefix is in the generated code."""
        if _get_backend() == "cute":
            fmt = prefix + " ".join(["{}"] * num_values)
            self.assertIn(f"'{fmt}'", code)
            self.assertIn(f"cute.printf('{fmt}'", code)
        else:
            self.assertIn(f"'{prefix}'", code)
            self.assertIn(f"tl.device_print('{prefix}'", code)

    def _synchronize_device_prints(self, result: object) -> None:
        if isinstance(result, torch.Tensor) and result.device.type == DEVICE.type:
            if result.device.type == "xpu":
                # Work around https://github.com/pytorch/pytorch/issues/208988:
                # torch.accelerator.synchronize() calls zeDeviceSynchronize on XPU,
                # which does not flush the device printf buffer; stream sync does.
                torch.xpu.current_stream(result.device).synchronize()
            torch.accelerator.synchronize()

    def run_kernel_and_capture_output(self, kernel_fn, args):
        """Helper to run kernel and capture output"""
        if hasattr(self, "_capfd"):
            # Using pytest - use capfd for cleaner output capture

            # Reset kernel to ensure compilation happens
            kernel_fn.reset()
            code, result = code_and_output(kernel_fn, args)

            # Wait for any device prints to reach the host
            self._synchronize_device_prints(result)

            # Grab what pytest captured:  stdout + stderr
            out, err = self._capfd.readouterr()
            return code, result, out + err
        # Running with unittest directly - use file descriptor redirection
        import sys
        import tempfile

        # Reset kernel to ensure compilation happens
        kernel_fn.reset()

        # Create a temporary file to capture output
        with tempfile.NamedTemporaryFile(mode="w+", delete=False) as temp_file:
            temp_filename = temp_file.name

        # Save original stdout file descriptor
        stdout_fd = sys.stdout.fileno()
        stdout_copy = os.dup(stdout_fd)

        try:
            # Open temp file and redirect stdout to it at the file descriptor level
            with open(temp_filename, "w+") as f:
                os.dup2(f.fileno(), stdout_fd)
                sys.stdout.flush()

                # Get the generated code and result
                code, result = code_and_output(kernel_fn, args)

                # Force GPU synchronization to ensure all device prints complete
                self._synchronize_device_prints(result)

                # Ensure all output is flushed
                sys.stdout.flush()

            # Read captured output
            output_str = Path(temp_filename).read_text()

        finally:
            # Restore original stdout
            os.dup2(stdout_copy, stdout_fd)
            os.close(stdout_copy)
            # Clean up temp file
            os.unlink(temp_filename)

        return code, result, output_str

    def run_test_with_and_without_triton_interpret_envvar(self, test_func):
        """Helper to run a test function with and without TRITON_INTERPRET=1"""
        if _get_backend() == "cute":
            test_func(interpret_mode=False)
            return

        original_env = os.environ.get("TRITON_INTERPRET")

        try:
            # First run without TRITON_INTERPRET
            if original_env:
                os.environ.pop("TRITON_INTERPRET", None)
            test_func(interpret_mode=False)

            if not hasattr(triton_interpreter, "_MISSING"):
                return  # see https://github.com/triton-lang/triton/pull/8735
            os.environ["TRITON_INTERPRET"] = "1"
            test_func(interpret_mode=True)
        finally:
            # Restore original env
            if original_env is None:
                os.environ.pop("TRITON_INTERPRET", None)
            else:
                os.environ["TRITON_INTERPRET"] = original_env

    def test_basic_print(self):
        """Test basic print with prefix and tensor values"""

        def run_test(interpret_mode):
            @helion.kernel
            def print_kernel(x: torch.Tensor) -> torch.Tensor:
                out = torch.empty_like(x)
                m, n = x.shape
                for tile_m, tile_n in hl.tile([m, n]):
                    val = x[tile_m, tile_n]
                    print("tensor value: ", val)
                    out[tile_m, tile_n] = val * 2
                return out

            x = torch.ones([2, 2], device=DEVICE) * 42.0  # Use predictable values

            # Run kernel and capture output
            code, result, output = self.run_kernel_and_capture_output(
                print_kernel, (x,)
            )
            torch.testing.assert_close(result, x * 2)

            # Check that print is generated in the code
            self.assert_print_in_code(code, "tensor value: ", num_values=1)

            # On ROCm the HIP device printf buffer (12KB) may truncate some
            # output lines, so check the whole output rather than every line.
            self.assertIn("tensor value:", output)
            self.assertIn("42", output)

        self.run_test_with_and_without_triton_interpret_envvar(run_test)

    def test_print_multiple_tensors(self):
        """Test print with multiple tensor arguments"""

        def run_test(interpret_mode):
            @helion.kernel
            def print_multi_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                out = torch.empty_like(x)
                m, n = x.shape
                for tile_m, tile_n in hl.tile([m, n]):
                    x_val = x[tile_m, tile_n]
                    y_val = y[tile_m, tile_n]
                    print("x and y: ", x_val, y_val)
                    out[tile_m, tile_n] = x_val + y_val
                return out

            x = torch.ones([2, 2], device=DEVICE) * 10.0
            y = torch.ones([2, 2], device=DEVICE) * 20.0

            # Run kernel and capture output
            code, result, output = self.run_kernel_and_capture_output(
                print_multi_kernel, (x, y)
            )
            torch.testing.assert_close(result, x + y)

            self.assert_print_in_code(code, "x and y: ", num_values=2)

            self.assertIn("x and y:", output)
            self.assertTrue("10" in output or "20" in output)

        self.run_test_with_and_without_triton_interpret_envvar(run_test)

    def assert_print_type_error(self, kernel: helion.Kernel, message: str) -> None:
        with (
            cpu_render_target(),
            pytest.raises(helion.exc.TypeInferenceError, match=message),
        ):
            cpu_bind(kernel, (torch.empty(4),))

    @pytest.mark.cpu_only
    def test_device_print_tile_begin_diagnostic(self) -> None:
        @helion.kernel
        def print_begin(x: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(x.size(0)):
                hl.device_print("begin", tile.begin)
            return x

        self.assert_print_type_error(print_begin, r"Argument 1 is .*not a tensor")

    @pytest.mark.cpu_only
    def test_print_no_prefix_error(self) -> None:
        @helion.kernel
        def missing(x: torch.Tensor) -> None:
            for _ in hl.tile(x.size(0)):
                print()

        self.assert_print_type_error(
            missing, r"print\(\) requires at least one argument"
        )

    @pytest.mark.cpu_only
    def test_print_non_string_prefix_error(self) -> None:
        @helion.kernel
        def bad_prefix(x: torch.Tensor) -> None:
            for tile in hl.tile(x.size(0)):
                print(123, x[tile])

        self.assert_print_type_error(
            bad_prefix, r"First argument to print\(\) must be a string prefix"
        )

    @pytest.mark.cpu_only
    def test_print_compile_time_value_error(self) -> None:
        """A tensor shape used as a print value raises during type inference."""

        @helion.kernel
        def shape(x: torch.Tensor) -> None:
            size = x.size(0)
            for _ in hl.tile(size):
                print("shape: ", size)

        self.assert_print_type_error(
            shape, r"print\(\) only supports runtime tensor values"
        )

    @pytest.mark.cpu_only
    def test_device_print_duplicate_prefix_error(self) -> None:
        @helion.kernel
        def duplicate(x: torch.Tensor) -> None:
            for _ in hl.tile(x.size(0)):
                hl.device_print("first", prefix="second")

        @helion.kernel
        def duplicate_keyword(x: torch.Tensor) -> None:
            for _ in hl.tile(x.size(0)):
                options = {"prefix": "second"}
                hl.device_print(prefix="first", **options)

        self.assert_print_type_error(duplicate, "multiple values for argument 'prefix'")
        self.assert_print_type_error(
            duplicate_keyword, "multiple values for keyword argument 'prefix'"
        )

    @pytest.mark.cpu_only
    def test_builtin_print_rejects_keyword_prefix(self) -> None:
        @helion.kernel
        def builtin(x: torch.Tensor) -> None:
            for _ in hl.tile(x.size(0)):
                print(prefix="begin")

        self.assert_print_type_error(builtin, "invalid keyword argument for print")

    @pytest.mark.cpu_only
    def test_device_print_rejects_origin_keyword(self) -> None:
        @helion.kernel
        def unexpected_origin(x: torch.Tensor) -> None:
            for _ in hl.tile(x.size(0)):
                hl.device_print("begin", origin=0)

        self.assert_print_type_error(
            unexpected_origin, "unexpected keyword argument 'origin'"
        )

    def test_print_prefix_only(self):
        def run_test(interpret_mode):
            @helion.kernel
            def print_message_kernel(x: torch.Tensor, prefix: str) -> torch.Tensor:
                out = torch.empty_like(x)
                m, n = x.shape
                for tile_m, tile_n in hl.tile([m, n]):
                    print("processing tile")
                    hl.device_print(prefix=prefix)
                    out[tile_m, tile_n] = x[tile_m, tile_n] * 2
                return out

            x = torch.ones([2, 2], device=DEVICE)

            code, result, output = self.run_kernel_and_capture_output(
                print_message_kernel, (x, "keyword prefix")
            )
            torch.testing.assert_close(result, x * 2)

            self.assert_print_in_code(code, "processing tile")
            self.assert_print_in_code(code, "keyword prefix")

            if not interpret_mode:
                self.assertIn("processing tile", output)
                self.assertIn("keyword prefix", output)

        self.run_test_with_and_without_triton_interpret_envvar(run_test)

    def test_print_in_nested_loops(self):
        def run_test(interpret_mode):
            @helion.kernel
            def print_nested_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                m, k = x.shape
                k2, n = y.shape
                assert k == k2
                out = torch.zeros([m, n], device=x.device, dtype=x.dtype)

                for tile_m, tile_n in hl.tile([m, n]):
                    acc = hl.zeros([tile_m, tile_n], dtype=x.dtype)
                    for tile_k in hl.tile(k):
                        x_val = x[tile_m, tile_k]
                        y_val = y[tile_k, tile_n]
                        print("inner loop x: ", x_val)
                        print("inner loop y: ", y_val)
                        acc = torch.addmm(acc, x_val, y_val)
                    print("accumulator: ", acc)
                    out[tile_m, tile_n] = acc
                return out

            x = torch.ones([16, 16], device=DEVICE) * 2.0
            y = torch.ones([16, 16], device=DEVICE) * 3.0

            code, result, output = self.run_kernel_and_capture_output(
                print_nested_kernel, (x, y)
            )
            expected = x @ y
            torch.testing.assert_close(result, expected)

            self.assert_print_in_code(code, "inner loop x: ", num_values=1)
            self.assert_print_in_code(code, "inner loop y: ", num_values=1)
            self.assert_print_in_code(code, "accumulator: ", num_values=1)

            self.assertIn("inner loop x:", output)
            self.assertIn("inner loop y:", output)
            self.assertIn("accumulator:", output)
            self.assertIn("2.", output)
            self.assertIn("3.", output)
            self.assertIn("96.", output)

        self.run_test_with_and_without_triton_interpret_envvar(run_test)

    def test_print_outside_tile_loops(self):
        """Test print statements outside tile loops"""

        def run_test(interpret_mode):
            @helion.kernel
            def print_outside_kernel(x: torch.Tensor) -> torch.Tensor:
                out = torch.empty_like(x)
                m, n = x.shape

                # Print outside tile loops
                print("starting kernel")

                for tile_m, tile_n in hl.tile([m, n]):
                    out[tile_m, tile_n] = x[tile_m, tile_n] * 2
                return out

            x = torch.ones([2, 2], device=DEVICE)

            # Run kernel and capture output
            code, result, output = self.run_kernel_and_capture_output(
                print_outside_kernel, (x,)
            )
            torch.testing.assert_close(result, x * 2)

            self.assertIn("print('starting kernel')", code)
            self.assertIn("starting kernel", output)

        self.run_test_with_and_without_triton_interpret_envvar(run_test)

    def test_print_with_conditional(self):
        """Test print with conditional statements"""

        def run_test(interpret_mode):
            @helion.kernel
            def print_conditional_kernel(x: torch.Tensor) -> torch.Tensor:
                out = torch.empty_like(x)
                m, n = x.shape
                for tile_m, tile_n in hl.tile([m, n]):
                    val = x[tile_m, tile_n]
                    mask = val > 0
                    print("value is positive: ", val)
                    print("value sign: ", torch.where(mask, 1.0, -1.0))
                    out[tile_m, tile_n] = torch.where(mask, val * 2, val * 3)
                return out

            x = torch.tensor([[1.0, 2.0], [3.0, -4.0]], device=DEVICE)

            code, result, output = self.run_kernel_and_capture_output(
                print_conditional_kernel, (x,)
            )
            expected = torch.where(x > 0, x * 2, x * 3)
            torch.testing.assert_close(result, expected)

            self.assert_print_in_code(code, "value is positive: ", num_values=1)
            self.assert_print_in_code(code, "value sign: ", num_values=1)

            self.assertIn("value is positive:", output)
            self.assertIn("value sign:", output)

        self.run_test_with_and_without_triton_interpret_envvar(run_test)

    def test_print_computed_values(self):
        """Test print with computed/derived values"""

        def run_test(interpret_mode):
            @helion.kernel
            def print_computed_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                out = torch.empty_like(x)
                m, n = x.shape
                for tile_m, tile_n in hl.tile([m, n]):
                    x_val = x[tile_m, tile_n]
                    y_val = y[tile_m, tile_n]
                    sum_val = x_val + y_val
                    prod_val = x_val * y_val
                    print("sum: ", sum_val)
                    print("product: ", prod_val)
                    print("x/y ratio: ", x_val / y_val)
                    out[tile_m, tile_n] = sum_val + prod_val
                return out

            x = torch.tensor([[6.0, 8.0]], device=DEVICE)
            y = torch.tensor([[2.0, 4.0]], device=DEVICE)

            code, result, output = self.run_kernel_and_capture_output(
                print_computed_kernel, (x, y)
            )
            torch.testing.assert_close(result, x + y + x * y)

            self.assert_print_in_code(code, "sum: ", num_values=1)
            self.assert_print_in_code(code, "product: ", num_values=1)
            self.assert_print_in_code(code, "x/y ratio: ", num_values=1)

            self.assertIn("sum:", output)
            self.assertIn("product:", output)
            self.assertIn("x/y ratio:", output)

        self.run_test_with_and_without_triton_interpret_envvar(run_test)

    @skipIfTileIR("TileIR's device print output lacks the 'row sum: <value>' lines")
    def test_print_reduction(self):
        """Test print reduction output"""

        def run_test(interpret_mode):
            @helion.kernel
            def print_reduction_kernel(x: torch.Tensor) -> torch.Tensor:
                m, n = x.shape
                out = torch.zeros([m], device=x.device, dtype=x.dtype)

                # Simple reduction using built-in sum
                for tile_m in hl.tile(m):
                    row_data = x[tile_m, :]
                    # Do the reduction
                    row_sum = row_data.sum(-1)
                    print("row sum: ", row_sum)
                    out[tile_m] = row_sum
                return out

            # Use smaller tensor for testing
            x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=DEVICE)

            # Run kernel and capture output
            code, result, output = self.run_kernel_and_capture_output(
                print_reduction_kernel, (x,)
            )
            torch.testing.assert_close(result, x.sum(dim=1))

            # Check that prints are generated
            self.assert_print_in_code(code, "row sum: ", 1)

            # The process may write unrelated lines (e.g. library logging) too.
            output_lines = [line for line in output.split("\n") if "row sum" in line]
            self.assertGreater(
                len(output_lines), 0, "Expected print output to be captured"
            )
            for line in output_lines:
                self.assertTrue("row sum: 6" in line or "row sum: 15" in line)

        self.run_test_with_and_without_triton_interpret_envvar(run_test)

    def test_print_multiple_data_types(self):
        """Test print with different tensor data types"""

        def run_test(interpret_mode):
            @helion.kernel
            def print_dtypes_kernel(
                x_float: torch.Tensor, x_int: torch.Tensor
            ) -> torch.Tensor:
                out = torch.empty_like(x_float)
                m, n = x_float.shape
                for tile_m, tile_n in hl.tile([m, n]):
                    f_val = x_float[tile_m, tile_n]
                    i_val = x_int[tile_m, tile_n]
                    print("float val: ", f_val)
                    print("int val: ", i_val)
                    # Convert int to float for output
                    out[tile_m, tile_n] = f_val + i_val.to(x_float.dtype)
                return out

            x_float = torch.tensor(
                [[math.pi, math.e]], device=DEVICE, dtype=torch.float32
            )
            x_int = torch.tensor([[42, 100]], device=DEVICE, dtype=torch.int32)

            # Run kernel and capture output
            code, result, output = self.run_kernel_and_capture_output(
                print_dtypes_kernel, (x_float, x_int)
            )
            torch.testing.assert_close(result, x_float + x_int.float())

            # Check that prints are generated
            self.assert_print_in_code(code, "float val: ", num_values=1)
            self.assert_print_in_code(code, "int val: ", num_values=1)

            self.assertIn("float val:", output)
            self.assertIn("int val:", output)
            self.assertTrue("3.14" in output or "2.71" in output)
            self.assertTrue("42" in output or "100" in output)

        self.run_test_with_and_without_triton_interpret_envvar(run_test)

    def test_print_with_starred_args(self):
        """Test print with starred/unpacked arguments"""

        def run_test(interpret_mode):
            @helion.kernel
            def print_starred_kernel(
                x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
            ) -> torch.Tensor:
                out = torch.empty_like(x)
                m, n = x.shape
                for tile_m, tile_n in hl.tile([m, n]):
                    x_val = x[tile_m, tile_n]
                    y_val = y[tile_m, tile_n]
                    z_val = z[tile_m, tile_n]

                    # Create a list of values and unpack with *
                    values = [x_val, y_val, z_val]
                    print("unpacked values: ", *values)

                    # Also test with tuple unpacking
                    tuple_values = (x_val + 1, y_val + 1, z_val + 1)
                    print("unpacked tuple: ", *tuple_values)

                    out[tile_m, tile_n] = x_val + y_val + z_val
                return out

            x = torch.tensor([[1.0, 2.0]], device=DEVICE)
            y = torch.tensor([[3.0, 4.0]], device=DEVICE)
            z = torch.tensor([[5.0, 6.0]], device=DEVICE)

            # Run kernel and capture output
            code, result, output = self.run_kernel_and_capture_output(
                print_starred_kernel, (x, y, z)
            )
            torch.testing.assert_close(result, x + y + z)

            # Check that print is generated with multiple arguments
            self.assert_print_in_code(code, "unpacked values: ", num_values=3)
            self.assert_print_in_code(code, "unpacked tuple: ", num_values=3)

            self.assertTrue("unpacked values:" in output or "unpacked tuple:" in output)

        self.run_test_with_and_without_triton_interpret_envvar(run_test)


if __name__ == "__main__":
    unittest.main()
