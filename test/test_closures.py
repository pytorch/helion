from __future__ import annotations

import functools
from pathlib import Path
import unittest

import torch

import helion
from helion._testing import DEVICE
from helion._testing import RefEagerTestBase
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import import_path
from helion._testing import onlyBackends
import helion.language as hl
from helion.language import atomic_add
from helion.language._decorators import is_api_func
from helion.language._decorators import is_api_func_itself
from helion.language._decorators import is_device_op_wrapper

basic_kernels = import_path(Path(__file__).parent / "data/basic_kernels.py")


# Initialized lazily in setUp() to avoid CUDA init at import time,
# which causes "CUDA unknown error" with pytest-xdist worker spawning.
global_tensor = None


@helion.kernel(static_shapes=False)
def sin_func_arg(a, fn) -> torch.Tensor:
    out = torch.empty_like(a)
    for tile in hl.tile(a.size()):
        out[tile] = fn(torch.sin(a[tile]), tile)
    return out


@helion.kernel(static_shapes=True)
def sin_func_arg_static(a, fn) -> torch.Tensor:
    out = torch.empty_like(a)
    for tile in hl.tile(a.size()):
        out[tile] = fn(torch.sin(a[tile]), tile)
    return out


# Helion API functions that the kernels below take out of a module's containers
_UPDATES = {"add": hl.atomic_add, "store": hl.store, "load": hl.load}
_EXTREMA = [hl.atomic_max, (hl.atomic_min,)]


@helion.kernel
def api_functions_from_containers(
    x: torch.Tensor,
    total: torch.Tensor,
    largest: torch.Tensor,
    smallest: torch.Tensor,
    copy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    for tile in hl.tile(x.size(0)):
        _UPDATES["add"](total, [tile], x[tile])
        _EXTREMA[0](largest, [tile], x[tile])
        _EXTREMA[1][0](smallest, [tile], x[tile])
        _UPDATES["store"](copy, [tile], x[tile])
    return total, largest, smallest, copy


@helion.kernel
def api_function_from_a_dict_beside_a_store(
    x: torch.Tensor, total: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        _UPDATES["add"](total, [tile], x[tile])
        out[tile] = x[tile] * 2
    return out, total


@helion.kernel
def api_function_from_a_dict_in_two_dims(
    x: torch.Tensor, total: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
        _UPDATES["add"](total, [tile_r, tile_c], x[tile_r, tile_c])
    return total


@helion.kernel
def api_function_from_a_dict_with_its_result(
    x: torch.Tensor, total: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    old = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        old[tile] = _UPDATES["add"](total, [tile], x[tile])
    return old, total


@helion.kernel
def api_load_from_a_dict(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = _UPDATES["load"](x, [tile]) + 1
    return out


def add_by_an_imported_name(total, tile, value):
    atomic_add(total, [tile], value)


def _adding_through_a_cell(update):
    def add(total, tile, value):
        update(total, [tile], value)

    return add


# Helpers that a kernel takes out of a module's dict are lifted, as a helper
# passed as an argument is: their globals and closure cells become values of
# the trace
_HELPERS = {
    "imported": add_by_an_imported_name,
    "cell": _adding_through_a_cell(hl.atomic_add),
}


@helion.kernel
def api_function_in_a_fn_arg(
    x: torch.Tensor, total: torch.Tensor, fn
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        fn(total, tile, x[tile])
        out[tile] = x[tile] * 2
    return out, total


@helion.kernel
def api_function_in_helpers_from_a_dict(
    x: torch.Tensor, first: torch.Tensor, second: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        _HELPERS["imported"](first, tile, x[tile])
        _HELPERS["cell"](second, tile, x[tile])
        out[tile] = x[tile] * 2
    return out, first, second


@helion.kernel
def update_in_a_fn_arg(
    x: torch.Tensor, total: torch.Tensor, fn
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        fn(total, [tile], x[tile])
        out[tile] = x[tile] * 2
    return out, total


# User's wrappers that carry an API function's attributes, which
# ``functools.wraps`` copies: one of a device operation, with a calling
# convention of its own, and one of a device loop
@functools.wraps(hl.atomic_add)
def _add_at(total, tile, value):
    return hl.atomic_add(total, [tile], value)


@functools.wraps(hl.tile)
def _tile_over(n):
    return hl.tile(n)


@helion.kernel
def wrapper_of_a_device_operation_by_name(
    x: torch.Tensor, total: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        _add_at(total, tile, x[tile])
        out[tile] = x[tile] * 2
    return out, total


@helion.kernel
def wrapper_of_a_device_loop_by_name(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in _tile_over(x.size(0)):
        out[tile] = x[tile] + 1
    return out


# A wrapper of ``hl.device_print``, a device operation too, with a calling
# convention of its own
@functools.wraps(hl.device_print)
def _show(values):
    hl.device_print("values =", values)


@helion.kernel
def wrapper_of_device_print_by_name(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        _show(x[tile])
        out[tile] = x[tile] * 2
    return out


@onlyBackends(["triton", "cute"])
class TestClosures(RefEagerTestBase, TestCase):
    def setUp(self):
        super().setUp()
        global global_tensor
        if global_tensor is None:
            global_tensor = torch.randn([512], device=DEVICE)
        basic_kernels._init_globals()

    def test_add_global(self):
        args = (torch.randn([512, 512], device=DEVICE),)
        code, out = code_and_output(basic_kernels.use_globals, args)
        torch.testing.assert_close(
            out,
            torch.sin(args[0] + basic_kernels.global_tensor[None, :])
            + basic_kernels.global_float,
        )

    def test_fn_arg_with_global(self):
        def fn_with_global(x, tile) -> torch.Tensor:
            return x + global_tensor[tile]

        args = (torch.randn([512], device=DEVICE), fn_with_global)
        code, out = code_and_output(sin_func_arg, args)
        torch.testing.assert_close(out, args[0].sin() + global_tensor)

    def test_fn_arg_with_global_static_shapes(self):
        # A static-shapes kernel fakes a global tensor through
        # ``torch.empty_strided``; the function argument reads the global again
        # while the device body is traced, and that allocation used to be
        # recorded as a device node without a host origin (a KeyError in
        # codegen).  Lifted globals are now faked once per host function.
        def fn_with_global(x, tile) -> torch.Tensor:
            return x + global_tensor[tile]

        args = (torch.randn([512], device=DEVICE), fn_with_global)
        code, out = code_and_output(sin_func_arg_static, args)
        torch.testing.assert_close(out, args[0].sin() + global_tensor)
        # Passed through as the module attribute, not re-allocated on device.
        self.assertIn("_source_module.global_tensor", code)
        self.assertNotIn("empty_strided", code)

    def test_lambda_arg_with_global_static_shapes(self):
        args = (
            torch.randn([512], device=DEVICE),
            lambda x, tile: x + global_tensor[tile],
        )
        code, out = code_and_output(sin_func_arg_static, args)
        torch.testing.assert_close(out, args[0].sin() + global_tensor)

    def test_fn_arg_with_global_different_file(self):
        args = (torch.randn([512], device=DEVICE), basic_kernels.add_global_float)
        code, out = code_and_output(sin_func_arg, args)
        torch.testing.assert_close(out, args[0].sin() + basic_kernels.global_float)

    def test_fn_arg_from_different_file_uses_library_import(self):
        # ``torch`` in a function from another module is the module the
        # generated code imports, so it is used directly, not imported from
        # that module.
        args = (torch.randn([512], device=DEVICE), basic_kernels.sigmoid_with_torch)
        code, out = code_and_output(sin_func_arg, args)
        torch.testing.assert_close(out, torch.sigmoid(args[0].sin()))
        self.assertNotIn("_global_source", code)

    def test_fn_arg_with_closure(self):
        def fn_with_closure(x, tile) -> torch.Tensor:
            return x + closure_tensor[tile]

        closure_tensor = torch.randn([512], device=DEVICE)
        args = (torch.randn([512], device=DEVICE), fn_with_closure)
        code, out = code_and_output(sin_func_arg, args)
        torch.testing.assert_close(out, args[0].sin() + closure_tensor)

    def test_fn_arg_with_nested_closure(self):
        def fn_with_closure_a(x, tile) -> torch.Tensor:
            return x + closure_tensor[tile]

        def fn_with_closure_b(x, tile) -> torch.Tensor:
            return fn_with_closure_a(x, tile) + int_closure

        closure_tensor = torch.randn([512], device=DEVICE)
        int_closure = 42
        args = (torch.randn([512], device=DEVICE), fn_with_closure_b)
        code, out = code_and_output(sin_func_arg, args)
        torch.testing.assert_close(out, args[0].sin() + closure_tensor + int_closure)

    def test_fn_arg_default_closure_values_specialize(self):
        # A default of the callable argument is baked into the kernel with
        # everything it closes over (``lift_closures`` passes defaults through
        # raw), so a default lambda's cell value is part of the specialization:
        # the 7.5 call must not reuse the kernel compiled for 2.5.
        def closing_over(value):
            return lambda t: t * value

        def with_scale(scale_fn):
            def apply(t, scale=scale_fn):
                return scale(t)

            return apply

        @helion.kernel(static_shapes=False)
        def scale_with(x: torch.Tensor, fn) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = fn(x[tile])
            return out

        x = torch.randn([512], device=DEVICE)
        _, out_2_5 = code_and_output(scale_with, (x, with_scale(closing_over(2.5))))
        torch.testing.assert_close(out_2_5, x * 2.5)
        _, out_7_5 = code_and_output(scale_with, (x, with_scale(closing_over(7.5))))
        torch.testing.assert_close(out_7_5, x * 7.5)
        bound_7_5 = scale_with.bind((x, with_scale(closing_over(7.5))))
        self.assertIsNot(bound_7_5, scale_with.bind((x, with_scale(closing_over(2.5)))))
        # a rebuilt default with the same cell value shares the specialization
        self.assertIs(bound_7_5, scale_with.bind((x, with_scale(closing_over(7.5)))))

    def test_fn_called_on_host(self):
        def alloc(x):
            return torch.empty_like(x)

        @helion.kernel
        def call_func_arg_on_host(a, alloc) -> torch.Tensor:
            out = alloc(a)
            for tile in hl.tile(a.size()):
                out[tile] = a[tile].sin()
            return out

        args = (torch.randn([512], device=DEVICE), alloc)
        code, out = code_and_output(call_func_arg_on_host, args)
        torch.testing.assert_close(out, args[0].sin())

    def test_nested_def_simple(self):
        @helion.kernel
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)

            def double(a):
                return a * 2.0

            for tile in hl.tile(x.size(0)):
                out[tile] = double(x[tile])
            return out

        x = torch.randn(128, device=DEVICE)
        code, result = code_and_output(fn, (x,))
        torch.testing.assert_close(result, x * 2.0)

    def test_nested_def_closure(self):
        @helion.kernel
        def fn(x: torch.Tensor, scale: float) -> torch.Tensor:
            out = torch.empty_like(x)

            def transform(a):
                return a * scale

            for tile in hl.tile(x.size(0)):
                out[tile] = transform(x[tile])
            return out

        x = torch.randn(128, device=DEVICE)
        code, result = code_and_output(fn, (x, 3.0))
        torch.testing.assert_close(result, x * 3.0)

    def test_nested_def_multi_stmt(self):
        @helion.kernel
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)

            def clamp_and_scale(a):
                clamped = torch.clamp(a, min=0.0)
                return clamped * 2.0

            for tile in hl.tile(x.size(0)):
                out[tile] = clamp_and_scale(x[tile])
            return out

        x = torch.randn(128, device=DEVICE)
        code, result = code_and_output(fn, (x,))
        torch.testing.assert_close(result, torch.clamp(x, min=0.0) * 2.0)

    def test_nested_def_multi_args(self):
        @helion.kernel
        def fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)

            def weighted_add(a, b):
                return a * 0.7 + b * 0.3

            for tile in hl.tile(x.size(0)):
                out[tile] = weighted_add(x[tile], y[tile])
            return out

        x = torch.randn(128, device=DEVICE)
        y = torch.randn(128, device=DEVICE)
        code, result = code_and_output(fn, (x, y))
        torch.testing.assert_close(result, x * 0.7 + y * 0.3)

    def test_nested_def_calls_nested_def(self):
        @helion.kernel
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)

            def a(v):
                return v * 2.0

            def b(v):
                return a(v) + 1.0

            for tile in hl.tile(x.size(0)):
                out[tile] = b(x[tile])
            return out

        x = torch.randn(128, device=DEVICE)
        _, result = code_and_output(fn, (x,))
        torch.testing.assert_close(result, x * 2.0 + 1.0)

    def test_nested_def_tuple_return_unpack(self):
        @helion.kernel
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)

            def pair(v):
                return v * 2.0, v * 3.0

            for tile in hl.tile(x.size(0)):
                a, b = pair(x[tile])
                out[tile] = a + b
            return out

        x = torch.randn(128, device=DEVICE)
        _, result = code_and_output(fn, (x,))
        torch.testing.assert_close(result, x * 5.0)

    def test_nested_def_alias(self):
        @helion.kernel
        def fn(x: torch.tensor) -> torch.tensor:
            out = torch.empty_like(x)

            def double(v):
                return v * 2.0

            g = double
            for tile in hl.tile(x.size(0)):
                out[tile] = g(x[tile])
            return out

        x = torch.randn(128, device=DEVICE)
        _, result = code_and_output(fn, (x,))
        torch.testing.assert_close(result, x * 2.0)

    def test_nested_def_in_control_flow(self):
        # A nested function defined inside a branch is still callable afterwards.
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            if x.size(0) > 0:

                def double(a):
                    return a * 2.0

            for tile in hl.tile(x.size(0)):
                out[tile] = double(x[tile])
            return out

        x = torch.randn(128, device=DEVICE)
        _, result = code_and_output(fn, (x,))
        torch.testing.assert_close(result, x * 2.0)

    def test_nested_def_dead_code_after_return(self):
        @helion.kernel
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)

            def f(a):  # noqa: RET503
                b = a * 2.0
                return b  # noqa: RET504
                # dead code
                c = a * 3.0  # noqa: F841

            for tile in hl.tile(x.size(0)):
                out[tile] = f(x[tile])
            return out

        x = torch.randn(128, device=DEVICE)
        _, result = code_and_output(fn, (x,))
        torch.testing.assert_close(result, x * 2.0)

    def test_nested_def_called_on_host(self):
        @helion.kernel
        def fn(x: torch.Tensor) -> torch.Tensor:
            def allocate():
                return torch.empty_like(x)

            out = allocate()

            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] * 2.0
            return out

        x = torch.randn(128, device=DEVICE)
        _, result = code_and_output(fn, (x,))
        torch.testing.assert_close(result, x * 2.0)

    def test_api_functions_from_containers_keep_their_side_effects(self):
        # A Helion API function that a kernel takes out of a module's dict,
        # list or tuple is the function ``helion.language`` exports, and not a
        # lifted copy of it: the device graph keeps a call whose result is
        # not used for the function that ``has_side_effect`` registered.
        # With a copy the first kernel had no statement left
        # (EmptyDeviceLoopAfterDCE), and the second and the third compiled
        # without their atomic.
        x = torch.arange(-40, 88, dtype=torch.int32, device=DEVICE)
        _, (total, largest, smallest, copy) = code_and_output(
            api_functions_from_containers,
            (
                x,
                torch.full_like(x, 100),
                torch.full_like(x, 7),
                torch.full_like(x, 7),
                torch.zeros_like(x),
            ),
        )
        torch.testing.assert_close(total, x + 100)
        torch.testing.assert_close(largest, x.clamp(min=7))
        torch.testing.assert_close(smallest, x.clamp(max=7))
        torch.testing.assert_close(copy, x)

        _, (out, total) = code_and_output(
            api_function_from_a_dict_beside_a_store, (x, torch.full_like(x, 100))
        )
        torch.testing.assert_close(out, x * 2)
        torch.testing.assert_close(total, x + 100)

        grid = x.reshape(16, 8)
        _, total = code_and_output(
            api_function_from_a_dict_in_two_dims, (grid, torch.full_like(grid, 100))
        )
        torch.testing.assert_close(total, grid + 100)

        # A result that is used kept the call; the atomic is the same.
        _, (old, total) = code_and_output(
            api_function_from_a_dict_with_its_result, (x, torch.full_like(x, 100))
        )
        torch.testing.assert_close(old, torch.full_like(x, 100))
        torch.testing.assert_close(total, x + 100)

        # ``hl.load`` out of the dict: its node had no ``indexing`` slot, and
        # Triton's default config failed for it.
        _, out = code_and_output(api_load_from_a_dict, (x,))
        torch.testing.assert_close(out, x + 1)

    def test_api_functions_in_lifted_helpers_keep_their_side_effects(self):
        # A helper that is passed as an argument or taken out of a module's
        # dict is lifted: the globals it reads and its closure cells become
        # values of the trace. An API function among them is the function
        # itself there too. As a lifted copy, an atomic that a helper
        # reached by an imported name or through a cell was dropped, and
        # the kernels below stored ``out`` and left the totals as they were.
        x = torch.arange(-40, 88, dtype=torch.int32, device=DEVICE)
        _, (out, total) = code_and_output(
            api_function_in_a_fn_arg,
            (x, torch.full_like(x, 100), add_by_an_imported_name),
        )
        torch.testing.assert_close(out, x * 2)
        torch.testing.assert_close(total, x + 100)

        _, (out, first, second) = code_and_output(
            api_function_in_helpers_from_a_dict,
            (x, torch.full_like(x, 100), torch.full_like(x, 200)),
        )
        torch.testing.assert_close(out, x * 2)
        torch.testing.assert_close(first, x + 100)
        torch.testing.assert_close(second, x + 200)

    def test_a_wrapper_of_an_api_function_is_lifted_as_a_helper(self):
        # ``functools.wraps`` copies an API function's attributes, its mark
        # among them, to a user's wrapper. The wrapper is a helper with a
        # body and closure cells of its own, not the function the compiler
        # knows: it is lifted, so a cell it reads is a value of the call.
        # Taken for the API function, it was traced as it stood, and the
        # kernel kept the first call's cell.
        def scaled_add(scale):
            @functools.wraps(hl.atomic_add)
            def add(total, index, value):
                hl.atomic_add(total, index, value * scale)

            def rescale(value):
                nonlocal scale
                scale = value

            return add, rescale

        def through(add):
            def fn(total, index, value):
                add(total, index, value)

            return fn

        add, _ = scaled_add(2)
        self.assertTrue(is_api_func(add))
        self.assertFalse(is_api_func_itself(add))
        self.assertTrue(is_api_func_itself(hl.atomic_add))
        # Neither is None, nor an object without the mark.
        self.assertFalse(is_api_func_itself(None))
        self.assertFalse(is_api_func_itself(object()))

        x = torch.arange(-40, 88, dtype=torch.int32, device=DEVICE)
        for held in (False, True):
            add, rescale = scaled_add(2)
            fn = through(add) if held else add
            for scale in (2, 3):
                rescale(scale)
                with self.subTest(held=held, scale=scale):
                    _, (out, total) = code_and_output(
                        update_in_a_fn_arg, (x, torch.full_like(x, 100), fn)
                    )
                    torch.testing.assert_close(out, x * 2)
                    torch.testing.assert_close(total, x * scale + 100)

    def test_a_wrapper_of_a_device_operation_is_typed_as_a_helper(self):
        # A user's wrapper that carries the attributes of an API function
        # for device code that is no loop (``functools.wraps`` around
        # ``hl.atomic_add``) is a helper: its call is typed through its own
        # body, with its own arguments. Taken for the API function, a
        # wrapper with another calling convention was typed by
        # ``hl.atomic_add``'s type function and raised an internal error,
        # called by name and as a kernel argument.
        self.assertTrue(is_device_op_wrapper(_add_at))
        self.assertFalse(is_device_op_wrapper(hl.atomic_add))
        self.assertFalse(is_device_op_wrapper(add_by_an_imported_name))
        self.assertFalse(is_device_op_wrapper(None))
        x = torch.arange(-40, 88, dtype=torch.int32, device=DEVICE)
        _, (out, total) = code_and_output(
            wrapper_of_a_device_operation_by_name, (x, torch.full_like(x, 100))
        )
        torch.testing.assert_close(out, x * 2)
        torch.testing.assert_close(total, x + 100)
        _, (out, total) = code_and_output(
            api_function_in_a_fn_arg, (x, torch.full_like(x, 100), _add_at)
        )
        torch.testing.assert_close(out, x * 2)
        torch.testing.assert_close(total, x + 100)
        # ``hl.device_print`` is a device operation as well: its wrapper was
        # typed by ``hl.device_print``'s type function, which asks for a
        # string first, and raised an internal error too.
        self.assertTrue(is_device_op_wrapper(_show))
        x = torch.arange(8, dtype=torch.int32, device=DEVICE)
        _, out = code_and_output(wrapper_of_device_print_by_name, (x,))
        torch.testing.assert_close(out, x * 2)

    def test_a_wrapper_of_a_device_loop_is_still_the_loop(self):
        # A wrapper that carries the attributes of ``hl.tile`` is taken for
        # ``hl.tile`` in a ``for``, as before: the same function without the
        # attributes is no device loop and does not compile, so kernels
        # that loop over such a wrapper depend on it (``KNOWN_GAPS.md``).
        self.assertFalse(is_device_op_wrapper(_tile_over))
        x = torch.arange(-40, 88, dtype=torch.int32, device=DEVICE)
        _, out = code_and_output(wrapper_of_a_device_loop_by_name, (x,))
        torch.testing.assert_close(out, x + 1)


if __name__ == "__main__":
    unittest.main()
