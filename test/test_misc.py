from __future__ import annotations

import ast
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import functools
from functools import partial
import itertools
import math
import operator
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
from typing import cast
import unittest
from unittest.mock import patch

from packaging import version
import pytest
import sympy
import torch
from torch._inductor.utils import device_supports_fp64
from torch.testing._internal.common_utils import instantiate_parametrized_tests
from torch.testing._internal.common_utils import parametrize
from torch.utils._sympy.functions import PowByNatural
from torch.utils._sympy.value_ranges import ValueRanges

from .cute_population_contracts import _target
import helion
from helion import _compat
from helion import exc
from helion._compat import supports_block_ptr
from helion._compiler.backend_registry import get_backend_class
from helion._compiler.clamp_bounds import eager_compares_python_integers
from helion._compiler.cute.printer import cute_texpr
from helion._compiler.integer_power import lower_integer_powers
from helion._testing import DEVICE
from helion._testing import EXAMPLES_DIR
from helion._testing import PROJECT_ROOT
from helion._testing import RefEagerTestBase
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import get_test_dot_precision
from helion._testing import import_path
from helion._testing import matchesBackends
from helion._testing import onlyBackends
from helion._testing import onlyOn
from helion._testing import skipIfCute
from helion._testing import skipIfFbTriton
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfPyTorchBaseVerLessThan
from helion._testing import skipIfRefEager
from helion._testing import skipIfRocm
from helion._testing import skipIfTileIR
from helion._testing import skipIfXPU
from helion._testing import skipUnlessBackends
from helion._testing import skipUnlessCuteAvailable
from helion._testing import skipUnlessTensorDescriptor
from helion._testing.cute_codegen import codegen_skip_reason
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.host_scalars import BEYOND_INT64_ARGUMENTS
from helion._testing.host_scalars import DECIMAL_ARGUMENTS
from helion._testing.host_scalars import FLOAT_ARGUMENTS
from helion._testing.host_scalars import HALFWAY_ARGUMENTS
from helion._testing.host_scalars import HOST_FLOAT_ARGUMENTS
from helion._testing.host_scalars import HOST_ROUNDED_ARGUMENTS
from helion._testing.host_scalars import LARGE_WHOLE_ARGUMENTS
from helion._testing.host_scalars import QUOTIENT_ARGUMENTS
from helion._testing.host_scalars import SUBNORMAL_ARGUMENTS
from helion._testing.host_scalars import ZERO_ROUNDED_ARGUMENTS
from helion._testing.host_scalars import compare_quotient
from helion._testing.host_scalars import extent_of_a_rounded_argument
from helion._testing.host_scalars import extent_of_a_rounded_argument_in_python
from helion._testing.host_scalars import float_divmod_readers
from helion._testing.host_scalars import float_divmod_readers_in_python
from helion._testing.host_scalars import floats_computed_by_the_host
from helion._testing.host_scalars import floats_computed_by_the_host_in_python
from helion._testing.host_scalars import index_bound_and_condition
from helion._testing.host_scalars import index_bound_and_condition_in_python
from helion._testing.host_scalars import integer_quotient_readers
from helion._testing.host_scalars import integer_quotient_readers_in_python
from helion._testing.host_scalars import nearest_stored_and_inverted
from helion._testing.host_scalars import nearest_stored_and_inverted_in_python
from helion._testing.host_scalars import negative_block_quotient
from helion._testing.host_scalars import power_computed_by_the_host
from helion._testing.host_scalars import power_computed_by_the_host_in_python
from helion._testing.host_scalars import rounded_and_compared
from helion._testing.host_scalars import rounded_and_compared_in_python
from helion._testing.host_scalars import rounded_by_the_host
from helion._testing.host_scalars import rounded_by_the_host_in_python
from helion._testing.host_scalars import rounded_for_floats
from helion._testing.host_scalars import rounded_for_floats_in_python
from helion._testing.host_scalars import rounded_for_integers
from helion._testing.host_scalars import rounded_for_integers_in_python
from helion._testing.host_scalars import rounded_into_a_compare_and_swap
from helion._testing.host_scalars import rounded_into_a_compare_and_swap_in_python
from helion._testing.host_scalars import rounded_into_an_atomic
from helion._testing.host_scalars import rounded_into_an_atomic_in_python
from helion._testing.host_scalars import rounded_stored_and_inverted
from helion._testing.host_scalars import rounded_stored_and_inverted_in_python
from helion._testing.host_scalars import rounded_to_a_decimal
from helion._testing.host_scalars import rounded_to_a_decimal_in_python
from helion._testing.host_scalars import rounded_to_the_nearest
from helion._testing.host_scalars import rounded_to_the_nearest_in_python
from helion._testing.host_scalars import truncated_float_remainder
from helion._testing.host_scalars import truncated_int_quotient
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl
from helion.runtime import default_launcher
from helion.runtime.settings import _get_backend

_CUTE_BACKEND = get_backend_class("cute")()


@functools.cache
def _negated_int16_extremum_keeps_32768() -> bool:
    """Whether the device compares the negation of an int16 -32768 as
    +32768 in an extremum (KNOWN_GAPS.md,
    negation-of-the-least-int16-read-wider-is-32768): the entry's
    reproducer, ``torch.clamp(-x, -5, 7)`` at -32768, which is -5 in eager
    and -32768 where the device has the gap."""

    @helion.kernel(autotune_effort="none")
    def clamped(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = torch.clamp(-x[tile], -5, 7)
        return out

    least = torch.tensor([-(2**15)], dtype=torch.int16, device=DEVICE)
    return int(clamped(least)[0]) == -(2**15)


@onlyBackends(["triton", "cute"])
class TestMisc(RefEagerTestBase, TestCase):
    @onlyOn(["cuda", "xpu"])
    @skipIfTileIR("TileIR does not lower libdevice.nearbyint")
    def test_round_decimal_places_uses_the_input_dtype(self):
        @helion.kernel(autotune_effort="none")
        def rounded(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
            for t in hl.tile(x.size(0)):
                v = x[t]
                out[0, t] = torch.round(v, decimals=2)
                out[1, t] = torch.round(v, decimals=-1)
                out[2, t] = v.round(decimals=5)
                out[3, t] = torch.round(v, decimals=-5)
            return out

        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            # Exercise ties, a scale overflowing fp16, and negative zeros.
            x = torch.arange(-512, 512, dtype=dtype, device=DEVICE) / 16
            x[:4] = torch.tensor(
                [-0.0, 26.53125, 326, -326], device=DEVICE, dtype=dtype
            )
            expected = torch.stack([torch.round(x, decimals=d) for d in (2, -1, 5, -5)])
            self._assert_eagers_bits(rounded(x), expected)

    def test_inplace_op_keeps_mutated_dtype(self):
        """``half.mul_(float)`` lowers as the functional ``aten.mul`` but rounds to
        the mutated tensor's dtype before the next op, as the in-place op does."""

        @helion.kernel(autotune_effort="none")
        def fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                acc = x[tile]
                acc.mul_(y[tile])
                out[tile] = acc * 1000.0
            return out

        x = torch.randn([1024], device=DEVICE, dtype=torch.float16)
        y = torch.randn([1024], device=DEVICE)
        expected = x.clone()
        expected.mul_(y)
        expected = expected * 1000.0
        code, result = code_and_output(fn, (x, y), block_size=128)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)

    def test_binary_operation_duplicate_args(self):
        """Test case to reproduce issue #221: binary operations with duplicate tensor references"""

        @helion.kernel(autotune_effort="none")
        def kernel_with_duplicate_refs(x: torch.Tensor) -> torch.Tensor:
            result = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                val = x[tile]
                result[tile] = (
                    val * val + val
                )  # Multiple uses of same variable - triggers the bug
            return result

        x = torch.randn([16, 16], device=DEVICE)
        expected = x * x + x

        code, result = code_and_output(kernel_with_duplicate_refs, (x,))
        torch.testing.assert_close(result, expected)

    def test_parameter_argument_treated_as_tensor(self):
        @helion.kernel(autotune_effort="none")
        def add_param(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = x[tile] + w[tile]
            return out

        x = torch.randn([16, 16], device=DEVICE)
        w = torch.nn.Parameter(torch.randn_like(x))
        result = add_param(x, w)
        torch.testing.assert_close(result, x + w)

    def test_min_hoist(self):
        """Test case to reproduce issue #1155: offsets are hoisted out of loops"""

        @helion.kernel(autotune_effort="none")
        def kernel(
            k: torch.Tensor,
            w: torch.Tensor,
            u: torch.Tensor,
            g: torch.Tensor,
            chunk_size: int,
        ) -> torch.Tensor:
            batch, seqlen, nheads = g.shape
            dstate = u.shape[-1]
            chunk_size = hl.specialize(chunk_size)
            nchunks = (seqlen + chunk_size - 1) // chunk_size
            out = torch.empty(
                (batch, nchunks, nheads, dstate), device=g.device, dtype=g.dtype
            )
            block_v = hl.register_block_size(dstate)
            for tile_b, tile_h, tile_v in hl.tile(
                [batch, nheads, dstate], block_size=[1, 1, block_v]
            ):
                for t_i in hl.tile(seqlen, block_size=chunk_size):
                    last = min(t_i.begin + chunk_size - 1, seqlen - 1)
                    g_scalar = g[tile_b.begin, last, tile_h.begin]
                    out[tile_b.begin, t_i.id, tile_h.begin, tile_v] = (
                        g_scalar + hl.zeros([tile_v], dtype=g.dtype)
                    )
            return out

        batch, seqlen, nheads, dhead, dstate = 1, 10, 1, 1, 2
        chunk_size = 4
        k = torch.zeros(
            batch, seqlen, nheads, dhead, device=DEVICE, dtype=torch.float32
        )
        w = torch.zeros_like(k)
        u = torch.zeros(
            batch, seqlen, nheads, dstate, device=DEVICE, dtype=torch.float32
        )
        g = torch.arange(seqlen, device=DEVICE, dtype=torch.float32).view(
            batch, seqlen, nheads
        )

        expected = torch.tensor(
            [[[[3, 3]], [[7, 7]], [[9, 9]]]], device=DEVICE, dtype=torch.float32
        )

        result = kernel(k, w, u, g, chunk_size)
        torch.testing.assert_close(result, expected)

    def test_torch_alloc(self):
        @helion.kernel(config={"block_sizes": [64, 64]})
        def fn(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = x.new_empty([m])
            block_size_n = hl.register_block_size(n)
            for tile_m in hl.tile(m):
                # pyrefly: ignore [no-matching-overload]
                acc = x.new_zeros([tile_m, block_size_n])
                for tile_n in hl.tile(n, block_size=block_size_n):
                    acc += x[tile_m, tile_n]
                out[tile_m] = acc.sum(dim=-1)
            return out

        x = torch.randn([512, 512], device=DEVICE)
        code, result = code_and_output(fn, (x,))
        torch.testing.assert_close(result, x.sum(-1), atol=1e-2, rtol=1e-2)

    @skipIfRefEager("Decorator ordering checks not applicable in ref eager mode")
    def test_decorator(self):
        def mydec(func):
            return func

        @mydec
        @helion.kernel
        def add1(x, y):
            x, y = torch.broadcast_tensors(x, y)
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + y[tile]
            return out

        @helion.kernel
        @mydec
        def add2(x, y):
            x, y = torch.broadcast_tensors(x, y)
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + y[tile]
            return out

        @mydec
        @helion.kernel(config=helion.Config(block_size=[4]))
        def add3(x, y):
            x, y = torch.broadcast_tensors(x, y)
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + y[tile]
            return out

        x = torch.randn(4, device=DEVICE)

        code_and_output(add1, (x, x))

        with pytest.raises(
            expected_exception=helion.exc.DecoratorAfterHelionKernelDecorator,
            match="Decorators after helion kernel decorator are not allowed",
        ):
            code_and_output(add2, (x, x))

        code_and_output(add3, (x, x))

    @skipIfRefEager("Inductor lowering tests not applicable in ref eager mode")
    def test_patch_inductor_lowerings(self):
        if version.parse(torch.__version__.split("+")[0]) < version.parse("2.8"):
            from helion._compiler.inductor_lowering_extra import (
                register_inductor_lowering,
            )
        else:
            from torch._inductor.lowering import (
                register_lowering as register_inductor_lowering,
            )

        from helion._compiler.inductor_lowering_extra import inductor_lowering_dispatch
        from helion._compiler.inductor_lowering_extra import patch_inductor_lowerings

        inductor_lowerings_orig = torch._inductor.lowering.lowerings.copy()

        @torch.library.custom_op("helion_test::foo", mutates_args={})
        def foo(x: torch.Tensor) -> torch.Tensor:
            return x

        with patch.dict(inductor_lowering_dispatch):
            # Case 1: Register new lowering for the custom op
            @register_inductor_lowering(
                torch.ops.helion_test.foo, lowering_dict=inductor_lowering_dispatch
            )
            def foo_lowering(x):
                return x

            # Case 2: Register a patched lowering for add.Tensor
            @register_inductor_lowering(
                torch.ops.aten.add.Tensor, lowering_dict=inductor_lowering_dispatch
            )
            def add_lowering(*args, **kwargs):
                pass

            # Check that the patched lowerings are installed only in the context.
            with patch_inductor_lowerings():
                assert torch.ops.helion_test.foo in torch._inductor.lowering.lowerings
                assert torch.ops.aten.add.Tensor in torch._inductor.lowering.lowerings
                assert (
                    torch._inductor.lowering.lowerings[torch.ops.aten.add.Tensor]
                    != inductor_lowerings_orig[torch.ops.aten.add.Tensor]
                )
                with pytest.raises(KeyError):
                    torch._inductor.lowering.lowerings[torch.ops.helion_test.foo](
                        object()
                    )

        # Check that outside the context manager, the original lowerings are restored.
        assert len(torch._inductor.lowering.lowerings.keys()) == len(
            inductor_lowerings_orig.keys()
        )
        for op in torch._inductor.lowering.lowerings:
            assert torch._inductor.lowering.lowerings[op] == inductor_lowerings_orig[op]

    @skipIfRefEager("Inductor lowering tests not applicable in ref eager mode")
    def test_overlapping_inductor_lowering_patches_restore_once(self):
        from helion._compiler.inductor_lowering_extra import patch_inductor_lowerings

        lowerings = torch._inductor.lowering.lowerings
        restored_op = torch.ops.aten.rsqrt.default
        replaced_op = torch.ops.aten.sqrt.default
        restored_original = lowerings[restored_op]
        replaced_original = lowerings[replaced_op]

        def replacement_lowering() -> None:
            pass

        entered = [threading.Event(), threading.Event()]
        release = [threading.Event(), threading.Event()]

        def use_patch(index: int) -> None:
            with patch_inductor_lowerings():
                entered[index].set()
                self.assertTrue(release[index].wait(5))
                if index == 0:
                    raise RuntimeError("test exceptional cleanup")

        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(use_patch, index) for index in range(2)]
                try:
                    self.assertTrue(entered[0].wait(5))
                    self.assertTrue(entered[1].wait(5))
                    installed = lowerings[restored_op]
                    self.assertIsNot(installed, restored_original)
                    lowerings[replaced_op] = replacement_lowering

                    release[0].set()
                    with self.assertRaisesRegex(
                        RuntimeError, "test exceptional cleanup"
                    ):
                        futures[0].result(timeout=5)
                    self.assertIs(lowerings[restored_op], installed)
                    self.assertIs(lowerings[replaced_op], replacement_lowering)

                    release[1].set()
                    futures[1].result(timeout=5)
                finally:
                    release[0].set()
                    release[1].set()

            self.assertIs(torch._inductor.lowering.lowerings, lowerings)
            self.assertIs(lowerings[restored_op], restored_original)
            self.assertIs(lowerings[replaced_op], replacement_lowering)
        finally:
            lowerings[restored_op] = restored_original
            lowerings[replaced_op] = replaced_original

    @skipIfRefEager("Inductor lowering tests not applicable in ref eager mode")
    def test_inductor_lowering_override_is_helion_scoped(self):
        from helion._compiler.compile_environment import CompileEnvironment
        from helion._compiler.inductor_lowering_extra import (
            _compile_environment_lowering,
        )

        previous_result = object()
        patched_result = object()
        scoped = _compile_environment_lowering(
            "test_op",
            lambda: patched_result,
            lambda: previous_result,
        )

        self.assertIs(scoped(), previous_result)
        with patch.object(CompileEnvironment, "has_current", return_value=True):
            self.assertIs(scoped(), patched_result)

    @skipIfRefEager("Inductor lowering tests not applicable in ref eager mode")
    def test_fp32_fallback_is_scoped_to_helion_triton(self):
        from helion._compiler import inductor_lowering_extra
        from helion._compiler.compile_environment import CompileEnvironment

        class FakeTensorBox:
            def __init__(self, dtype: torch.dtype) -> None:
                self.dtype = dtype

            def get_dtype(self) -> torch.dtype:
                return self.dtype

            def get_size(self) -> list[int]:
                return [4]

        value = FakeTensorBox(torch.bfloat16)
        fp32_value = FakeTensorBox(torch.float32)
        fp32_result = FakeTensorBox(torch.float32)
        final_result = FakeTensorBox(torch.bfloat16)
        bypass_result = object()
        calls: list[FakeTensorBox] = []

        def original(arg: object) -> object:
            assert isinstance(arg, FakeTensorBox)
            calls.append(arg)
            return fp32_result if arg is fp32_value else bypass_result

        with (
            patch.object(inductor_lowering_extra, "TensorBox", FakeTensorBox),
            patch.object(
                inductor_lowering_extra,
                "to_dtype",
                side_effect=(fp32_value, final_result),
            ) as to_dtype,
        ):
            fallback = inductor_lowering_extra.create_fp16_to_fp32_fallback_lowering(
                original
            )
            self.assertIs(fallback(value), bypass_result)
            with (
                patch.object(CompileEnvironment, "has_current", return_value=True),
                patch.object(CompileEnvironment, "current") as current,
            ):
                current.return_value.backend_name = "pallas"
                self.assertIs(fallback(value), bypass_result)

                current.return_value.backend_name = "triton"
                self.assertIs(fallback(value), final_result)

        self.assertEqual(calls, [value, value, fp32_value])
        self.assertEqual(
            to_dtype.call_args_list,
            [
                unittest.mock.call(value, torch.float32),
                unittest.mock.call(fp32_result, torch.bfloat16),
            ],
        )

    def _assert_eagers_bits(self, result: torch.Tensor, expected: torch.Tensor) -> None:
        """``result`` has the bits of ``expected``, NaN payloads aside: the
        same values, a NaN where ``expected`` has one, and zeros of the same
        sign.  Through the checks that reference mode counts too."""
        torch.testing.assert_close(result, expected, rtol=0, atol=0, equal_nan=True)
        numbers = ~torch.isnan(expected)
        self.assertTrue(
            torch.equal(
                torch.signbit(result)[numbers], torch.signbit(expected)[numbers]
            )
        )

    @skipIfTileIR("TileIR fails to compile the libdevice calls (PassManager::run)")
    def test_unary_in_place_methods_match_eager(self):
        # ``x.floor_()`` and the other unary methods are their functional
        # forms, kept in the tensor (``device_ir._kept_in_the_tensor``); they
        # had no lowering.
        @helion.kernel(autotune_effort="none", static_shapes=False)
        def in_place(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([7, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                a = x[tile] + 0
                a.abs_()
                out[0, tile] = a
                b = x[tile] + 0
                b.neg_()
                out[1, tile] = b
                c = x[tile] + 0
                c.floor_()
                out[2, tile] = c
                d = x[tile] + 0
                d.trunc_()
                out[3, tile] = d
                e = x[tile] + 0
                e.ceil_()
                out[4, tile] = e
                f = x[tile] + 0
                f.round_()
                out[5, tile] = f
                g = x[tile] + 0
                g.sign_()
                out[6, tile] = g
            return out

        special = [0.5, 1.5, 2.5, -0.5, -2.5, -0.0, float("nan"), float("inf")]
        for dtype in (torch.float32, torch.float16):
            with self.subTest(dtype=str(dtype)):
                x = torch.randn(1000, device=DEVICE) * 8
                x[: len(special)] = torch.tensor(special)
                x = x.to(dtype)
                _, result = code_and_output(in_place, (x,))
                # The kernel's value is ``x + 0``: a -0.0 of ``x`` is +0.0 in it.
                expected = torch.stack(
                    [
                        getattr(x + 0, method)()
                        for method in (
                            "abs_",
                            "neg_",
                            "floor_",
                            "trunc_",
                            "ceil_",
                            "round_",
                            "sign_",
                        )
                    ]
                )
                self._assert_eagers_bits(result, expected)

    @skipIfTileIR("TileIR fails to compile the libdevice calls (PassManager::run)")
    def test_pointwise_in_place_methods_match_eager(self):
        # ``x.fmod_(y)``, ``x.eq_(y)``, the clamps, the square, the conjugate
        # and the other pointwise methods are their functional forms too; a
        # comparison's bool is stored in the tensor's dtype.
        @helion.kernel(autotune_effort="none", static_shapes=False)
        def in_place(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty([10, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                a = x[tile] + 0
                a.fmod_(y[tile])
                out[0, tile] = a
                b = x[tile] + 0
                b.remainder_(y[tile])
                out[1, tile] = b
                c = x[tile] + 0
                c.copysign_(y[tile])
                out[2, tile] = c
                d = x[tile] + 0
                d.conj_physical_()
                out[3, tile] = d
                e = x[tile] + 0
                e.eq_(y[tile])
                out[4, tile] = e
                f = x[tile] + 0
                f.lt_(0.5)
                out[5, tile] = f
                g = x[tile] + 0
                g.ge_(y[tile])
                out[6, tile] = g
                h = x[tile] + 0
                h.clamp_max_(0.5)
                out[7, tile] = h
                i = x[tile] + 0
                i.clamp_(-0.5, 0.75)
                out[8, tile] = i
                j = x[tile] + 0
                j.square_()
                out[9, tile] = j
            return out

        special = [0.5, 1.5, 2.5, -0.5, -2.5, -0.0, float("nan"), float("inf")]
        for dtype in (torch.float32, torch.float16):
            with self.subTest(dtype=str(dtype)):
                x = torch.randn(1000, device=DEVICE) * 8
                x[: len(special)] = torch.tensor(special)
                x = x.to(dtype)
                y = (torch.randn(1000, device=DEVICE) * 3).to(dtype)
                y[16:32] = x[16:32]
                _, result = code_and_output(in_place, (x, y))
                expected = [
                    (x + 0).fmod_(y),
                    (x + 0).remainder_(y),
                    (x + 0).copysign_(y),
                    (x + 0).conj_physical_(),
                    (x + 0).eq_(y),
                    (x + 0).lt_(0.5),
                    (x + 0).ge_(y),
                    (x + 0).clamp_max_(0.5),
                    (x + 0).clamp_(-0.5, 0.75),
                    (x + 0).square_(),
                ]
                self._assert_eagers_bits(result, torch.stack(expected))

    def test_an_in_place_method_computes_in_a_wider_operands_dtype(self):
        # ``x.remainder_(y)`` with an int8 ``x`` and an int64 ``y`` is the
        # int64 remainder converted to int8, as ``torch.remainder(x, y)`` is:
        # an operand narrowed to the tensor's dtype first gives another
        # remainder for every ``y`` past the dtype.
        @helion.kernel(autotune_effort="none", static_shapes=False)
        def in_place(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                a = x[tile] + 0
                a.remainder_(y[tile])
                out[0, tile] = a
                b = x[tile] + 0
                b.fmod_(y[tile])
                out[1, tile] = b
                c = x[tile] + 0
                c.eq_(y[tile])
                out[2, tile] = c
                d = x[tile] + 0
                d.lt_(y[tile])
                out[3, tile] = d
            return out

        generator = torch.Generator().manual_seed(0)
        for dtype in (torch.int8, torch.uint8, torch.int32):
            with self.subTest(dtype=str(dtype)):
                info = torch.iinfo(dtype)
                x = torch.randint(
                    info.min, info.max + 1, (1000,), generator=generator
                ).to(dtype)
                # Past the dtype's values; every fourth is the tile's own.
                y = torch.randint(
                    info.max + 2, info.max * 4 + 8, (1000,), generator=generator
                )
                y[::4] = x[::4]
                y[y == 0] = 3
                x, y = x.to(DEVICE), y.to(DEVICE)
                _, result = code_and_output(in_place, (x, y))
                expected = [
                    (x + 0).remainder_(y),
                    (x + 0).fmod_(y),
                    (x + 0).eq_(y),
                    (x + 0).lt_(y),
                ]
                self.assertTrue(torch.equal(result, torch.stack(expected)))

    @skipIfTileIR("TileIR fails to compile the libdevice calls (PassManager::run)")
    def test_half_precision_libdevice_math_computes_in_fp32(self):
        # Triton's libdevice functions only take fp32/fp64 operands, so a 16-bit
        # result of these ops is computed in fp32 (FP32_FALLBACK_OPS_*).
        @helion.kernel(autotune_effort="none", static_shapes=False)
        def libdevice_math(
            x: torch.Tensor, w: torch.Tensor, y: torch.Tensor, flag: bool
        ) -> torch.Tensor:
            out = torch.empty([19, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                u = w[tile]
                out[0, tile] = torch.floor(u)
                out[1, tile] = torch.ceil(u)
                out[2, tile] = torch.trunc(u)
                out[3, tile] = torch.round(u)
                out[4, tile] = torch.exp2(u)
                out[5, tile] = torch.tan(u)
                out[6, tile] = torch.atan(u)
                out[7, tile] = torch.sinh(u)
                out[8, tile] = torch.cosh(u)
                out[9, tile] = torch.asinh(u)
                out[10, tile] = torch.erf(u)
                out[11, tile] = torch.atan2(u, y[tile])
                out[12, tile] = torch.erfc(v)
                out[13, tile] = torch.log2(v)
                out[14, tile] = torch.log10(v)
                out[15, tile] = torch.asin(v)
                out[16, tile] = torch.acos(v)
                out[17, tile] = torch.atanh(v)
                if flag:
                    v = torch.log2(v)
                out[18, tile] = v
            return out

        special = [0.5, 1.5, 2.5, -0.5, -2.5, -0.0, float("nan"), float("inf")]
        for dtype in (torch.float16, torch.bfloat16):
            x = (torch.rand(1000, device=DEVICE) * 0.8 + 0.1).to(dtype)
            w = torch.randn(1000, device=DEVICE) * 8
            w[: len(special)] = torch.tensor(special)
            w = w.to(dtype)
            y = (torch.randn(1000, device=DEVICE) * 8).to(dtype)
            for flag in (True, False):
                with self.subTest(dtype=str(dtype), flag=flag):
                    _, result = code_and_output(libdevice_math, (x, w, y, flag))
                    exact = [torch.floor(w), torch.ceil(w), torch.trunc(w)]
                    exact.append(torch.round(w))
                    torch.testing.assert_close(
                        result[:4], torch.stack(exact), rtol=0, atol=0, equal_nan=True
                    )
                    expected = [
                        *(
                            op(w)
                            for op in (
                                torch.exp2,
                                torch.tan,
                                torch.atan,
                                torch.sinh,
                                torch.cosh,
                                torch.asinh,
                                torch.erf,
                            )
                        ),
                        torch.atan2(w, y),
                        *(
                            op(x)
                            for op in (
                                torch.erfc,
                                torch.log2,
                                torch.log10,
                                torch.asin,
                                torch.acos,
                                torch.atanh,
                            )
                        ),
                        torch.log2(x) if flag else x,
                    ]
                    torch.testing.assert_close(
                        result[4:],
                        torch.stack(expected),
                        rtol=1e-2,
                        atol=1e-2,
                        equal_nan=True,
                    )

    @skipIfTileIR("TileIR fails to compile libdevice.copysign (PassManager::run)")
    @skipIfXPU("XPU results differ from XPU eager on inf and NaN signs")
    @skipIfRocm("ROCm results differ from ROCm eager on zero and NaN signs")
    def test_copysign_matches_eager(self):
        # copysign is exact in any format, and moves the sign onto a NaN or
        # reads it off one like off any other value.  Only copysign reads a
        # -nan literal's sign: clamp and arithmetic on one give +NaN.
        @helion.kernel(autotune_effort="none")
        def copysign(x: torch.Tensor, y: torch.Tensor, s: float) -> torch.Tensor:
            out = torch.empty([7, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                out[0, tile] = torch.copysign(x[tile], y[tile])
                out[1, tile] = torch.copysign(x[tile], -2.0)
                out[2, tile] = torch.copysign(x[tile], 0.0)
                out[3, tile] = torch.copysign(x[tile], s)
                out[4, tile] = torch.copysign(x[tile], -float("nan"))
                out[5, tile] = torch.clamp(x[tile], min=-float("nan"))
                out[6, tile] = x[tile] * 0 + -float("nan")
            return out

        nan = float("nan")
        special = [0.0, -0.0, float("inf"), float("-inf"), 1.5, -1.5, nan, -nan]
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for s in (-0.0, 3.0):
                with self.subTest(dtype=str(dtype), s=s):
                    x = torch.randn(1000, device=DEVICE) * 4
                    y = torch.randn(1000, device=DEVICE) * 4
                    x[: len(special)] = torch.tensor(special)
                    y[: len(special)] = torch.tensor(special[::-1])
                    x, y = x.to(dtype), y.to(dtype)
                    _, result = code_and_output(copysign, (x, y, s))
                    expected = torch.stack(
                        [
                            torch.copysign(x, y),
                            torch.copysign(x, -2.0),
                            torch.copysign(x, 0.0),
                            torch.copysign(x, s),
                            torch.copysign(x, -nan),
                            torch.clamp(x, min=-nan),
                            x * 0 + -nan,
                        ]
                    )
                    torch.testing.assert_close(
                        result, expected, rtol=0, atol=0, equal_nan=True
                    )
                    signed = torch.ones_like(expected, dtype=torch.bool)
                    if dtype != torch.float32:
                        # Helion computes 16-bit copysign in fp32, and rounding
                        # a NaN to bf16 drops the sign eager's bitwise 16-bit
                        # copysign keeps.
                        signed = ~torch.isnan(expected)
                    # Triton's clamp returns a NaN input with its own sign.
                    signed[5:, torch.isnan(x)] = False
                    self.assertTrue(
                        torch.equal(
                            torch.signbit(result)[signed],
                            torch.signbit(expected)[signed],
                        )
                    )

    @skipIfCute("CuTe lowers none of erfinv, lgamma or i0")
    @skipIfTileIR("TileIR fails to compile the libdevice calls (PassManager::run)")
    def test_half_precision_libdevice_special_functions_compute_in_fp32(self):
        @helion.kernel(autotune_effort="none")
        def special_functions(
            x: torch.Tensor, y: torch.Tensor, p: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty([6, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                u = x[tile]
                out[0, tile] = torch.fmod(u, y[tile])
                out[1, tile] = torch.copysign(u, y[tile])
                out[2, tile] = torch.hypot(u, y[tile])
                out[3, tile] = torch.erfinv(p[tile])
                out[4, tile] = torch.lgamma(u)
                out[5, tile] = torch.i0(u)
            return out

        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=str(dtype)):
                x = (torch.randn(1000, device=DEVICE) * 4).to(dtype)
                y = (torch.randn(1000, device=DEVICE) * 4).to(dtype)
                p = torch.tanh(torch.randn(1000, device=DEVICE) * 2).to(dtype)
                _, result = code_and_output(special_functions, (x, y, p))
                # fmod and copysign are exact in any format.
                torch.testing.assert_close(
                    result[:2],
                    torch.stack([torch.fmod(x, y), torch.copysign(x, y)]),
                    rtol=0,
                    atol=0,
                    equal_nan=True,
                )
                torch.testing.assert_close(
                    result[2:],
                    torch.stack(
                        [
                            torch.hypot(x, y),
                            torch.erfinv(p),
                            torch.lgamma(x),
                            torch.i0(x),
                        ]
                    ),
                    rtol=1e-2,
                    atol=1e-2,
                    equal_nan=True,
                )

    @skipUnlessBackends(["triton"])
    @unittest.skipUnless(DEVICE.type == "cuda", "eager's CUDA pow is the reference")
    @skipIfRocm("libdevice's pow was measured against eager on NVIDIA GPUs only")
    @skipIfRefEager("launches a compiled config with and without fp fusion")
    def test_float_powers_match_eager(self):
        # Nothing that reached ops.pow lowered on Triton: Inductor's pow reads
        # its operands' dtypes, which the handler's plain names do not carry.
        @helion.kernel(autotune_effort="none")
        def powers(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty([8, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                w = y[tile]
                out[0, tile] = v**1.5
                out[1, tile] = torch.pow(v, w)
                out[2, tile] = 1.5**w
                out[3, tile] = v**40
                out[4, tile] = torch.pow(v, w.to(torch.int32))
                # Literals that a 16-bit dtype does not hold.
                out[5, tile] = v**0.1
                out[6, tile] = 1.7**w
                # A 16-bit power is rounded before the next op.
                out[7, tile] = (v**1.5) * v
            return out

        # Triton's fp fusion contracts inside libdevice's pow.  It is on by
        # default in Triton's releases through 3.9 (3.10 turns it off), and
        # Helion launches with Triton's default.  Without it the fp32 pow is
        # eager's bit for bit and the fp64 one within an ulp; with it the fp64
        # pow is eager's and the fp32 one up to 13 ulps off (measured on a
        # B200, a million values a form), with other results where eager's
        # are subnormal.  A 16-bit power is the fp32 one rounded: eager's
        # without fusion, a rare ulp off with it (two after the product of
        # row 7).  Triton before 3.9 is within five ulps either way and
        # can flush subnormal results with Triton's default launch options.
        launches = {
            "without fp fusion": {
                "_launcher": partial(default_launcher, enable_fp_fusion=False)
            },
            "default": {},
        }
        old = _compat.get_triton_version().release < (3, 9)
        special = [0.0, 1.0, 2.0, 4.0, float("inf"), float("nan")]
        for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            x = torch.rand(10000, device=DEVICE, dtype=torch.float64) * 3 + 0.05
            x[: len(special)] = torch.tensor(special, dtype=torch.float64)
            x = x.to(dtype)
            y = torch.randn(10000, device=DEVICE, dtype=torch.float64) * 3
            y = y.to(dtype)
            bound = powers.bind((x, y))
            compiled = bound.compile_config(bound.config_spec.default_config())
            expected = torch.stack(
                [
                    x**1.5,
                    torch.pow(x, y),
                    1.5**y,
                    x**40,
                    torch.pow(x, y.to(torch.int32)),
                    x**0.1,
                    1.7**y,
                    (x**1.5) * x,
                ]
            )
            finfo = torch.finfo(dtype)
            for name, options in launches.items():
                with self.subTest(dtype=str(dtype), launch=name):
                    result = compiled(x, y, **options)
                    fused = name == "default"
                    if dtype == torch.float32:
                        ulps = 16 if fused or old else 0
                    elif dtype == torch.float64:
                        ulps = 2
                    else:
                        ulps = 2 if fused or old else 0
                    torch.testing.assert_close(
                        result,
                        expected,
                        rtol=ulps * finfo.eps,
                        atol=finfo.tiny if fused or old else 0,
                        equal_nan=True,
                    )

    @skipUnlessBackends(["triton", "cute"])
    @unittest.skipUnless(DEVICE.type == "cuda", "eager's CUDA ldexp is the reference")
    @skipIfRocm("libdevice's pow was measured against eager on NVIDIA GPUs only")
    @skipIfRefEager("launches a compiled config without fp fusion")
    def test_the_product_named_for_a_refused_ldexp_is_eagers(self):
        # The backends refuse torch.ldexp(x, n) of a float n or an integer x
        # (CuTe every torch.ldexp) and name the product to write.  Eager
        # computes x * pow(2.0, n), the power in the dtype of n: so is the
        # power of two tensors.
        @helion.kernel(autotune_effort="none")
        def product(
            x: torch.Tensor, n: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            for tile in hl.tile(x.size(0)):
                w = n[tile]
                out[tile] = x[tile] * torch.full_like(w, 2.0) ** w
            return out

        @helion.kernel(autotune_effort="none")
        def product_by_integers(
            x: torch.Tensor, n: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            for tile in hl.tile(x.size(0)):
                w = n[tile].float()
                out[tile] = x[tile] * torch.full_like(w, 2.0) ** w
            return out

        # Without Triton's fp fusion, which contracts inside libdevice's pow
        # (test_float_powers_match_eager).
        launcher = partial(default_launcher, enable_fp_fusion=False)
        inf, nan = float("inf"), float("nan")
        values = torch.randn(4096, device=DEVICE, dtype=torch.float64) * 3
        values[:6] = torch.tensor([0.0, -0.0, inf, -inf, nan, 0.5])
        exponents = torch.rand(4096, device=DEVICE, dtype=torch.float64) * 60 - 30
        exponents[:8] = torch.tensor([0.0, 1.0, -1.0, 16.0, 0.5, inf, -inf, nan])
        counts = torch.randint(-30, 31, (4096,), device=DEVICE)
        f16, f32, f64 = torch.float16, torch.float32, torch.float64
        i32 = torch.int32
        for kernel, x_dtype, n_dtype in (
            (product, f32, f32),
            (product, f64, f64),
            (product, f32, f16),
            (product, f16, f32),
            (product, i32, f32),
            (product_by_integers, i32, i32),
            (product_by_integers, i32, torch.bool),
        ):
            with self.subTest(x=str(x_dtype), n=str(n_dtype)):
                x = (counts if x_dtype == i32 else values).to(x_dtype)
                if n_dtype == torch.bool:
                    n = counts > 0
                else:
                    n = (counts if n_dtype == i32 else exponents).to(n_dtype)
                expected = torch.ldexp(x, n)
                out = torch.empty_like(expected)
                if _get_backend() == "triton":
                    bound = kernel.bind((x, n, out))
                    compiled = bound.compile_config(bound.config_spec.default_config())
                    result = compiled(x, n, out, _launcher=launcher)
                else:
                    _, result = code_and_output(kernel, (x, n, out))
                # libdevice's fp64 pow is within an ulp of eager's.  Triton
                # before 3.9 has an fp32 pow within five ulps and flushes
                # subnormal results (test_float_powers_match_eager).
                old = (
                    _get_backend() != "cute"
                    and _compat.get_triton_version().release < (3, 9)
                )
                finfo = torch.finfo(expected.dtype)
                if expected.dtype == f64:
                    ulps = 2
                else:
                    ulps = 16 if old else 0
                torch.testing.assert_close(
                    result,
                    expected,
                    rtol=ulps * finfo.eps,
                    atol=finfo.tiny if old else 0,
                    equal_nan=True,
                )

    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    def test_powers_of_a_number_base_match_eager(self):
        # The DSL's ``**`` needs one of its values for the base: 1.5 ** x
        # raised TypeError when the kernel was compiled.
        @helion.kernel(autotune_effort="none")
        def powers(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[0, tile] = 1.5**v
                out[1, tile] = 3**v
                out[2, tile] = 1.7**v
            return out

        for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            with self.subTest(dtype=str(dtype)):
                x = (torch.randn(10000, device=DEVICE, dtype=torch.float64) * 3).to(
                    dtype
                )
                _, result = code_and_output(powers, (x,))
                expected = torch.stack([1.5**x, 3**x, 1.7**x])
                torch.testing.assert_close(result, expected, rtol=0, atol=0)

    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    def test_powers_by_a_constant_exponent_match_eager(self):
        # The DSL's compiler took a power by an exponent it knew to be 0.5,
        # -0.5, 0.75, 1, 2, 3 or -1 for roots, products and a quotient:
        # x ** 0.75 was NaN for -inf, where eager's pow is +inf, and they
        # round differently.
        @helion.kernel(autotune_effort="none")
        def powers(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([10, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[0, tile] = v**0.75
                # Literals that fp32 and the 16-bit dtypes round to 0.5,
                # -0.5 and -1: eager reads them as given, and they are none.
                out[1, tile] = v**0.5000000001
                out[2, tile] = v**-0.5000000001
                out[3, tile] = v**-1.00000000001
                # Tensor exponents that are constants.
                out[4, tile] = v ** torch.full_like(v, 0.5)
                out[5, tile] = v ** torch.full_like(v, -0.5)
                out[6, tile] = v ** torch.full_like(v, 2.0)
                out[7, tile] = v ** torch.full_like(v, 1.0)
                out[8, tile] = v ** torch.full_like(v, 3.0)
                out[9, tile] = v ** torch.full_like(v, -1.0)
            return out

        for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            with self.subTest(dtype=str(dtype)):
                x, special = self._power_operands(dtype)
                _, result = code_and_output(powers, (x,))
                expected = torch.stack(
                    [
                        x**0.75,
                        x**0.5000000001,
                        x**-0.5000000001,
                        x**-1.00000000001,
                        x ** torch.full_like(x, 0.5),
                        x ** torch.full_like(x, -0.5),
                        x ** torch.full_like(x, 2.0),
                        x ** torch.full_like(x, 1.0),
                        x ** torch.full_like(x, 3.0),
                        x ** torch.full_like(x, -1.0),
                    ]
                )
                self._assert_powers(result, expected, special, rtol=0)

    @onlyBackends(["triton", "cute"])
    @skipIfNotCUDA()
    def test_powers_by_an_integer_literal_are_eagers_pow(self):
        # Inductor multiplies an integer exponent below 32 in magnitude out,
        # by squares, of the reciprocal for a negative one, and each product
        # rounds: fp32 x ** 8 of 0.7 was 0.05764799937605858 for eager's
        # 0.05764800310134888, and three in four fp32 elements differed, by
        # up to 42 ulps.  Eager's table multiplies for 2 and 3 (and -2, of
        # the square); every other integer is its pow.
        @helion.kernel(autotune_effort="none")
        def powers(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([6, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[0, tile] = v**4
                out[1, tile] = v**8
                out[2, tile] = v**31
                out[3, tile] = v**-3
                out[4, tile] = v**-4
                out[5, tile] = v**-31
            return out

        # The CuTe backend's pow is eager's bit for bit.  Triton's is
        # libdevice's under its default fp fusion, with the bounds of
        # test_float_powers_match_eager.
        triton = _get_backend() == "triton"
        for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            with self.subTest(dtype=str(dtype)):
                x = torch.rand(4096, device=DEVICE, dtype=torch.float64) * 5.7 + 0.3
                x[::3] *= -1
                x[:2] = torch.tensor([5.3, 0.7], dtype=torch.float64)
                x = x.to(dtype)
                _, result = code_and_output(powers, (x,))
                expected = torch.stack([x**4, x**8, x**31, x**-3, x**-4, x**-31])
                finfo = torch.finfo(dtype)
                ulps = (16 if dtype == torch.float32 else 2) if triton else 0
                torch.testing.assert_close(
                    result,
                    expected,
                    rtol=ulps * finfo.eps,
                    atol=finfo.tiny if triton else 0,
                    equal_nan=True,
                )

    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    def test_powers_of_two_constants_match_eager(self):
        # With a base and an exponent that are both constants of the kernel
        # the DSL computed the power when it traced the kernel, in Python's
        # double: 1.7 ** 2.3 was an ulp from the fp32 pow that eager computes
        # on the device.  A 16-bit power is that fp32 pow of the numbers as
        # the dtype holds them, which the fills are.
        @helion.kernel(autotune_effort="none")
        def powers(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([9, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[0, tile] = 1.7 ** torch.full_like(v, 2.3)
                out[1, tile] = 0.3 ** torch.full_like(v, 0.75)
                out[2, tile] = 1.3 ** torch.full_like(v, 31.7)
                out[3, tile] = torch.full_like(v, 1.7) ** 2.3
                out[4, tile] = torch.full_like(v, 0.3) ** 0.75
                out[5, tile] = torch.full_like(v, 1.3) ** 31.7
                out[6, tile] = torch.full_like(v, 1.7) ** torch.full_like(v, 2.3)
                out[7, tile] = torch.full_like(v, 0.3) ** torch.full_like(v, 0.75)
                out[8, tile] = torch.full_like(v, 1.3) ** torch.full_like(v, 31.7)
            return out

        for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            with self.subTest(dtype=str(dtype)):
                x = torch.ones(64, device=DEVICE, dtype=dtype)
                _, result = code_and_output(powers, (x,))
                pairs = [(1.7, 2.3), (0.3, 0.75), (1.3, 31.7)]
                expected = torch.stack(
                    [b ** torch.full_like(x, e) for b, e in pairs]
                    + [torch.full_like(x, b) ** e for b, e in pairs]
                    + [torch.full_like(x, b) ** torch.full_like(x, e) for b, e in pairs]
                )
                torch.testing.assert_close(result, expected, rtol=0, atol=0)

    @skipIfNotCUDA()
    def test_fp64_square_root_matches_eager(self):
        # An fp64 torch.sqrt, and x ** 0.5, which is lowered through it, did
        # not compile on Triton: tl.sqrt_rn takes fp32 only.
        @helion.kernel(autotune_effort="none")
        def roots(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[0, tile] = torch.sqrt(v)
                out[1, tile] = v**0.5
            return out

        inf, nan = float("inf"), float("nan")
        special = [0.0, -0.0, inf, -inf, nan, -1.0, 2.0, 1e-30, 1e30, 2.0**-127]
        for dtype in (torch.float64, torch.float32):
            with self.subTest(dtype=str(dtype)):
                x = torch.rand(4096, device=DEVICE, dtype=torch.float64) * 100
                x[: len(special)] = torch.tensor(special, dtype=torch.float64)
                x = x.to(dtype)
                _, result = code_and_output(roots, (x,))
                expected = torch.stack([torch.sqrt(x), x**0.5])
                torch.testing.assert_close(
                    result, expected, rtol=0, atol=0, equal_nan=True
                )
                self.assertTrue(
                    torch.equal(
                        torch.signbit(result) | result.isnan(),
                        torch.signbit(expected) | expected.isnan(),
                    )
                )

    @skipUnlessBackends(["triton"])
    @skipIfNotCUDA()
    @skipIfRocm("CUDA libdevice")
    @skipIfTileIR("TileIR fails to compile libdevice.fmod (PassManager::run)")
    def test_libdevice_preserves_subnormal_operands_and_results(self):
        @helion.kernel(autotune_effort="none")
        def compute(x: torch.Tensor, y: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
            out = torch.empty([7, x.size(0)], dtype=x.dtype, device=x.device)
            for t in hl.tile(x.size(0)):
                a = x[t]
                b = y[t]
                power = e[t]
                out[0, t] = torch.rsqrt(a)
                out[1, t] = torch.exp2(power)
                out[2, t] = torch.pow(b, power)
                out[3, t] = torch.fmod(a, b)
                out[4, t] = a % b
                out[5, t] = torch.remainder(a, 0.5)
                out[6, t] = torch.floor(a)
            return out

        tiny = torch.finfo(torch.float32).tiny
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.tensor(
                [tiny / 2, -tiny / 2, 0.0, 1.5 * tiny], device=DEVICE, dtype=dtype
            )
            y = torch.tensor([2.0, tiny, tiny / 4, tiny], device=DEVICE, dtype=dtype)
            e = torch.tensor([-127, 1, 1, 1], device=DEVICE, dtype=dtype)
            expected = torch.stack(
                [
                    torch.rsqrt(x),
                    torch.exp2(e),
                    torch.pow(y, e),
                    torch.fmod(x, y),
                    x % y,
                    torch.remainder(x, 0.5),
                    torch.floor(x),
                ]
            )
            result = compute(x, y, e)
            for row in range(len(expected)):
                # As in test_float_powers_match_eager, libdevice's power
                # need not be exact. Triton 3.7.1 returns the next fp32
                # above (tiny / 4)**1. Zero is never close here.
                tolerance = 16 * torch.finfo(torch.float32).eps if row == 2 else 0
                torch.testing.assert_close(
                    result[row], expected[row], rtol=tolerance, atol=0, equal_nan=True
                )

    @skipIfTileIR("TileIR fails to compile libdevice.fmod (PassManager::run)")
    def test_remainder_and_fmod_match_eager_bit_exactly(self):
        # Eager converts a Python number operand to the tensor's dtype, computes
        # in fp32, and takes the divisor's sign (remainder) or the dividend's
        # (fmod), keeping the sign of an exact zero.
        @helion.kernel(autotune_effort="none")
        def modulus(x: torch.Tensor, y: torch.Tensor, s: float) -> torch.Tensor:
            out = torch.empty([8, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                u = x[tile]
                v = y[tile]
                out[0, tile] = torch.remainder(u, v)
                out[1, tile] = torch.remainder(u, 0.7)
                out[2, tile] = u % -0.7
                out[3, tile] = torch.remainder(u, s)
                out[4, tile] = torch.fmod(u, v)
                out[5, tile] = torch.fmod(u, 0.7)
                out[6, tile] = torch.fmod(u, s)
                out[7, tile] = torch.remainder(1.3, v)
            return out

        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for s in (1.3, -1.3):
                with self.subTest(dtype=str(dtype), s=s):
                    x = torch.randn(4096, device=DEVICE) * 4
                    y = torch.randn(4096, device=DEVICE) * 2
                    # Exact multiples, whose remainder is a signed zero.
                    x[:4] = torch.tensor([-1.5, 1.5, -2.0, 0.0])
                    y[:4] = torch.tensor([0.5, -0.5, 0.25, -1.0])
                    x, y = x.to(dtype), y.to(dtype)
                    # About one float16 subtest in 2000 draws a divisor that
                    # rounds to zero, whose NaNs the exact comparison below
                    # counts as a mismatch.
                    y[y == 0] = 1.0
                    _, result = code_and_output(modulus, (x, y, s))
                    expected = torch.stack(
                        [
                            torch.remainder(x, y),
                            torch.remainder(x, 0.7),
                            x % -0.7,
                            torch.remainder(x, s),
                            torch.fmod(x, y),
                            torch.fmod(x, 0.7),
                            torch.fmod(x, s),
                            torch.remainder(1.3, y),
                        ]
                    )
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
                    self.assertTrue(
                        torch.equal(torch.signbit(result), torch.signbit(expected))
                    )

    @staticmethod
    def _power_operands(dtype: torch.dtype) -> tuple[torch.Tensor, int]:
        """Operands for the power tests, and how many of them are special:
        signed zeros, infinities, NaN, powers of two whose squares overflow
        and underflow and the largest values (whose reciprocal, rounded to a
        16-bit dtype, times the value is not one), then values of both signs
        whose powers stay normal."""
        exponent = {torch.float16: 9, torch.float64: 520}.get(dtype, 70)
        inf, big, largest = float("inf"), 2.0**exponent, torch.finfo(dtype).max
        special = [0.0, -0.0, inf, -inf, float("nan"), 1.0, -1.0, 4.0, -4.0, 0.25]
        special += [big, -big, 1 / big, largest, -largest]
        span = 5 if dtype == torch.float16 else 20
        uniform = torch.rand(4096, device=DEVICE, dtype=torch.float64) * 2 - 1
        values = torch.exp2(uniform * span)
        values[::3] *= -1
        operands = torch.cat(
            [torch.tensor(special, device=DEVICE, dtype=torch.float64), values]
        )
        return operands.to(dtype), len(special)

    def _assert_powers(
        self,
        result: torch.Tensor,
        expected: torch.Tensor,
        special: int,
        rtol: float,
    ) -> None:
        """``result`` is ``expected``: bit for bit in the first ``special``
        columns and in the sign of every zero, within ``rtol`` elsewhere."""
        torch.testing.assert_close(
            result[..., :special],
            expected[..., :special],
            rtol=0,
            atol=0,
            equal_nan=True,
        )
        torch.testing.assert_close(result, expected, rtol=rtol, atol=0, equal_nan=True)
        self.assertTrue(
            torch.equal(
                torch.signbit(result) | result.isnan(),
                torch.signbit(expected) | expected.isnan(),
            )
        )

    @skipIfNotCUDA()
    def test_scalar_exponent_powers_match_eager(self):
        # Eager picks a kernel by the value of a scalar exponent: its rsqrt
        # for -0.5 (-inf for -0.0 and NaN for -inf, where a pow gives +inf
        # and +0.0), 1 / (x * x) for -2 (zero where the square overflows,
        # where the square of the reciprocal is a subnormal) and the
        # reciprocal for -1.  A 16-bit one is rounded before the next op.
        @helion.kernel(autotune_effort="none")
        def powers(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([6, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[0, tile] = v**-0.5
                out[1, tile] = torch.pow(v, -0.5) * v
                out[2, tile] = v**-2
                out[3, tile] = torch.pow(v, -2.0) * v
                out[4, tile] = v**-1
                out[5, tile] = (v**-1) * v
            return out

        for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            with self.subTest(dtype=str(dtype)):
                x, special = self._power_operands(dtype)
                _, result = code_and_output(powers, (x,))
                expected = torch.stack(
                    [
                        x**-0.5,
                        torch.pow(x, -0.5) * x,
                        x**-2,
                        torch.pow(x, -2.0) * x,
                        x**-1,
                        (x**-1) * x,
                    ]
                )
                # The rsqrt is eager's.  The other rows divide: fp64 exactly,
                # the other dtypes with the backends' fp32 ``/`` (within an
                # ulp of fp32, which can move a 16-bit rounding).
                self._assert_powers(result[:2], expected[:2], special, 0)
                divided = 0 if dtype == torch.float64 else 2 * torch.finfo(dtype).eps
                self._assert_powers(result[2:], expected[2:], special, divided)

    @skipIfNotCUDA()
    def test_a_literal_exponent_that_the_dtype_rounds_to_zero_gives_ones(self):
        # ``x ** 1e-50`` is pow(x, 0.0) in eager at fp32 and the 16-bit
        # dtypes: one for every x, a NaN included.
        @helion.kernel(autotune_effort="none")
        def power(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] ** 1e-50
            return out

        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=str(dtype)):
                x, special = self._power_operands(dtype)
                _, result = code_and_output(power, (x,))
                self._assert_powers(result, x**1e-50, special, 0)
                self.assertTrue(torch.equal(result, torch.ones_like(x)))

    @staticmethod
    def _pow_ulps(dtype: torch.dtype) -> int:
        """How far the backend's pow may be from eager's: CuTe's is eager's;
        Triton's is within the bounds of test_float_powers_match_eager,
        launched with Triton's default for fp fusion."""
        if not matchesBackends(["triton"]):
            return 0
        return 16 if dtype == torch.float32 else 2

    # The Triton backend refuses a float power by an argument of the kernel.
    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    def test_host_scalar_exponent_powers_match_eager(self):
        # A float argument of the kernel has its value when the kernel runs,
        # and eager picks the kernel of the power by that value.
        @helion.kernel(autotune_effort="none")
        def power(x: torch.Tensor, p: float) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[tile] = v**p
            return out

        for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            x, special = self._power_operands(dtype)
            eps = torch.finfo(dtype).eps
            for p in (1.0, 0.5, -0.5, -1.0, 2.0, 3.0, -2.0, 0.0):
                with self.subTest(dtype=str(dtype), p=p):
                    _, result = code_and_output(power, (x, p))
                    divides = p in (-1.0, -2.0) and dtype != torch.float64
                    self._assert_powers(result, x**p, special, 2 * eps * divides)
            # No kernel of its own, also for a double that fp32 rounds to
            # 0.5: the backend's pow, which is eager's.  (An fp64 power
            # reads the argument rounded to fp32: only 1.5 there.)
            for p in (1.5, 0.5000000001, -0.5000000001):
                if dtype == torch.float64 and p != 1.5:
                    continue
                with self.subTest(dtype=str(dtype), p=p):
                    _, result = code_and_output(power, (x, p))
                    self._assert_powers(result, x**p, 0, 0)

        # A copy of the argument that the device loop makes is the argument:
        # the host compares its double too.  A scalar that the device loop
        # computes is fp32 there, where 0.5000000001 is 0.5: it selects no
        # root, and the double beside 0.5 is the pow that eager computes.
        @helion.kernel(autotune_effort="none")
        def copied(x: torch.Tensor, p: float) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                q = p
                out[0, tile] = x[tile] ** q
                one = tile.begin // x.size(0) + 1
                out[1, tile] = x[tile] ** (p * one)
            return out

        x, special = self._power_operands(torch.float32)
        for p in (0.5, 0.5000000001, -0.5000000001):
            with self.subTest(copied=p):
                _, result = code_and_output(copied, (x, p))
                self._assert_powers(result[0], x**p, special if p == 0.5 else 0, 0)
                if p != 0.5:
                    self._assert_powers(result[1], x**p, 0, 0)

    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    def test_powers_by_a_tunable_of_the_device_loop_match_eager(self):
        # A tunable that the device loop declares is a number of the kernel's
        # code for a config, and so are its copy and a number that the loop
        # computes from it: eager picks the kernel of the power by that
        # number's double, the root for 0.5 and pow for the double beside it.
        @helion.kernel(autotune_effort="none")
        def power(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                p = hl.register_tunable(
                    "p", EnumFragment(choices=(0.5, -0.5, 0.5000000001))
                )
                q = p
                out[0, tile] = x[tile] ** p
                out[1, tile] = x[tile] ** q
            return out

        @helion.kernel(autotune_effort="none")
        def doubled(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                h = hl.register_tunable("h", EnumFragment(choices=(0.25, -0.25)))
                out[tile] = x[tile] ** (h * 2)
            return out

        for dtype, exponents in (
            (torch.float32, (0.5, -0.5, 0.5000000001)),
            (torch.float16, (0.5,)),
        ):
            x, special = self._power_operands(dtype)
            for p in exponents:
                with self.subTest(dtype=str(dtype), p=p):
                    _, result = code_and_output(power, (x,), block_sizes=[128], p=p)
                    root = special if abs(p) == 0.5 else 0
                    self._assert_powers(result[0], x**p, root, 0)
                    self._assert_powers(result[1], x**p, root, 0)
        x, special = self._power_operands(torch.float32)
        for h in (0.25, -0.25):
            with self.subTest(doubled=h):
                _, result = code_and_output(doubled, (x,), block_sizes=[128], h=h)
                self._assert_powers(result, x ** (h * 2), special, 0)

    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    def test_powers_by_a_sum_of_a_tunable_of_the_device_loop_match_eager(self):
        # The number that the loop computes is the double that the statements
        # compute, in their order: h + 0.4 is 0.5 for h = 0.1 (the root; the
        # number's expression less 0.5 is 2.8e-17 there), h + 0.2 is the
        # double above -0.5 for h = -0.7 (a pow; the expression plus 0.5 is
        # zero there), and (h + 0.1) + 2.2 is 2.0 for h = -0.3 (the square;
        # the expression's value is the double above 2.0).
        @helion.kernel(autotune_effort="none")
        def sums(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                h = hl.register_tunable("h", EnumFragment(choices=(0.1, -0.7, -0.3)))
                q = h
                out[0, tile] = x[tile] ** (h + 0.4)
                out[1, tile] = x[tile] ** (h + 0.2)
                out[2, tile] = x[tile] ** ((h + 0.1) + 2.2)
                out[3, tile] = x[tile] ** (q + 0.4)
            return out

        for dtype in (torch.float32, torch.float64, torch.float16):
            x, _ = self._power_operands(dtype)
            for h in (0.1, -0.7, -0.3):
                with self.subTest(dtype=str(dtype), h=h):
                    _, result = code_and_output(sums, (x,), block_sizes=[128], h=h)
                    exponents = (h + 0.4, h + 0.2, (h + 0.1) + 2.2, h + 0.4)
                    for row, exponent in zip(result, exponents, strict=True):
                        self._assert_powers(row, x**exponent, 0, 0)

    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    def test_power_by_an_exponent_that_a_loop_rebinds_matches_eager(self):
        # `e = h` copies a tunable of the device loop, and the nested loop
        # that reads `e` assigns it again: each of its iterations has
        # another exponent, and none of them selects a kernel by the
        # tunable's number.
        @helion.kernel(autotune_effort="none")
        def carried(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                h = hl.register_tunable("h", EnumFragment(choices=(0.5, -0.5)))
                e = h
                for inner in hl.tile(x.size(1)):
                    out[tile, inner] = x[tile, inner] ** e
                    e = e + 0.5
            return out

        # Values whose root is their pow: the first iteration's exponent is
        # one that the device loop computes
        # (float-power-by-a-half-of-the-device-loop).
        x = torch.rand([4, 8], device=DEVICE) * 4 + 0.25
        for h in (0.5, -0.5):
            with self.subTest(h=h):
                _, result = code_and_output(carried, (x,), block_sizes=[4, 2], h=h)
                expected = torch.empty_like(x)
                for step in range(4):
                    columns = slice(2 * step, 2 * step + 2)
                    expected[:, columns] = x[:, columns] ** (h + 0.5 * step)
                torch.testing.assert_close(result, expected, rtol=1e-6, atol=0)

    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    def test_powers_by_a_copy_that_no_loop_carries_match_eager(self):
        # A loop or a branch assigns `e` again.  A copy of it that is made
        # anywhere but inside the loop that does so is the tunable's number:
        # one saved ahead of the statement, one that a loop makes which only
        # reads the name ahead of a branch that assigns it, and the branch's
        # own ahead of its assignment.  For 0.5 and -0.5 eager's kernel is
        # the root: -0.0 and NaN, and -inf and NaN, at -0.0 and -inf, where
        # `pow` has +0.0 and +inf, and +inf and +0.0.
        @helion.kernel(autotune_effort="none")
        def saved_ahead_of_the_loop(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            for tile in hl.tile(x.size(0)):
                h = hl.register_tunable("h", EnumFragment(choices=(0.5, -0.5, 1.5)))
                e = h
                saved = e
                for inner in hl.tile(x.size(1)):
                    out[tile, inner] = x[tile, inner] ** saved
                    e = e + 0.5
            return out

        @helion.kernel(autotune_effort="none")
        def read_by_a_loop_ahead_of_the_branch(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            for tile in hl.tile(x.size(0)):
                h = hl.register_tunable("h", EnumFragment(choices=(0.5, -0.5, 1.5)))
                e = h
                q = e
                for inner in hl.tile(x.size(1)):
                    out[tile, inner] = x[tile, inner] ** e
                if tile.begin < 4:
                    e = e * 2.0
                for inner in hl.tile(x.size(1)):
                    out[tile, inner] = out[tile, inner] + x[tile, inner] ** q
            return out

        @helion.kernel(autotune_effort="none")
        def read_in_the_arm_ahead_of_its_assignment(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            for tile in hl.tile(x.size(0)):
                h = hl.register_tunable("h", EnumFragment(choices=(0.5, -0.5, 1.5)))
                e = h
                if tile.begin < 4:
                    out[tile, :] = x[tile, :] ** e
                    e = e + 0.5
            return out

        values = [-0.0, 0.0, float("-inf"), float("inf"), 4.0, 0.25, 2.5, 7.0]
        x = torch.tensor(
            [[values[(2 * r + c) % 8] for c in range(8)] for r in range(8)],
            device=DEVICE,
        )
        taken = torch.arange(8, device=DEVICE)[:, None] < 4
        for h in (0.5, -0.5, 1.5):
            power = x**h
            for kernel, sizes, expected in (
                (saved_ahead_of_the_loop, [4, 4], power),
                (read_by_a_loop_ahead_of_the_branch, [4, 4, 4], power + power),
                (
                    read_in_the_arm_ahead_of_its_assignment,
                    [4],
                    torch.where(taken, power, torch.zeros_like(x)),
                ),
            ):
                with self.subTest(kernel=kernel.name, h=h):
                    _, result = code_and_output(kernel, (x,), block_sizes=sizes, h=h)
                    self._assert_powers(result, expected, 8, 0)

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("ref eager mode runs one tile and refuses no power")
    @skipIfNotCUDA()
    def test_float_that_both_arms_of_a_branch_assign_is_their_number(self):
        # Each arm computes a number of the config, which the kernel's code
        # holds as a number: the branch reads the two by the names of their
        # variables, and the product behind it the arm's.  A power by such a
        # name is refused: which of eager's kernels computes it is the
        # arm's to say when the kernel runs.
        @helion.kernel(autotune_effort="none")
        def product(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            for tile in hl.tile(x.size(0)):
                h = hl.register_tunable("h", EnumFragment(choices=(0.5, -0.75)))
                e = h
                if tile.begin < 4:
                    e = e + 0.5
                else:
                    e = e + 1.0
                out[tile] = x[tile] * e
            return out

        @helion.kernel(autotune_effort="none")
        def power(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            for tile in hl.tile(x.size(0)):
                h = hl.register_tunable("h", EnumFragment(choices=(0.5, -0.75)))
                e = h
                if tile.begin < 4:
                    e = e + 0.5
                else:
                    e = e + 1.0
                out[tile] = x[tile] ** e
            return out

        x = torch.arange(1, 9, device=DEVICE, dtype=torch.float32)
        for h in (0.5, -0.75):
            with self.subTest(h=h):
                _, result = code_and_output(product, (x,), block_sizes=[4], h=h)
                expected = torch.cat([x[:4] * (h + 0.5), x[4:] * (h + 1.0)])
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
        with self.assertRaisesRegex(
            helion.exc.BackendUnsupported,
            "both arms of a branch|a float power whose base or exponent is a scalar",
        ):
            code_and_output(power, (x,), block_sizes=[4], h=0.5)

    @skipIfNotCUDA()
    def test_16_bit_literals_rounded_to_a_kernel_exponent_are_pows(self):
        # bf16 x ** 0.501 and x ** -0.4999 are pow(x, 0.5) and pow(x, -0.5)
        # in eager, whose scalar is no 0.5: +0.0 and +inf, and +inf and
        # +0.0, at -0.0 and -inf, where the roots have -0.0 and NaN, and
        # -inf and NaN.  x ** -1.00004 is pow(x, -1.0), rounded to 16 bits
        # before the product, and x ** 4.001 is pow(x, 4.0): no chain of
        # 16-bit products.
        @helion.kernel(autotune_effort="none")
        def powers(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[0, tile] = v**0.501
                out[1, tile] = v**-0.4999
                out[2, tile] = (v**-1.00004) * v
                out[3, tile] = v**4.001
            return out

        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=str(dtype)):
                x, special = self._power_operands(dtype)
                _, result = code_and_output(powers, (x,))
                expected = torch.stack(
                    [x**0.501, x**-0.4999, (x**-1.00004) * x, x**4.001]
                )
                # Each row is the backend's pow, rounded.
                ulps = self._pow_ulps(dtype)
                self._assert_powers(
                    result,
                    expected,
                    0 if ulps else special,
                    ulps * torch.finfo(dtype).eps,
                )

    @skipIfFbTriton(
        "fbtriton crashes the test worker on 8- and 16-bit integer math "
        "(every fbtriton-h100 CI run, Nov 2026)"
    )
    def test_shifts_by_a_literal_count_past_the_width_equal_eager(self):
        # A shift by a literal count that is negative or at least the
        # dtype's width, once eager has converted it to the dtype, moves
        # every bit out: zero, and the sign for the right shift of a signed
        # dtype.  The shift by such a constant is undefined in the compiled
        # code: x_uint8 << 9 was 128 on Triton and x_int32 >> 32 zero for a
        # negative element.
        @helion.kernel(autotune_effort="none")
        def shifts(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([16, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[0, tile] = v << 3
                out[1, tile] = v >> 3
                out[2, tile] = v << 8
                out[3, tile] = v >> 8
                out[4, tile] = v << 16
                out[5, tile] = v >> 16
                out[6, tile] = v << 32
                out[7, tile] = v >> 32
                out[8, tile] = torch.bitwise_left_shift(v, 64)
                out[9, tile] = torch.bitwise_right_shift(v, 64)
                # Eager converts the count to the dtype first: 256 is zero
                # in an 8-bit dtype and 257 one, -1 is 255 in uint8.
                out[10, tile] = v << 256
                out[11, tile] = v >> 256
                out[12, tile] = v << 257
                out[13, tile] = v >> 257
                out[14, tile] = v << -1
                out[15, tile] = v >> -1
            return out

        for dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            with self.subTest(dtype=str(dtype)):
                info = torch.iinfo(dtype)
                values = [0, 1, 3, 5, 77, info.max, info.max - 1, info.min]
                values += [-1, -3, -77, info.min + 1] if dtype.is_signed else [200]
                x = torch.tensor(values * 4, dtype=dtype, device=DEVICE)
                _, result = code_and_output(shifts, (x,))
                expected = torch.stack(
                    [
                        x << 3,
                        x >> 3,
                        x << 8,
                        x >> 8,
                        x << 16,
                        x >> 16,
                        x << 32,
                        x >> 32,
                        torch.bitwise_left_shift(x, 64),
                        torch.bitwise_right_shift(x, 64),
                        x << 256,
                        x >> 256,
                        x << 257,
                        x >> 257,
                        x << -1,
                        x >> -1,
                    ]
                )
                self.assertTrue(torch.equal(result, expected))

    @skipIfRefEager("one count is the block size, which ref mode does not have")
    @skipIfFbTriton(
        "fbtriton crashes the test worker on 8- and 16-bit integer math "
        "(every fbtriton-h100 CI run, Nov 2026)"
    )
    def test_shifts_by_a_count_that_is_no_literal_equal_eager(self):
        # A count that is negative or at least the dtype's width moves every
        # bit out, whatever holds it: a count tensor, a kernel argument, a
        # constant tensor, the block size.  The compiled shift by such a
        # count is undefined.  LLVM folds a count that it can evaluate into
        # an arbitrary value (a kernel shifting by torch.full_like(v, 100)
        # stored nothing on CuTe), and PTX's shift takes the low 32 bits of
        # an int64 count, so x << 2**32 was x.
        @helion.kernel(autotune_effort="none")
        def shifts(x: torch.Tensor, c: torch.Tensor, n: int) -> torch.Tensor:
            out = torch.empty([14, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                w = c[tile]
                out[0, tile] = v << w
                out[1, tile] = v >> w
                out[2, tile] = v << n
                out[3, tile] = v >> n
                out[4, tile] = torch.bitwise_left_shift(n, w)
                out[5, tile] = torch.bitwise_right_shift(n, w)
                out[6, tile] = v << torch.full_like(v, 3)
                out[7, tile] = v >> torch.full_like(v, 3)
                out[8, tile] = v << torch.full_like(v, 100)
                out[9, tile] = v >> torch.full_like(v, 100)
                out[10, tile] = v << (torch.full_like(v, 4) + 5)
                out[11, tile] = v >> torch.full_like(v, -1)
                out[12, tile] = v << tile.block_size
                out[13, tile] = v >> tile.block_size
            return out

        block_size = 64
        for dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            info = torch.iinfo(dtype)
            bits = info.bits
            values = [0, 1, 3, 5, 77, info.max, info.max - 1, info.min]
            values += [-1, -3, -77, info.min + 1] if dtype.is_signed else [200]
            counts = [0, 1, 3, bits - 1, bits, bits + 1, 2 * bits - 1, info.max]
            counts += [-1, -bits, info.min] if dtype.is_signed else [128, 200]
            if dtype == torch.int64:
                # Counts whose low 32 bits are a count in range.
                counts += [2**32, 2**32 + 3, 2**40 + 63, -(2**32), -(2**32) + 3]
            x = torch.tensor(
                [value for value in values for _ in counts], dtype=dtype, device=DEVICE
            )
            c = torch.tensor(
                [count for _ in values for count in counts], dtype=dtype, device=DEVICE
            )

            def full(count: int, like: torch.Tensor = x) -> torch.Tensor:
                return torch.full_like(like, count)

            # A kernel argument in range, at the width, and negative.
            for n in (3, bits, -1):
                with self.subTest(dtype=str(dtype), n=n):
                    _, result = code_and_output(
                        shifts, (x, c, n), block_size=block_size
                    )
                    expected = torch.stack(
                        [
                            x << c,
                            x >> c,
                            x << n,
                            x >> n,
                            torch.bitwise_left_shift(n, c),
                            torch.bitwise_right_shift(n, c),
                            x << full(3),
                            x >> full(3),
                            x << full(100),
                            x >> full(100),
                            x << (full(4) + 5),
                            x >> full(-1),
                            x << block_size,
                            x >> block_size,
                        ]
                    )
                    self.assertTrue(torch.equal(result, expected))

    def test_uint64_shifts_by_a_count_tensor_move_every_bit_out(self):
        # Both shifts of an unsigned dtype select zero behind the shift, for
        # a count at or above the width.  PTX's shift reads a 32-bit count,
        # and NVVM and the NVPTX backend of some Triton releases compile the
        # select into that instruction: x_uint64 >> 2**32 was x.  The count
        # of a 64-bit shift is masked, which keeps the select.
        @helion.kernel(autotune_effort="none")
        def shifts(x: torch.Tensor, c: torch.Tensor, n: int) -> torch.Tensor:
            out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                w = c[tile]
                out[0, tile] = v << w
                out[1, tile] = v >> w
                out[2, tile] = torch.bitwise_left_shift(n, w)
                out[3, tile] = torch.bitwise_right_shift(n, w)
            return out

        top = 2**64
        values = [0, 1, 3, 5, 77, top - 1, top - 2, 2**63, 2**63 + 1, 2**32]
        counts = [0, 1, 3, 31, 32, 33, 63, 64, 65, 127, 200, top - 1]
        # Counts whose low 32 bits are a count in range.
        counts += [2**32, 2**32 + 3, 2**40 + 63, 2**63, 2**63 + 3, top - 2**32 + 3]
        xs = [value for value in values for _ in counts]
        cs = [count for _ in values for count in counts]
        n = 3

        def bits(numbers: list[int]) -> torch.Tensor:
            # The int64 tensor with the bits of uint64 ``numbers``: eager
            # stacks and compares int64 tensors on every device, where it
            # may lack an operator for uint64 ones.
            signed = [number - top if number >= 2**63 else number for number in numbers]
            return torch.tensor(signed, dtype=torch.int64, device=DEVICE)

        x, c = bits(xs).view(torch.uint64), bits(cs).view(torch.uint64)
        try:
            expected = torch.stack(
                [
                    (x << c).view(torch.int64),
                    (x >> c).view(torch.int64),
                    torch.bitwise_left_shift(n, c).view(torch.int64),
                    torch.bitwise_right_shift(n, c).view(torch.int64),
                ]
            )
        except NotImplementedError:
            # This eager has no uint64 shift on the device: Python's
            # integers, cut to 64 bits.
            if os.environ.get("HELION_INTERPRET") == "1":
                self.skipTest("ref mode shifts in eager, which has no uint64 shift")
            pairs = list(zip(xs, cs, strict=True))
            expected = torch.stack(
                [
                    bits([(a << k) % top if k < 64 else 0 for a, k in pairs]),
                    bits([a >> k if k < 64 else 0 for a, k in pairs]),
                    bits([(n << k) % top if k < 64 else 0 for k in cs]),
                    bits([n >> k if k < 64 else 0 for k in cs]),
                ]
            )
        _, result = code_and_output(shifts, (x, c, n), block_size=64)
        self.assertTrue(torch.equal(result.view(torch.int64), expected))

    @skipIfXPU("one wrapped 8-bit result differs from XPU eager by 256")
    @skipIfFbTriton(
        "fbtriton crashes the test worker on 8- and 16-bit integer math "
        "(every fbtriton-h100 CI run, Nov 2026)"
    )
    def test_narrow_integer_math_wraps_like_eager(self):
        # Eager wraps every 8- and 16-bit integer result, and converts a
        # Python number operand to the tensor's dtype first (x_uint8 % -7
        # divides by 249).
        @helion.kernel(autotune_effort="none")
        def narrow_math(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([8, x.size(0)], dtype=torch.float32, device=x.device)
            for tile in hl.tile(x.size(0)):
                u = x[tile]
                out[0, tile] = (u * 3 + 100).to(torch.float32)
                out[1, tile] = ((u << 4) >> 4).to(torch.float32)
                out[2, tile] = (u * 2).to(torch.float32)
                out[3, tile] = ((u + 90) % -7).to(torch.float32)
                out[4, tile] = ((u * 3) // -5).to(torch.float32)
                out[5, tile] = torch.fmod(u * 3, -7).to(torch.float32)
                out[6, tile] = torch.div(u * 3, -7, rounding_mode="trunc").to(
                    torch.float32
                )
                out[7, tile] = torch.abs(u * 3).to(torch.float32)
            return out

        for dtype in (torch.int8, torch.int16, torch.uint8):
            with self.subTest(dtype=str(dtype)):
                info = torch.iinfo(dtype)
                x = torch.randint(
                    info.min, info.max + 1, (1000,), device=DEVICE, dtype=torch.int32
                ).to(dtype)
                _, result = code_and_output(narrow_math, (x,))
                expected = torch.stack(
                    [
                        u.to(torch.float32)
                        for u in (
                            x * 3 + 100,
                            (x << 4) >> 4,
                            x * 2,
                            (x + 90) % -7,
                            (x * 3) // -5,
                            torch.fmod(x * 3, -7),
                            torch.div(x * 3, -7, rounding_mode="trunc"),
                            torch.abs(x * 3),
                        )
                    ]
                )
                torch.testing.assert_close(result, expected, rtol=0, atol=0)

    @skipIfNotCUDA()
    @skipIfRefEager("Autotuning not supported in ref eager mode")
    def test_a_refused_exponent_raises_eagers_error_from_an_autotuning_call(self):
        # A kernel without a config autotunes on its first call, and the
        # autotuner first runs the kernel for its baseline: the host
        # function's check of the exponent raises eager's error there too,
        # not as a config that failed.
        @helion.kernel(
            configs=[helion.Config(block_sizes=[32]), helion.Config(block_sizes=[64])],
            autotune_log_level=0,
        )
        def power(x: torch.Tensor, exponent: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] ** exponent
            return out

        x = torch.arange(-8, 120, dtype=torch.int32, device=DEVICE)
        # No config is chosen by a call that raises: the next autotunes too.
        for _ in range(2):
            with self.assertRaisesRegex(
                RuntimeError, "Integers to negative integer powers are not allowed"
            ) as raised:
                power(x, -1)
            self.assertIs(type(raised.exception), RuntimeError)

    @skipIfNotCUDA()
    def test_a_bool_tensor_to_a_bool_is_a_bool(self):
        # The tensor for True and ones for False, a bool tensor in eager.
        # PyTorch's reference types the power int64, so the next operation
        # read it as one: ``y + y`` was 2, or a wrapped 0, where a bool's
        # sum is True, and ``~y`` was -2.  An argument and a literal.
        @helion.kernel(autotune_effort="none")
        def flags_read_again(x: torch.Tensor, flag: bool) -> torch.Tensor:
            out = torch.empty([6, x.size(0)], dtype=torch.int64, device=x.device)
            for tile in hl.tile(x.size(0)):
                y = x[tile] ** flag
                z = x[tile] ** False
                out[0, tile] = y + y
                out[1, tile] = ~y
                out[2, tile] = y * 5
                out[3, tile] = z + z
                out[4, tile] = ~z
                out[5, tile] = z * 5
            return out

        flags = torch.tensor([False, True] * 64, device=DEVICE)
        for flag in (True, False):
            _, result = code_and_output(flags_read_again, (flags, flag))
            y, z = flags**flag, flags**False
            expected = torch.stack([y + y, ~y, y * 5, z + z, ~z, z * 5])
            self.assertTrue(torch.equal(result, expected.to(torch.int64)))

    @skipIfNotCUDA()
    @skipIfFbTriton(
        "fbtriton crashes the test worker on 8- and 16-bit integer math "
        "(every fbtriton-h100 CI run, Nov 2026)"
    )
    def test_integer_powers_match_eager(self):
        # An integer power whose exponent is no literal is eager's kernel:
        # square and multiply over the bits of the exponent, wrapping as the
        # dtype does, and for a negative exponent 1, -1 or 0 by the base.
        # Eager raises for a negative scalar exponent, and for one the dtype
        # cannot hold, when the power is called.
        @helion.kernel(autotune_effort="none")
        def powers(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty([7, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                w = y[tile]
                out[0, tile] = v**w
                out[1, tile] = 3**w
                out[2, tile] = (-2) ** w
                # A base that an int8 tensor wraps to 44.
                out[3, tile] = 300**w
                # 1 or -1, for a negative exponent too.
                out[4, tile] = (-1) ** w
                # A base that an int8 tensor wraps to 1.
                out[5, tile] = 257**w
                # A base of 1.
                out[6, tile] = True**w
            return out

        @helion.kernel(autotune_effort="none")
        def by_arguments(x: torch.Tensor, base: int, exponent: int) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[0, tile] = v**exponent
                out[1, tile] = base**v
            return out

        # A bool argument is an exponent or a base of 0 or 1.
        @helion.kernel(autotune_effort="none")
        def by_a_flag(x: torch.Tensor, flag: bool) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[0, tile] = v**flag
                out[1, tile] = flag**v
            return out

        @helion.kernel(autotune_effort="none")
        def flags_by_a_flag(x: torch.Tensor, flag: bool) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] ** flag
            return out

        # A value that host code computes before the loop is passed whole:
        # the sum of two ints that each fit int32 does not.
        @helion.kernel(autotune_effort="none")
        def by_a_host_value(x: torch.Tensor, n: int) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            m = n + n
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[0, tile] = v**m
                out[1, tile] = m**v
            return out

        # So is a bool that host code computes before the loop.
        @helion.kernel(autotune_effort="none")
        def by_a_host_flag(x: torch.Tensor, n: int) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            positive = n + n > 0
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[0, tile] = v**positive
                out[1, tile] = positive**v
            return out

        big = 2**62
        wide = [0, 1, -1, 2, -2, 3, 7, 127, -128, 2**31, -(2**31) - 1, 3037000500]
        wide += [big, 2 * big - 1, -2 * big]
        wide_exponents = [0, 1, 2, 3, 5, 31, 62, 63, 64, 100, -1, -2, -63]
        wide_exponents += [big, 2 * big - 1, -2 * big]
        cases = {
            # Every pair of int8 elements.
            torch.int8: (range(-128, 128), range(-128, 128), [(3, 5), (300, 127)]),
            torch.int64: (wide, wide_exponents, [(3037000500, 40), (-3, 2**31)]),
        }
        for dtype, (bases, exponents, arguments) in cases.items():
            with self.subTest(dtype=str(dtype)):
                x, y = torch.cartesian_prod(
                    torch.tensor(list(bases), dtype=dtype, device=DEVICE),
                    torch.tensor(list(exponents), dtype=dtype, device=DEVICE),
                ).unbind(1)
                _, result = code_and_output(powers, (x, y))
                self.assertEqual(result.dtype, dtype)
                expected = torch.stack(
                    [x**y, 3**y, (-2) ** y, 300**y, (-1) ** y, 257**y, True**y]
                )
                self.assertTrue(torch.equal(result, expected))
                for flag in (True, False):
                    _, result = code_and_output(by_a_flag, (x, flag))
                    self.assertEqual(result.dtype, dtype)
                    self.assertTrue(
                        torch.equal(result, torch.stack([x**flag, flag**x]))
                    )
                for base, exponent in arguments:
                    _, result = code_and_output(by_arguments, (x, base, exponent))
                    expected = torch.stack([x**exponent, base**x])
                    self.assertTrue(torch.equal(result, expected))
                with self.assertRaisesRegex(RuntimeError, "negative integer powers"):
                    by_arguments(x, 3, -1)
        n = 2**30 + 1
        _, result = code_and_output(by_a_host_value, (x, n))
        self.assertTrue(torch.equal(result, torch.stack([x ** (n + n), (n + n) ** x])))
        # ... and so is the sign of that sum, which wraps in int32.
        for m in (n, -n):
            _, result = code_and_output(by_a_host_flag, (x, m))
            flag = m + m > 0
            self.assertTrue(torch.equal(result, torch.stack([x**flag, flag**x])))
        # An exponent that int64 cannot hold is refused by that name, at
        # every dtype.
        with self.assertRaisesRegex(RuntimeError, "int64_t without overflow"):
            by_arguments(x, 3, 2**63)
        with self.assertRaisesRegex(RuntimeError, "int64_t without overflow"):
            by_arguments(x.to(torch.int8), 3, 2**63)
        with self.assertRaisesRegex(RuntimeError, "int8_t without overflow"):
            by_arguments(x.to(torch.int8), 3, 128)
        # A bool tensor to a bool argument is the tensor, or ones.
        flags = torch.tensor([False, True] * 64, device=DEVICE)
        for flag in (True, False):
            _, result = code_and_output(flags_by_a_flag, (flags, flag))
            self.assertTrue(torch.equal(result, flags**flag))

        # A base wraps under an integer tensor.  Under a bool tensor one
        # that int64 cannot hold is a uint64 scalar, which eager does not
        # promote a bool tensor with.
        @helion.kernel(autotune_effort="none")
        def base_of_flags(x: torch.Tensor, base: int) -> torch.Tensor:
            out = torch.empty([x.size(0)], dtype=torch.int64, device=x.device)
            for tile in hl.tile(x.size(0)):
                out[tile] = base ** x[tile]
            return out

        for base in (3, -5, 2**63 - 1):
            _, result = code_and_output(base_of_flags, (flags, base))
            self.assertTrue(torch.equal(result, base**flags))
        with self.assertRaisesRegex(RuntimeError, "attempted to promote Bool"):
            base_of_flags(flags, 2**63)

    @skipIfNotCUDA()
    @skipIfFbTriton(
        "fbtriton crashes the test worker on 8- and 16-bit integer math "
        "(every fbtriton-h100 CI run, Nov 2026)"
    )
    def test_integer_powers_of_an_element_wrap_as_the_element_does(self):
        # An hl.grid element to an int argument, and the argument to the
        # element: the power is in the element's dtype, which eager gives a
        # tensor beside a Python int.  Inductor promotes the two 0-dim
        # operands to int64, where a square that leaves the element's dtype
        # does not wrap: the store wraps it, and what reads the power before
        # the store (a division, a shift, a comparison, a product with a
        # float) would read another number.  The int64 rows of the output
        # hold each value as the element's dtype has it.
        @helion.kernel(autotune_effort="none")
        def powers(x: torch.Tensor, n: int) -> torch.Tensor:
            out = torch.zeros([6, x.size(0)], dtype=torch.int64, device=x.device)
            for i in hl.grid(x.size(0)):
                out[0, i] = x[i] ** n
                out[1, i] = (x[i] ** n) // 2
                out[2, i] = (x[i] ** n) >> 1
                out[3, i] = torch.where(x[i] ** n > 0, 1, 0)
                out[4, i] = (x[i] ** n) * 0.5
                out[5, i] = (n ** x[i]) // 2
            return out

        elements = {
            # 46341 ** 2 wraps to a negative int32 and 65536 ** 2 to 0.
            torch.int32: [3, 16, 12, 181, 46341, 65536, -46341, 7],
            # 16 ** 2 wraps to 0 and 12 ** 2 to -112.
            torch.int8: [3, 16, 12, 7, -5, 11, 2, 1],
            torch.uint8: [3, 16, 12, 7, 200, 15, 2, 1],
        }
        for dtype, values in elements.items():
            x = torch.tensor(values, dtype=dtype, device=DEVICE)
            for n in (2, 5):
                with self.subTest(dtype=str(dtype), n=n):
                    _, result = code_and_output(powers, (x, n))
                    power = x**n
                    rows = (
                        power,
                        power // 2,
                        power >> 1,
                        torch.where(power > 0, 1, 0),
                        power * 0.5,
                        (n**x) // 2,
                    )
                    expected = torch.stack([row.to(torch.int64) for row in rows])
                    self.assertTrue(torch.equal(result, expected))

    @skipIfNotCUDA()
    @skipUnlessBackends(["triton"])
    @skipIfFbTriton(
        "fbtriton crashes the test worker on 8- and 16-bit integer math "
        "(every fbtriton-h100 CI run, Nov 2026)"
    )
    def test_narrow_integer_quotients_wrap_as_their_dtype_does(self):
        # Inductor's Triton text for an integer floor division types its
        # constants int32, so the quotient of narrower operands was an int32:
        # the least int8 by -1 was 128, which a store into an int8 tensor
        # wraps and which a wider tensor, a shift, a comparison or a second
        # division read as it was.  The int64 rows of the output hold each
        # value as the operands' dtype has it.
        @helion.kernel(autotune_effort="none")
        def quotients(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.zeros([5, x.size(0)], dtype=torch.int64, device=x.device)
            for tile in hl.tile(x.size(0)):
                out[0, tile] = x[tile] // -1
                out[1, tile] = ((x[tile] // 1) + 100) >> 1
                out[2, tile] = (x[tile] // -1) >> 1
                out[3, tile] = torch.where(x[tile] // -1 > 0, 1, 0)
                out[4, tile] = (x[tile] // y[tile]) // 2
            return out

        # KNOWN_GAPS.md, negation-of-the-least-int16-read-wider-is-32768: the
        # assembler of some Triton builds keeps +32768 for the negation of
        # an int16 -32768 that is stored wider or shifted, and under PyTorch
        # 2.13 and 2.14 the floor division by -1 compiles to that negation.
        # This kernel is the entry's reproducer: where the device returns
        # 32768 for it, the two quotient cells that the negation reaches
        # may hold the entry's numbers.
        @helion.kernel(autotune_effort="none")
        def negated(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros([x.size(0)], dtype=torch.int64, device=x.device)
            for tile in hl.tile(x.size(0)):
                out[tile] = -x[tile]
            return out

        operands = {
            torch.int8: ([-128, 127, 100, 12, -100, 7, -1, 3], -1),
            torch.uint8: ([0, 255, 250, 12, 200, 7, 1, 3], 3),
            torch.int16: ([-(2**15), 2**15 - 1, 100, 12, -100, 7, -1, 3], -1),
            torch.int32: ([-(2**31), 2**31 - 1, 100, 12, -100, 7, -1, 3], -1),
        }
        least = torch.tensor(operands[torch.int16][0], dtype=torch.int16, device=DEVICE)
        negation_keeps_32768 = int(negated(least)[0]) == 2**15
        for dtype, (values, divisor) in operands.items():
            with self.subTest(dtype=str(dtype)):
                x = torch.tensor(values, dtype=dtype, device=DEVICE)
                y = torch.full_like(x, divisor)
                _, result = code_and_output(quotients, (x, y))
                rows = (
                    x // -1,
                    ((x // 1) + 100) >> 1,
                    (x // -1) >> 1,
                    torch.where(x // -1 > 0, 1, 0),
                    (x // y) // 2,
                )
                expected = torch.stack([row.to(torch.int64) for row in rows])
                if dtype == torch.int16 and negation_keeps_32768:
                    # -32768 // -1 stored wider, and shifted before the store
                    for row, listed in ((0, 2**15), (2, 2**14)):
                        if int(result[row, 0]) == listed:
                            expected[row, 0] = listed
                self.assertTrue(torch.equal(result, expected))

    @skipIfNotCUDA()
    @skipUnlessBackends(["triton"])
    def test_ldexp_of_a_float_narrower_than_float64_matches_eager(self):
        # libdevice has ldexp for float32 and float64, and Inductor's Triton
        # text handed it the operand as it was: Triton's compiler refused a
        # float16 or bfloat16 one, and the float32 function returned twice a
        # subnormal operand whatever the exponent.  The operand is scaled in
        # float64 and rounded once.  Each number with each exponent: below,
        # in and above the dtype's exponents, with subnormal operands and
        # results.
        @helion.kernel(autotune_effort="none")
        def scaled(x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = torch.ldexp(x[tile], n[tile])
            return out

        # The exponent of the least subnormal and of the greatest number.
        dtypes = (
            (torch.float16, -24, 15),
            (torch.bfloat16, -133, 127),
            (torch.float32, -149, 127),
        )
        for dtype, low, high in dtypes:
            finfo = torch.finfo(dtype)
            least = 2.0**low
            numbers = [1.0, -1.5, 0.3, finfo.max, -finfo.max, finfo.tiny, -finfo.tiny]
            numbers += [least, -least, finfo.tiny / 2, -finfo.tiny * 0.75]
            numbers += [0.0, -0.0, float("inf"), float("-inf"), float("nan")]
            span = high - low + 1
            exponents = [-(2**31), -100000, -span - 5, -span, 2 - span, low, -3, -1]
            exponents += [0, 1, 3, high, span - 2, span, span + 5, 100000, 2**31 - 1]
            values = [value for value in numbers for _ in exponents]
            scales = [exponent for _ in numbers for exponent in exponents]
            x = torch.tensor(values, dtype=torch.float64, device=DEVICE).to(dtype)
            for exponent_dtype in (torch.int32, torch.int64):
                with self.subTest(dtype=str(dtype), n=str(exponent_dtype)):
                    n = torch.tensor(scales, dtype=exponent_dtype, device=DEVICE)
                    _, result = code_and_output(scaled, (x, n))
                    got, want = result.float(), torch.ldexp(x, n).float()
                    same = (got == want) & (torch.signbit(got) == torch.signbit(want))
                    self.assertTrue(bool((same | (got.isnan() & want.isnan())).all()))
                    self.assertEqual(result.dtype, dtype)

    @skipIfNotCUDA()
    @skipIfRefEager("eager has no power for these dtypes")
    @skipIfFbTriton(
        "fbtriton crashes the test worker on 8- and 16-bit integer math "
        "(every fbtriton-h100 CI run, Nov 2026)"
    )
    def test_literal_powers_of_unsigned_tensors_are_wrapped_products(self):
        # Eager has no power for uint16, uint32 and uint64 ("pow" not
        # implemented for 'UInt16').  A literal power of one compiles, as it
        # did before the integer powers of tensors and arguments were
        # lowered, to the product wrapped in the dtype; nothing of eager's
        # compares with it.  So does True ** x, to ones.
        @helion.kernel(autotune_effort="none")
        def powers(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[0, tile] = v**3
                out[1, tile] = v**40
                # Beyond the largest uint16.
                out[2, tile] = v**70000
                out[3, tile] = True**v
            return out

        values = [0, 1, 2, 3, 41, 1000, 7, 65535]
        dtypes = [torch.uint32, torch.uint64]
        if _get_backend() == "triton":
            # The CuTe backend has no uint16.
            dtypes.append(torch.uint16)
        for dtype in dtypes:
            with self.subTest(dtype=str(dtype)):
                modulus = 2 ** torch.iinfo(dtype).bits
                x = torch.tensor(values * 16, device=DEVICE).to(dtype)
                _, result = code_and_output(powers, (x,))
                self.assertEqual(result.dtype, dtype)
                for row, exponent in enumerate((3, 40, 70000)):
                    self.assertEqual(
                        [v % modulus for v in result[row, : len(values)].tolist()],
                        [pow(v, exponent, modulus) for v in values],
                    )
                self.assertTrue(torch.equal(result[3], torch.ones_like(x)))

    # The Triton backend does not bind a power by an argument of the kernel.
    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    def test_host_exponent_the_dtype_cannot_hold_raises_as_eager(self):
        # Eager converts a scalar exponent to the dtype of the power and
        # raises when the dtype cannot hold it.  An argument of the kernel
        # has its value when the kernel is called: the host function raises
        # (the kernel computed pow(x, inf)).  An infinity converts.
        @helion.kernel(autotune_effort="none")
        def power(x: torch.Tensor, p: float) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] ** p
            return out

        values = [0.0, 0.5, 1.0, 2.0, -2.0]
        for dtype, exponent, name in (
            (torch.float16, 1e5, "c10::Half"),
            (torch.bfloat16, 1e39, "c10::BFloat16"),
            (torch.float32, -1e40, "float"),
        ):
            with self.subTest(dtype=str(dtype)):
                x = torch.tensor(values * 8, dtype=dtype, device=DEVICE)
                message = f"value cannot be converted to type {name} without overflow"
                with self.assertRaisesRegex(RuntimeError, message):
                    x**exponent
                with self.assertRaisesRegex(RuntimeError, message):
                    power(x, exponent)
                for held in (float("inf"), float("-inf")):
                    _, result = code_and_output(power, (x, held))
                    torch.testing.assert_close(result, x**held, rtol=0, atol=0)

    @skipIfFbTriton(
        "fbtriton crashes the test worker on 8- and 16-bit integer math "
        "(every fbtriton-h100 CI run, Nov 2026)"
    )
    @unittest.skipUnless(
        eager_compares_python_integers(),
        "this eager converts a clamp bound to the tensor's dtype",
    )
    def test_integer_clamp_by_literals_outside_the_dtype_equals_eager(self):
        # Since PyTorch 2.15 eager compares the elements with a Python
        # integer bound as it is: a lower bound below the dtype's range, or
        # an upper bound above it, changes nothing.  The bound was converted
        # to the dtype first: -5 clamped a uint8 tensor from below at 251,
        # 300 from above at 44.
        @helion.kernel(autotune_effort="none")
        def clamps(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([8, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                u = x[tile]
                out[0, tile] = torch.clamp(-u, -5, 7)
                out[1, tile] = torch.clamp(u, -200, 300)
                out[2, tile] = torch.clamp(u, 3, 2**40)
                out[3, tile] = torch.clamp_min(u, -(2**40))
                out[4, tile] = u.clamp(max=40000)
                out[5, tile] = torch.clip(u, -70000, 100)
                lower = u + 0
                lower.clamp_min_(-200)
                out[6, tile] = lower
                # Two maxima around a bound that changes nothing: a chain
                # that ptxas miscompiles for int16 unless CuTe keys it.
                inner = torch.clamp(torch.maximum(-u, -(u * 2)), max=40000)
                out[7, tile] = torch.maximum(inner, -(u + 1))
            return out

        def clamps_reference(x: torch.Tensor) -> torch.Tensor:
            return torch.stack(
                [
                    torch.clamp(-x, -5, 7),
                    torch.clamp(x, -200, 300),
                    torch.clamp(x, 3, 2**40),
                    torch.clamp_min(x, -(2**40)),
                    x.clamp(max=40000),
                    torch.clip(x, -70000, 100),
                    x.clone().clamp_min_(-200),
                    torch.maximum(
                        torch.clamp(torch.maximum(-x, -(x * 2)), max=40000),
                        -(x + 1),
                    ),
                ]
            )

        # The wide unsigned dtypes, which eager does not negate.
        @helion.kernel(autotune_effort="none")
        def unsigned_clamps(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                u = x[tile]
                out[0, tile] = torch.clamp(u, -200, 300)
                out[1, tile] = torch.clamp_min(u, -(2**40))
                out[2, tile] = torch.clamp(u, -5, 2**40)
                out[3, tile] = u.clamp(max=2**33)
            return out

        def unsigned_clamps_reference(x: torch.Tensor) -> torch.Tensor:
            return torch.stack(
                [
                    torch.clamp(x, -200, 300),
                    torch.clamp_min(x, -(2**40)),
                    torch.clamp(x, -5, 2**40),
                    x.clamp(max=2**33),
                ]
            )

        # KNOWN_GAPS.md, negation-of-the-least-int16-read-wider-is-32768: where
        # the device compares a negated int16 -32768 as +32768 in an extremum
        # (the entry's reproducer), the int16 cells (row, element, the
        # entry's value) of the two extremum forms with a negation may hold
        # the entry's numbers; every other cell is eager's.
        listed = (
            (0, -(2**15), -(2**15)),
            (7, -(2**14), 2**14 - 1),
            (7, 2**14, -(2**14) - 1),
        )

        # Every value of the narrow dtypes; the wide ones at the ends of
        # their range and next to each bound that lies in it.
        marks = [0, 1, 3, 5, 7, 8, 100, 101, 200, 201, 300, 301, 40000, 40001]
        marks += [70000, 70001, 2**33, 2**33 + 1, 2**40, 2**40 + 1, 2**63]
        for dtype in (
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint32,
            torch.uint64,
        ):
            info = torch.iinfo(dtype)
            if info.bits <= 16:
                x = torch.arange(info.min, info.max + 1, device=DEVICE).to(dtype)
            else:
                ends = [info.min, info.min + 1, info.max - 1, info.max]
                ends += marks + [-mark for mark in marks]
                values = [value for value in ends if info.min <= value <= info.max]
                x = torch.tensor(values * 10, dtype=dtype, device=DEVICE)
            negates = info.min < 0 or info.bits <= 16
            kernel = clamps if negates else unsigned_clamps
            reference = clamps_reference if negates else unsigned_clamps_reference
            with self.subTest(dtype=str(dtype)):
                _, result = code_and_output(kernel, (x,))
                expected = reference(x)
                if dtype is torch.int16 and _negated_int16_extremum_keeps_32768():
                    for row, value, number in listed:
                        if int(result[row, value - info.min]) == number:
                            expected[row, value - info.min] = number
                self.assertTrue(torch.equal(result, expected))

    @skipIfFbTriton(
        "fbtriton crashes the test worker on 8- and 16-bit integer math "
        "(every fbtriton-h100 CI run, Nov 2026)"
    )
    @skipIfRefEager("the bounds are what tracing reads at a hint")
    @unittest.skipUnless(
        eager_compares_python_integers(),
        "this eager converts a clamp bound to the tensor's dtype",
    )
    def test_integer_clamp_by_a_bound_read_at_a_hint_keeps_its_wrap(self):
        # An integer that tracing took from a hint reaches the clamp through
        # a call or a name, not as a bound that the call writes: the stock
        # lowering wraps it, and the wrapped value can be the bound's.
        # Dropped as a bound above the dtype, it would clamp nothing.  The
        # host statement's min() is evaluated at the block size's hint, 32:
        # ``high`` is 256 there, 0 in eight bits, and 0 for the block size
        # of 4 that the kernel runs with.
        @helion.kernel(autotune_effort="none")
        def block_size_bound(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            block_size = hl.register_block_size(x.size(0))
            high = min(block_size - 3, 3) * 128 - 128
            for tile in hl.tile(x.size(0), block_size=block_size):
                out[tile] = torch.clamp_max(x[tile], high)
            return out

        for dtype in (torch.uint8, torch.int8):
            x = (torch.arange(32, device=DEVICE) - 8).to(dtype)
            with self.subTest(bound="block size", dtype=str(dtype)):
                _, result = code_and_output(block_size_bound, (x,), block_sizes=[4])
                self.assertTrue(torch.equal(result, torch.clamp_max(x, 0)))

        # A written bound in a kernel with one that is not keeps its wrap
        # too: in one call, in a clamp of a clamp, with another op or a
        # stored tensor between the two.  The argument -5 is 251 in eight
        # bits and the written 300 is 44: together they return 44 for every
        # element, which is eager's result for an input of 44s.  The 300
        # dropped alone would leave 251.
        @helion.kernel(autotune_effort="none")
        def argument_beside_a_written_bound(x: torch.Tensor, low: int) -> torch.Tensor:
            out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
            stored = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[0, tile] = torch.clamp(x[tile], low, 300)
                out[1, tile] = torch.clamp_max(torch.clamp_min(x[tile], low), 300)
                out[2, tile] = torch.clamp_max(torch.clamp_min(x[tile], low) * 1, 300)
                stored[tile] = torch.clamp_min(x[tile], low)
                out[3, tile] = torch.clamp_max(stored[tile], 300)
            return out

        x = torch.full([32], 44, dtype=torch.uint8, device=DEVICE)
        with self.subTest(bound="an argument beside a written bound"):
            _, result = code_and_output(argument_beside_a_written_bound, (x, -5))
            expected = torch.clamp(x, -5, 300).expand(4, -1)
            self.assertTrue(torch.equal(result, expected))

    @skipIfTileIR("TileIR's integer remainder of a partial tile stores out of bounds")
    def test_integer_division_of_a_partial_tile_stays_in_bounds(self):
        # A masked-off lane divides by its load's zero fill.  Integer
        # division by zero is undefined behavior, which let the compiler drop
        # that lane's masks and store past the end of the tensor and of each
        # row.  The output is a view into a sentinel-filled buffer.
        @helion.kernel(autotune_effort="none")
        def divide_1d(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, op: str):
            for tile in hl.tile(x.size(0)):
                if op == "remainder":
                    out[tile] = x[tile] % y[tile]
                elif op == "fmod":
                    out[tile] = torch.fmod(x[tile], y[tile])
                elif op == "floor":
                    out[tile] = x[tile] // y[tile]
                else:
                    out[tile] = torch.div(x[tile], y[tile], rounding_mode="trunc")
            return out

        @helion.kernel(autotune_effort="none")
        def divide_2d(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, op: str):
            for tile in hl.tile(x.size(0)):
                if op == "remainder":
                    out[tile, :] = x[tile, :] % y[tile, :]
                elif op == "fmod":
                    out[tile, :] = torch.fmod(x[tile, :], y[tile, :])
                elif op == "floor":
                    out[tile, :] = x[tile, :] // y[tile, :]
                else:
                    out[tile, :] = torch.div(
                        x[tile, :], y[tile, :], rounding_mode="trunc"
                    )
            return out

        eager = {
            "remainder": torch.remainder,
            "fmod": torch.fmod,
            "floor": torch.floor_divide,
            "trunc": lambda x, y: torch.div(x, y, rounding_mode="trunc"),
        }
        sentinel = 12345
        for kernel, shape, block_size in (
            (divide_1d, (1000,), 128),
            (divide_2d, (100, 200), 16),
        ):
            for dtype in (torch.int32, torch.int64):
                x = torch.randint(-1000, 1000, shape, device=DEVICE, dtype=dtype)
                # Includes zero divisors in valid lanes, whose results eager
                # leaves undefined on CUDA.
                y = torch.randint(-30, 30, shape, device=DEVICE, dtype=dtype)
                valid = y != 0
                region = tuple(slice(0, size) for size in shape)
                for op, reference in eager.items():
                    with self.subTest(shape=shape, dtype=str(dtype), op=op):
                        buffer = torch.full(
                            [size + 256 for size in shape],
                            sentinel,
                            device=DEVICE,
                            dtype=dtype,
                        )
                        _, result = code_and_output(
                            kernel, (x, y, buffer[region], op), block_sizes=[block_size]
                        )
                        expected = reference(x, y)
                        torch.testing.assert_close(result[valid], expected[valid])
                        # Nothing past the output's rows or end was written.
                        buffer[region] = sentinel
                        self.assertTrue(torch.all(buffer == sentinel))

    @skipIfRefEager("Inductor config tests not applicable in ref eager mode")
    def test_patched_inductor_config(self):
        from unittest.mock import MagicMock

        from torch._inductor import config as inductor_config

        from helion._compiler.inductor_lowering import _patched_inductor_config

        # Maps helion settings to expected inductor config values
        settings_to_inductor = {
            "fast_math": "use_fast_math",
        }

        # The kernel's setting, whatever the process set for Inductor
        # (TORCHINDUCTOR_USE_FAST_MATH).
        for settings_attr, inductor_attr in settings_to_inductor.items():
            for enabled, process_value in itertools.product((True, False), repeat=2):
                mock_env = MagicMock()
                setattr(mock_env.settings, settings_attr, enabled)
                with (
                    inductor_config.patch({inductor_attr: process_value}),
                    patch(
                        "helion._compiler.inductor_lowering.CompileEnvironment.current",
                        return_value=mock_env,
                    ),
                    _patched_inductor_config(),
                ):
                    assert getattr(inductor_config, inductor_attr) == enabled, (
                        f"expected inductor {inductor_attr}={enabled} "
                        f"when settings.{settings_attr}={enabled} "
                        f"and the process's is {process_value}"
                    )

    def test_inputs(self):
        @helion.kernel
        def kernel(a_list, b_dict, b_tuple, c_named_tuple, d_dataclass):
            a0, a1 = a_list
            b0 = b_dict["b0"]
            (b1,) = b_tuple
            c0, c1 = c_named_tuple.x, c_named_tuple.y
            d0, d1 = d_dataclass.x, d_dataclass.y

            o0, o1 = torch.empty_like(a0), torch.empty_like(a1)
            for tile in hl.tile(a0.size()):
                o0[tile] = a0[tile] + b0[tile] + c0[tile] + d0[tile]
                o1[tile] = a1[tile] + b1[tile] + c1[tile] + d1[tile]
            return [o0, o1]

        x = torch.ones(4, device=DEVICE)
        Point = namedtuple("Point", ["x", "y"])  # noqa: PYI024
        p = Point(x, x)

        @dataclass(frozen=True)
        class Point2:
            x: torch.Tensor
            y: torch.Tensor

        p2 = Point2(x, x)

        code, result = code_and_output(kernel, ([x, x], {"b0": x}, (x,), p, p2))
        torch.testing.assert_close(result[0], 4 * x)
        torch.testing.assert_close(result[1], 4 * x)

    def test_dtype_cast_preserved_before_second_dot(self):
        """Regression for issue #512: ensure p.to(v.dtype) is honored before a second dot.

        Pattern: qk = hl.dot(q, k) -> pointwise silu -> cast to v.dtype -> hl.dot(p, v)
        Previously, the cast could be hoisted/ignored leading to FP32 p fed into BF16 v.
        This test ensures kernel runs and matches reference with BF16 inputs.
        """

        @helion.kernel(autotune_effort="none", dot_precision=get_test_dot_precision())
        def kernel(
            q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor
        ) -> torch.Tensor:
            # 2D dot test: q[M, K], k[K, N], v[N, H] -> out[M, H]
            m_dim, k_dim = q_in.size()
            k2_dim, n_dim = k_in.size()
            assert k2_dim == k_dim
            v2_dim, h_dim = v_in.size()
            h_dim = hl.specialize(h_dim)
            assert v2_dim == n_dim
            out = torch.empty([m_dim, h_dim], dtype=q_in.dtype, device=q_in.device)
            for tile_m in hl.tile(m_dim):
                acc = hl.zeros([tile_m, h_dim], dtype=torch.float32)
                q = q_in[tile_m, :]
                for tile_n in hl.tile(n_dim):
                    k = k_in[:, tile_n]
                    # First dot: accumulate in TF32 (fp32 compute)
                    qk = hl.dot(q, k)
                    # Apply SiLU = x * sigmoid(x) in pointwise ops
                    p = torch.sigmoid(qk)
                    p = qk * p
                    v = v_in[tile_n, :]
                    # Cast to match v's dtype (bf16)
                    p = p.to(v.dtype)
                    # Second dot
                    acc = hl.dot(p, v, acc=acc)
                out[tile_m, :] = acc.to(out.dtype)
            return out

        # Small sizes for quick runtime
        M, K, N, H = 32, 64, 32, 64
        q = torch.randn(M, K, device=DEVICE, dtype=torch.bfloat16)
        k = torch.randn(K, N, device=DEVICE, dtype=torch.bfloat16)
        v = torch.randn(N, H, device=DEVICE, dtype=torch.bfloat16)

        code, out = code_and_output(kernel, (q, k, v))

        # Reference computation in float32, with explicit bf16 cast for p
        qf = q.to(torch.float32)
        kf = k.to(torch.float32)
        vf = v.to(torch.float32)
        qk = qf @ kf  # [M, N]
        p = qk * torch.sigmoid(qk)
        p = p.to(torch.bfloat16).to(torch.float32)
        expected = p @ vf  # [M, H]
        expected = expected.to(out.dtype)

        torch.testing.assert_close(out, expected, atol=0.2, rtol=1e-2)

    @skipIfRefEager("Config tests not applicable in ref eager mode")
    def test_config_flatten_issue(self):
        @helion.kernel(autotune_effort="none")
        def test_tile_begin(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x, dtype=torch.int32)
            for tile_m, tile_n in hl.tile(x.size()):
                out[tile_m.begin, tile_n.begin] = 1
            return out

        x = torch.randn(64, 64, device=DEVICE)
        config = helion.Config(block_sizes=[16, 16])
        test_tile_begin.bind((x,)).to_triton_code(config)
        result = test_tile_begin.bind((x,)).compile_config(config)(x)
        self.assertEqual(result.sum().item(), 16)

        @helion.kernel(autotune_effort="none")
        def test_tile_end(x: torch.Tensor) -> torch.Tensor:
            # The last tile ends behind the last element.
            shape = [n + 1 for n in x.shape]
            out = torch.zeros(shape, dtype=torch.int32, device=x.device)
            for tile_m, tile_n in hl.tile(x.size()):
                out[tile_m.end, tile_n.end] = 1
            return out

        x = torch.randn(64, 64, device=DEVICE)
        config = helion.Config(block_sizes=[16, 16])
        test_tile_end.bind((x,)).to_triton_code(config)
        result = test_tile_end.bind((x,)).compile_config(config)(x)
        self.assertEqual(result.sum().item(), 16)
        self.assertTrue(result[16::16, 16::16].all())

        @helion.kernel(autotune_effort="none")
        def test_tile_id(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x, dtype=torch.int32)
            for tile_m, tile_n in hl.tile(x.size()):
                out[tile_m.id, tile_n.id] = 1
            return out

        x = torch.randn(64, 64, device=DEVICE)
        config = helion.Config(block_sizes=[16, 16])
        test_tile_id.bind((x,)).to_triton_code(config)
        result = test_tile_id.bind((x,)).compile_config(config)(x)
        self.assertEqual(result.sum().item(), 16)

    @skipIfRefEager(
        "Test is block size dependent which is not supported in ref eager mode"
    )
    def test_tile_block_size_constexpr_fix(self):
        """Test that tile.block_size can be used in expressions without compilation errors."""

        @helion.kernel(autotune_effort="none")
        def test_tile_block_size_usage(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x, dtype=torch.int32)
            for tile in hl.tile(x.shape[0]):
                # This should not cause a compilation error when tile.block_size is used
                # in expressions that generate .to() calls
                block_size_temp = tile.block_size
                mask = tile.index % block_size_temp == block_size_temp - 1
                out[tile] = torch.where(mask, 1, 0)
            return out

        x = torch.randn(32, device=DEVICE)
        code, result = code_and_output(test_tile_block_size_usage, (x,))
        # The result should have 1s at positions that are last in their tile
        self.assertTrue(result.sum().item() > 0)

    @skipIfRefEager("Config tests not applicable in ref eager mode")
    def test_to_triton_code_optional_config(self):
        """Test that to_triton_code() works without explicit config argument."""

        # Test 1: Kernel with single config - should use that config
        @helion.kernel(config={"block_sizes": [64]})
        def kernel_single_config(x: torch.Tensor) -> torch.Tensor:
            result = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                result[tile] = x[tile] * 2
            return result

        x = torch.randn([32], device=DEVICE)
        bound_kernel = kernel_single_config.bind((x,))

        # Should work without config argument
        code_without_config = bound_kernel.to_triton_code()
        code_with_config = bound_kernel.to_triton_code({"block_sizes": [64]})
        self.assertEqual(code_without_config, code_with_config)

        # Test 2: Kernel with autotune_effort="none" - should use default config
        @helion.kernel(autotune_effort="none")
        def kernel_default_config(x: torch.Tensor) -> torch.Tensor:
            result = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                result[tile] = x[tile] * 3
            return result

        bound_kernel_default = kernel_default_config.bind((x,))

        # Should work without config argument using default config
        code_default = bound_kernel_default.to_triton_code()
        self.assertIsInstance(code_default, str)
        self.assertIn("def", code_default)  # Basic sanity check

        # Test 3: Kernel with no configs and no default - should raise error
        @helion.kernel()
        def kernel_no_config(x: torch.Tensor) -> torch.Tensor:
            result = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                result[tile] = x[tile] * 4
            return result

        bound_kernel_no_config = kernel_no_config.bind((x,))

        # Should raise RuntimeError when no implicit config available
        # pyrefly: ignore [bad-context-manager]
        with self.assertRaises(RuntimeError) as cm:
            bound_kernel_no_config.to_triton_code()
        self.assertIn(
            "no config provided and no implicit config available", str(cm.exception)
        )

    def test_scalar_tensor_item_method(self):
        """Test using scalar_tensor.item() to extract scalar value in kernel"""

        @helion.kernel(autotune_effort="none")
        def kernel_with_scalar_item(
            x: torch.Tensor, scalar_tensor: torch.Tensor
        ) -> torch.Tensor:
            result = torch.empty_like(x)
            scalar_val = scalar_tensor.item()
            for tile in hl.tile(x.shape):
                result[tile] = x[tile] + scalar_val
            return result

        x = torch.randn(100, device=DEVICE)
        code, result = code_and_output(
            kernel_with_scalar_item, (x, torch.tensor(5.0, device=DEVICE))
        )
        torch.testing.assert_close(result, x + 5)

        code2, result2 = code_and_output(
            kernel_with_scalar_item, (x, torch.tensor(10.0, device=DEVICE))
        )
        self.assertEqual(code, code2)
        torch.testing.assert_close(result2, x + 10)

    def test_kernel_launch_without_tensor_args(self):
        """A device loop whose loads are dead launches a kernel with no args."""

        @helion.kernel(autotune_effort="none")
        def kernel_returns_scalars(x: torch.Tensor, a: int, b: int) -> tuple[int, int]:
            for tile in hl.tile(x.size()):
                _ = x[tile]
            return a * 2, b * 3

        x = torch.randn(4, 8, device=DEVICE)
        torch.testing.assert_close(kernel_returns_scalars(x, 10, 20), (20, 60))

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    def test_tuple_literal_subscript(self):
        @helion.kernel
        def tuple_literal_index_kernel(inp_tuple) -> torch.Tensor:
            out = torch.empty_like(inp_tuple[0])
            for tile in hl.tile(out.size()):
                out[tile] = (inp_tuple[0][tile] + inp_tuple[1][tile]) * inp_tuple[2]
            return out

        inp_tuple = (
            torch.randn(8, 30, device=DEVICE, dtype=torch.float32),
            torch.randn(8, 32, device=DEVICE, dtype=torch.bfloat16),
            3,
        )
        code_pointer, result = code_and_output(
            tuple_literal_index_kernel,
            (inp_tuple,),
            block_size=[8, 8],
            indexing="pointer",
        )
        torch.testing.assert_close(result, (inp_tuple[0] + inp_tuple[1][:, :30]) * 3)

        code_block, result = code_and_output(
            tuple_literal_index_kernel,
            (inp_tuple,),
            block_size=[8, 8],
            indexing="block_ptr",
        )
        torch.testing.assert_close(result, (inp_tuple[0] + inp_tuple[1][:, :30]) * 3)

        if _get_backend() == "triton" and supports_block_ptr():
            # Without block pointers the block_ptr request lowers as pointer code.
            self.assertNotEqualCode(code_pointer, code_block)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_tuple_literal_subscript_w_descriptor(self):
        @helion.kernel
        def tuple_literal_index_kernel(inp_tuple) -> torch.Tensor:
            out = torch.empty_like(inp_tuple[0])
            for tile in hl.tile(out.size()):
                out[tile] = (inp_tuple[0][tile] + inp_tuple[1][tile]) * inp_tuple[2]
            return out

        inp_tuple = (
            torch.randn(8, 30, device=DEVICE, dtype=torch.float32),
            torch.randn(8, 32, device=DEVICE, dtype=torch.bfloat16),
            3,
        )
        code, result = code_and_output(
            tuple_literal_index_kernel,
            (inp_tuple,),
            block_size=[8, 8],
            indexing="tensor_descriptor",
        )
        torch.testing.assert_close(result, (inp_tuple[0] + inp_tuple[1][:, :30]) * 3)

    def test_tuple_unpack(self):
        @helion.kernel
        def tuple_unpack_kernel(inp_tuple) -> torch.Tensor:
            a, b, x = inp_tuple
            out = torch.empty_like(a)
            for tile in hl.tile(out.size(0)):
                out[tile] = a[tile] + b[tile] + x
            return out

        inp_tuple = (
            torch.randn(16, device=DEVICE, dtype=torch.float32),
            torch.randn(16, device=DEVICE, dtype=torch.bfloat16),
            5,
        )
        code, result = code_and_output(tuple_unpack_kernel, (inp_tuple,), block_size=4)
        torch.testing.assert_close(result, inp_tuple[0] + inp_tuple[1] + 5)

    def test_propagate_tile(self):
        @helion.kernel
        def copy_kernel(a: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)

            for tile in hl.tile(a.size(0), block_size=4):
                t1 = tile
                t2 = tile
                out[t2] = a[t1]
            return out

        args = (torch.randn(16, device=DEVICE, dtype=torch.bfloat16),)
        code, result = code_and_output(copy_kernel, args)
        torch.testing.assert_close(result, args[0])

    @parametrize("static_shapes", (True, False))
    def test_sequence_assert(self, static_shapes):
        @helion.kernel(static_shapes=static_shapes)
        def kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            assert a.shape == b.shape
            out = torch.empty_like(a)

            for tile in hl.tile(a.size()):
                out[tile] = a[tile] + b[tile] + b.size(0) + b.size(1)
            return out

        a = torch.randn(16, 8, device=DEVICE)
        b = torch.randn_like(a)
        code, result = code_and_output(kernel, (a, b))
        torch.testing.assert_close(result, a + b + sum(b.shape))

        if (
            not static_shapes
            and _get_backend() == "triton"
            and not self._in_ref_eager_mode
        ):
            self.assertIn("a_size_0", code)
            self.assertNotIn("b_size_", code)
            bound = kernel.bind((a, b))
            compiled = bound.compile_config(bound.config_spec.default_config())
            with self.assertRaises(AssertionError):
                compiled(a, torch.randn(16, 7, device=DEVICE))

    def test_size_assert_unifies_symbols(self):
        @helion.kernel(static_shapes=False)
        def kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            # Equality expressions in messages and nested asserts must not unify.
            assert a.size(0) == b.size(1), a.size(1) == b.size(0)
            if a.size(0) > 0:
                assert a.size(1) == b.size(0)
            out = torch.empty_like(a)

            for tile in hl.tile((b.size(1), a.size(1))):
                out[tile] = a[tile] + a.size(0) + b.size(0) + b.size(1)
            return out

        a = torch.randn(16, 8, device=DEVICE)
        b = torch.randn(8, 16, device=DEVICE)
        code, result = code_and_output(kernel, (a, b), block_size=[8, 8])
        torch.testing.assert_close(
            result,
            a + a.size(0) + b.size(0) + b.size(1),
        )

        if _get_backend() == "triton":
            self.assertIn("a_size_0", code)
            self.assertNotIn("b_size_1", code)
            self.assertIn("b_size_0", code)

    # Each repro test runs its script in a fresh interpreter; this one is the
    # smoke test, the custom-argument variants below are the slow tier.
    @skipIfRefEager("no code execution")
    def test_triton_repro_add(self):
        mod = import_path(EXAMPLES_DIR / "add.py")
        a = torch.randn(16, 1, device=DEVICE)
        bound_kernel = mod.add.bind((a, a))
        code = bound_kernel.to_triton_code(
            config=bound_kernel.config_spec.default_config(), emit_repro_caller=True
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir) / "test.py"
            tmp.write_text(code)
            result = subprocess.run(
                [sys.executable, str(tmp)],
                capture_output=True,
                text=True,
                cwd=PROJECT_ROOT,
                env={
                    **os.environ,
                    "PYTHONPATH": f"{PROJECT_ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
                },
            )
            self.assertEqual(result.returncode, 0, msg=f"stderr:\n{result.stderr}")

    @pytest.mark.slow
    @skipIfRefEager("no code execution")
    @parametrize("static_shapes", (True, False))
    def test_triton_repro_custom(self, static_shapes):
        @helion.kernel(static_shapes=static_shapes)
        def kernel(
            t: torch.Tensor, i: int, s: str, b: bool, f: float, zero_dim_t: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out = torch.empty_like(t)
            for tile in hl.tile(t.size()):
                if b and len(s) > 2:
                    out[tile] = t[tile] + i + f
            return out, zero_dim_t

        a = torch.randn(16, 1, device=DEVICE)
        bound_kernel = kernel.bind((a, 1, "foo", True, 1.2, a.sum()))
        code = bound_kernel.to_triton_code(
            config=bound_kernel.config_spec.default_config(), emit_repro_caller=True
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir) / "test.py"
            tmp.write_text(code)
            result = subprocess.run(
                [sys.executable, str(tmp)],
                capture_output=True,
                text=True,
                cwd=PROJECT_ROOT,
                env={
                    **os.environ,
                    "PYTHONPATH": f"{PROJECT_ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
                },
            )
            self.assertEqual(
                result.returncode, 0, msg=f"code:{code}\nstderr:\n{result.stderr}"
            )

    @skipIfRefEager("no code execution")
    def test_repro_parseable(self):
        @helion.kernel
        def kernel(fn, t: torch.Tensor):
            a = torch.empty_like(t)
            for h in hl.tile(a.size(0)):
                a[h] = fn(t[h])
            return a

        bound_kernel = kernel.bind((lambda a: a, torch.ones(4, device=DEVICE)))
        code = bound_kernel.to_triton_code(
            config=bound_kernel.config_spec.default_config(), emit_repro_caller=True
        )
        ast.parse(code)

    @skipIfPyTorchBaseVerLessThan("2.10")
    def test_builtin_min(self) -> None:
        @helion.kernel(autotune_effort="none")
        def helion_min_kernel(x_c):
            nchunks, chunk_size = x_c.shape
            chunk_size = hl.specialize(chunk_size)
            seqlen = chunk_size * nchunks
            out = torch.zeros(nchunks, dtype=x_c.dtype, device=x_c.device)
            for chunk in hl.grid(nchunks):
                last_idx = min((chunk + 1) * chunk_size, seqlen) - 1
                out[chunk] = x_c[last_idx // chunk_size, last_idx % chunk_size]
            return out

        def ref_min(x):
            nchunks, chunk_size = x.shape
            chunk_size = int(chunk_size)
            seqlen = chunk_size * nchunks
            out = torch.zeros(nchunks, dtype=x.dtype, device=x.device)
            for chunk in range(nchunks):
                last_idx = min((chunk + 1) * chunk_size, seqlen) - 1
                out[chunk] = x[last_idx // chunk_size, last_idx % chunk_size]
            return out

        nchunks, chunk_size = 3, 2
        x = torch.arange(
            nchunks * chunk_size, dtype=torch.float32, device=DEVICE
        ).reshape(nchunks, chunk_size)

        code, helion_out = code_and_output(helion_min_kernel, (x,))
        ref_out = ref_min(x)

        torch.testing.assert_close(helion_out, ref_out, rtol=1e-3, atol=1e-3)

    def test_builtin_max(self) -> None:
        @helion.kernel(autotune_effort="none")
        def helion_max_kernel(x_c):
            nchunks, chunk_size = x_c.shape
            chunk_size = hl.specialize(chunk_size)
            seqlen = chunk_size * nchunks
            out = torch.zeros(nchunks, dtype=x_c.dtype, device=x_c.device)
            for chunk in hl.grid(nchunks):
                first_idx = chunk * chunk_size
                last_idx = max(first_idx, seqlen - 1)
                out[chunk] = x_c[last_idx // chunk_size, last_idx % chunk_size]
            return out

        def ref_max(x):
            nchunks, chunk_size = x.shape
            chunk_size = int(chunk_size)
            seqlen = chunk_size * nchunks
            out = torch.zeros(nchunks, dtype=x.dtype, device=x.device)
            for chunk in range(nchunks):
                first_idx = chunk * chunk_size
                last_idx = max(first_idx, seqlen - 1)
                out[chunk] = x[last_idx // chunk_size, last_idx % chunk_size]
            return out

        nchunks, chunk_size = 3, 2
        x = torch.arange(
            nchunks * chunk_size, dtype=torch.float32, device=DEVICE
        ).reshape(nchunks, chunk_size)

        code, helion_out = code_and_output(helion_max_kernel, (x,))
        ref_out = ref_max(x)

        torch.testing.assert_close(helion_out, ref_out, rtol=1e-3, atol=1e-3)

    def test_builtin_min_max_over_scalar_tensors(self) -> None:
        """min()/max() mixing a loaded 0-D tensor with an int must pick correctly.

        The Pallas worklist rewrites such a bound into its own metadata, so the
        traced op is dead there and a min/max mix-up would not show up in those
        numerics.  Here the value reaches the output.
        """

        @helion.kernel(autotune_effort="none")
        def clamp_kernel(values):
            out = torch.zeros_like(values)
            for i in hl.grid(values.size(0)):
                out[i] = min(max(values[i], 3), 7)
            return out

        values = torch.tensor([-5, 0, 3, 4, 7, 9], dtype=torch.int32, device=DEVICE)
        _, result = code_and_output(clamp_kernel, (values,))
        torch.testing.assert_close(result, values.clamp(3, 7))

    def test_torch_tensor_constant_in_kernel(self):
        """Test that torch.tensor() with a constant value works inside a kernel."""

        @helion.kernel(static_shapes=True)
        def foo(x: torch.Tensor, val: hl.constexpr) -> torch.Tensor:
            out = x.new_empty(x.shape)
            for x_tile in hl.tile([x.shape[0]]):
                out[x_tile] = x[x_tile] + torch.tensor(val, dtype=torch.float32)
            return out

        x = torch.ones(64, dtype=torch.int32, device=DEVICE)
        code, result = code_and_output(foo, (x, 16))
        expected = torch.full([64], 17, dtype=torch.int32, device=DEVICE)
        torch.testing.assert_close(result, expected)
        if _get_backend() == "triton":
            # Verify that tl.full is used for the constant
            self.assertIn("tl.full([], 16", code)

    def test_torch_sort_in_kernel(self):
        """Test that torch.sort works inside Helion kernels.

        torch.sort returns both sorted values and indices. We implement this
        using tl.sort for values and a custom argsort using ranking.
        """

        @helion.kernel()
        def sort_kernel(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            m, n = x.shape
            out_vals = torch.empty_like(x)
            out_indices = torch.empty(m, n, dtype=torch.int64, device=x.device)
            for tile_m in hl.tile(m):
                vals, indices = torch.sort(x[tile_m, :], dim=-1, descending=True)
                out_vals[tile_m, :] = vals
                out_indices[tile_m, :] = indices
            return out_vals, out_indices

        x = torch.randn(4, 16, device=DEVICE)
        code, (vals, indices) = code_and_output(sort_kernel, (x,))

        ref_vals, ref_indices = torch.sort(x, dim=-1, descending=True)
        torch.testing.assert_close(vals, ref_vals)
        torch.testing.assert_close(indices, ref_indices)
        if _get_backend() == "triton":
            self.assertIn("tl.sort", code)

    def test_torch_sort_ascending(self):
        """Test torch.sort with ascending order (descending=False)."""

        @helion.kernel()
        def sort_ascending_kernel(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            m, n = x.shape
            out_vals = torch.empty_like(x)
            out_indices = torch.empty(m, n, dtype=torch.int64, device=x.device)
            for tile_m in hl.tile(m):
                vals, indices = torch.sort(x[tile_m, :], dim=-1, descending=False)
                out_vals[tile_m, :] = vals
                out_indices[tile_m, :] = indices
            return out_vals, out_indices

        x = torch.randn(4, 16, device=DEVICE)
        code, (vals, indices) = code_and_output(sort_ascending_kernel, (x,))

        ref_vals, ref_indices = torch.sort(x, dim=-1, descending=False)
        torch.testing.assert_close(vals, ref_vals)
        torch.testing.assert_close(indices, ref_indices)
        if _get_backend() == "triton":
            self.assertIn("tl.sort", code)

    @skipIfXPU(
        "Intel's Triton compiler fails an assertion in its "
        "TritonIntelGPURemoveLayoutConversions pass for a scan of a sort's output "
        "when one constant is used before and after the sort, as the sort keys' "
        "encoding and decoding do"
    )
    def test_torch_sort_then_cumsum(self):
        """Test that torch.sort result can be used as input to torch.cumsum.

        This is a regression test for a bug where unpacking torch.sort()
        (a torch.return_types.sort structseq) via ClassType.unpack() returned
        the dict keys ("values", "indices") instead of the actual TensorType
        values, causing subsequent operations on the unpacked tensors to fail
        with: TypeError: empty_like(): argument 'input' must be Tensor, not str
        """

        @helion.kernel(autotune_effort="none")
        def sort_cumsum_kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            result = torch.empty_like(x)
            for tile_m in hl.tile(m):
                vals, indices = torch.sort(x[tile_m, :], dim=-1, descending=True)
                cumsum = torch.cumsum(vals, dim=-1)
                result[tile_m, :] = cumsum
            return result

        x = torch.randn(4, 16, device=DEVICE)
        code, result = code_and_output(sort_cumsum_kernel, (x,))

        # Reference: sort then cumsum
        ref_vals, _ = torch.sort(x, dim=-1, descending=True)
        ref_cumsum = torch.cumsum(ref_vals, dim=-1)
        torch.testing.assert_close(result, ref_cumsum)
        if _get_backend() == "triton":
            self.assertIn("tl.sort", code)
            self.assertIn("tl.associative_scan", code)

    def test_torch_sort_skips_argsort_when_indices_unused(self):
        """Test that sort skips O(N^2) argsort when indices are not used.

        When only values from torch.sort() are used, the compiler should
        skip generating the rank-based argsort code (which creates
        O(N^2) intermediate tensors and would exceed Triton's 1M element limit
        for large N). On Triton, 32-bit values never rank: their indices come
        from sorting packed value/index keys. 64-bit values rank only for used
        indices (test_triton_selection.py).
        """

        @helion.kernel()
        def sort_values_only_kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                vals, _indices = torch.sort(x[tile_m, :], dim=-1, descending=True)
                out[tile_m, :] = vals
            return out

        x = torch.randn(4, 16, device=DEVICE)
        code, result = code_and_output(sort_values_only_kernel, (x,))

        ref_vals, _ = torch.sort(x, dim=-1, descending=True)
        torch.testing.assert_close(result, ref_vals)
        if _get_backend() == "triton":
            self.assertIn("tl.sort", code)
            # Argsort rank computation should NOT be present
            self.assertNotIn("tl.sum(tl.where(", code)

        # Contrast: the indices are used
        @helion.kernel()
        def sort_with_indices_kernel(
            x: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, n = x.shape
            out_vals = torch.empty_like(x)
            out_idx = torch.empty(m, n, dtype=torch.int64, device=x.device)
            for tile_m in hl.tile(m):
                vals, indices = torch.sort(x[tile_m, :], dim=-1, descending=True)
                out_vals[tile_m, :] = vals
                out_idx[tile_m, :] = indices
            return out_vals, out_idx

        code2, (vals2, idx2) = code_and_output(sort_with_indices_kernel, (x,))
        ref_vals2, ref_idx2 = torch.sort(x, dim=-1, descending=True)
        torch.testing.assert_close(vals2, ref_vals2)
        torch.testing.assert_close(idx2, ref_idx2)
        if _get_backend() == "triton":
            # Sorted value/index keys give the indices, without ranks
            self.assertIn("tl.sort", code2)
            self.assertNotIn("tl.sum(tl.where(", code2)

    def test_cumsum_does_not_alias_input(self):
        """Regression test: torch.cumsum output must not alias its input.

        tl.associative_scan modifies its input in-place, so the tracing
        logic must allocate a distinct output tensor to avoid corrupting
        the input when it is reused after the cumsum.
        """

        @helion.kernel(autotune_effort="none")
        def exclusive_cumsum_kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            result = torch.empty_like(x)
            for tile_m in hl.tile(m):
                row = x[tile_m, :]
                cumsum = torch.cumsum(row, dim=-1)
                # row should still hold original values, not cumsum
                result[tile_m, :] = cumsum - row
            return result

        x = torch.randn(4, 16, device=DEVICE)
        code, result = code_and_output(exclusive_cumsum_kernel, (x,))

        ref = torch.cumsum(x, dim=-1) - x
        torch.testing.assert_close(result, ref)
        if _get_backend() == "triton":
            self.assertIn("tl.associative_scan", code)

    def test_torch_topk_in_kernel(self):
        """Test that torch.topk works inside Helion kernels.

        torch.topk returns the k largest elements and their indices.
        We implement this using tl.sort and then extracting the first k elements.
        """

        @helion.kernel()
        def topk_kernel(x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
            m, n = x.shape
            k = hl.specialize(k)
            out_vals = torch.empty(m, k, dtype=x.dtype, device=x.device)
            out_indices = torch.empty(m, k, dtype=torch.int64, device=x.device)
            for tile_m in hl.tile(m):
                vals, indices = torch.topk(x[tile_m, :], k, dim=-1, largest=True)
                out_vals[tile_m, :] = vals
                out_indices[tile_m, :] = indices
            return out_vals, out_indices

        x = torch.randn(4, 16, device=DEVICE)
        k = 4
        code, (vals, indices) = code_and_output(topk_kernel, (x, k))

        ref_vals, ref_indices = torch.topk(x, k, dim=-1, largest=True)
        torch.testing.assert_close(vals, ref_vals)
        torch.testing.assert_close(indices, ref_indices)
        if _get_backend() == "triton":
            # Uses tl.topk for largest=True
            self.assertIn("tl.topk", code)

    def test_torch_topk_smallest(self):
        """Test torch.topk with largest=False (k smallest elements)."""

        @helion.kernel()
        def topk_smallest_kernel(
            x: torch.Tensor, k: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, n = x.shape
            k = hl.specialize(k)
            out_vals = torch.empty(m, k, dtype=x.dtype, device=x.device)
            out_indices = torch.empty(m, k, dtype=torch.int64, device=x.device)
            for tile_m in hl.tile(m):
                vals, indices = torch.topk(x[tile_m, :], k, dim=-1, largest=False)
                out_vals[tile_m, :] = vals
                out_indices[tile_m, :] = indices
            return out_vals, out_indices

        x = torch.randn(4, 16, device=DEVICE)
        k = 4
        code, (vals, indices) = code_and_output(topk_smallest_kernel, (x, k))

        ref_vals, ref_indices = torch.topk(x, k, dim=-1, largest=False)
        torch.testing.assert_close(vals, ref_vals)
        torch.testing.assert_close(indices, ref_indices)
        if _get_backend() == "triton":
            # Inverted ordered keys use the same descending top-k primitive.
            self.assertIn("tl.topk", code)

    def test_profiler_does_not_concretize_block_vars(self):
        """Compiling a kernel inside a torch.profiler context must not
        concretize block-size SymInts."""

        @helion.kernel(config=helion.Config(block_sizes=[128, 128]))
        def affine(
            x: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor,
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile(x.size()):
                w = weight[tile_n]
                b = bias[tile_n]
                out[tile_m, tile_n] = x[tile_m, tile_n] * w[None, :] + b[None, :]
            return out

        # Warmup outside profiler to populate the cache for these shapes.
        x1 = torch.randn([1024, 256], device=DEVICE, dtype=torch.float32)
        w1 = torch.randn([256], device=DEVICE, dtype=torch.float32)
        b1 = torch.randn([256], device=DEVICE, dtype=torch.float32)
        affine(x1, w1, b1)

        # Force recompile inside profiler with different shapes.
        x2 = torch.randn([2048, 512], device=DEVICE, dtype=torch.float32)
        w2 = torch.randn([512], device=DEVICE, dtype=torch.float32)
        b2 = torch.randn([512], device=DEVICE, dtype=torch.float32)

        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
            with_flops=True,
            with_modules=True,
        ):
            result = affine(x2, w2, b2)

        expected = x2 * w2[None, :] + b2[None, :]
        torch.testing.assert_close(result, expected)

    @skipIfRefEager("Config tests not applicable in ref eager mode")
    def test_default_block_sizes_high_dim_with_reduction(self):
        """Regression test for issue #1354: default config hangs when indexing
        tensor with enough dims.

        When a kernel tiles over 3+ dimensions and also accesses a non-tiled
        (reduction/full-slice) dimension, the total tensor elements per block
        must stay within a reasonable limit to avoid extremely slow Triton
        JIT compilation.
        """
        from helion.autotuner.config_generation import TRITON_MAX_TENSOR_NUMEL

        @helion.kernel(
            static_shapes=False,
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
        )
        def helion_merge_attention_fwd(a, lse_a, b, lse_b):
            batch, heads, seq_len, head_dim = a.shape
            out = torch.empty_like(a)
            for tile_b, tile_h, tile_s in hl.tile([batch, heads, seq_len]):
                a_tile = a[tile_b, tile_h, tile_s, :].to(torch.float32)
                b_tile = b[tile_b, tile_h, tile_s, :].to(torch.float32)
                max_lse = torch.maximum(
                    lse_a[tile_b, tile_h, tile_s, None],
                    lse_b[tile_b, tile_h, tile_s, None],
                )
                exp_a = torch.exp(lse_a[tile_b, tile_h, tile_s, None] - max_lse)
                exp_b = torch.exp(lse_b[tile_b, tile_h, tile_s, None] - max_lse)
                out[tile_b, tile_h, tile_s, :] = (
                    (a_tile * exp_a + b_tile * exp_b) / (exp_a + exp_b)
                ).to(a.dtype)
            return out

        batch, heads, seq_len, head_dim = 32, 32, 8192, 128
        # Non-contiguous layout (stride order 0,2,1,3) from the original repro
        a = (
            torch.randn(
                batch,
                heads,
                seq_len,
                head_dim,
                dtype=torch.bfloat16,
                device=DEVICE,
            )
            .transpose(1, 2)
            .contiguous()
            .transpose(1, 2)
        )
        b = (
            torch.randn(
                batch,
                heads,
                seq_len,
                head_dim,
                dtype=torch.bfloat16,
                device=DEVICE,
            )
            .transpose(1, 2)
            .contiguous()
            .transpose(1, 2)
        )
        lse_a = torch.randn(batch, heads, seq_len, dtype=torch.float32, device=DEVICE)
        lse_b = torch.randn_like(lse_a)

        bound = helion_merge_attention_fwd.bind((a, lse_a, b, lse_b))
        config_spec = bound.env.config_spec
        default_config = config_spec.default_config()
        block_sizes = cast("list[int]", default_config.config["block_sizes"])
        block_numel = 1
        for bs in block_sizes:
            block_numel *= bs
        reduction_numel = 1
        for rl in config_spec.reduction_loops:
            reduction_numel *= rl.size_hint
        total_numel = block_numel * reduction_numel
        self.assertLessEqual(
            total_numel,
            TRITON_MAX_TENSOR_NUMEL,
            f"Default block_sizes={block_sizes} with "
            f"reduction_numel={reduction_numel} "
            f"gives total_numel={total_numel} which exceeds "
            f"{TRITON_MAX_TENSOR_NUMEL}. "
            f"This will cause Triton JIT compilation to hang.",
        )
        promoted = config_spec.compiler_default_config
        if promoted is None:
            # The heuristic in BlockSizeSpec._fragment() should pick default=4
            # for 3 tiled dims + reduction_numel=128, giving 4^3*128 = 8K
            # (safe for 64KB shared memory with bf16).
            self.assertEqual(block_sizes, [4, 4, 4])
        elif _get_backend() == "cute":
            # The packets of CutePointwiseVecHeuristic: rows of one slab in a CTA.
            self.assertIn("cute_pointwise_vec", config_spec.autotuner_heuristics)
            self.assertEqual(block_sizes[:2], [1, 1])
        else:
            # A kernel that only streams a full head_dim slab per element is
            # pointwise; on the arches where the Triton pointwise seed is
            # promoted (TritonPointwiseSeedHeuristic.PROMOTE_TARGETS) that seed
            # is the default. Its byte budget over the 128-wide bf16 slab gives
            # one row per CTA on the batch and head axes and 16 rows along the
            # sequence.
            self.assertIn("triton_pointwise", config_spec.autotuner_heuristics)
            self.assertEqual(block_sizes, [1, 1, 16])

        # Also verify it actually runs successfully
        code, result = code_and_output(helion_merge_attention_fwd, (a, lse_a, b, lse_b))
        self.assertEqual(result.shape, a.shape)

    @skipIfRefEager("Codegen inspection not applicable in ref eager mode")
    @skipIfCute("inspects the Triton lowering's libdevice fp32 round-trip")
    def test_gelu_tanh_approx_bf16_triton_dtype_cast(self):
        """``F.gelu(x, approximate="tanh")`` on a bf16 input renders the
        fp32 round-trip *and* the trailing cast back to ``tl.bfloat16``.

        Pins the triton lowering's same-dtype contract: the
        ``aten.gelu.default`` decomp routes the tanh form to the
        internal ``_gelu_tanh_approx`` op whose ``register_fake`` is
        ``torch.empty_like(x)``, so the rendered expression must end
        with a ``.to(tl.bfloat16)`` (or equivalent) when the input is
        bf16. Without the trailing cast, the result would leak fp32
        from ``libdevice.tanh`` and break callers that rely on the
        FX-level dtype.
        """

        @helion.kernel(autotune_effort="none")
        def gelu_tanh_approx_kernel(x: torch.Tensor) -> torch.Tensor:
            result = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                result[tile] = torch.nn.functional.gelu(x[tile], approximate="tanh")
            return result

        x = torch.randn([32], device=DEVICE, dtype=torch.bfloat16)
        code, result = code_and_output(gelu_tanh_approx_kernel, (x,))
        # Result must preserve the input dtype.
        self.assertEqual(result.dtype, torch.bfloat16)
        expected = torch.nn.functional.gelu(x, approximate="tanh")
        torch.testing.assert_close(result, expected, atol=2e-2, rtol=2e-2)
        # Pin the rendered fp32 round-trip + final narrowing cast so a
        # future refactor can't drop either half of the contract.
        self.assertIn("libdevice.tanh", code)
        self.assertIn("tl.float32", code)
        self.assertIn("tl.bfloat16", code)

    @skipIfXPU("XPU 16-bit tanh GELU differs from XPU eager by an ulp")
    @skipIfRocm("ROCm 16-bit tanh GELU differs from ROCm eager by an ulp")
    def test_gelu_rounds_like_eager(self):
        # Eager computes GELU in fp32 and rounds it to the input dtype before
        # the next op.  The tanh form, associated as in eager's kernel, is
        # bit-exact once rounded to 16 bits; in fp32, Triton's tanh can differ
        # from eager's by an ulp on some GPUs.  erf differs from eager's by up
        # to 1 fp32 ulp, which moves a few rounded results (mostly where
        # 1 + erf cancels).
        @helion.kernel(autotune_effort="none")
        def gelu_then_mul(
            x: torch.Tensor, w: torch.Tensor, approximate: str
        ) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                g = torch.nn.functional.gelu(x[tile], approximate=approximate)
                out[0, tile] = g
                out[1, tile] = g * w[tile]
            return out

        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = (torch.randn(4096, device=DEVICE) * 3).to(dtype)
            w = torch.randn(4096, device=DEVICE).to(dtype)
            for approximate in ("tanh", "none"):
                with self.subTest(dtype=str(dtype), approximate=approximate):
                    _, result = code_and_output(gelu_then_mul, (x, w, approximate))
                    gelu = torch.nn.functional.gelu(x, approximate=approximate)
                    expected = torch.stack([gelu, gelu * w])
                    if dtype == torch.float32:
                        torch.testing.assert_close(result, expected)
                    elif approximate == "tanh":
                        torch.testing.assert_close(result, expected, rtol=0, atol=0)
                    else:
                        # An unrounded GELU moved about a quarter of gelu * w.
                        mismatched = (result != expected).float().mean().item()
                        self.assertLess(mismatched, 0.05)

    @onlyOn(["cuda", "xpu"])
    def test_gelu_half_subnormal_rounds_like_eager(self):
        # Odd fp16 subnormals cannot represent x / 2 exactly. GELU must keep
        # that prefactor in fp32 and round only its completed result.
        @helion.kernel(autotune_effort="none")
        def gelu_then_mul(
            x: torch.Tensor, w: torch.Tensor, approximate: str
        ) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                g = torch.nn.functional.gelu(x[tile], approximate=approximate)
                out[0, tile] = g
                out[1, tile] = g * w[tile]
            return out

        x = (torch.arange(-2048, 2048, device=DEVICE).float() * 2**-24).half()
        w = torch.full_like(x, 1.5)
        for approximate in ("tanh", "none"):
            with self.subTest(approximate=approximate):
                _, result = code_and_output(gelu_then_mul, (x, w, approximate))
                gelu = torch.nn.functional.gelu(x, approximate=approximate)
                expected = torch.stack([gelu, gelu * w])
                torch.testing.assert_close(result, expected, rtol=0, atol=0)

    @skipIfNotCUDA()
    @skipIfTileIR("implicit cross-loop scheduling is unavailable on TileIR")
    @onlyBackends(["triton", "cute"])
    def test_device_symint_local_not_lifted_as_host_arg(self):
        """A SymInt local assigned in an earlier root's device code leaks into
        the locals seen at the next top-level loop.  It must not be given a
        host ``NameOrigin``, or the device codegen lifts its expression as an
        undefined host kernel argument (``NameError: group_begin``)."""

        @helion.kernel(autotune_effort="none", static_shapes=True)
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.zeros_like(x)
            out2 = torch.empty_like(x)
            for tile_m in hl.tile(m, block_size=8):
                if tile_m.begin < m:
                    for s in [1, 2]:
                        out[tile_m, :] += s
                    for tile_n in hl.tile(n, block_size=8):
                        group_begin = tile_m.begin * 2 + tile_n.begin
                        out[tile_m, tile_n] += x[tile_m, tile_n] + group_begin
            for tile in hl.tile(m, block_size=8):
                out2[tile, :] = out[tile, :] * 2
            return out2

        x = torch.randn(32, 16, device=DEVICE)
        code, result = code_and_output(kernel, (x,))
        rows = torch.arange(32, device=DEVICE)[:, None] // 8 * 8
        cols = torch.arange(16, device=DEVICE)[None, :] // 8 * 8
        torch.testing.assert_close(result, (x + 3 + rows * 2 + cols) * 2)
        launches = [line for line in code.splitlines() if "_launcher(" in line]
        self.assertFalse(any("group_begin" in line for line in launches))

    @skipIfNotCUDA()
    @skipIfTileIR("implicit cross-loop scheduling is unavailable on TileIR")
    @onlyBackends(["triton", "cute"])
    def test_device_size_local_does_not_rename_host_size(self):
        """``m = x.size(0)`` in an earlier root's device code must not replace
        the host origin of ``x.size(0)`` with the device-only name ``m``."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            out2 = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                m = x.size(0)
                out[tile] = x[tile] + m
            for tile in hl.tile(x.size(0)):
                out2[tile] = out[tile] * 2
            return out2

        x = torch.randn(64, device=DEVICE)
        _, result = code_and_output(kernel, (x,))
        torch.testing.assert_close(result, (x + 64) * 2)


instantiate_parametrized_tests(TestMisc)


@onlyBackends(["triton"])
class TestTritonExactGelu(RefEagerTestBase, TestCase):
    @skipIfRefEager("Codegen inspection not applicable in ref eager mode")
    def test_gelu_exact_bf16_triton_dtype_cast(self):
        """Default ``F.gelu`` lowers through the exact erf path and
        preserves bf16 dtype for the Triton backend."""

        @helion.kernel(autotune_effort="none")
        def gelu_exact_kernel(x: torch.Tensor) -> torch.Tensor:
            result = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                result[tile] = torch.nn.functional.gelu(x[tile])
            return result

        x = torch.randn([32], device=DEVICE, dtype=torch.bfloat16)
        code, result = code_and_output(gelu_exact_kernel, (x,))
        self.assertEqual(result.dtype, torch.bfloat16)
        expected = torch.nn.functional.gelu(x)
        torch.testing.assert_close(result, expected, atol=2e-2, rtol=2e-2)
        self.assertIn("libdevice.erf", code)
        self.assertIn("tl.float32", code)
        self.assertIn("tl.bfloat16", code)


# Reference mode (``HELION_INTERPRET=1``) runs a kernel's Python, where the
# rounding of a whole float that no int64 holds is a Python integer, which
# eager PyTorch refuses beside a tensor (``OverflowError``; it adds one that
# a uint64 holds).  Compiled code takes the rounding as a float.  The tests
# of that float rounding leave those arguments out in reference mode.
_ROUNDS_AS_COMPILED_CODE = os.environ.get("HELION_INTERPRET") != "1"
_BEYOND_INT64_AS_COMPILED = BEYOND_INT64_ARGUMENTS if _ROUNDS_AS_COMPILED_CODE else ()


class TestHelionCutePrinter(TestCase):
    @skipIfRefEager("inspects generated device code")
    def test_host_integer_power_keeps_runtime_scalar_origin(self) -> None:
        def powers(x: torch.Tensor, bits: int) -> torch.Tensor:
            value = 1 << bits
            result = torch.empty_like(x)
            for row in hl.tile(x.numel()):
                result[row] = x[row] + value
            return result

        backends = [
            backend
            for backend in ("cute", "triton")
            if codegen_skip_reason(backend) is None
        ]
        if not backends:
            raise unittest.SkipTest("no backend can generate device source")
        with (
            mock_cuda_unavailable(),
            _target(),
            forbid_native_compile(),
            patch("torch.cuda._lazy_init", side_effect=AssertionError("GPU forbidden")),
        ):
            for backend in backends:
                kernel = helion.kernel(
                    powers, backend=backend, static_shapes=True, autotune_effort="none"
                )
                for bits in (5, 31, 62):
                    with self.subTest(backend=backend, bits=bits):
                        bound = cpu_bind(
                            kernel, (torch.ones(3, dtype=torch.int64), bits)
                        )
                        code = bound.to_code(bound.config_spec.default_config())
                        tree = ast.parse(code)
                        device = next(
                            node
                            for node in tree.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name.startswith("_helion_")
                        )
                        self.assertIn("value", [arg.arg for arg in device.args.args])
                        self.assertNotIn("bits", [arg.arg for arg in device.args.args])
                        self.assertIn("value = 1 << bits", code)
                        self.assertFalse(
                            any(
                                isinstance(node, ast.LShift)
                                for node in ast.walk(device)
                            )
                        )

    @skipUnlessBackends(["cute", "triton"])
    def test_host_integer_power_runtime_scalar_native(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def powers(x: torch.Tensor, bits: int) -> torch.Tensor:
            value = 1 << bits
            result = torch.empty_like(x)
            for row in hl.tile(x.numel()):
                result[row] = x[row] + value
            return result

        x = torch.arange(17, device=DEVICE, dtype=torch.int64)
        for bits in (5, 31, 62):
            with self.subTest(bits=bits):
                torch.testing.assert_close(
                    powers(x, bits), x + (1 << bits), rtol=0, atol=0
                )

    @skipUnlessBackends(["cute", "triton"])
    def test_float_scalar_rounding_native(self) -> None:
        # ``math.floor(s / 0.1)`` of a float argument was Inductor's Triton
        # text in a CuTe module, which did not compile.  Compiled CuTe code
        # keeps refusing it, by name: the float32 quotient can miss Python's
        # (KNOWN_GAPS.md, float-arguments-read-as-fp32).  Reference mode
        # runs the kernel's Python.
        refused = _get_backend() == "cute" and _ROUNDS_AS_COMPILED_CODE

        @helion.kernel(static_shapes=True, autotune_effort="none")
        def rounded(x: torch.Tensor, s: float) -> torch.Tensor:
            out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                out[0, tile] = x[tile] + math.floor(s / 0.1)
                out[1, tile] = x[tile] + math.ceil(s / 0.1)
                out[2, tile] = x[tile] + math.trunc(s / 0.1)
                out[3, tile] = x[tile] + round(s / 0.1)
                out[4, tile] = x[tile] + abs(math.floor(s / 0.1))
            return out

        x = torch.zeros(17, device=DEVICE)
        # Direct quotients of host arguments round before launch on Triton.
        for s in (0.72, -0.72, 3.37, -12.34):
            with self.subTest(s=s):
                if refused:
                    with self.assertRaisesRegex(
                        exc.BackendUnsupported, r"scalar expression \w+\(FloatTrueDiv"
                    ):
                        rounded(x, s)
                    continue
                quotient = s / 0.1
                expected = torch.tensor(
                    [
                        math.floor(quotient),
                        math.ceil(quotient),
                        math.trunc(quotient),
                        round(quotient),
                        abs(math.floor(quotient)),
                    ],
                    device=DEVICE,
                    dtype=torch.float32,
                )
                torch.testing.assert_close(
                    rounded(x, s), expected[:, None].expand(5, 17), rtol=0, atol=0
                )

        @helion.kernel(static_shapes=True, autotune_effort="none")
        def halves(x: torch.Tensor, s: float) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + round(s / 2.0)
            return out

        # A quotient halfway between two integers, exact in float32:
        # ``round`` gives the even one (2 for 2.5, 4 for 3.5).
        for s in (5.0, -5.0, 7.0, -7.0):
            with self.subTest(half=s):
                if refused:
                    with self.assertRaisesRegex(
                        exc.BackendUnsupported, r"scalar expression RoundToInt\("
                    ):
                        halves(x, s)
                    continue
                torch.testing.assert_close(
                    halves(x, s),
                    torch.full_like(x, float(round(s / 2.0))),
                    rtol=0,
                    atol=0,
                )

        # A rounding of the argument itself: without a form of the printer
        # it was the argument, so ``abs(math.floor(s))`` was ``abs(s)``.
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def of_the_argument(x: torch.Tensor, s: float) -> torch.Tensor:
            out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                out[0, tile] = x[tile] + math.floor(s)
                out[1, tile] = x[tile] + math.ceil(s)
                out[2, tile] = x[tile] + abs(math.floor(s))
            return out

        # ``round`` of the argument, and a rounding of what is computed
        # from a rounding of it: Triton text in a CuTe module as well.
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def of_more_than_the_argument(x: torch.Tensor, s: float) -> torch.Tensor:
            out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                out[0, tile] = x[tile] + round(s)
                out[1, tile] = x[tile] + math.floor(math.floor(s) / 0.1)
                out[2, tile] = x[tile] + (math.floor(s) + math.floor(s / 0.1))
            return out

        for s in (0.72, -0.72, 3.37, -12.34):
            with self.subTest(argument=s):
                expected = torch.tensor(
                    [math.floor(s), math.ceil(s), abs(math.floor(s))],
                    device=DEVICE,
                    dtype=torch.float32,
                )
                torch.testing.assert_close(
                    of_the_argument(x, s),
                    expected[:, None].expand(3, 17),
                    rtol=0,
                    atol=0,
                )
                if refused:
                    with self.assertRaisesRegex(
                        exc.BackendUnsupported, r"scalar expression \w+ToInt\("
                    ):
                        of_more_than_the_argument(x, s)
                    continue
                expected = torch.tensor(
                    [
                        round(s),
                        math.floor(math.floor(s) / 0.1),
                        math.floor(s) + math.floor(s / 0.1),
                    ],
                    device=DEVICE,
                    dtype=torch.float32,
                )
                torch.testing.assert_close(
                    of_more_than_the_argument(x, s),
                    expected[:, None].expand(3, 17),
                    rtol=0,
                    atol=0,
                )

        # A float takes the rounding as a float: a whole float that no
        # int64 holds is itself, as it was while the rounding was dropped.
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def taken_by_floats(x: torch.Tensor, s: float) -> torch.Tensor:
            out = torch.zeros([3, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                out[0, tile] = x[tile] + math.floor(s)
                out[1, tile] = math.ceil(s)
                hl.atomic_add(out, [2, tile], math.trunc(s))
            return out

        largest = 3.4028234663852886e38
        beyond_int64 = (1.5 * 2.0**63, -1.5 * 2.0**63, largest, -largest)
        if not _ROUNDS_AS_COMPILED_CODE:
            beyond_int64 = ()
        for s in (*beyond_int64, 2.5, -2.5):
            with self.subTest(taken_by_floats=s):
                expected = torch.tensor(
                    [
                        float(math.floor(s)),
                        float(math.ceil(s)),
                        float(math.trunc(s)),
                    ],
                    device=DEVICE,
                    dtype=torch.float32,
                )
                torch.testing.assert_close(
                    taken_by_floats(x, s),
                    expected[:, None].expand(3, 17),
                    rtol=0,
                    atol=0,
                )

    def test_integer_powers_preserve_full_int64_precision(self) -> None:
        exponent = sympy.Symbol("exponent", integer=True)
        for base, last in ((2, 62), (4, 31), (8, 20), (16, 15)):
            expression = cast("sympy.Expr", PowByNatural(sympy.Integer(base), exponent))
            lowered = lower_integer_powers(
                expression, {exponent: ValueRanges(0, last)}, backend=_CUTE_BACKEND
            )
            rendered = cute_texpr(lowered)
            for value in range(last + 1):
                with self.subTest(base=base, exponent=value):
                    actual = eval(
                        rendered,
                        {"__builtins__": {}},
                        {"exponent": value, "cutlass": SimpleNamespace(Int64=int)},
                    )
                    self.assertEqual(actual, base**value)
                    self.assertIsInstance(actual, int)

    def test_integer_powers_reject_unproved_or_overflowing_results(self) -> None:
        exponent = sympy.Symbol("exponent", integer=True)
        for base, bounds in (
            (2, ValueRanges(0, 63)),
            (2, ValueRanges(-1, 30)),
            (2, ValueRanges.unknown_int()),
            (4, ValueRanges(0, 32)),
            (8, ValueRanges(0, 21)),
            (3, ValueRanges(0, 10)),
            (-2, ValueRanges(0, 10)),
        ):
            with self.subTest(base=base, bounds=bounds):
                expression = cast(
                    "sympy.Expr",
                    sympy.Function.__new__(
                        PowByNatural, sympy.Integer(base), exponent, evaluate=False
                    ),
                )
                with self.assertRaises(exc.BackendUnsupported):
                    lower_integer_powers(
                        expression, {exponent: bounds}, backend=_CUTE_BACKEND
                    )
        # Unprepared powers must not fall through to Triton's floating printer.
        with self.assertRaises(exc.BackendUnsupported):
            cute_texpr(cast("sympy.Expr", PowByNatural(2, exponent)))

    def test_integer_powers_affine_exponents_and_identity(self) -> None:
        index = sympy.Symbol("index", integer=True)
        for expression, bounds in (
            (PowByNatural(2, sympy.Add(30, sympy.Mul(-1, index))), ValueRanges(0, 30)),
            (PowByNatural(4, sympy.Add(index, -3)), ValueRanges(3, 34)),
            (
                sympy.Function.__new__(
                    PowByNatural, sympy.Integer(1), index, evaluate=False
                ),
                ValueRanges.unknown_int(),
            ),
        ):
            expression = cast("sympy.Expr", expression)
            rendered = cute_texpr(
                lower_integer_powers(expression, {index: bounds}, backend=_CUTE_BACKEND)
            )
            for value in (3, 17, 30):
                actual = eval(
                    rendered,
                    {"__builtins__": {}},
                    {"index": value, "cutlass": SimpleNamespace(Int64=int)},
                )
                self.assertEqual(actual, expression.subs(index, value))
        unchanged = sympy.Add(sympy.Mul(3, index), 4)
        self.assertIs(
            lower_integer_powers(unchanged, {}, backend=_CUTE_BACKEND), unchanged
        )

    @skipIfRefEager("inspects generated device code")
    def test_scalar_loop_integer_power_range_proof(self) -> None:
        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def powers(
            x: torch.Tensor,
            begin: hl.constexpr,
            end: hl.constexpr,
            step: hl.constexpr,
        ) -> torch.Tensor:
            result = torch.empty((x.numel(), 64), device=x.device, dtype=torch.int64)
            for row in hl.tile(x.numel()):
                for exponent in range(begin, end, step):
                    result[row, exponent] = x[row] + (1 << exponent)
            return result

        with (
            mock_cuda_unavailable(),
            _target(),
            forbid_native_compile(),
            patch("torch.cuda._lazy_init", side_effect=AssertionError("GPU forbidden")),
        ):
            for begin, end, step in ((0, 63, 1), (3, 63, 2), (62, -1, -1)):
                with self.subTest(begin=begin, end=end, step=step):
                    bound = cpu_bind(
                        powers, (torch.ones(5, dtype=torch.int64), begin, end, step)
                    )
                    code = bound.to_code(bound.config_spec.default_config())
                    tree = ast.parse(code)
                    shifts = [
                        node
                        for node in ast.walk(tree)
                        if isinstance(node, ast.BinOp)
                        and isinstance(node.op, ast.LShift)
                    ]
                    self.assertTrue(shifts)
                    # Execute the emitted integer expression for every actual
                    # scalar-loop index, including nonzero and descending starts.
                    for shift in shifts:
                        names = {
                            node.id
                            for node in ast.walk(shift)
                            if isinstance(node, ast.Name) and node.id != "cutlass"
                        }
                        self.assertEqual(len(names), 1)
                        name = names.pop()
                        compiled = compile(
                            ast.Expression(shift), "<generated shift>", "eval"
                        )
                        for value in range(begin, end, step):
                            actual = eval(
                                compiled,
                                {"__builtins__": {}},
                                {
                                    name: value,
                                    "cutlass": SimpleNamespace(Int64=int),
                                },
                            )
                            self.assertEqual(actual, 1 << value)
            bound = cpu_bind(powers, (torch.ones(5, dtype=torch.int64), 0, 64, 1))
            with self.assertRaisesRegex(exc.BackendUnsupported, "proved exponent"):
                bound.to_code(bound.config_spec.default_config())

    @skipUnlessBackends(["cute"])
    def test_scalar_loop_integer_power_int32_consumer_native(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def masks(x: torch.Tensor) -> torch.Tensor:
            result = torch.empty((x.numel(), 31), device=x.device, dtype=torch.int32)
            for row in hl.tile(x.numel()):
                for bit in range(31):
                    result[row, bit] = x[row] | (1 << (30 - bit))
            return result

        x = torch.arange(17, dtype=torch.int32, device=DEVICE)
        expected = (
            x[:, None]
            | torch.tensor(
                [1 << (30 - bit) for bit in range(31)], dtype=torch.int32, device=DEVICE
            )[None, :]
        )
        torch.testing.assert_close(masks(x), expected, rtol=0, atol=0)

    @skipUnlessBackends(["cute"])
    def test_scalar_loop_integer_power_native(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def powers(x: torch.Tensor) -> torch.Tensor:
            result = torch.empty((x.numel(), 63), device=x.device, dtype=torch.int64)
            for row in hl.tile(x.numel()):
                for exponent in range(63):
                    result[row, exponent] = x[row] + (1 << exponent)
            return result

        x = torch.arange(17, dtype=torch.int64, device=DEVICE)
        expected = (
            x[:, None]
            + torch.tensor(
                [1 << index for index in range(63)], dtype=torch.int64, device=DEVICE
            )[None, :]
        )
        torch.testing.assert_close(powers(x), expected, rtol=0, atol=0)

    def test_compound_division_operands_are_parenthesized(self) -> None:
        import operator

        import sympy
        from torch.utils._sympy.functions import CeilDiv
        from torch.utils._sympy.functions import CleanDiv
        from torch.utils._sympy.functions import FloorDiv
        from torch.utils._sympy.functions import PythonMod

        from helion._compiler.cute.printer import cute_texpr

        x = sympy.Symbol("x", integer=True)
        expressions = (
            FloorDiv(2 * x + 1, 128),
            PythonMod(2 * x + 1, 32),
            sympy.Function.__new__(
                CleanDiv, 2 * x + 1, sympy.Integer(128), evaluate=False
            ),
            sympy.Function.__new__(
                CeilDiv, 2 * x + 1, sympy.Integer(128), evaluate=False
            ),
        )
        for expression in expressions:
            rendered = cute_texpr(expression)
            for value in (-129, -31, 0, 31, 64, 129):
                self.assertEqual(
                    eval(
                        rendered,
                        {"__builtins__": {}, "_cute_python_mod": operator.mod},
                        {"x": value},
                    ),
                    int(expression.subs(x, value)),
                )


@onlyBackends(["triton", "cute"])
class TestHostScalarExpressions(TestCase):
    """A kernel's scalar arguments in device code against Python's values,
    compiled.  ``test_host_scalar_expressions.py`` reads the same kernels'
    code on the CPU."""

    def test_negative_block_quotients(self) -> None:
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        kernel = helion.kernel(
            negative_block_quotient, static_shapes=True, autotune_effort="none"
        )
        torch.testing.assert_close(
            kernel(x), torch.stack([x - 1] * 5 + [x - 5]), atol=0, rtol=0
        )

    @onlyBackends(["triton"])
    def test_mixed_quotient_comparison(self) -> None:
        x = torch.zeros(8, device=DEVICE)
        kernel = helion.kernel(
            compare_quotient, static_shapes=True, autotune_effort="none"
        )
        for s in (7.0, math.nextafter(7.0, -math.inf)):
            result = kernel(x, 7, 3, s, 3.0)
            equal = x + (s / 3.0 == 7 / 3)
            expected = torch.stack([x, x + 1, x + math.floor(7 / 3 - s), equal, equal])
            torch.testing.assert_close(result, expected, atol=0, rtol=0)

    def test_truncated_host_quotient_and_remainder(self) -> None:
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        for fn, inputs in (
            (truncated_int_quotient, ((-7, 3), (7, -3))),
            (truncated_float_remainder, ((7.5, 2.0), (7.5, -3.0))),
        ):
            kernel = helion.kernel(fn, static_shapes=True, autotune_effort="none")
            for a, b in inputs:
                number = a / b if fn is truncated_int_quotient else a % b
                torch.testing.assert_close(
                    kernel(x, a, b), x + math.trunc(number), rtol=0, atol=0
                )

    @onlyBackends(["triton"])
    def test_quotients_at_rounding_boundaries(self) -> None:
        x = torch.ones(8, device=DEVICE, dtype=torch.float32)
        divided = helion.kernel(
            float_divmod_readers, static_shapes=True, autotune_effort="none"
        )
        for s, r in (
            (1.0, 0.1),
            (7.0, 0.1),
            (2.5, 0.1),
            (0.7, 0.1),
            (7.5, -3.0),
            (-0.0, 1.0),
        ):
            actual = divided(x, s, r)
            expected = float_divmod_readers_in_python(x, s, r)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertTrue(torch.equal(actual.signbit(), expected.signbit()))
        if device_supports_fp64(x.device):
            x = x.double()
            integers = helion.kernel(
                integer_quotient_readers, static_shapes=True, autotune_effort="none"
            )
            for n, m in QUOTIENT_ARGUMENTS:
                torch.testing.assert_close(
                    integers(x, n, m),
                    integer_quotient_readers_in_python(x, n, m),
                    rtol=0,
                    atol=0,
                )

    def test_a_float_argument_is_rounded_and_compared_as_python_does(self) -> None:
        kernel = helion.kernel(
            rounded_and_compared, static_shapes=True, autotune_effort="none"
        )
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        # A whole float past an int64 was right as the unrounded scalar:
        # among float tensors the rounding has no integer in between.
        arguments = (
            *FLOAT_ARGUMENTS,
            *LARGE_WHOLE_ARGUMENTS,
            *_BEYOND_INT64_AS_COMPILED,
        )
        if device_supports_fp64(torch.device(DEVICE)):
            # The float32 floor and ceiling of libdevice flush these to
            # zero; the kernel rounds them in float64.
            arguments = (*arguments, *SUBNORMAL_ARGUMENTS)
        for s in arguments:
            with self.subTest(s=s):
                torch.testing.assert_close(
                    kernel(x, s), rounded_and_compared_in_python(x, s), rtol=0, atol=0
                )

    # The CuTe printer refuses the remainder of two float scalars, the
    # fourth row of the first kernel; the atomics have a test of their own
    # there.
    @onlyBackends(["triton"])
    def test_a_float_takes_a_rounding_with_no_integer_in_between(self) -> None:
        # A stored value, ``torch.where``'s number, an operand, the rounding
        # of a remainder and an atomic's value.
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        arguments = (
            *FLOAT_ARGUMENTS,
            *LARGE_WHOLE_ARGUMENTS,
            *_BEYOND_INT64_AS_COMPILED,
        )
        kernel = helion.kernel(
            rounded_for_floats, static_shapes=True, autotune_effort="none"
        )
        atomic = helion.kernel(
            rounded_into_an_atomic, static_shapes=True, autotune_effort="none"
        )
        swap = helion.kernel(
            rounded_into_a_compare_and_swap,
            static_shapes=True,
            autotune_effort="none",
        )
        for s in arguments:
            with self.subTest(s=s):
                result = kernel(x, s, 2.0)
                expected = rounded_for_floats_in_python(x, s, 2.0)
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
                # A zero is the integer's +0.0 (the ceiling of -0.25), which
                # an equal value does not show.
                self.assertTrue(
                    torch.equal(torch.signbit(result), torch.signbit(expected))
                )
                torch.testing.assert_close(
                    atomic(x, s),
                    rounded_into_an_atomic_in_python(x, s),
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    swap(x, s),
                    rounded_into_a_compare_and_swap_in_python(x, s),
                    rtol=0,
                    atol=0,
                )

    @onlyBackends(["cute"])
    def test_cute_atomics_take_a_rounding_with_no_integer_in_between(self) -> None:
        # An atomic's value, and both values of a compare-and-swap.
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        atomic = helion.kernel(
            rounded_into_an_atomic, static_shapes=True, autotune_effort="none"
        )
        swap = helion.kernel(
            rounded_into_a_compare_and_swap,
            static_shapes=True,
            autotune_effort="none",
        )
        for s in (*FLOAT_ARGUMENTS, *LARGE_WHOLE_ARGUMENTS, *_BEYOND_INT64_AS_COMPILED):
            with self.subTest(s=s):
                torch.testing.assert_close(
                    atomic(x, s),
                    rounded_into_an_atomic_in_python(x, s),
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    swap(x, s),
                    rounded_into_a_compare_and_swap_in_python(x, s),
                    rtol=0,
                    atol=0,
                )

    def test_a_rounding_s_zero_is_the_integer_s(self) -> None:
        # ``math.ceil(-0.25)`` is the integer 0, +0.0 as a float: a float
        # rounding gives -0.0, whose reciprocal is -inf.
        kernel = helion.kernel(
            rounded_stored_and_inverted, static_shapes=True, autotune_effort="none"
        )
        x = torch.zeros(8, device=DEVICE, dtype=torch.float32)
        kernels = [(kernel, rounded_stored_and_inverted_in_python)]
        if _get_backend() == "triton":
            # ``round`` as well: the CuTe printer refuses it.
            nearest = helion.kernel(
                nearest_stored_and_inverted, static_shapes=True, autotune_effort="none"
            )
            kernels.append((nearest, nearest_stored_and_inverted_in_python))
        for s in ZERO_ROUNDED_ARGUMENTS:
            for compiled, in_python in kernels:
                with self.subTest(s=s, kernel=compiled.name):
                    result = compiled(x, s)
                    expected = in_python(x, s)
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
                    self.assertTrue(
                        torch.equal(torch.signbit(result), torch.signbit(expected))
                    )

    # The CuTe launcher takes an int argument as an int64, which the floor of
    # twice the last value is not: a test of its own there.
    @onlyBackends(["triton"])
    @skipIfRefEager("ref mode computes with the float64 argument, not its float32")
    def test_a_float_takes_the_host_s_rounding_from_the_host(self) -> None:
        # The host rounds the float64 argument; the kernel's own is a
        # float32, for which these values are whole numbers.  An integer
        # from 2**64 has no kernel argument (eager refuses it as well).
        kernel = helion.kernel(
            rounded_by_the_host, static_shapes=True, autotune_effort="none"
        )
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        for s in HOST_ROUNDED_ARGUMENTS:
            with self.subTest(s=s):
                torch.testing.assert_close(
                    kernel(x, s), rounded_by_the_host_in_python(x, s), rtol=0, atol=0
                )
        # A float that the host computes from a rounding (``s // r``,
        # ``float(math.ceil(s))``) is the host's number as well.
        kernel = helion.kernel(
            floats_computed_by_the_host, static_shapes=True, autotune_effort="none"
        )
        for s, r in HOST_FLOAT_ARGUMENTS:
            with self.subTest(s=s, r=r):
                torch.testing.assert_close(
                    kernel(x, s, r),
                    floats_computed_by_the_host_in_python(x, s, r),
                    rtol=0,
                    atol=0,
                )

    @onlyBackends(["cute"])
    @skipIfRefEager("ref mode computes with the float64 argument, not its float32")
    def test_cute_takes_the_host_s_rounding_from_the_host(self) -> None:
        # As above, for the values whose roundings an int64 holds.
        kernel = helion.kernel(
            rounded_by_the_host, static_shapes=True, autotune_effort="none"
        )
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        for s in HOST_ROUNDED_ARGUMENTS[:-1]:
            with self.subTest(s=s):
                torch.testing.assert_close(
                    kernel(x, s), rounded_by_the_host_in_python(x, s), rtol=0, atol=0
                )

    def test_an_integer_takes_a_rounding_as_an_integer(self) -> None:
        # An integer tensor's operand, and integer arithmetic over the
        # rounding.
        kernel = helion.kernel(
            rounded_for_integers, static_shapes=True, autotune_effort="none"
        )
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        xi = torch.arange(8, device=DEVICE, dtype=torch.int32)
        for s in FLOAT_ARGUMENTS:
            with self.subTest(s=s):
                torch.testing.assert_close(
                    kernel(x, xi, s),
                    rounded_for_integers_in_python(x, xi, s),
                    rtol=0,
                    atol=0,
                )

    def test_a_rounded_argument_is_an_index_a_bound_and_a_condition(self) -> None:
        kernel = helion.kernel(
            index_bound_and_condition, static_shapes=True, autotune_effort="none"
        )
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        y = x * 10.0
        for s in (1.5, 2.5, 3.0, 0.75):
            with self.subTest(s=s):
                torch.testing.assert_close(
                    kernel(x, y, s),
                    index_bound_and_condition_in_python(x, y, s),
                    rtol=0,
                    atol=0,
                )

    def test_the_host_rounds_a_float_argument_for_the_launch_grid(self) -> None:
        kernel = helion.kernel(
            extent_of_a_rounded_argument, static_shapes=True, autotune_effort="none"
        )
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        for s in (2.5, 1.5, 3.0, 0.75):
            with self.subTest(s=s):
                torch.testing.assert_close(
                    kernel(x, s),
                    extent_of_a_rounded_argument_in_python(x, s),
                    rtol=0,
                    atol=0,
                )

    # The CuTe printer refuses ``round(s)``.
    @onlyBackends(["triton"])
    def test_a_float_argument_rounds_to_the_nearest_integer(self) -> None:
        # ``round(s)`` was not dropped with the other roundings (SymPy keeps
        # it for an integer symbol) and was right for a float an int64 holds.
        kernel = helion.kernel(
            rounded_to_the_nearest, static_shapes=True, autotune_effort="none"
        )
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        # Past an int64 it was wrong: the float takes the float rounding.
        arguments = (
            *HALFWAY_ARGUMENTS,
            *SUBNORMAL_ARGUMENTS,
            *_BEYOND_INT64_AS_COMPILED,
        )
        for s in arguments:
            with self.subTest(s=s):
                torch.testing.assert_close(
                    kernel(x, s),
                    rounded_to_the_nearest_in_python(x, s),
                    rtol=0,
                    atol=0,
                )

    # The CuTe printer refuses ``round(s, n)``.
    @onlyBackends(["triton"])
    @skipIfTileIR("TileIR fails to compile the libdevice calls (PassManager::run)")
    @skipIfRefEager("ref mode computes with the float64 argument, not its float32")
    def test_a_float_argument_rounds_to_a_decimal_place(self) -> None:
        kernel = helion.kernel(
            rounded_to_a_decimal, static_shapes=True, autotune_effort="none"
        )
        x = torch.zeros(8, device=DEVICE)
        if not device_supports_fp64(torch.device(DEVICE)):
            # The float32 product is a wrong value: refused.
            with self.assertRaisesRegex(
                helion.exc.BackendUnsupported, "without float64"
            ):
                kernel(x, DECIMAL_ARGUMENTS[0])
            return
        for s in DECIMAL_ARGUMENTS:
            with self.subTest(s=s):
                torch.testing.assert_close(
                    kernel(x, s), rounded_to_a_decimal_in_python(x, s), rtol=0, atol=0
                )

    def test_a_power_computed_by_the_host_is_the_kernel_s_argument(self) -> None:
        # ``s ** r`` in device code is refused by name.  In a host statement
        # above the device loop the host computes it, and the kernel takes
        # its number as a float argument: a float32 tensor takes
        # 8193 ** 2 = 67125249 as its float32, as eager takes a Python
        # float, on both paths of a branch that reads it.
        kernel = helion.kernel(
            power_computed_by_the_host, static_shapes=True, autotune_effort="none"
        )
        for first in (0.0, 2.0):
            with self.subTest(first=first):
                x = torch.arange(8, device=DEVICE, dtype=torch.float32) + first
                torch.testing.assert_close(
                    kernel(x, 8193.0, 2.0),
                    power_computed_by_the_host_in_python(x, 8193.0, 2.0),
                    rtol=0,
                    atol=0,
                )


@onlyBackends(["triton", "cute"])
class TestLauncher(TestCase):
    """Launcher-agnostic contract tests — every launcher
    implementation must satisfy these regardless of which Triton
    dispatch path it uses. Currently exercises whichever launcher
    Helion installs by default; the same scenarios are pinned down
    against the static-kernel launcher in
    ``test/test_static_launcher.py``.
    """

    def test_unaligned_input_produces_correct_output(self) -> None:
        """An unaligned tensor (e.g. ``x[1:]`` on fp32) primed after
        an aligned call must still produce the correct numeric output:
        the launcher either falls back to Triton's full path or
        otherwise handles the new alignment cleanly."""

        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[1024], num_warps=4, num_stages=2),
        )
        def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for i in hl.tile(out.size(0)):
                out[i] = x[i] + y[i]
            return out

        n = 1024
        base = torch.randn(n + 4, device=DEVICE, dtype=torch.float32)
        aligned = base[:n]
        unaligned = base[1 : n + 1]
        self.assertEqual(aligned.data_ptr() % 16, 0)
        self.assertNotEqual(unaligned.data_ptr() % 16, 0)

        add(aligned, aligned)
        torch.accelerator.synchronize()
        out = add(unaligned, unaligned)
        torch.accelerator.synchronize()
        torch.testing.assert_close(out, unaligned + unaligned)

    def test_unaligned_writes_to_user_out_arg_land_on_original(self) -> None:
        """If the kernel writes to an unaligned user-supplied output
        buffer, those writes must land on the user's tensor (not on
        a clone)."""

        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[1024], num_warps=4, num_stages=2),
        )
        def add_write_out(
            x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            for i in hl.tile(out.size(0)):
                out[i] = x[i] + y[i]
            return out

        n = 1024
        x_aligned = torch.randn(n, device=DEVICE, dtype=torch.float32)
        y_aligned = torch.randn(n, device=DEVICE, dtype=torch.float32)
        base_out = torch.zeros(n + 4, device=DEVICE, dtype=torch.float32)

        # Prime with aligned slices, then call with only ``out``
        # unaligned so the test isolates the write-to-unaligned case.
        add_write_out(x_aligned, y_aligned, base_out[:n])
        torch.accelerator.synchronize()

        out_unaligned = base_out[1 : n + 1]
        self.assertEqual(x_aligned.data_ptr() % 16, 0)
        self.assertEqual(y_aligned.data_ptr() % 16, 0)
        self.assertNotEqual(out_unaligned.data_ptr() % 16, 0)
        out_unaligned.fill_(0.0)
        add_write_out(x_aligned, y_aligned, out_unaligned)
        torch.accelerator.synchronize()
        torch.testing.assert_close(out_unaligned, x_aligned + y_aligned)

    @skipIfRefEager(
        "Inspects the bound kernel's Triton JITFunction, which doesn't "
        "exist in ref-eager mode"
    )
    @skipIfCute(
        "mutates the used_global_vals guard of the kernel's Triton JITFunction; "
        "a CuTe kernel has none"
    )
    def test_used_global_vals_mutation_raises(self) -> None:
        """Mutating a tracked global (e.g. a ``_BLOCK_SIZE_*``
        constexpr captured via ``used_global_vals``) between calls
        must trigger ``RuntimeError`` from Triton's own guard."""

        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[1024], num_warps=4, num_stages=2),
        )
        def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for i in hl.tile(out.size(0)):
                out[i] = x[i] + y[i]
            return out

        x = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        add(x, x)
        torch.accelerator.synchronize()

        from triton.runtime.jit import JITFunction

        bound = next(iter(add._bound_kernels.values()))  # type: ignore[attr-defined]
        jit_fn = next(
            v for v in bound._run.__globals__.values() if isinstance(v, JITFunction)
        )
        ugv = getattr(jit_fn, "used_global_vals", None)
        if not ugv:
            self.skipTest("This kernel has no used_global_vals to mutate")

        (name, _gid), (val, gdict) = next(iter(ugv.items()))
        original = gdict[name]
        gdict[name] = "MUTATED_NOPE"
        try:
            with self.assertRaises(RuntimeError):
                add(x, x)
                torch.accelerator.synchronize()
        finally:
            gdict[name] = original

    def test_correct_result_on_each_cuda_device(self) -> None:
        """The same kernel called on ``cuda:0`` then ``cuda:1`` must
        yield correct numeric results landing on each device. Whether
        the two calls share a ``BoundKernel`` (cache key collapses on
        ``device.type``) or get distinct entries (key includes the
        full ``torch.device``) is an implementation detail covered in
        ``test_static_launcher.py``; this contract test only pins
        down per-device correctness.

        Triton's launcher requires the current CUDA context to match
        the tensor's device — like raw Triton, Helion expects the
        caller to set the device via ``torch.cuda.device(N)`` (or
        ``torch.cuda.set_device(N)``) before launching on a
        non-default device."""
        if torch.cuda.device_count() < 2:
            self.skipTest("requires >= 2 CUDA devices")

        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[1024], num_warps=4, num_stages=2),
        )
        def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for i in hl.tile(out.size(0)):
                out[i] = x[i] + y[i]
            return out

        device0 = torch.device(DEVICE.type, 0)
        device1 = torch.device(DEVICE.type, 1)

        x0 = torch.randn(1024, device=device0, dtype=torch.float32)
        with torch.cuda.device(device0.index):
            out0 = add(x0, x0)
        torch.cuda.synchronize(0)

        x1 = torch.randn(1024, device=device1, dtype=torch.float32)
        with torch.cuda.device(device1.index):
            out1 = add(x1, x1)
        torch.cuda.synchronize(1)

        self.assertEqual(out0.device, device0)
        self.assertEqual(out1.device, device1)
        torch.testing.assert_close(out0, 2 * x0)
        torch.testing.assert_close(out1, 2 * x1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _narrow_integer_shift_chain(
    x: torch.Tensor, shifts: torch.Tensor, tensor_count: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    chained = torch.empty(x.shape, dtype=torch.int64, device=x.device)
    left = torch.empty_like(chained)
    right = torch.empty_like(chained)
    for tile in hl.tile(x.shape):
        values = x[tile]
        if tensor_count:
            count = shifts[tile]
        else:
            count = 4
        shifted = values << count
        chained[tile] = (shifted >> count).to(torch.int64)
        left[tile] = shifted.to(torch.int64)
        right[tile] = (values >> count).to(torch.int64)
    return chained, left, right


def _narrow_shift_inputs(dtype, count_kind, device="cpu"):
    # All byte payloads, plus the 16-bit overflow boundaries and a masked tail.
    values = torch.arange(-128, 129, dtype=torch.int64)
    if dtype == torch.int16:
        values[:8] = torch.tensor(
            [-32768, -32767, -4097, -2049, 2048, 4095, 32766, 32767]
        )
    x = values.to(device=device, dtype=dtype)
    counts = torch.full_like(x, 4, dtype=torch.int64 if count_kind == "wide" else dtype)
    if count_kind != "scalar":
        counts[::3] = 1
        counts[1::3] = 7
    return x, counts, count_kind != "scalar"


def _narrow_shift_reference(x, shifts, tensor_count):
    count = shifts if tensor_count else 4
    shifted = x << count
    return ((shifted >> count).long(), shifted.long(), (x >> count).long())


def _run_narrow_shift_generated(code, x, shifts):
    # Use real CuTe scalar arithmetic: NumPy int8 arithmetic wraps eagerly and
    # would hide CuTe's Int8/Python-int -> Int32 promotion regression.
    cutlass = pytest.importorskip("cutlass")
    types = {
        torch.int8: cutlass.Int8,
        torch.uint8: cutlass.Uint8,
        torch.int16: cutlass.Int16,
        torch.int64: cutlass.Int64,
    }
    outputs = [torch.empty_like(x, dtype=torch.int64) for _ in range(3)]
    counts = [torch.zeros_like(x, dtype=torch.int64) for _ in outputs]

    class Pointer:
        def __init__(self, tensor, offset=0, written=None):
            self.tensor = tensor
            self.offset = offset
            self.written = written

        def __add__(self, offset):
            return Pointer(self.tensor, self.offset + int(offset), self.written)

        def load(self):
            assert 0 <= self.offset < self.tensor.numel()
            value = int(self.tensor[self.offset])
            if self.tensor.dtype == torch.uint8:
                # Match the SDK's signless pointer-offset reconstruction. The
                # load lowering must restore unsignedness before arithmetic.
                return cutlass.Int8(value if value < 128 else value - 256)
            return types[self.tensor.dtype](value)

        def store(self, value):
            assert self.written is not None
            assert 0 <= self.offset < self.tensor.numel()
            self.written[self.offset] += 1
            self.tensor[self.offset] = int(value)

    def tensor(t, written=None):
        return SimpleNamespace(
            iterator=Pointer(t, written=written), layout=SimpleNamespace(stride=(1,))
        )

    tree = ast.parse(code)
    device = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
    )
    device.decorator_list = []
    constants = [n for n in tree.body if isinstance(n, ast.Assign)]
    module = ast.Module(body=[*constants, device], type_ignores=[])
    arch = SimpleNamespace()
    # ``operator`` is a library import of every generated module (the guard
    # of a shift by a tensor count compares through it).
    namespace = {
        "cutlass": cutlass,
        "cute": SimpleNamespace(arch=arch),
        "operator": operator,
    }
    exec(
        compile(ast.fix_missing_locations(module), "<generated narrow shifts>", "exec"),
        namespace,
    )
    arguments = {"x": tensor(x), "shifts": tensor(shifts)}
    arguments.update(
        {
            name: tensor(out, written)
            for name, out, written in zip(
                ("chained", "left", "right"), outputs, counts, strict=True
            )
        }
    )
    host = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and not n.name.startswith("_helion_")
    )
    launch = next(
        n
        for n in ast.walk(host)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_launcher"
    )
    block = ast.literal_eval(next(k.value for k in launch.keywords if k.arg == "block"))
    assert block[1:] == (1, 1)
    size = namespace["_BLOCK_SIZE_0"]
    for pid in range((x.numel() + size - 1) // size):
        arch.block_idx = lambda pid=pid: (pid, 0, 0)
        for tid in range(block[0]):
            arch.thread_idx = lambda tid=tid: (tid, 0, 0)
            namespace[device.name](*(arguments[a.arg] for a in device.args.args))
    for written in counts:
        torch.testing.assert_close(written, torch.ones_like(written), rtol=0, atol=0)
    return tuple(outputs)


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("dtype", (torch.int8, torch.uint8, torch.int16))
@pytest.mark.parametrize("count_kind", ("scalar", "narrow", "wide"))
def test_cute_narrow_integer_shifts_generated(dtype, count_kind):
    args = _narrow_shift_inputs(dtype, count_kind)
    snapshots = [a.clone() for a in args[:2]]
    with mock_cuda_unavailable(), _target(), forbid_native_compile():
        bound = cpu_bind(_narrow_integer_shift_chain, args)
        for block_size in (32, 128):
            code = bound.to_code(
                helion.Config(block_sizes=[block_size], num_threads=[32])
            )
            actual = _run_narrow_shift_generated(code, *args[:2])
            torch.testing.assert_close(
                actual, _narrow_shift_reference(*args), rtol=0, atol=0
            )
    for arg, snapshot in zip(args[:2], snapshots, strict=True):
        torch.testing.assert_close(arg, snapshot, rtol=0, atol=0)


@onlyBackends(["cute"])
class TestNarrowIntegerShifts(TestCase):
    def test_narrow_shift_chains_native(self):
        for dtype in (torch.int8, torch.uint8, torch.int16):
            for count_kind in ("scalar", "narrow", "wide"):
                args = _narrow_shift_inputs(dtype, count_kind, DEVICE)
                originals = [a.clone() for a in args[:2]]
                for block_size in (32, 128):
                    with self.subTest(
                        dtype=dtype, count_kind=count_kind, block_size=block_size
                    ):
                        _, actual = code_and_output(
                            _narrow_integer_shift_chain,
                            args,
                            block_sizes=[block_size],
                            num_threads=[32],
                        )
                        torch.testing.assert_close(
                            actual, _narrow_shift_reference(*args), rtol=0, atol=0
                        )
                        for arg, original in zip(args[:2], originals, strict=True):
                            torch.testing.assert_close(arg, original, rtol=0, atol=0)


@skipUnlessBackends(["cute"])
@skipUnlessCuteAvailable("requires the supported CuTe DSL")
@pytest.mark.parametrize("dtype", (torch.uint8, torch.uint32))
def test_cute_unsigned_scalar_load_sdk_type(dtype):
    cutlass = pytest.importorskip("cutlass")
    cute = pytest.importorskip("cutlass.cute")
    ir = pytest.importorskip("cutlass._mlir.ir")
    from helion._compiler.cute.backend import CuteBackend
    from helion._compiler.cute.emitters.memory_access import _cute_scalar_load_expr

    logical = cutlass.Uint8 if dtype == torch.uint8 else cutlass.Uint32
    environment = SimpleNamespace(
        backend=CuteBackend(), index_type=lambda: "cutlass.Int32"
    )
    with patch(
        "helion._compiler.compile_environment.CompileEnvironment.current",
        return_value=environment,
    ):
        expression = _cute_scalar_load_expr("x", ["1"], dtype)
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            pointer = cute.make_ptr(logical, 4096, cute.AddressSpace.gmem)
            tensor = SimpleNamespace(
                iterator=pointer, layout=SimpleNamespace(stride=(1,))
            )
            loaded = eval(expression, {"x": tensor, "cutlass": cutlass})
            # Check the real SDK type at the masked-zero join, then the actual
            # extension operation. Merely inspecting Torch metadata misses the
            # signed Numeric reconstructed from a signless offset pointer.
            assert loaded.dtype is logical
            assert loaded.dtype is logical(0).dtype
            cutlass.Int64(loaded)
        assembly = str(module)
        assert assembly.count("llvm.load") == 1
        assert "arith.extui" in assembly
        assert "arith.extsi" not in assembly


@skipUnlessBackends(["cute"])
def test_cute_scalar_load_non_unsigned_paths_unchanged():
    from helion._compiler.cute.backend import CuteBackend
    from helion._compiler.cute.emitters.memory_access import _cute_scalar_load_expr
    from helion._compiler.cute.emitters.memory_access import _cute_scalar_pointer_expr

    environment = SimpleNamespace(
        backend=CuteBackend(), index_type=lambda: "cutlass.Int32"
    )
    with patch(
        "helion._compiler.compile_environment.CompileEnvironment.current",
        return_value=environment,
    ):
        for dtype in (
            torch.bool,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            assert _cute_scalar_load_expr("x", ["1"], dtype) == (
                _cute_scalar_pointer_expr("x", ["1"]) + ".load()"
            )
        assert _cute_scalar_load_expr("x", ["None"], torch.uint8) == "x[None]"
        assert _cute_scalar_load_expr("x", ["1"], torch.float8_e4m3fn) == (
            f"cute.arch.load({_cute_scalar_pointer_expr('x', ['1'])}, cutlass.Uint8)"
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _unsigned_scalar_widen(x):
    out = torch.empty(x.shape, dtype=torch.int64, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile].to(torch.int64)
    return out


def _unsigned_load_input(dtype, device):
    bits = torch.iinfo(dtype).bits
    values = torch.arange(516, dtype=torch.int64)
    boundary = torch.tensor([0, 1, 2 ** (bits - 1) - 1, 2 ** (bits - 1), 2**bits - 1])
    values = boundary[values % 5].to(dtype=dtype, device=device)
    return values[1:515:2]


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("dtype", (torch.uint8, torch.uint32))
def test_cute_unsigned_scalar_load_codegen(dtype):
    x = _unsigned_load_input(dtype, "cpu")
    with mock_cuda_unavailable(), _target(), forbid_native_compile():
        bound = cpu_bind(_unsigned_scalar_widen, (x,))
        for size in (32, 128):
            code = bound.to_code(helion.Config(block_sizes=[size], num_threads=[32]))
            branches = [
                node
                for node in ast.walk(ast.parse(code))
                if isinstance(node, ast.IfExp) and ".load()" in ast.unparse(node.body)
            ]
            assert len(branches) == 1
            logical = "cutlass.Uint8" if dtype == torch.uint8 else "cutlass.Uint32"
            assert isinstance(branches[0].body, ast.Call)
            assert ast.unparse(branches[0].body.func) == logical
            assert ast.unparse(branches[0].orelse) == f"{logical}(0)"


@onlyBackends(["cute"])
class TestUnsignedScalarLoads(TestCase):
    def test_unsigned_scalar_loads_preserve_high_bits_and_tails(self):
        for dtype in (torch.uint8, torch.uint32):
            for size in (32, 128):
                with self.subTest(dtype=dtype, block_size=size):
                    x = _unsigned_load_input(dtype, DEVICE)
                    before = x.clone()
                    _, actual = code_and_output(
                        _unsigned_scalar_widen,
                        (x,),
                        block_sizes=[size],
                        num_threads=[32],
                    )
                    torch.testing.assert_close(actual, x.long(), rtol=0, atol=0)
                    torch.testing.assert_close(x, before, rtol=0, atol=0)


@helion.kernel
def _clamped_without_infinities(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i, j in hl.tile(x.size()):
        out[i, j] = torch.nan_to_num(x[i, j].float().clamp(-1000.1, 1000.1).half())
    return out


@onlyBackends(["triton", "cute"])
class TestInfinityComparisons(TestCase):
    def test_nan_to_num_of_a_clamped_value(self) -> None:
        inf = float("inf")
        special = [inf, -inf, float("nan"), 0.0, -0.0, 65504.0, -65504.0, 1000.5]
        x = torch.randn([64, 65], dtype=torch.float16, device=DEVICE)
        x[:, :8] = torch.tensor(special, dtype=torch.float16, device=DEVICE)
        _, result = code_and_output(_clamped_without_infinities, (x,))
        expected = torch.nan_to_num(x.float().clamp(-1000.1, 1000.1).half())
        assert torch.equal(result.view(torch.int16), expected.view(torch.int16))


if __name__ == "__main__":
    unittest.main()
