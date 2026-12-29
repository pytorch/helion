from __future__ import annotations

import unittest

import pytest
import torch
from torch._dynamo.exc import BackendCompilerFailed

import helion
from helion._compat import supports_torch_compile_template_lowering
from helion._compiler._dynamo.variables import torch_compile_captures_kernel_hop
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import _get_backend
from helion._testing import code_and_output
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfCudaCapabilityLessThan
import helion.language as hl


@onlyBackends(["triton", "cute"])
class TestStackTensor(RefEagerTestDisabled, TestCase):
    @onlyBackends(["cute"])
    def test_unsigned_member_values_in_atomics(self):
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def update(raw, other, ptrs, enabled, sums, swaps, conditional, old):
            for m, n in hl.tile(raw.size(), block_size=[1, 32]):
                word = hl.stacktensor_like(raw, ptrs[0])[m, n]
                replacement = hl.stacktensor_like(other, ptrs[1])[m, n]
                old[m, n, 0] = hl.atomic_add(sums, [m, n], word)
                old[m, n, 1] = hl.atomic_cas(swaps, [m, n], word, replacement)
                hl.atomic_add(conditional, [m, n], torch.where(enabled[m, n], word, 0))

        for source_type, target_type in (
            (torch.uint8, torch.int32),
            (torch.uint32, torch.int64),
        ):
            high_bit = 1 << (torch.iinfo(source_type).bits - 1)
            words = (
                torch.arange(64, device=DEVICE, dtype=target_type).view(2, 32)
                + high_bit
            )
            raw = words.to(source_type)
            flipped = words ^ (2 * high_bit - 1)
            other = torch.where(words % 2 == 0, flipped, words ^ 3).to(source_type)
            ptrs = torch.tensor(
                [raw.data_ptr(), other.data_ptr()],
                device=raw.device,
                dtype=torch.uint64,
            )
            enabled = words % 3 != 0
            sums = torch.ones_like(words)
            swaps = words.clone()
            conditional = torch.zeros_like(words)
            old = words.new_empty((*words.shape, 2))
            update(raw, other, ptrs, enabled, sums, swaps, conditional, old)
            torch.testing.assert_close(sums, words + 1)
            torch.testing.assert_close(swaps, other.to(target_type))
            torch.testing.assert_close(conditional, torch.where(enabled, words, 0))
            torch.testing.assert_close(old[..., 0], torch.ones_like(words))
            torch.testing.assert_close(old[..., 1], words)

    @onlyBackends(["cute"])
    def test_unsigned_member_coordinates_for_load_and_atomic(self):
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def select(raw, ptrs, values, bins, selected, scalar_bins, scalar_value):
            for tile in hl.tile(raw.numel(), block_size=32):
                pos = hl.stacktensor_like(raw, ptrs[0])[tile]
                selected[tile] = hl.load(values, [pos])
                hl.atomic_add(bins, [pos], 1)
            hl.barrier()
            for i in hl.grid(1):
                pos = hl.stacktensor_like(raw, ptrs[0])[i]
                scalar_value[i] = hl.load(values, [pos])
                hl.atomic_add(scalar_bins, [pos], 1)

        raw = (torch.arange(256, device=DEVICE, dtype=torch.int32) * 37 + 252).to(
            torch.uint8
        )
        ptrs = torch.tensor([raw.data_ptr()], device=raw.device, dtype=torch.uint64)
        values = torch.arange(256, dtype=torch.int32, device=raw.device) * 3 - 17
        selected = torch.empty_like(values)
        bins = torch.zeros_like(values)
        scalar_bins = torch.zeros_like(values)
        scalar_value = values.new_full((1,), -73)
        select(raw, ptrs, values, bins, selected, scalar_bins, scalar_value)
        torch.testing.assert_close(selected, values[raw.long()])
        torch.testing.assert_close(bins, torch.ones_like(bins))
        torch.testing.assert_close(scalar_value, values[252:253])
        expected = torch.zeros_like(scalar_bins)
        expected[252] = 1
        torch.testing.assert_close(scalar_bins, expected)

    @onlyBackends(["cute"])
    def test_corrected_member_can_select_a_partial_contraction(self):
        @helion.kernel(static_shapes=True, autotune_effort="none", fast_math=False)
        def kernel(raw, ptrs, x, y, scale, steps, word, out, loop: hl.constexpr):
            for one in hl.grid(1):
                member = hl.stacktensor_like(raw, ptrs[0])
                word[one] = member[one].long()
            hl.barrier()
            for m, n in hl.tile([out.size(0), out.size(1)]):
                acc = hl.zeros([m, n], torch.float32)
                if word[0] == 252:
                    for k in hl.tile(x.size(1)):
                        operand = scale[0] * (1.0 - x[m, k]) * 2.0
                        if loop:
                            remaining = steps[0]
                            while remaining > 0:
                                acc = hl.dot(operand, y[k, n], acc=acc)
                                remaining -= 1
                        else:
                            acc = hl.dot(operand, y[k, n], acc=acc)
                out[m, n] = acc

        for width in (31, 32):
            x = torch.ones((16, width), device=DEVICE)
            y = x.T.contiguous()
            x[:, 0] = 1.0 - 2.0**-24
            y[0, :] = 2.0**-104
            scale = x.new_tensor([2.0**127])
            out = x.new_full((16, 18), -73.0)
            word = torch.full((3,), -73, dtype=torch.int64, device=DEVICE)
            expected = torch.full_like(out, -73.0)
            # The int32 trip count keeps this a runtime while. Reuse each
            # compiled configuration for the different launch-time values.
            raw = torch.empty(1, dtype=torch.uint8, device=DEVICE)
            ptrs = torch.tensor([raw.data_ptr()], dtype=torch.uint64, device=DEVICE)
            steps = torch.empty(1, dtype=torch.int32, device=DEVICE)
            for loop, launches in (
                (False, ((252, 1),)),
                (True, ((252, 1), (252, 0), (1, 1))),
            ):
                args = (raw, ptrs, x, y, scale, steps, word[1:2], out[:, 1:-1], loop)
                compiled = kernel.bind(args).compile_config(
                    helion.Config(block_sizes=[16, 16, 32], num_threads=[1, 1, 32])
                )
                for byte, trips in launches:
                    raw.fill_(byte)
                    steps.fill_(trips)
                    expected[:, 1:-1] = int(byte == 252 and trips == 1)
                    out.fill_(-73.0)
                    word.fill_(-73)
                    compiled(*args)
                    self.assertEqual(word.tolist(), [-73, byte, -73])
                    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @onlyBackends(["cute"])
    def test_private_member_index_read_can_select_a_partial_contraction(self):
        @helion.kernel(static_shapes=True, autotune_effort="none", fast_math=False)
        def kernel(raw, ptrs, flags, x, y, scale, out):
            word = torch.empty((), dtype=torch.int64, device=raw.device)
            for i in hl.grid(1):
                member = hl.stacktensor_like(raw, ptrs[0])
                word[()] = member[i].long()
            hl.barrier()
            for m, n in hl.tile([out.size(0), out.size(1)]):
                acc = hl.zeros([m, n], torch.float32)
                if hl.load(flags, [word]) == 1:
                    for k in hl.tile(x.size(1)):
                        operand = scale[0] * (1.0 - x[m, k]) * 2.0
                        acc = hl.dot(operand, y[k, n], acc=acc)
                out[m, n] = acc
            return word

        raw = torch.tensor([252], dtype=torch.uint8, device=DEVICE)
        ptrs = torch.tensor([raw.data_ptr()], dtype=torch.uint64, device=DEVICE)
        flags = torch.zeros(264, dtype=torch.int32, device=DEVICE)
        flags[4 + 252] = 1
        x = torch.ones((16, 31), device=DEVICE)
        y = x.T.contiguous()
        x[:, 0] = 1.0 - 2.0**-24
        y[0, :] = 2.0**-104
        scale = x.new_tensor([2.0**127])
        out = x.new_full((16, 18), -73.0)
        args = (raw, ptrs, flags[4:260], x, y, scale, out[:, 1:-1])
        compiled = kernel.bind(args).compile_config(
            helion.Config(block_sizes=[16, 16, 32], num_threads=[1, 1, 32])
        )
        for byte in (252, 1):
            raw.fill_(byte)
            self.assertEqual(compiled(*args).item(), byte)
            expected = torch.full_like(out, -73.0)
            expected[:, 1:-1] = int(byte == 252)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @onlyBackends(["cute"])
    def test_private_member_cast_preserves_independent_stack_and_factory(self):
        @helion.kernel(static_shapes=True, autotune_effort="none", fast_math=False)
        def kernel(
            raw, ptrs, low, upper, ordinary, x, y, scale, out, member: hl.constexpr
        ):
            wide = torch.empty_like(raw, dtype=torch.int64)
            stack = torch.empty_like(raw, dtype=torch.int64)
            factory = torch.empty_like(raw, dtype=torch.int64)
            for tile in hl.tile(raw.numel(), block_size=32):
                if member:
                    wide[tile] = hl.stacktensor_like(raw, ptrs[0])[tile]
                else:
                    wide[tile] = raw[tile].long()
            hl.barrier()
            for tile in hl.tile(low.numel(), block_size=32):
                left, _ = torch.unbind(torch.stack((low[tile], upper[tile])), dim=0)
                stack[tile] = (left + left).long()
                factory[tile] = hl.full([tile], ordinary[0], dtype=torch.int64)
            hl.barrier()
            for m, n in hl.tile([x.size(0), y.size(1)], block_size=[16, 16]):
                acc = hl.zeros([m, n], torch.float32)
                if stack[0] == 200:
                    for k in hl.tile(x.size(1), block_size=32):
                        operand = scale[0] * (1.0 - x[m, k]) * 2.0
                        acc = hl.dot(operand, y[k, n], acc=acc)
                out[m, n] = acc
            return wide, stack, factory

        raw = torch.full((32,), 252, dtype=torch.uint8, device=DEVICE)
        ptrs = torch.tensor([raw.data_ptr()], dtype=torch.uint64, device=DEVICE)
        low = torch.full_like(raw, 100, dtype=torch.int8)
        low[1::2] = -100
        upper = torch.full_like(raw, 1222, dtype=torch.int16)
        ordinary = torch.full_like(raw[:1], 250)
        x = torch.ones(16, 31, device=DEVICE)
        y = x.T.contiguous()
        x[:, 0] = 1.0 - 2.0**-24
        y[0, :] = 2.0**-104
        scale = x.new_tensor([2.0**127])
        out = x.new_full((16, 18), -73.0)
        expected = torch.full_like(out, -73.0)
        expected[:, 1:-1] = 1.0
        for member in (False, True):
            out.fill_(-73.0)
            wide, stack, factory = kernel(
                raw, ptrs, low, upper, ordinary, x, y, scale, out[:, 1:-1], member
            )
            torch.testing.assert_close(wide, raw.long())
            torch.testing.assert_close(stack, 2 * low.long())
            torch.testing.assert_close(factory, torch.full_like(factory, 250))
            torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @onlyBackends(["cute"])
    def test_a_promoted_signed_half_bounds_negative_store_coordinates(self):
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def kernel(low, high, target):
            for tile in hl.tile(low.numel(), block_size=32):
                left, _ = torch.unbind(torch.stack((low[tile], high[tile])))
                pos = (left + left).long()
                hl.store(target, [pos], 1, extra_mask=tile.index < low.numel())

        for size in (31, 32):
            # A negative promoted coordinate and its former int8 wrap both
            # stay backed. Include the partial and full static tile paths.
            low = torch.arange(-112, -112 + size, dtype=torch.int8, device=DEVICE)
            high = torch.full_like(low, 3, dtype=torch.int16)
            backing = torch.full((640,), -73, dtype=torch.int32, device=DEVICE)
            kernel(low, high, backing[272:368])
            torch.testing.assert_close(backing, torch.full_like(backing, -73))

    @onlyBackends(["cute"])
    def test_an_unbound_integer_half_uses_the_stacks_floating_dtype(self):
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def kernel(narrow, other, out):
            for t in hl.tile(narrow.numel(), block_size=32):
                left, right = torch.unbind(torch.stack((narrow[t], other[t])))
                out[t, 0] = left + left
                out[t, 1] = right

        for integer, floating, words in (
            (torch.int8, torch.float32, [100, -100]),
            (torch.int16, torch.bfloat16, [18000, -18000]),
            (torch.uint64, torch.float64, [2**64 - 1, 2**63 + 4095]),
        ):
            narrow = torch.tensor(words * 16, dtype=integer, device=DEVICE)
            other = torch.full((32,), 3.5, dtype=floating, device=DEVICE)
            out = torch.full((34, 2), -73, dtype=floating, device=DEVICE)
            kernel(narrow, other, out[1:-1])
            left, right = torch.stack((narrow, other)).unbind()
            expected = torch.full_like(out, -73)
            expected[1:-1] = torch.stack((left + left, right), dim=-1)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @onlyBackends(["cute"])
    def test_restack_of_a_promoted_integer_half_preserves_its_consumers(self):
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def kernel(low, upper, third, out, doubled: hl.constexpr):
            for tile in hl.tile(low.numel(), block_size=32):
                left, _ = torch.unbind(torch.stack((low[tile], upper[tile])))
                part = left + left if doubled else left
                out[:, tile] = torch.stack((part, third[tile]))

        for dtype, common, words, third_words in (
            (torch.int8, torch.int16, [100, -100], [13, -8]),
            (
                torch.uint64,
                torch.float64,
                [2**64 - 1, 2**63 + 4095],
                [2**64 - 15, 2**63 + 31],
            ),
        ):
            low = torch.tensor(words * 16, device=DEVICE, dtype=dtype)
            upper = torch.full((32,), 115, device=DEVICE, dtype=common)
            third = torch.tensor(third_words * 16, device=DEVICE, dtype=dtype)
            for doubled in (False, True):
                out = torch.full((2, 34), -73, device=DEVICE, dtype=common)
                kernel(low, upper, third, out[:, 1:-1], doubled)
                left, _ = torch.stack((low, upper)).unbind()
                expected = torch.full_like(out, -73)
                expected[:, 1:-1] = torch.stack(
                    (left + left if doubled else left, third)
                )
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @onlyBackends(["cute"])
    def test_mixed_member_unbind_passes_numeric_high_bits_to_its_consumers(self):
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def kernel(x, ptrs, signed, out):
            for tile in hl.tile(x.numel(), block_size=8):
                word = hl.stacktensor_like(x, ptrs[0])[tile]
                left, right = torch.unbind(torch.stack((word, signed[tile])))
                out[:, tile] = torch.stack((~left, right))

        x = torch.tensor(
            [252, 0, 131, 127, 64, 255, 128, 1], dtype=torch.uint8, device=DEVICE
        )
        signed = torch.arange(-4, 4, dtype=torch.int8, device=DEVICE)
        ptrs = torch.tensor([x.data_ptr()], device=DEVICE, dtype=torch.uint64)
        output = torch.full((2, 10), -777, device=DEVICE, dtype=torch.int16)
        expected = output.clone()
        left, right = torch.unbind(torch.stack((x, signed)))
        expected[:, 1:-1] = torch.stack((~left, right))
        kernel(x, ptrs, signed, output[:, 1:-1])
        torch.testing.assert_close(output, expected, rtol=0, atol=0)

    @onlyBackends(["cute"])
    def test_packed_fp4_member_bytes(self):
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def kernel(raw, ptrs, copied):
            for tile in hl.tile(raw.numel(), block_size=32):
                copied[tile] = hl.stacktensor_like(raw, ptrs[0])[tile]

        bits = torch.arange(256, device=DEVICE).to(torch.uint8)
        raw = bits.view(torch.float4_e2m1fn_x2)
        ptrs = torch.tensor([raw.data_ptr()], device=DEVICE, dtype=torch.uint64)
        copy = torch.full((258,), 165, dtype=torch.uint8, device=DEVICE)
        kernel(raw, ptrs, copy[1:-1].view(raw.dtype))
        expected = torch.full_like(copy, 165)
        expected[1:-1] = bits
        torch.testing.assert_close(copy, expected, rtol=0, atol=0)

    @onlyBackends(["cute"])
    @skipIfCudaCapabilityLessThan(
        (10, 0), reason="FP4 conversion instructions require Blackwell"
    )
    def test_packed_fp4_member_bytes_and_both_nibbles(self):
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def kernel(raw, ptrs, copied, lo, hi):
            for tile in hl.tile(raw.numel(), block_size=32):
                word = hl.stacktensor_like(raw, ptrs[0])[tile]
                copied[tile] = word
                first, second = hl.float4_e2m1fn_x2_to_float32(word)
                lo[tile] = first
                hi[tile] = second

        bits = torch.arange(256, device=DEVICE).to(torch.uint8)
        raw = bits.view(torch.float4_e2m1fn_x2)
        ptrs = torch.tensor([raw.data_ptr()], device=DEVICE, dtype=torch.uint64)
        table = torch.tensor(
            [
                0.0,
                0.5,
                1.0,
                1.5,
                2.0,
                3.0,
                4.0,
                6.0,
                -0.0,
                -0.5,
                -1.0,
                -1.5,
                -2.0,
                -3.0,
                -4.0,
                -6.0,
            ],
            device=DEVICE,
        )
        copy = torch.full((258,), 165, dtype=torch.uint8, device=DEVICE)
        lo = torch.full((258,), -73.0, device=DEVICE)
        hi = torch.full_like(lo, -73.0)
        kernel(raw, ptrs, copy[1:-1].view(raw.dtype), lo[1:-1], hi[1:-1])
        expected = torch.full_like(copy, 165)
        expected[1:-1] = bits
        torch.testing.assert_close(copy, expected, rtol=0, atol=0)
        for result, indices in ((lo, bits & 15), (hi, bits >> 4)):
            float_expected = torch.full_like(lo, -73.0)
            float_expected[1:-1] = table[indices.long()]
            torch.testing.assert_close(
                result.view(torch.int32),
                float_expected.view(torch.int32),
                rtol=0,
                atol=0,
            )

    @onlyBackends(["cute"])
    def test_ordered_numeric_uses_of_two_unsigned_words(self):
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def arithmetic(x, y, xp, yp, zero, out):
            for tile in hl.tile(x.numel(), block_size=8):
                left = hl.stacktensor_like(x, xp[0])
                right = hl.stacktensor_like(y, yp[0])
                a = left[tile]
                b = right[tile]
                out[tile, 0] = (a > b).long()
                out[tile, 1] = (a // b).long()
                out[tile, 2] = (a >> b).long()
                out[tile, 3] = hl.full([tile], left[0], torch.int64)
                out[tile, 4] = torch.fmax(a, zero[tile]).long()
                out[tile, 5] = torch.fmin(a, zero[tile]).long()
                out[tile, 6] = hl.reduce(torch.maximum, a, dim=0, other=0).long()
                out[tile, 7] = (a == 4_294_967_292).long()
                out[tile, 8] = torch.fmod(a, b).long()
                out[tile, 9] = (a % b).long()
                out[tile, 10] = torch.sign(a).long()
                out[tile, 11] = torch.ops.prims.gt.default(a, b).long()
                out[tile, 12] = (a == 4_294_967_297).long()
                out[tile, 13] = torch.fmod(a, 4_294_967_299).long()
            return out

        zero = torch.zeros(8, device=DEVICE)
        for dtype in (torch.uint8, torch.uint32):
            with self.subTest(dtype=dtype):
                x = torch.tensor(
                    [4_294_967_292, 1, 131, 127, 24, 245, 249, 253],
                    device=DEVICE,
                    dtype=torch.int64,
                ).to(dtype)
                y = torch.tensor([3, 5, 3, 7, 5, 7, 3, 7], device=DEVICE).to(dtype)
                xp = torch.tensor([x.data_ptr()], device=DEVICE, dtype=torch.uint64)
                yp = torch.tensor([y.data_ptr()], device=DEVICE, dtype=torch.uint64)
                a, b = x.long(), y.long()
                # Widen before applying the torch oracle: CUDA does not
                # implement every uint32 binary operation directly.
                expected = torch.stack(
                    (
                        a > b,
                        a // b,
                        a >> b,
                        a[0].expand_as(a),
                        torch.fmax(a.float(), zero).long(),
                        torch.fmin(a.float(), zero).long(),
                        a.amax().expand_as(a),
                        x == 4_294_967_292,
                        torch.fmod(a, b),
                        a % b,
                        torch.sign(a),
                        a > b,
                        x == 4_294_967_297,
                        torch.fmod(a, 3),
                    ),
                    dim=1,
                )
                out = torch.empty_like(expected)
                _, result = code_and_output(arithmetic, (x, y, xp, yp, zero, out))
                torch.testing.assert_close(result, expected, rtol=0, atol=0)

    @onlyBackends(["cute"])
    def test_unsigned_quotient_keeps_its_carrier_at_a_raw_join(self):
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def joined(x, ptr, y, yp, out, raw: hl.constexpr):
            for tile in hl.tile(x.numel(), block_size=8):
                a = hl.stacktensor_like(x, ptr[0])[tile]
                b = hl.stacktensor_like(y, yp[0])[tile]
                if raw:
                    other = a
                else:
                    other = x[tile]
                out[tile, :] = hl.join(a // b, other).long()
            return out

        x = torch.tensor(
            [252, 1, 131, 127, 24, 245, 249, 253], device=DEVICE, dtype=torch.uint8
        )
        y = torch.tensor([1, 2, 3, 4] * 2, device=DEVICE, dtype=torch.uint8)
        xp = torch.tensor([x.data_ptr()], device=DEVICE, dtype=torch.uint64)
        yp = torch.tensor([y.data_ptr()], device=DEVICE, dtype=torch.uint64)
        backing = torch.full((10, 2), -37, device=DEVICE, dtype=torch.int64)
        expected = torch.stack((x.long() // y.long(), x.long()), -1)
        args = (x, xp, y, yp, backing[:8])
        _, result = code_and_output(joined, (*args, True))
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        self.assertTrue(torch.all(backing[8:] == -37))
        backing.fill_(-37)
        with self.assertRaisesRegex(Exception, "TYPE_UNSTABLE_JOIN"):
            code_and_output(joined, (*args, False))
        self.assertTrue(torch.all(backing == -37))

    @onlyBackends(["cute"])
    def test_unsigned_member_and_lane_loop_use_the_reduction_producer(self):
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def row_max(rows, ptr):
            out = torch.empty(
                (rows.size(0), rows.size(1) // 64),
                device=rows.device,
                dtype=torch.int64,
            )
            for m, n in hl.tile([rows.size(0), rows.size(1)]):
                maximum = rows[m, n].amax(1).long()
                bank = hl.stacktensor_like(rows, ptr[0])
                out[m, n.begin // 64] = maximum + bank[m, 0].long()
            return out

        rows = (
            (torch.arange(8 * 128, device=DEVICE) * 17 % 256)
            .to(torch.uint8)
            .reshape(8, 128)
        )
        ptr = torch.tensor([rows.data_ptr()], device=DEVICE, dtype=torch.uint64)
        _, result = code_and_output(
            row_max, (rows, ptr), block_sizes=[4, 64], num_threads=[0, 16]
        )
        expected = rows.long().view(8, 2, 64).amax(-1) + rows[:, :1].long()
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    @onlyBackends(["cute"])
    def test_unsigned_matmul_argreduce_materializes_the_native_operand(self):
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def matrix_argmax(a, b, word, ptr, out):
            for rows, cols in hl.tile([a.shape[0], b.shape[1]]):
                acc = hl.dot(a[rows, :], b[:, cols])
                bank = hl.stacktensor_like(word, ptr[0])
                values = (acc + bank[0].float()).to(torch.uint8)
                out[rows, cols.begin // 128] = values.argmax(1)
            return out

        a = torch.ones((2, 16), device=DEVICE)
        b = torch.zeros((16, 128), device=DEVICE)
        b[0] = torch.arange(128, device=DEVICE)
        word = torch.tensor([128], device=DEVICE, dtype=torch.uint8)
        ptr = torch.tensor([word.data_ptr()], device=DEVICE, dtype=torch.uint64)
        expected = (a @ b + 128).to(torch.uint8).long().argmax(1)[:, None]
        source, actual = code_and_output(
            matrix_argmax,
            (a, b, word, ptr, torch.empty_like(expected)),
            block_sizes=[2, 128],
            num_threads=[0, 32],
        )
        self.assertRegex(source, r"argreduce_smem\[.*\] = cutlass\.Uint8\(")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_stack_load_unsigned_values_widen_before_arithmetic(self):
        @helion.kernel
        def widen(example: torch.Tensor, ptrs: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(example, dtype=torch.int64)
            for tile in hl.tile(example.size(0), block_size=8):
                member = hl.stacktensor_like(example, ptrs[0])
                out[tile] = member[tile].to(torch.int64)
            return out

        for dtype, bits in ((torch.uint8, 8), (torch.uint32, 32)):
            with self.subTest(dtype=dtype):
                high = 1 << (bits - 1)
                expected = torch.tensor(
                    [0, 1, high - 1, high, high + 1, 5, high * 2 - 1, 7],
                    device=DEVICE,
                    dtype=torch.int64,
                )
                values = expected.to(dtype)
                ptrs = torch.tensor(
                    [values.data_ptr()], device=DEVICE, dtype=torch.uint64
                )
                _, actual = code_and_output(widen, (values, ptrs))
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    @onlyBackends(["cute"])
    def test_proven_stack_load_bounds_keep_an_unsigned_value(self):
        @helion.kernel(static_shapes=True)
        def repeat_first(example: torch.Tensor, ptrs: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(example, dtype=torch.int64)
            for tile in hl.tile(example.size(0)):
                member = hl.stacktensor_like(example, ptrs[0])
                index = hl.full([tile], 0, torch.int32)
                out[tile] = member[index].to(torch.int64)
            return out

        values = torch.tensor(
            [252, 1, 131, 127, 24, 245, 249, 253], device=DEVICE, dtype=torch.uint8
        )
        ptrs = torch.tensor([values.data_ptr()], device=DEVICE, dtype=torch.uint64)
        _, result = code_and_output(
            repeat_first, (values, ptrs), block_sizes=[8], cute_proven_bounds=True
        )
        torch.testing.assert_close(result, values[0].long().expand_as(result))

    @onlyBackends(["cute"])
    def test_runtime_unsigned_member_mask_keeps_its_existing_join(self):
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def masked(member, ptr, flags, output):
            for tile in hl.tile(member.size(0), block_size=8):
                bank = hl.stacktensor_like(member, ptr[0])
                word = hl.load(bank, [tile], extra_mask=flags[tile])
                output[tile] = word.to(torch.int64)

        member = torch.arange(248, 256, dtype=torch.uint8, device=DEVICE)
        ptr = torch.tensor([member.data_ptr()], dtype=torch.uint64, device=DEVICE)
        flags = torch.tensor([True, False] * 4, device=DEVICE)
        output = torch.full((10,), -37, dtype=torch.int64, device=DEVICE)
        with self.assertRaisesRegex(Exception, "TYPE_UNSTABLE_JOIN") as raised:
            code_and_output(masked, (member, ptr, flags, output[:8]))
        self.assertIn("Int8", str(raised.exception))
        self.assertIn("Uint8", str(raised.exception))
        torch.testing.assert_close(output, torch.full_like(output, -37))

    @onlyBackends(["cute"])
    def test_raw_member_selects_keep_their_carrier_but_numeric_uses_are_unsigned(self):
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def observe(example, ptr, other, out, kind: hl.constexpr):
            for tile in hl.tile(example.numel(), block_size=8):
                bank = hl.stacktensor_like(example, ptr[0])
                word = bank[tile]
                if kind == "raw-pair":
                    out[tile, :] = hl.join(word, word).long()
                elif kind == "mixed-pair":
                    out[tile, :] = hl.join(word, other[tile]).long()
                elif kind == "where":
                    out[tile, 0] = torch.where(
                        tile.index % 2 == 0, word, other[tile]
                    ).long()
                elif kind == "sum":
                    out[tile, 0] = word.sum()
                elif kind == "maximum":
                    out[tile, 0] = word.amax().long()
                else:
                    out[tile, 0] = word.argmax()
            return out

        words = torch.tensor(
            [252, 1, 131, 127, 24, 245, 249, 253], device=DEVICE, dtype=torch.uint8
        )
        ordinary = torch.tensor(
            [5, 132, 160, 11, 2, 132, 3, 245], device=DEVICE, dtype=torch.uint8
        )
        ptr = torch.tensor([words.data_ptr()], device=DEVICE, dtype=torch.uint64)
        for kind in ("raw-pair", "mixed-pair", "where", "sum", "maximum", "argmax"):
            other = ordinary.to(torch.int8) if kind == "where" else ordinary
            backing = torch.full((9, 2), -917, device=DEVICE, dtype=torch.int64)
            if kind == "mixed-pair":
                with self.assertRaisesRegex(Exception, "TYPE_UNSTABLE_JOIN") as error:
                    code_and_output(observe, (words, ptr, other, backing[:8], kind))
                self.assertIn("Int8", str(error.exception))
                self.assertIn("Uint8", str(error.exception))
                torch.testing.assert_close(backing, torch.full_like(backing, -917))
                continue
            code_and_output(observe, (words, ptr, other, backing[:8], kind))
            correct = torch.full_like(backing, -917)
            if kind == "raw-pair":
                correct[:8] = torch.stack((words, words), -1)
            elif kind == "where":
                correct[:8, 0] = torch.where(
                    torch.arange(8, device=DEVICE) % 2 == 0, words, other
                )
            elif kind == "sum":
                correct[:8, 0] = words.sum()
            elif kind == "maximum":
                correct[:8, 0] = words.amax()
            else:
                correct[:8, 0] = words.argmax()
            torch.testing.assert_close(backing, correct)

    @pytest.mark.cpu_only
    def test_dev_ptrs_of_another_dtype_are_refused_by_name(self):
        """The pointers of a stack tensor are uint64, and the error for
        another dtype names that dtype and the one that it got."""

        @helion.kernel(autotune_effort="none")
        def load_rows(template: torch.Tensor, pointers: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(template)
            for tile in hl.tile(template.size(0)):
                out[tile] = hl.stacktensor_like(template, pointers[0])[tile]
            return out

        template = torch.empty(64)
        with cpu_render_target():
            for dtype in (torch.int64, torch.float64):
                with (
                    self.subTest(dtype=dtype),
                    self.assertRaisesRegex(
                        helion.exc.StackTensorDevPtrDtype,
                        rf"dev_ptr tensor of dtype uint64\. Got: {dtype}",
                    ),
                ):
                    load_rows.bind((template, torch.zeros(1, dtype=dtype)))
            load_rows.bind((template, torch.zeros(1, dtype=torch.uint64)))

    def test_stack_load_across_explicit_barrier(self):
        @helion.kernel
        def stack_load_kernel(
            dev_ptrs: torch.Tensor,
            example_tensor: torch.Tensor,
        ) -> torch.Tensor:
            m = hl.specialize(dev_ptrs.size(0))
            n = example_tensor.size(0)
            tmp = torch.empty(
                [m, n], dtype=example_tensor.dtype, device=dev_ptrs.device
            )
            out = torch.empty_like(tmp)

            for tile in hl.tile(n):
                tensors = hl.stacktensor_like(example_tensor, dev_ptrs[:])
                tmp[:, tile] = tensors[tile]
            hl.barrier()
            for tile in hl.tile(n):
                out[:, tile] = tmp[:, tile] + 1
            return out

        tensor_list = [
            torch.randn(4, device=DEVICE, dtype=torch.bfloat16) for _ in range(4)
        ]
        tensor_ptrs = torch.as_tensor(
            [tensor.data_ptr() for tensor in tensor_list],
            device=DEVICE,
            dtype=torch.uint64,
        )
        _code, result = code_and_output(
            stack_load_kernel,
            (tensor_ptrs, tensor_list[0]),
            block_sizes=[4, 4],
            pid_type="persistent_blocked",
        )

        torch.testing.assert_close(result, torch.stack(tensor_list) + 1)

    def test_stack_load_grid(self):
        @helion.kernel
        def stack_load_kernel(
            dev_ptrs: torch.Tensor,
            example_tensor: torch.Tensor,
        ) -> torch.Tensor:
            M = hl.specialize(dev_ptrs.size(0))
            N = example_tensor.size(0)
            out = torch.empty(M, N, dtype=torch.bfloat16, device=dev_ptrs.device)

            for i in hl.grid(N):
                ptr_tile = dev_ptrs[:]
                tensors = hl.stacktensor_like(example_tensor, ptr_tile)
                out[:, i] = tensors[i]
            return out

        tensor_list = [
            torch.randn(4, device=DEVICE, dtype=torch.bfloat16) for _ in range(4)
        ]
        tensor_ptrs = torch.as_tensor(
            [p.data_ptr() for p in tensor_list], device=DEVICE, dtype=torch.uint64
        )
        code, result = code_and_output(stack_load_kernel, (tensor_ptrs, tensor_list[0]))
        torch.testing.assert_close(result, torch.stack(tensor_list))

    def test_stack_load_2d_tensors(self):
        @helion.kernel
        def stack_load_kernel(
            dev_ptrs: torch.Tensor,
            example_tensor: torch.Tensor,
        ) -> torch.Tensor:
            M = dev_ptrs.size(0)
            N1, N2 = example_tensor.size()
            out = torch.empty(M, N1, N2, dtype=torch.bfloat16, device=dev_ptrs.device)

            for tile1, tile2 in hl.tile([N1, N2]):
                ptr_tile = dev_ptrs[:]
                tensors = hl.stacktensor_like(example_tensor, ptr_tile)
                out[:, tile1, tile2] = tensors[tile1, tile2]
            return out

        tensor_list = [
            torch.randn(4, 4, device=DEVICE, dtype=torch.bfloat16) for _ in range(8)
        ]
        tensor_ptrs = torch.as_tensor(
            [p.data_ptr() for p in tensor_list], device=DEVICE, dtype=torch.uint64
        )

        code, result = code_and_output(
            stack_load_kernel, (tensor_ptrs, tensor_list[0]), block_size=[4, 4]
        )
        torch.testing.assert_close(result, torch.stack(tensor_list))

    @onlyBackends(["cute"])
    def test_table_gather_sharing_the_column_block_writes_the_full_destination(self):
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def kernel(order, example, pointers, row, out):
            for _ in hl.grid(1):
                q = order[:]
                bank = hl.stacktensor_like(example, pointers[:, :])
                out[:, :, q] = bank[row, q]

        order = torch.tensor([2, 0, 3, 1], dtype=torch.int32, device=DEVICE)
        members = [
            torch.arange(8, dtype=torch.int32, device=DEVICE).view(2, 4) + 100 * i
            for i in range(8)
        ]
        pointers = torch.tensor(
            [x.data_ptr() for x in members], dtype=torch.uint64, device=DEVICE
        ).view(2, 4)
        row = torch.tensor(1, dtype=torch.int32, device=DEVICE)
        backing = torch.full((2, 4, 6), -73, dtype=torch.int32, device=DEVICE)
        kernel(order, members[0], pointers, row, backing[:, :, 1:-1])
        expected = torch.full_like(backing, -73)
        expected[:, :, 1:-1] = torch.stack([x[1] for x in members]).view(2, 4, 4)
        torch.testing.assert_close(backing, expected, rtol=0, atol=0)

    @onlyBackends(["cute"])
    def test_table_column_masks_preserve_expanded_rows_and_computed_values(self):
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def kernel(
            raw,
            source,
            example,
            table,
            disabled,
            active,
            codes,
            out,
            mode: hl.constexpr,
        ):
            for tile in hl.tile(raw.numel(), block_size=32):
                word = hl.stacktensor_like(raw, source[0])[tile]
                pos = (word.long() > 127).int() + 1
                bank = hl.stacktensor_like(example, table[:, :])
                if mode == "row":
                    mask = active[:, None, None].expand(-1, disabled.size(1), -1)
                elif mode == "numeric":
                    mask = (codes[0, :, None] * 3 % 5) < 3
                elif mode == "folded":
                    signed = codes[0, :, None].long() - 2
                    signed = ((signed + 2**31) & 0xFFFFFFFF) - 2**31
                    mask = torch.where(signed < 0, -signed - 1, signed) < 1
                elif mode == "fp8":
                    mask = codes[0, :, None].float() < 0.0
                elif mode == "indexed":
                    indices = (
                        hl.load(
                            codes,
                            [1, slice(None), None],
                            extra_mask=~disabled[0, :, None],
                        )
                        % 2
                    )
                    mask = ~hl.load(disabled, [0, indices])
                elif mode == "ramp":
                    mask = hl.full([disabled.size(1), 1], False, dtype=torch.bool) | (
                        hl.arange(disabled.size(1))[:, None] == 0
                    )
                else:
                    original = disabled[0, :, None]
                    disabled[0, :] = False
                    mask = (~original) & (codes[0, :, None] >= 3)
                out[:, :, tile] = hl.load(bank, [pos], extra_mask=mask)

        raw = torch.full((32,), 252, dtype=torch.uint8, device=DEVICE)
        source = torch.tensor([raw.data_ptr()], dtype=torch.uint64, device=DEVICE)
        members = [
            torch.tensor([0, 0, 9 + i, 0], dtype=torch.int32, device=DEVICE)
            for i in range(4)
        ]
        pointers = torch.tensor(
            [x.data_ptr() for x in members], dtype=torch.uint64, device=DEVICE
        ).view(2, 2)
        active = torch.tensor([True, False], device=DEVICE)
        codes = torch.tensor([[4, 1], [7, 1]], dtype=torch.int32, device=DEVICE)
        values = torch.stack(members).view(2, 2, 4)[:, :, 2]
        for mode in ("row", "numeric", "folded", "snapshot", "indexed", "ramp", "fp8"):
            disabled = torch.tensor([[False, True], [True, False]], device=DEVICE)
            backing = torch.full((2, 2, 34), -73, dtype=torch.int32, device=DEVICE)
            input_codes = codes
            if mode == "fp8":
                input_codes = torch.tensor(
                    [[1.0, -2.0], [3.0, -4.0]], device=DEVICE
                ).to(torch.float8_e4m3fn)
                mask = input_codes[:1].float() < 0.0
            elif mode == "row":
                mask = active[:, None]
            elif mode == "numeric":
                mask = (codes[:1] * 3 % 5) < 3
            elif mode == "folded":
                signed = codes[:1] - 2
                mask = torch.where(signed < 0, -signed - 1, signed) < 1
            elif mode == "indexed":
                indices = torch.where(~disabled[0], codes[1], 0).long() % 2
                mask = ~disabled[:1].index_select(1, indices)
            elif mode == "ramp":
                mask = (torch.arange(2, device=DEVICE) == 0)[None, :]
            else:
                mask = (~disabled[:1]) & (codes[:1] >= 3)
            expected = torch.full_like(backing, -73)
            expected[:, :, 1:-1] = torch.where(mask, values, 0)[:, :, None]
            kernel(
                raw,
                source,
                members[0],
                pointers,
                disabled,
                active,
                input_codes,
                backing[:, :, 1:-1],
                mode,
            )
            torch.testing.assert_close(backing, expected, rtol=0, atol=0)

    @onlyBackends(["cute"])
    def test_table_mask_grid_coordinate_and_uniform_gather_indices(self):
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def kernel(raw, source, example, ptrs, flags, out, uniform: hl.constexpr):
            for grid in hl.grid(flags.size(0)):
                for tile in hl.tile(raw.numel(), block_size=32):
                    word = hl.stacktensor_like(raw, source[0])[tile]
                    pos = (word.long() > 127).int() + 1
                    table = hl.stacktensor_like(example, ptrs[:, :])
                    if uniform:
                        zero = hl.full([2, 1], 0, torch.int32)
                        keep = hl.load(
                            flags,
                            [grid, 0, zero],
                            extra_mask=hl.arange(2)[:, None] == 0,
                        )
                    else:
                        keep = flags[grid, :, :, None]
                    out[:, :, grid, tile] = hl.load(table, [pos], extra_mask=keep)

        raw = torch.full((32,), 252, device=DEVICE, dtype=torch.uint8)
        source = torch.tensor([raw.data_ptr()], device=DEVICE, dtype=torch.uint64)
        members = [
            torch.tensor([0, 20 + i, 40 + i, 0], device=DEVICE, dtype=torch.int32)
            for i in range(4)
        ]
        ptrs = torch.tensor(
            [v.data_ptr() for v in members], device=DEVICE, dtype=torch.uint64
        ).view(2, 2)
        flags = torch.tensor(
            [
                [[True, False], [True, True]],
                [[False, True], [False, False]],
                [[True, True], [False, True]],
            ],
            device=DEVICE,
        )
        values = torch.stack(members).view(2, 2, 4)[:, :, 2]
        for uniform in (False, True):
            out = torch.full((2, 2, 3, 34), -73, device=DEVICE, dtype=torch.int32)
            keep = (
                flags[:, 0, 0][:, None, None] & (torch.arange(2, device=DEVICE) == 0)
                if uniform
                else flags
            )
            expected = torch.full_like(out, -73)
            expected[:, :, :, 1:-1] = torch.where(keep, values, 0).permute(1, 2, 0)[
                :, :, :, None
            ]
            kernel(raw, source, members[0], ptrs, flags, out[:, :, :, 1:-1], uniform)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @onlyBackends(["cute"])
    def test_table_column_mask_exchanges_the_transposed_tile(self):
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def kernel(
            raw,
            source,
            example,
            ptrs,
            values,
            enabled,
            order,
            observed,
            out,
            operation: hl.constexpr,
        ):
            for x, y in hl.tile([values.size(1), values.size(2)], block_size=[4, 4]):
                observed[x, y] = hl.stacktensor_like(raw, source[0])[0].long()
                bank = hl.stacktensor_like(example, ptrs[:, :])
                tile = values[:, x, y]
                transposed = tile.permute(0, 2, 1)
                if operation == "varying_load":
                    keep = (
                        hl.load(
                            values,
                            [slice(None), x, y],
                            extra_mask=enabled[:, x, y].permute(0, 2, 1),
                        )
                        > 0
                    )
                elif operation == "invariant_load":
                    keep = (
                        hl.load(values, [order[:], x, y], extra_mask=enabled[0, x, y].T)
                        > 0
                    )
                elif operation == "where":
                    keep = torch.where(enabled[:, x, y], tile, transposed) > 0
                else:
                    keep = tile > transposed
                out[:, :, x, y] = hl.load(bank, [x, y], extra_mask=keep)

        raw = torch.tensor([252], dtype=torch.uint8, device=DEVICE)
        source = torch.tensor([raw.data_ptr()], dtype=torch.uint64, device=DEVICE)
        values = (
            torch.arange(32, device=DEVICE, dtype=torch.int32) * 7 % 23 - 11
        ).view(2, 4, 4)
        enabled = values % 3 == 0
        members = [
            (torch.arange(16, device=DEVICE, dtype=torch.int32) + 100 * i + 1).view(
                4, 4
            )
            for i in range(4)
        ]
        ptrs = torch.tensor(
            [v.data_ptr() for v in members], device=DEVICE, dtype=torch.uint64
        ).view(2, 2)
        model = torch.stack(members).view(2, 2, 4, 4)
        order = torch.tensor([1, 0], dtype=torch.int32, device=DEVICE)
        for operation in ("comparison", "where", "varying_load", "invariant_load"):
            observed = torch.full((4, 6), -73, device=DEVICE, dtype=torch.int64)
            out = torch.full((2, 2, 4, 6), -73, device=DEVICE, dtype=torch.int32)
            transpose = values.permute(0, 2, 1)
            if operation == "varying_load":
                keep = enabled.permute(0, 2, 1) & (values > 0)
            elif operation == "invariant_load":
                keep = enabled[0].T & (values.index_select(0, order.long()) > 0)
            elif operation == "where":
                keep = torch.where(enabled, values, transpose) > 0
            else:
                keep = values > transpose
            expected = torch.full_like(out, -73)
            expected[:, :, :, 1:-1] = torch.where(keep, model, 0)
            kernel(
                raw,
                source,
                members[0],
                ptrs,
                values,
                enabled,
                order,
                observed[:, 1:-1],
                out[:, :, :, 1:-1],
                operation,
            )
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            word = torch.full_like(observed, -73)
            word[:, 1:-1] = 252
            torch.testing.assert_close(observed, word, rtol=0, atol=0)

    @onlyBackends(["cute"])
    def test_two_dimensional_table_copy_replays_unsigned_member_indices(self):
        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def copy(indices, index_ptr, example, pointers, row, out, kind: hl.constexpr):
            for tile in hl.tile(indices.numel(), block_size=32):
                pos = hl.stacktensor_like(indices, index_ptr[0])[tile]
                rows = hl.stacktensor_like(example, pointers[:, :])
                if kind == "widen":
                    out[:, :, tile] = rows[(pos.long() > 127).long() + 127]
                elif kind == "row":
                    out[:, :, tile] = rows[row, pos]
                else:
                    out[:, :, tile] = rows[pos]

        positions = (
            torch.arange(32, dtype=torch.int32, device=DEVICE) * 17 + 4
        ) % 128 + 128
        indices = positions.to(torch.uint8)
        index_ptr = torch.tensor(
            [indices.data_ptr()], dtype=torch.uint64, device=indices.device
        )
        for width, kind in ((256, "row"), (160, "raw"), (128, "widen"), (1, "raw")):
            shape = (2, width) if kind == "row" else (width,)
            members = [
                torch.arange(
                    2 * width if kind == "row" else width,
                    dtype=torch.int32,
                    device=indices.device,
                ).reshape(shape)
                + row * 1024
                for row in range(6)
            ]
            pointers = torch.tensor(
                [member.data_ptr() for member in members],
                dtype=torch.uint64,
                device=indices.device,
            ).view(2, 3)
            backing = members[0].new_full((2, 3, 34), -73)
            row = positions.new_tensor(1)
            copy(
                indices, index_ptr, members[0], pointers, row, backing[:, :, 1:-1], kind
            )
            source = torch.stack([m[1] if kind == "row" else m for m in members]).view(
                2, 3, width
            )
            pos = (
                (positions > 127).long() + 127 if kind == "widen" else positions.long()
            )
            expected = torch.full_like(backing, -73)
            if width == 1:
                expected[:, :, 1:-1] = source.expand(2, 3, positions.numel())
            else:
                gathered = source.index_select(2, pos.clamp_max(width - 1))
                expected[:, :, 1:-1] = torch.where(pos < width, gathered, 0)
            torch.testing.assert_close(backing, expected)

    @onlyBackends(["cute"])
    def test_table_copy_keeps_each_columns_mask_and_original_position(self):
        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def copy(raw, word_ptr, example, pointers, enabled, advance, seen, out):
            for tile in hl.tile(raw.numel(), block_size=32):
                word = hl.stacktensor_like(raw, word_ptr[0])[tile]
                position = (word.long() > 127).int() + 1
                rows = hl.stacktensor_like(example, pointers[:, :])
                saved = hl.load(rows, [position], extra_mask=enabled[:, :, None])
                if advance[0] != 0:
                    position = position + 1
                seen[tile] = position
                out[:, :, tile] = saved

        raw = torch.full((32,), 252, device=DEVICE, dtype=torch.uint8)
        word_ptr = torch.tensor([raw.data_ptr()], device=DEVICE, dtype=torch.uint64)
        advance = torch.ones(1, device=DEVICE, dtype=torch.int32)
        seen = torch.zeros_like(raw, dtype=torch.int32)
        # The square table ties the row and column to one physical lane axis.
        for rows in (3, 2):
            members = [
                torch.arange(8, device=DEVICE, dtype=torch.int32) + 16 * i
                for i in range(2 * rows)
            ]
            pointers = torch.tensor(
                [m.data_ptr() for m in members], device=DEVICE, dtype=torch.uint64
            ).reshape(rows, 2)
            enabled = torch.arange(2 * rows, device=DEVICE).view(rows, 2) % 2 == 0
            backing = torch.full((rows, 2, 34), -73, device=DEVICE, dtype=torch.int32)
            expected = backing.clone()
            data = torch.stack(members).reshape(rows, 2, 8)
            expected[:, :, 1:-1] = torch.where(enabled, data[:, :, 2], 0)[:, :, None]
            copy(
                raw,
                word_ptr,
                members[0],
                pointers,
                enabled,
                advance,
                seen,
                backing[:, :, 1:-1],
            )
            torch.testing.assert_close(backing, expected)
            torch.testing.assert_close(seen, torch.full_like(seen, 3))

    @onlyBackends(["cute"])
    def test_predicated_gather_checks_a_negative_member_derived_position(self):
        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def gather(raw, ptrs, data, out):
            for tile in hl.tile(out.numel(), block_size=32):
                word = hl.stacktensor_like(raw, ptrs[0])[tile]
                position = 1 - 2 * (word.long() > 127).int()
                first = hl.load(data, [position], extra_mask=position < 32)
                # This two-tap reduction admits predicated element loads.
                second = hl.load(data, [position + 1], extra_mask=position + 1 < 32)
                out[tile] = first + second.sum(0)
            return out

        raw = torch.tensor([4, 252] * 16, device=DEVICE, dtype=torch.uint8)
        pointers = torch.tensor([raw.data_ptr()], device=DEVICE, dtype=torch.uint64)
        backing = torch.arange(128, device=DEVICE, dtype=torch.int32) + 733
        data = backing[48:80]
        positions = 1 - 2 * (raw.long() > 127).int()
        expected = torch.where(positions >= 0, data[positions.clamp_min(0).long()], 0)
        expected += data[(positions + 1).long()].sum()
        _, result = code_and_output(
            gather,
            (raw, pointers, data, torch.empty_like(expected)),
            cute_predicated_element_loads=True,
        )
        torch.testing.assert_close(result, expected)

    @onlyBackends(["cute"])
    def test_partial_tile_checks_member_derived_coordinates(self):
        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def store_word(raw, ptrs, out, negative: hl.constexpr):
            for tile in hl.tile(31, block_size=32):
                word = hl.stacktensor_like(raw, ptrs[0])[0]
                shift = (word.long() > 127).int() * 64
                if negative:
                    positions = tile.index - shift
                else:
                    positions = (tile.index + shift).to(torch.uint8)
                hl.store(out, [positions], tile.index + 1, extra_mask=tile.index != 8)

        raw = torch.tensor([4], dtype=torch.uint8, device=DEVICE)
        ptrs = torch.tensor([raw.data_ptr()], device=raw.device, dtype=torch.uint64)
        for negative in (False, True):
            # Every possible widened or shifted coordinate has allocated backing.
            backing = torch.full((192,), -73, dtype=torch.int32, device=raw.device)
            destination = backing[64:128]
            for byte in (4, 252):
                raw.fill_(byte)
                backing.fill_(-73)
                destination.zero_()
                expected = backing.clone()
                store_word(raw, ptrs, destination, negative)
                if byte == 4:
                    expected[64:95] = torch.arange(
                        1, 32, dtype=backing.dtype, device=raw.device
                    )
                    expected[72] = 0
                torch.testing.assert_close(backing, expected)

    def test_stack_load_2d_dev_ptrs(self):
        @helion.kernel
        def stack_load_kernel_2d(
            dev_ptrs: torch.Tensor,
            example_tensor: torch.Tensor,
        ) -> torch.Tensor:
            M1, M2 = dev_ptrs.size()
            N = example_tensor.size(0)
            out = torch.empty(M1, M2, N, dtype=torch.bfloat16, device=dev_ptrs.device)

            for tile in hl.tile(N, block_size=4):
                ptr_tile = dev_ptrs[:, :]
                tensors = hl.stacktensor_like(example_tensor, ptr_tile)
                out[:, :, tile] = tensors[tile]
            return out

        tensor_list = [
            torch.randn(4, device=DEVICE, dtype=torch.bfloat16) for _ in range(16)
        ]
        tensor_ptrs = torch.as_tensor(
            [p.data_ptr() for p in tensor_list], device=DEVICE, dtype=torch.uint64
        ).reshape(4, 4)

        code_batched, result = code_and_output(
            stack_load_kernel_2d, (tensor_ptrs, tensor_list[0])
        )
        torch.testing.assert_close(result, torch.stack(tensor_list).reshape(4, 4, -1))

        @helion.kernel
        def stack_load_2d_looped(
            dev_ptrs: torch.Tensor,
            example_tensor: torch.Tensor,
        ) -> torch.Tensor:
            M1, M2 = dev_ptrs.size()
            N = example_tensor.size(0)
            out = torch.empty(M1, M2, N, dtype=torch.bfloat16, device=dev_ptrs.device)

            for tile in hl.tile(N, block_size=4):
                for i in range(M1):
                    ptr_tile = dev_ptrs[i, :]
                    tensors = hl.stacktensor_like(example_tensor, ptr_tile)
                    out[i, :, tile] = tensors[tile]
            return out

        code_looped, result = code_and_output(
            stack_load_2d_looped, (tensor_ptrs, tensor_list[0])
        )
        torch.testing.assert_close(result, torch.stack(tensor_list).reshape(4, 4, -1))

    def test_stack_load_dynamic_strides(self):
        """A stack tensor reads its members through the example's stride
        arguments, so dynamic shapes, non-contiguous examples, and a reused
        kernel whose example's specialized inner dim keeps its size but not
        its stride all load correctly (the stride was baked in or failed to
        lower)."""

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def gather_stack(dev_ptrs: torch.Tensor, example: torch.Tensor) -> torch.Tensor:
            m = hl.specialize(dev_ptrs.size(0))
            n1 = example.size(0)
            n2 = hl.specialize(example.size(1))
            out = torch.empty([m, n1, n2], dtype=example.dtype, device=dev_ptrs.device)
            for tile_1, tile_2 in hl.tile([n1, n2]):
                tensors = hl.stacktensor_like(example, dev_ptrs[:])
                out[:, tile_1, tile_2] = tensors[tile_1, tile_2]
            return out

        for name, make in (
            ("contiguous", lambda: torch.randn(7, 8, device=DEVICE)),
            ("padded", lambda: torch.randn(7, 16, device=DEVICE)[:, :8]),
            ("transposed", lambda: torch.randn(8, 7, device=DEVICE).T),
        ):
            with self.subTest(example=name):
                members = [make() for _ in range(4)]
                dev_ptrs = torch.as_tensor(
                    [t.data_ptr() for t in members], device=DEVICE, dtype=torch.uint64
                )
                torch.testing.assert_close(
                    gather_stack(dev_ptrs, members[0]), torch.stack(members)
                )

    def test_stack_mask(self):
        @helion.kernel
        def stack_load_w_mask(
            dev_ptrs: torch.Tensor,
            example_tensor: torch.Tensor,
        ) -> torch.Tensor:
            M = dev_ptrs.size(0)
            N = example_tensor.size(0)
            out = torch.empty(M, N, dtype=torch.bfloat16, device=dev_ptrs.device)

            for tile in hl.tile(N, block_size=4):
                for stack_tile in hl.tile(M, block_size=4):
                    ptr_tile = dev_ptrs[stack_tile]
                    tensors = hl.stacktensor_like(example_tensor, ptr_tile)
                    out[:, tile] = tensors[tile]
            return out

        tensor_list = [
            torch.randn(15, device=DEVICE, dtype=torch.bfloat16) for _ in range(3)
        ]
        tensor_ptrs = torch.as_tensor(
            [p.data_ptr() for p in tensor_list], device=DEVICE, dtype=torch.uint64
        )

        code, result = code_and_output(stack_load_w_mask, (tensor_ptrs, tensor_list[0]))
        torch.testing.assert_close(result, torch.stack(tensor_list))

    def test_stack_store_grid(self):
        @helion.kernel
        def stack_store_kernel(
            x: torch.Tensor,
            dev_ptrs: torch.Tensor,
            example_tensor: torch.Tensor,
        ) -> None:
            N = x.size(0)
            hl.specialize(dev_ptrs.size(0))

            for i in hl.grid(N):
                ptr_tile = dev_ptrs[:]
                tensors = hl.stacktensor_like(example_tensor, ptr_tile)
                tensors[i] = x[None, i]

        tensor_list = [
            torch.empty(16, device=DEVICE, dtype=torch.bfloat16) for _ in range(4)
        ]
        tensor_ptrs = torch.as_tensor(
            [p.data_ptr() for p in tensor_list], device=DEVICE, dtype=torch.uint64
        )

        x = torch.randn(16, device=DEVICE, dtype=torch.bfloat16)
        code, result = code_and_output(
            stack_store_kernel, (x, tensor_ptrs, tensor_list[0])
        )

        for tensor in tensor_list:
            torch.testing.assert_close(tensor, x)

    def test_stack_store_broadcast_masked(self):
        @helion.kernel
        def stack_store_kernel(
            x: torch.Tensor,
            dev_ptrs: torch.Tensor,
            example_tensor: torch.Tensor,
        ) -> None:
            N = x.size(0)
            hl.specialize(dev_ptrs.size(0))

            for tile in hl.tile(N, block_size=4):
                ptr_tile = dev_ptrs[:]
                tensors = hl.stacktensor_like(example_tensor, ptr_tile)
                x_tile = x[tile]
                tensors[tile] = x_tile[None, :]

        tensor_list = [
            torch.empty(15, device=DEVICE, dtype=torch.bfloat16) for _ in range(3)
        ]
        tensor_ptrs = torch.as_tensor(
            [p.data_ptr() for p in tensor_list], device=DEVICE, dtype=torch.uint64
        )

        x = torch.randn(15, device=DEVICE, dtype=torch.bfloat16)
        code, result = code_and_output(
            stack_store_kernel, (x, tensor_ptrs, tensor_list[0])
        )

        for tensor in tensor_list:
            torch.testing.assert_close(tensor, x)

    @onlyBackends(["cute"])
    def test_stack_store_call_with_mask(self):
        # ``hl.store`` on a stack tensor: the spelling that takes an
        # ``extra_mask``, where the backend takes the call
        # (``Backend.takes_stack_tensor_store_calls``).  The store goes
        # through one device address at a tile, under a mask of the tile's
        # dim or under one of no dim.
        @helion.kernel
        def stack_store_kernel(
            x: torch.Tensor,
            flag: torch.Tensor,
            dev_ptrs: torch.Tensor,
            example_tensor: torch.Tensor,
            mask: hl.constexpr,
        ) -> None:
            for tile in hl.tile(x.size(0), block_size=4):
                member = hl.stacktensor_like(example_tensor, dev_ptrs[0])
                x_tile = x[tile]
                if mask == "of the tile's dim":
                    hl.store(member, [tile], x_tile, extra_mask=x_tile > 0)
                else:
                    hl.store(member, [tile], x_tile, extra_mask=flag[0] != 0)

        x = torch.randn(15, device=DEVICE, dtype=torch.bfloat16)
        for mask, flag, expected in (
            ("of the tile's dim", 1, torch.where(x > 0, x, -1.0)),
            ("of no dim", 1, x),
            ("of no dim", 0, torch.full_like(x, -1.0)),
        ):
            with self.subTest(mask=mask, flag=flag):
                member = torch.full([15], -1.0, device=DEVICE, dtype=torch.bfloat16)
                tensor_ptrs = torch.as_tensor(
                    [member.data_ptr()], device=DEVICE, dtype=torch.uint64
                )
                flags = torch.tensor([flag], device=DEVICE, dtype=torch.int32)
                code_and_output(
                    stack_store_kernel, (x, flags, tensor_ptrs, member, mask)
                )
                torch.testing.assert_close(member, expected)

    @onlyBackends(["cute"])
    def test_stack_store_call_with_mask_at_indices_outside_the_member(self):
        # A masked store at a tile's index plus a number, which holds lanes
        # past the member's end.  The index is the pointer's offset: the
        # store asks ``index < size`` of it and leaves every element as it is
        # for such a lane, as ref mode does.  The member lies inside a larger
        # buffer, so a store without the bound would show behind it.  No
        # bound is asked from below (KNOWN_GAPS.md,
        # index-tensor-out-of-bounds): an index that its shift can take in
        # front of the member is refused by name
        # (``test/test_cute_second_reads.py``).
        @helion.kernel(static_shapes=True)
        def masked_stack_store_at_a_shifted_index(
            x: torch.Tensor,
            keep: torch.Tensor,
            dev_ptrs: torch.Tensor,
            example_tensor: torch.Tensor,
        ) -> None:
            for tile in hl.tile(x.size(0)):
                tensors = hl.stacktensor_like(example_tensor, dev_ptrs[0])
                hl.store(tensors, [tile.index + 2], x[tile], extra_mask=keep[tile] > 0)

        x = torch.arange(6, device=DEVICE, dtype=torch.float32) + 10
        keep = torch.tensor([1, 0, 1, 1, 1, 1], device=DEVICE, dtype=torch.int32)
        buffer = torch.full([12], -1.0, device=DEVICE, dtype=torch.float32)
        member = buffer[2:6]
        tensor_ptrs = torch.as_tensor(
            [member.data_ptr()], device=DEVICE, dtype=torch.uint64
        )
        # The lanes hold the indices 2 to 7 of a member of four elements: the
        # lane of index 3 is masked out, the lanes from index 4 on lie past
        # the member.
        code_and_output(
            masked_stack_store_at_a_shifted_index, (x, keep, tensor_ptrs, member)
        )
        expected = torch.full([12], -1.0, device=DEVICE)
        expected[4] = 10.0
        torch.testing.assert_close(buffer, expected)

    @onlyBackends(["cute"])
    def test_stack_store_call_with_mask_beside_a_signed_extremum_chain(self):
        # Beside the masked store the kernel computes two signed maxima over
        # negated operands, in 32 and in 16 bits, with a sum between them that
        # keeps the backend from seeing the chain: a form of KNOWN_GAPS.md's
        # ptxas-signed-extrema-chains.  The assembler of the pinned DSL keeps
        # every negation of the fused instruction, so the elements are
        # PyTorch's.
        @helion.kernel
        def masked_stack_store_beside_a_chain(
            x: torch.Tensor,
            keep: torch.Tensor,
            dev_ptrs: torch.Tensor,
            example_tensor: torch.Tensor,
            values: torch.Tensor,
            out: torch.Tensor,
        ) -> None:
            for tile in hl.tile(x.size(0)):
                v = values[tile]
                inner = torch.maximum(-v, -(v * 2))
                out[tile] = torch.maximum(inner + (v - v), -(v + 1))
                tensors = hl.stacktensor_like(example_tensor, dev_ptrs[0])
                hl.store(tensors, [tile], x[tile], extra_mask=keep[tile] > 0)

        x = torch.arange(4096, device=DEVICE, dtype=torch.float32)
        keep = (torch.arange(4096, device=DEVICE) % 3 != 0).to(torch.int32)
        for dtype in (torch.int32, torch.int16):
            with self.subTest(dtype=dtype):
                info = torch.iinfo(dtype)
                values = (
                    torch.randint(
                        info.min,
                        info.max + 1,
                        (4096,),
                        generator=torch.Generator().manual_seed(0),
                        dtype=torch.int64,
                    )
                    .to(dtype)
                    .to(DEVICE)
                )
                member = torch.full([4096], -1.0, device=DEVICE)
                tensor_ptrs = torch.as_tensor(
                    [member.data_ptr()], device=DEVICE, dtype=torch.uint64
                )
                out = torch.empty_like(values)
                code_and_output(
                    masked_stack_store_beside_a_chain,
                    (x, keep, tensor_ptrs, member, values, out),
                )
                torch.testing.assert_close(member, torch.where(keep > 0, x, -1.0))
                torch.testing.assert_close(
                    out,
                    torch.maximum(torch.maximum(-values, -(values * 2)), -(values + 1)),
                )

    @onlyBackends(["cute"])
    def test_stack_store_mask_along_the_table(self):
        # The pointer table loaded over a tile of its own and the store at a
        # second tile, under an ``extra_mask`` of the stored value's shape,
        # one that varies along the table: every entry takes its own row of
        # the value and of the mask.
        @helion.kernel
        def masked_stack_store(
            x: torch.Tensor,
            dev_ptrs: torch.Tensor,
            example_tensor: torch.Tensor,
            keep: torch.Tensor,
        ) -> None:
            for entry, tile in hl.tile([dev_ptrs.size(0), example_tensor.size(0)]):
                tensors = hl.stacktensor_like(example_tensor, dev_ptrs[entry])
                hl.store(
                    tensors, [tile], x[entry, tile], extra_mask=keep[entry, tile] > 0
                )

        tensor_list = [
            torch.full([15], -1.0, device=DEVICE, dtype=torch.float32) for _ in range(3)
        ]
        tensor_ptrs = torch.as_tensor(
            [p.data_ptr() for p in tensor_list], device=DEVICE, dtype=torch.uint64
        )
        x = torch.arange(45, device=DEVICE, dtype=torch.float32).reshape(3, 15) + 1
        entry = torch.arange(3, device=DEVICE)[:, None]
        element = torch.arange(15, device=DEVICE)[None, :]
        keep = ((entry + element) % 3 != 0).to(torch.int32)

        code_and_output(masked_stack_store, (x, tensor_ptrs, tensor_list[0], keep))

        torch.testing.assert_close(
            torch.stack(tensor_list), torch.where(keep > 0, x, -1.0)
        )

    @onlyBackends(["cute"])
    def test_stack_store_function(self):
        """``hl.store`` to a stack tensor is the assignment of the test
        above, where the backend takes the call
        (``Backend.takes_stack_tensor_store_calls``)."""

        @helion.kernel
        def stack_store_kernel(
            x: torch.Tensor,
            dev_ptrs: torch.Tensor,
            example_tensor: torch.Tensor,
        ) -> None:
            N = x.size(0)
            hl.specialize(dev_ptrs.size(0))

            for tile in hl.tile(N, block_size=4):
                ptr_tile = dev_ptrs[:]
                tensors = hl.stacktensor_like(example_tensor, ptr_tile)
                x_tile = x[tile]
                hl.store(tensors, [tile], x_tile[None, :])

        tensor_list = [
            torch.empty(15, device=DEVICE, dtype=torch.bfloat16) for _ in range(3)
        ]
        tensor_ptrs = torch.as_tensor(
            [p.data_ptr() for p in tensor_list], device=DEVICE, dtype=torch.uint64
        )

        x = torch.randn(15, device=DEVICE, dtype=torch.bfloat16)
        code, result = code_and_output(
            stack_store_kernel, (x, tensor_ptrs, tensor_list[0])
        )

        for tensor in tensor_list:
            torch.testing.assert_close(tensor, x)

    def test_stack_store_augmented(self):
        """``tensors[tile] += v`` stores what its plain assignment stores,
        and neither writes outside its tensors: each tensor is a window of
        a larger buffer."""

        @helion.kernel
        def augmented(
            x: torch.Tensor,
            dev_ptrs: torch.Tensor,
            example_tensor: torch.Tensor,
        ) -> None:
            N = x.size(0)
            hl.specialize(dev_ptrs.size(0))

            for tile in hl.tile(N, block_size=4):
                tensors = hl.stacktensor_like(example_tensor, dev_ptrs[:])
                tensors[tile] += x[tile][None, :]

        @helion.kernel
        def plain(
            x: torch.Tensor,
            dev_ptrs: torch.Tensor,
            example_tensor: torch.Tensor,
        ) -> None:
            N = x.size(0)
            hl.specialize(dev_ptrs.size(0))

            for tile in hl.tile(N, block_size=4):
                tensors = hl.stacktensor_like(example_tensor, dev_ptrs[:])
                tensors[tile] = tensors[tile] + x[tile][None, :]

        x = torch.randn(15, device=DEVICE)
        start = torch.arange(15.0, device=DEVICE)
        stored = []
        for kernel in (plain, augmented):
            buffers = [torch.full((31,), -7.0, device=DEVICE) for _ in range(3)]
            windows = [buffer[8:23] for buffer in buffers]
            for i, window in enumerate(windows):
                window.copy_(start + i)
            pointers = torch.as_tensor(
                [w.data_ptr() for w in windows], device=DEVICE, dtype=torch.uint64
            )
            code_and_output(kernel, (x, pointers, windows[0]))
            for i, (buffer, window) in enumerate(zip(buffers, windows, strict=True)):
                torch.testing.assert_close(window, start + i + x)
                self.assertTrue(bool((buffer[:8] == -7.0).all()))
                self.assertTrue(bool((buffer[23:] == -7.0).all()))
            stored.append(torch.stack(windows))
        torch.testing.assert_close(stored[0], stored[1], rtol=0, atol=0)

    def test_stack_store_scatter(self):
        @helion.kernel
        def stack_store_arange_kernel(
            dev_ptrs: torch.Tensor,
            example_tensor: torch.Tensor,
        ) -> None:
            N = example_tensor.size(0)
            M = hl.specialize(dev_ptrs.size(0))

            for i in hl.grid(N):
                ptr_tile = dev_ptrs[:]
                tensors = hl.stacktensor_like(example_tensor, ptr_tile)
                x = hl.arange(M)
                tensors[i] = x

        tensor_list = [
            torch.empty(15, device=DEVICE, dtype=torch.int32) for _ in range(4)
        ]
        tensor_ptrs = torch.as_tensor(
            [p.data_ptr() for p in tensor_list], device=DEVICE, dtype=torch.uint64
        )

        code, result = code_and_output(
            stack_store_arange_kernel, (tensor_ptrs, tensor_list[0])
        )

        for i, tensor in enumerate(tensor_list):
            assert tensor.eq(i).all().item()

    def test_stack_store_alone_in_a_compiled_function(self):
        # A kernel whose one effect is a store through a stack tensor, in a
        # function that ``torch.compile`` compiles.  The captured graph holds
        # the kernel's call, and a backend that runs the graph as it is runs
        # the kernel.  The step that makes the graph functional leaves a call
        # that declares no effect, which aot_eager and Inductor then remove,
        # and refuses the kernel by name.
        if not (
            torch_compile_captures_kernel_hop(_get_backend())
            and supports_torch_compile_template_lowering()
        ):
            self.skipTest("this build hands a backend no graph with the call")

        @helion.kernel(autotune_effort="none")
        def publish(
            dev_ptrs: torch.Tensor, example_tensor: torch.Tensor, x: torch.Tensor
        ) -> None:
            for tile in hl.tile(example_tensor.size(0)):
                tensors = hl.stacktensor_like(example_tensor, dev_ptrs[:])
                tensors[tile] = x[:, tile]

        def step(
            dev_ptrs: torch.Tensor, example_tensor: torch.Tensor, x: torch.Tensor
        ) -> torch.Tensor:
            publish(dev_ptrs, example_tensor, x)
            return x

        def zero_then_publish(dev_ptrs, example_tensor, x):
            # Functionalization can copy this update back over the first
            # row, even when an ordered effect keeps the launch alive.
            example_tensor.zero_()
            return step(dev_ptrs, example_tensor, x)

        tensor_list = [
            torch.full([8], -1.0, device=DEVICE, dtype=torch.float32) for _ in range(3)
        ]
        tensor_ptrs = torch.as_tensor(
            [p.data_ptr() for p in tensor_list], device=DEVICE, dtype=torch.uint64
        )
        x = torch.arange(24, device=DEVICE, dtype=torch.float32).reshape(3, 8) + 1

        torch._dynamo.reset()
        try:
            compiled = torch.compile(step, backend="eager", fullgraph=True)
            compiled(tensor_ptrs, tensor_list[0], x)
            torch.testing.assert_close(torch.stack(tensor_list), x)

            for fn in (step, zero_then_publish):
                torch._dynamo.reset()
                compiled = torch.compile(fn, backend="aot_eager", fullgraph=True)
                with self.assertRaisesRegex(
                    BackendCompilerFailed,
                    "stores through a stack tensor, returns no tensor and has no "
                    "argument that the capture records as written in place is not "
                    "supported with torch.compile where the backend makes the "
                    "captured graph functional",
                ):
                    compiled(tensor_ptrs, tensor_list[0], x)
                torch.testing.assert_close(torch.stack(tensor_list), x)
        finally:
            torch._dynamo.reset()


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stack_memory_proof_kernel(x, dev_ptrs, write: hl.constexpr):
    count = hl.specialize(dev_ptrs.size(0))
    out = torch.empty((count, x.size(0)), dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        tensors = hl.stacktensor_like(x, dev_ptrs[:])
        if write:
            tensors[tile] = x[tile][None, :]
            out[:, tile] = x[tile][None, :]
        else:
            out[:, tile] = tensors[tile]
    return out


@onlyBackends(["cute"])
class TestStackTensorOwnershipCPU(TestCase):
    def test_indirect_memory_keeps_load_ownership_conservative(self):
        from unittest.mock import patch

        from torch.fx import Node

        from test.cute_population_contracts import _target

        from helion._compiler.cute.register_loads import host_load_is_readonly
        from helion._compiler.cute.register_loads import lane_private_load
        from helion._compiler.device_ir import reachable_graphs
        from helion._testing.cute_codegen import cpu_bind
        from helion._testing.cute_codegen import forbid_native_compile
        from helion._testing.cute_codegen import mock_cuda_unavailable
        from helion.language import memory_ops

        with (
            mock_cuda_unavailable(),
            _target(),
            forbid_native_compile(),
            patch("torch.cuda._lazy_init", side_effect=AssertionError("CPU only")),
        ):
            for width in (5, 16):
                for write in (False, True):
                    with self.subTest(width=width, write=write):
                        x = torch.arange(width).float()
                        pointers = torch.zeros(3, dtype=torch.uint64)
                        bound = cpu_bind(
                            _stack_memory_proof_kernel, (x, pointers, write)
                        )
                        code = bound.to_code(bound.config_spec.default_config())
                        self.assertTrue(code)
                        host = bound.host_function
                        graphs = reachable_graphs(host.device_ir.graphs)
                        loads = [
                            node
                            for graph in graphs
                            for node in graph.graph.nodes
                            if node.target is memory_ops.load
                        ]
                        checked = 0
                        with bound.env, host:
                            for load in loads:
                                if write or not isinstance(load.args[0], Node):
                                    # A disjoint pointer array says nothing about
                                    # its pointees. Indirect writes can alias x.
                                    self.assertFalse(
                                        host_load_is_readonly(load, bound.env, graphs)
                                    )
                                    if not isinstance(load.args[0], Node):
                                        self.assertFalse(
                                            lane_private_load(load, bound.env)
                                        )
                                    checked += 1
                        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
