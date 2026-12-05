from __future__ import annotations

import unittest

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
from helion._testing import onlyBackends
import helion.language as hl


@onlyBackends(["triton", "cute"])
class TestStackTensor(RefEagerTestDisabled, TestCase):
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

            torch._dynamo.reset()
            compiled = torch.compile(step, backend="aot_eager", fullgraph=True)
            with self.assertRaisesRegex(
                BackendCompilerFailed,
                "stores through a stack tensor, returns no tensor and has no "
                "argument that the capture records as written in place is not "
                "supported with torch.compile where the backend makes the "
                "captured graph functional",
            ):
                compiled(tensor_ptrs, tensor_list[0], x)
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

        from helion._compiler.cute.local_atomic import _reachable_graphs
        from helion._compiler.cute.register_loads import host_load_is_readonly
        from helion._compiler.cute.register_loads import lane_private_load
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
                        graphs = _reachable_graphs(host.device_ir.graphs)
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
