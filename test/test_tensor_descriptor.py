from __future__ import annotations

from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

import torch
from torch._inductor.codecache import PyCodeCache

import helion
from helion._compat import get_tensor_descriptor_fn_name
from helion._compat import supports_block_ptr
from helion._compat import supports_host_tensor_descriptor
from helion._compat import use_tileir_tunables
from helion._testing import DEVICE
from helion._testing import HALF_DTYPE
from helion._testing import RefEagerTestBase
from helion._testing import TestCase
from helion._testing import _get_backend
from helion._testing import check_example
from helion._testing import code_and_output
from helion._testing import import_example
from helion._testing import onlyBackends
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing import skipIfXPU
from helion._testing import skipUnlessHostTensorDescriptor
from helion._testing import skipUnlessTensorDescriptor
from helion._testing.row_iota_kernels import onehot_row_update
from helion.autotuner.aot_compile import _standalone_call_key
from helion.autotuner.aot_compile import generate_standalone_file
import helion.language as hl
from helion.runtime.kernel import BoundKernel
from helion.runtime.kernel import OutputCodeOptions


@onlyBackends(["triton"])
class TestTensorDescriptor(RefEagerTestBase, TestCase):
    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    def test_host_tensor_descriptors(self):
        @helion.kernel(autotune_effort="none", static_shapes=False)
        def add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(), block_size=[16, 16]):
                out[tile] = x[tile] + 1
            return out

        x = torch.randn([32, 64], device=DEVICE)
        code, result = code_and_output(
            add_one,
            (x,),
            indexing="tensor_descriptor",
            host_tensor_descriptors=True,
        )

        torch.testing.assert_close(result, x + 1)
        self.assertIn("_helion_tensor_descriptor(", code)
        self.assertNotIn(get_tensor_descriptor_fn_name(), code)
        # A Triton import can have a Helion-prefixed local alias. Package
        # the actual descriptor wrapper and execute its public dispatcher.
        if not self._in_ref_eager_mode:
            with TemporaryDirectory() as directory:
                path = generate_standalone_file(
                    "add_one",
                    [code],
                    "",
                    Path(directory),
                    dispatch_keys=[_standalone_call_key((x,))],
                )
                exported = PyCodeCache.load(path.read_text())
                torch.testing.assert_close(exported.add_one(x), result)
            self_contained = add_one.bind((x,)).to_code(
                helion.Config(
                    indexing="tensor_descriptor", host_tensor_descriptors=True
                ),
                options=OutputCodeOptions(allow_helion_deps=False),
            )
            generated = PyCodeCache.load(self_contained)
            torch.testing.assert_close(generated.add_one(x), result)

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def add_one_transposed(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(), block_size=[16, 16]):
                out[tile] = x[tile] + 1
            return out

        transposed = torch.randn([32, 64], device=DEVICE).T
        transposed_code, transposed_result = code_and_output(
            add_one_transposed,
            (transposed,),
            indexing="tensor_descriptor",
            host_tensor_descriptors=True,
        )
        torch.testing.assert_close(transposed_result, transposed + 1)
        self.assertIn("_helion_tensor_descriptor(", transposed_code)
        self.assertIn("tl.permute", transposed_code)
        self.assertNotIn(get_tensor_descriptor_fn_name(), transposed_code)

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    @skipIfTileIR("tileir does not take host_tensor_descriptors")
    def test_device_function_does_not_shadow_the_host_descriptor(self):
        @helion.kernel(autotune_effort="none", static_shapes=False)
        def tensor_descriptor(_triton_tensor_descriptor: torch.Tensor) -> torch.Tensor:
            _triton_tensor_descriptor_ = torch.empty_like(_triton_tensor_descriptor)

            def result() -> torch.Tensor:
                return _triton_tensor_descriptor_

            for tile in hl.tile(_triton_tensor_descriptor.size(), block_size=[16, 16]):
                _triton_tensor_descriptor_[tile] = _triton_tensor_descriptor[tile] + 1
            return result()

        x = torch.randn((32, 64), device=DEVICE)
        code, result = code_and_output(
            tensor_descriptor,
            (x,),
            indexing="tensor_descriptor",
            host_tensor_descriptors=True,
        )
        torch.testing.assert_close(result, x + 1)
        self.assertIn("_triton_tensor_descriptor__(", code)
        # The private function can keep the same name on a pointer kernel,
        # where no host descriptor has to be constructed.
        _, pointer_result = code_and_output(tensor_descriptor, (x,), indexing="pointer")
        torch.testing.assert_close(pointer_result, x + 1)

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    def test_host_tensor_descriptor_packed_fp4_base(self):
        @helion.kernel(autotune_effort="none", static_shapes=False)
        def copy(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(), block_size=[16, 16]):
                out[tile] = x[tile]
            return out

        raw = torch.randint(0, 256, [32, 64], device=DEVICE, dtype=torch.uint8)
        x = raw.view(torch.float4_e2m1fn_x2)
        code, result = code_and_output(
            copy,
            (x,),
            indexing="tensor_descriptor",
            host_tensor_descriptors=True,
        )

        torch.testing.assert_close(result.view(torch.uint8), raw)
        self.assertIn(".view(torch.uint8)", code)
        self.assertIn("_helion_tensor_descriptor(", code)

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    @skipIfRefEager("Test checks generated code")
    @skipIfTileIR("tileir does not take host_tensor_descriptors")
    def test_whole_tiles_short_of_dim_keep_tensor_descriptors(self):
        def make_add_one_head(indexing: str):
            @helion.kernel(
                autotune_effort="none",
                static_shapes=True,
                config=helion.Config(
                    block_sizes=[16, 16],
                    indexing=indexing,
                    host_tensor_descriptors=indexing == "tensor_descriptor",
                ),
            )
            def add_one_head(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
                for tile_m, tile_n in hl.tile([x.size(0) // 2, x.size(1)]):
                    out[tile_m, tile_n] = x[tile_m, tile_n] + 1
                return out

            return add_one_head

        # Whole tiles over the first half of 64 rows: no tile reaches past the
        # loop's end, so the store keeps its tensor descriptor (or block
        # pointer).  Over the first half of 40 rows the last tile (rows 16..31)
        # is partial: a descriptor store would write rows 20..31, so it falls
        # back to masked pointers.
        cases = [("tensor_descriptor", "_helion_tensor_descriptor(")]
        if supports_block_ptr():
            cases.append(("block_ptr", "tl.make_block_ptr("))
        for indexing, call in cases:
            add_one_head = make_add_one_head(indexing)
            for rows, blocked in ((64, 2), (40, 1)):
                x = torch.randn([rows, 32], device=DEVICE)
                out = torch.zeros_like(x)
                code, result = code_and_output(add_one_head, (x, out))
                expected = torch.zeros_like(x)
                expected[: rows // 2] = x[: rows // 2] + 1
                torch.testing.assert_close(result, expected)
                self.assertEqual(code.count(call), blocked, (indexing, rows))

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    @skipIfRefEager("Test checks bound kernel specialization cache")
    def test_host_tensor_descriptor_runtime_safety_classes(self):
        @helion.kernel(
            static_shapes=False,
            autotune_effort="none",
            config=helion.Config(
                block_sizes=[16, 16],
                indexing=["tensor_descriptor", "pointer"],
                host_tensor_descriptors=True,
            ),
        )
        def copy(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile]
            return out

        aligned = torch.randn([32, 64], device=DEVICE)
        code, result = code_and_output(copy, (aligned,))
        torch.testing.assert_close(result, aligned)
        self.assertIn("_helion_tensor_descriptor(", code)
        aligned_bound = copy.bind((aligned,))
        self.assertEqual(len(copy._bound_kernels), 1)

        # Both sizes exceed the largest configured descriptor block, so they
        # share the same dynamic specialization.
        same_class = torch.randn([63, 64], device=DEVICE)
        torch.testing.assert_close(copy(same_class), same_class)
        self.assertIs(aligned_bound, copy.bind((same_class,)))
        self.assertEqual(len(copy._bound_kernels), 1)

        # Crossing the block-size threshold recompiles and safely falls back.
        too_small = torch.randn([8, 64], device=DEVICE)
        small_code, small_result = code_and_output(copy, (too_small,))
        torch.testing.assert_close(small_result, too_small)
        self.assertNotIn("_helion_tensor_descriptor(", small_code)
        self.assertEqual(len(copy._bound_kernels), 2)

        empty = torch.empty([0, 64], device=DEVICE)
        empty_code, empty_result = code_and_output(copy, (empty,))
        torch.testing.assert_close(empty_result, empty)
        self.assertNotIn("_helion_tensor_descriptor(", empty_code)
        self.assertEqual(len(copy._bound_kernels), 3)

        storage = torch.randn(32 * 64 + 1, device=DEVICE)
        unaligned = storage[1:].view(32, 64)
        self.assertNotEqual(unaligned.data_ptr() % 16, 0)
        # Exercise the prepared dispatch path before asking for its code.
        torch.testing.assert_close(copy(aligned), aligned)
        torch.testing.assert_close(copy(unaligned), unaligned)
        unaligned_code, unaligned_result = code_and_output(copy, (unaligned,))
        torch.testing.assert_close(unaligned_result, unaligned)
        self.assertNotIn("_helion_tensor_descriptor(", unaligned_code)
        self.assertEqual(len(copy._bound_kernels), 4)

        @helion.kernel(
            static_shapes=True,
            autotune_effort="none",
            config=helion.Config(
                block_sizes=[16, 16],
                indexing=["tensor_descriptor", "pointer"],
                host_tensor_descriptors=True,
            ),
        )
        def static_copy(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile]
            return out

        static_code, static_result = code_and_output(static_copy, (aligned,))
        torch.testing.assert_close(static_result, aligned)
        self.assertIn("_helion_tensor_descriptor(", static_code)
        static_unaligned_code, static_unaligned_result = code_and_output(
            static_copy, (unaligned,)
        )
        torch.testing.assert_close(static_unaligned_result, unaligned)
        self.assertNotIn("_helion_tensor_descriptor(", static_unaligned_code)
        self.assertEqual(len(static_copy._bound_kernels), 2)

        @helion.kernel(
            static_shapes=True,
            autotune_effort="none",
            config=helion.Config(
                block_sizes=[16, 16],
                indexing=["tensor_descriptor", "pointer"],
                host_tensor_descriptors=True,
            ),
        )
        def static_dict_copy(xs: dict[str, torch.Tensor]) -> torch.Tensor:
            x = xs["x"]
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile]
            return out

        dict_code, dict_result = code_and_output(static_dict_copy, ({"x": aligned},))
        torch.testing.assert_close(dict_result, aligned)
        self.assertIn("_helion_tensor_descriptor(", dict_code)
        dict_unaligned_code, dict_unaligned_result = code_and_output(
            static_dict_copy, ({"x": unaligned},)
        )
        torch.testing.assert_close(dict_unaligned_result, unaligned)
        self.assertNotIn("_helion_tensor_descriptor(", dict_unaligned_code)
        self.assertEqual(len(static_dict_copy._bound_kernels), 2)

    @skipIfXPU("XPU doesn't have CUDA_TENSOR_DESCRIPTOR_MAX_BLOCK_SIZE")
    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfRefEager("Test checks bound kernel specialization cache")
    def test_unfixed_cuda_descriptor_extent_cache_caps_at_tma_limit(self):
        @helion.kernel(
            static_shapes=False,
            disable_autotuner_heuristics=True,
        )
        def copy(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile]
            return out

        inputs = [torch.randn([size, 64], device=DEVICE) for size in (512, 1024, 2048)]
        first = copy.bind((inputs[0],))
        for value in inputs[1:]:
            self.assertIs(first, copy.bind((value,)))

        # An empty explicit config list is still an unknown autotune space, so
        # descriptor guards remain active below the CUDA extent ceiling.
        smaller = torch.randn([128, 64], device=DEVICE)
        self.assertIsNot(first, copy.bind((smaller,)))
        self.assertEqual(len(copy._bound_kernels), 2)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfRefEager("Test checks bound kernel specialization cache")
    def test_multiple_pointer_configs_skip_descriptor_guards(self):
        @helion.kernel(
            static_shapes=False,
            disable_autotuner_heuristics=True,
            configs=[
                helion.Config(block_sizes=[16, 16], indexing="pointer"),
                helion.Config(block_sizes=[32, 32], indexing="pointer"),
            ],
        )
        def copy(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile]
            return out

        aligned = torch.randn([512, 64], device=DEVICE)
        storage = torch.randn(512 * 64 + 1, device=DEVICE)
        unaligned = storage[1:].view(512, 64)
        larger = torch.randn([1024, 64], device=DEVICE)
        first = copy.bind((aligned,))
        self.assertIs(first, copy.bind((unaligned,)))
        self.assertIs(first, copy.bind((larger,)))
        self.assertEqual(len(copy._bound_kernels), 1)

        @helion.kernel(
            static_shapes=False,
            disable_autotuner_heuristics=True,
            force_autotune=True,
            configs=[
                helion.Config(block_sizes=[16, 16], indexing="pointer"),
                helion.Config(block_sizes=[32, 32], indexing="pointer"),
            ],
        )
        def forced_copy(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile]
            return out

        # force_autotune can search outside the decorator configs, so those
        # pointer-only entries cannot suppress descriptor safety guards.
        forced_aligned = forced_copy.bind((aligned,))
        self.assertIsNot(forced_aligned, forced_copy.bind((unaligned,)))
        self.assertEqual(len(forced_copy._bound_kernels), 2)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfRefEager("Test checks bound kernel specialization cache")
    def test_multiple_configs_keep_atomic_descriptor_guards(self):
        @helion.kernel(
            static_shapes=False,
            disable_autotuner_heuristics=True,
            configs=[
                helion.Config(
                    block_sizes=[16, 16],
                    indexing="pointer",
                    atomic_indexing="pointer",
                ),
                helion.Config(
                    block_sizes=[32, 32],
                    indexing="pointer",
                    atomic_indexing="tensor_descriptor",
                ),
            ],
        )
        def atomic_add(x: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(x.size()):
                hl.atomic_add(x, tile, value[tile])
            return x

        aligned = torch.zeros([512, 64], device=DEVICE)
        storage = torch.zeros(512 * 64 + 1, device=DEVICE)
        unaligned = storage[1:].view(512, 64)
        value = torch.ones_like(aligned)

        first = atomic_add.bind((aligned, value))
        self.assertIsNot(first, atomic_add.bind((unaligned, value)))
        self.assertEqual(len(atomic_add._bound_kernels), 2)

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    @skipIfRefEager("Test checks bound kernel specialization cache")
    def test_scaled_descriptor_extent_cache_classes(self):
        from helion.runtime.kernel import _tensor_descriptor_extent_class

        # A descriptor width can be a multiple of a raw configured block.
        # Keep every CUDA-legal width distinct in the dynamic cache key.
        self.assertEqual(_tensor_descriptor_extent_class(64, 256), 64)
        self.assertEqual(_tensor_descriptor_extent_class(128, 256), 128)
        self.assertEqual(_tensor_descriptor_extent_class(512, 256), 256)

        @helion.kernel(
            static_shapes=False,
            autotune_effort="none",
            config=helion.Config(
                block_sizes=[16],
                indexing=["tensor_descriptor", "pointer"],
                host_tensor_descriptors=True,
            ),
        )
        def copy_scaled_tiles(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            tile_width = hl.register_block_size(16, 16)
            for row, tile in hl.tile(
                [x.size(0), x.size(1) // 2], block_size=[1, tile_width]
            ):
                index = tile.begin * 2 + hl.arange(tile_width * 2)
                mask = index < x.size(1)
                value = hl.load(x, [row.begin, index], extra_mask=mask)
                hl.store(out, [row.begin, index], value, extra_mask=mask)
            return out

        large = torch.randn([4, 64], device=DEVICE)
        large_code, large_result = code_and_output(copy_scaled_tiles, (large,))
        torch.testing.assert_close(large_result, large)
        self.assertIn("_helion_tensor_descriptor(", large_code)
        large_bound = copy_scaled_tiles.bind((large,))

        # The descriptor box is 2 * block_size = 32, not the raw block size
        # of 16. A width-16 input must therefore enter a distinct cache class
        # and compile the safe pointer fallback instead of replaying the
        # width-64 descriptor kernel.
        small = torch.randn([4, 16], device=DEVICE)
        small_code, small_result = code_and_output(copy_scaled_tiles, (small,))
        torch.testing.assert_close(small_result, small)
        self.assertNotIn("_helion_tensor_descriptor(", small_code)
        self.assertIsNot(large_bound, copy_scaled_tiles.bind((small,)))
        self.assertEqual(len(copy_scaled_tiles._bound_kernels), 2)

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    def test_host_tensor_descriptor_infers_omitted_block_sizes(self):
        @helion.kernel(
            static_shapes=False,
            autotune_effort="none",
            config=helion.Config(
                indexing="tensor_descriptor",
                host_tensor_descriptors=True,
            ),
        )
        def copy(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(), block_size=[16, 16]):
                out[tile] = x[tile]
            return out

        x = torch.randn([32, 64], device=DEVICE)
        code, result = code_and_output(copy, (x,))
        torch.testing.assert_close(result, x)
        self.assertIn("_helion_tensor_descriptor(", code)

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    def test_host_tensor_descriptor_scalar_tensor_offset(self):
        @helion.kernel(
            autotune_effort="none",
            static_shapes=True,
        )
        def select_plane(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
            _, rows, columns = x.shape
            out = torch.empty((rows, columns), dtype=x.dtype, device=x.device)
            for tile_expert in hl.tile(1, block_size=1):
                expert = indices[tile_expert.begin]
                for tile_m, tile_n in hl.tile([rows, columns], block_size=[16, 16]):
                    out[tile_m, tile_n] = x[expert, tile_m, tile_n]
            return out

        x = torch.randn([4, 32, 64], device=DEVICE)
        indices = torch.tensor([2], dtype=torch.int64, device=DEVICE)
        code, result = code_and_output(
            select_plane,
            (x, indices),
            indexing="tensor_descriptor",
            host_tensor_descriptors=True,
        )

        torch.testing.assert_close(result, x[2])
        self.assertIn("_helion_tensor_descriptor(", code)
        self.assertIn(".load([tl.cast(", code)

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    def test_host_tensor_descriptor_contiguous_tensor_index(self):
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def copy_scaled_tiles(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            tile_width = hl.register_block_size(16, 16)
            for row, tile in hl.tile([4, 32], block_size=[1, tile_width]):
                index = tile.begin * 2 + hl.arange(tile_width * 2)
                out[row.begin, index] = x[row.begin, index]
            return out

        x = torch.randn([4, 64], device=DEVICE)
        code, result = code_and_output(
            copy_scaled_tiles,
            (x,),
            block_sizes=[16],
            indexing=["tensor_descriptor", "pointer"],
            host_tensor_descriptors=True,
        )

        torch.testing.assert_close(result, x)
        # The generated code's descriptor call and the layout guards of its
        # bind: in reference mode ``code`` is the kernel's own source, which
        # has no such call, and the bind has no layout guard.
        calls = code.count("_helion_tensor_descriptor(")
        self.assertTrueIfInNormalMode(calls == 1, f"{calls} descriptor calls")
        self.assertTrueIfInNormalMode(
            any(
                guard.has_derived_block_extent
                for guard in copy_scaled_tiles.bind(
                    (x,)
                ).env.tensor_descriptor_layout_guards.values()
            )
        )

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    def test_host_tensor_descriptor_contiguous_index_with_scalar_tensor_base(self):
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def gather_block(x: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
            out = torch.empty([16], dtype=x.dtype, device=x.device)
            for row in hl.tile(1, block_size=1):
                lane = hl.arange(16)
                index = base[()] + lane
                out[lane] = x[row.begin, index]
            return out

        x = torch.randn([1, 64], device=DEVICE)
        base = torch.tensor(16, dtype=torch.int64, device=DEVICE)
        code, result = code_and_output(
            gather_block,
            (x, base),
            indexing=["pointer", "tensor_descriptor", "pointer"],
            host_tensor_descriptors=True,
        )

        torch.testing.assert_close(result, x[0, 16:32])
        calls = code.count("_helion_tensor_descriptor(")
        self.assertTrueIfInNormalMode(calls == 1, f"{calls} descriptor calls")

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    def test_host_tensor_descriptor_contiguous_index_reduction_operand(self):
        # A reduction relies on the load's masked lanes reading 0, which TMA's
        # zero fill keeps.
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def row_sums(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
            for row in hl.tile(x.size(0), block_size=1):
                acc = hl.zeros([32], dtype=torch.float32)
                for tile_k in hl.tile(x.size(1) // 32, block_size=1):
                    index = tile_k.begin * 32 + hl.arange(32)
                    acc = acc + x[row.begin, index]
                out[row.begin] = acc.sum(0)
            return out

        x = torch.randn([4, 128], device=DEVICE)
        code, result = code_and_output(
            row_sums,
            (x,),
            indexing=["tensor_descriptor", "pointer"],
            host_tensor_descriptors=True,
        )

        torch.testing.assert_close(result, x.sum(1), rtol=1e-4, atol=1e-4)
        calls = code.count("_helion_tensor_descriptor(")
        self.assertTrueIfInNormalMode(calls == 1, f"{calls} descriptor calls")

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    def test_host_tensor_descriptor_non_power_of_two_index_falls_back(self):
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def copy_scaled_tiles(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for row, tile in hl.tile([4, 2], block_size=[1, 1]):
                index = tile.begin * 48 + hl.arange(48)
                out[row.begin, index] = x[row.begin, index]
            return out

        x = torch.randn([4, 96], device=DEVICE)
        code, result = code_and_output(
            copy_scaled_tiles,
            (x,),
            indexing=["tensor_descriptor", "pointer"],
            host_tensor_descriptors=True,
        )

        torch.testing.assert_close(result, x)
        self.assertNotIn("_helion_tensor_descriptor(", code)

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    def test_host_tensor_descriptor_oversized_index_falls_back(self):
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def copy_block(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for row in hl.tile(1, block_size=1):
                index = hl.arange(512)
                out[row.begin, index] = x[row.begin, index]
            return out

        x = torch.randn([1, 512], device=DEVICE)
        code, result = code_and_output(
            copy_block,
            (x,),
            indexing=["tensor_descriptor", "pointer"],
            host_tensor_descriptors=True,
        )

        torch.testing.assert_close(result, x)
        self.assertNotIn("_helion_tensor_descriptor(", code)

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    def test_host_tensor_descriptor_multiple_tensor_indices(self):
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def copy_cartesian_block(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([16, 16], dtype=x.dtype, device=x.device)
            for _ in hl.tile(1, block_size=1):
                row_index = hl.arange(16)
                column_index = hl.arange(16)
                # Masks that repeat a tensor's extent are the descriptor's
                # own bounds: neither sends the access to pointers.
                indices = [row_index, column_index]
                value = hl.load(x, indices, extra_mask=(row_index < x.size(0))[:, None])
                hl.store(
                    out,
                    indices,
                    value,
                    extra_mask=(column_index < out.size(1))[None, :],
                )
            return out

        x = torch.randn([32, 32], device=DEVICE)
        code, result = code_and_output(
            copy_cartesian_block,
            (x,),
            indexing="tensor_descriptor",
            host_tensor_descriptors=True,
        )

        torch.testing.assert_close(result, x[:16, :16])
        calls = code.count("_helion_tensor_descriptor(")
        self.assertTrueIfInNormalMode(calls == 2, f"{calls} descriptor calls")

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    def test_host_tensor_descriptor_non_cartesian_tensor_indices_fall_back(self):
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def gather_diagonal(x: torch.Tensor, plane: torch.Tensor) -> torch.Tensor:
            out = torch.empty([16], dtype=x.dtype, device=x.device)
            for _ in hl.tile(1, block_size=1):
                row_index = hl.arange(16)
                column_index = hl.arange(16)
                out[row_index] = x[plane[()], row_index, column_index]
            return out

        x = torch.randn([4, 32, 32], device=DEVICE)
        plane = torch.tensor(2, dtype=torch.int64, device=DEVICE)
        code, result = code_and_output(
            gather_diagonal,
            (x, plane),
            indexing=["pointer", "tensor_descriptor", "pointer"],
            host_tensor_descriptors=True,
        )

        torch.testing.assert_close(result, x[2, :16, :16].diagonal())
        self.assertNotIn("_helion_tensor_descriptor(", code)

    @skipUnlessTensorDescriptor("TensorDescriptor support is required")
    def test_tensor_descriptor_cartesian_tensor_indices(self):
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def copy_cartesian_block(
            x: torch.Tensor, offsets: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty([16, 16], dtype=x.dtype, device=x.device)
            for idx in hl.grid(1):
                base_r = offsets[idx]
                base_c = offsets[idx + 1]
                row_index = base_r + hl.arange(16)
                column_index = base_c + hl.arange(16)
                out[hl.arange(16), hl.arange(16)] = x[row_index, column_index]
            return out

        x = torch.randn([32, 32], device=DEVICE, dtype=torch.float32)
        offsets = torch.tensor([16, 8], dtype=torch.int32, device=DEVICE)
        code, result = code_and_output(
            copy_cartesian_block,
            (x, offsets),
            indexing=["pointer", "pointer", "tensor_descriptor", "tensor_descriptor"],
        )

        torch.testing.assert_close(result, x[16:32, 8:24])
        calls = code.count(get_tensor_descriptor_fn_name())
        self.assertTrueIfInNormalMode(calls == 2, f"{calls} descriptors")

    @skipUnlessTensorDescriptor("TensorDescriptor support is required")
    def test_tensor_descriptor_nested_loop_cross_scope_indices(self):
        @helion.kernel(
            autotune_effort="none",
            static_shapes=True,
            config=helion.Config(
                indexing=[
                    "pointer",
                    "pointer",
                    "pointer",
                    "tensor_descriptor",
                    "tensor_descriptor",
                ],
            ),
        )
        def accumulate_shifted_blocks(
            x: torch.Tensor, bounds: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty([32, 16], dtype=x.dtype, device=x.device)
            for worker in hl.grid(1):
                base_r = bounds[worker]
                for step in hl.grid(2):
                    row_end = bounds[1]
                    if step > 0:
                        row_end = bounds[2]
                    row_index = base_r + hl.arange(16)
                    col_index = hl.arange(16)
                    rows_valid = row_index < row_end
                    acc = hl.zeros([16, 16], dtype=torch.float32)
                    for k_tile in hl.tile(32, block_size=16):
                        blk = hl.load(
                            x,
                            [row_index, k_tile],
                            extra_mask=rows_valid[:, None],
                        )
                        acc = acc + blk
                    hl.store(
                        out,
                        [step * 16 + hl.arange(16), col_index],
                        acc.to(out.dtype),
                    )
                    base_r = base_r + 16
            return out

        x = torch.randn([40, 32], device=DEVICE, dtype=torch.float32)
        bounds = torch.tensor([4, 16, 30], dtype=torch.int32, device=DEVICE)
        code, result = code_and_output(accumulate_shifted_blocks, (x, bounds))

        expected = torch.zeros([32, 16], device=DEVICE, dtype=torch.float32)
        expected[:12] = x[4:16, :16] + x[4:16, 16:32]
        expected[16:26] = x[20:30, :16] + x[20:30, 16:32]
        torch.testing.assert_close(result, expected)
        calls = code.count(get_tensor_descriptor_fn_name())
        self.assertTrueIfInNormalMode(calls == 2, f"{calls} descriptors")

    @skipUnlessTensorDescriptor("TensorDescriptor support is required")
    def test_tensor_descriptor_extra_mask_fallback_and_nonpositive_bounds(self):
        """Folded dynamic bounds preserve extra_mask on misaligned/negative
        fallback paths and treat non-positive dynamic bounds as empty."""

        @helion.kernel(
            autotune_effort="none",
            static_shapes=True,
            config=helion.Config(
                indexing=[
                    "pointer",
                    "pointer",
                    "pointer",
                    "tensor_descriptor",
                    "tensor_descriptor",
                ],
            ),
        )
        def copy_bounded_window(
            x: torch.Tensor,
            out: torch.Tensor,
            window: torch.Tensor,
        ) -> torch.Tensor:
            for i in hl.grid(window.size(0)):
                base_r = window[i, 0]
                base_c = window[i, 1]
                row_end = window[i, 2]
                row_idx = base_r + hl.arange(16)
                col_idx = base_c + hl.arange(16)
                rows_valid = row_idx < row_end
                cols_valid = col_idx < x.size(1)
                blk = hl.load(
                    x,
                    [row_idx, col_idx],
                    extra_mask=rows_valid[:, None] & cols_valid[None, :],
                )
                hl.store(
                    out,
                    [row_idx, col_idx],
                    blk + 1.0,
                    extra_mask=rows_valid[:, None] & cols_valid[None, :],
                )
            return out

        x = torch.arange(32 * 32, device=DEVICE, dtype=torch.float32).reshape(32, 32)
        cases = ([0, 1, 10], [-4, 0, 6], [0, 0, 0], [0, 0, -3], [4, 0, 10])
        if self._in_ref_eager_mode:
            runner = copy_bounded_window
        else:
            sample_window = torch.tensor([cases[0]], dtype=torch.int32, device=DEVICE)
            sample_out = torch.full((32, 32), -7.0, device=DEVICE, dtype=torch.float32)
            bound = copy_bounded_window.bind((x, sample_out, sample_window))
            code = bound.to_triton_code()
            self.assertEqual(code.count(get_tensor_descriptor_fn_name()), 2)
            runner = bound.compile_config()
        # Case 0: misaligned base_c=1 with dynamic row_end=10 (hits pointer fallback).
        # Case 1: negative base_r=-4 with dynamic row_end=6 (hits pointer fallback).
        # Case 2: non-positive row_end=0 (must be a no-op, not write row 0).
        # Case 3: negative row_end=-3 (must be a no-op).
        # Case 4: aligned positive base_r=4, base_c=0 with row_end=10 (descriptor path).
        for case in cases:
            window = torch.tensor([case], dtype=torch.int32, device=DEVICE)
            out = torch.full((32, 32), -7.0, device=DEVICE, dtype=torch.float32)
            result = runner(x, out, window)
            expected = torch.full((32, 32), -7.0, device=DEVICE, dtype=torch.float32)
            br, bc, re = case
            for r in range(br, br + 16):
                for c in range(bc, bc + 16):
                    if 0 <= r < min(re, 32) and 0 <= c < 32:
                        expected[r, c] = x[r, c] + 1.0
            torch.testing.assert_close(result, expected)

    @skipUnlessTensorDescriptor("TensorDescriptor support is required")
    def test_tensor_descriptor_block_multiple_whole_box_and_aligned_store(self):
        """A block-size multiple base hits branchless whole_box_descriptor on
        loads and omits the runtime alignment check on stores."""

        @helion.kernel(
            autotune_effort="none",
            static_shapes=True,
            config=helion.Config(
                block_sizes=[16, 16],
                indexing=[
                    "pointer",
                    "tensor_descriptor",
                    "tensor_descriptor",
                ],
            ),
        )
        def copy_block_multiple(
            x: torch.Tensor, tile_ids: torch.Tensor
        ) -> torch.Tensor:
            BLOCK_M = hl.register_block_size(16, 32)
            BLOCK_N = hl.register_block_size(16, 32)
            out = torch.zeros([32, 48], dtype=x.dtype, device=x.device)
            for i in hl.grid(tile_ids.size(0)):
                n_tile = tile_ids[i]
                col_idx = n_tile * BLOCK_N + hl.arange(BLOCK_N)
                cols_valid = col_idx < x.size(1)
                for m_tile in hl.tile(x.size(0), block_size=BLOCK_M):
                    blk = hl.load(
                        x,
                        [m_tile, col_idx],
                        extra_mask=cols_valid[None, :],
                    )
                    hl.store(
                        out,
                        [m_tile, col_idx],
                        blk,
                        extra_mask=cols_valid[None, :],
                    )
            return out

        x = torch.randn([32, 48], device=DEVICE, dtype=torch.float32)
        tile_ids = torch.tensor([0, 1, 2], dtype=torch.int32, device=DEVICE)
        code, result = code_and_output(copy_block_multiple, (x, tile_ids))

        torch.testing.assert_close(result, x)
        calls = code.count(get_tensor_descriptor_fn_name())
        self.assertTrueIfInNormalMode(calls == 2, f"{calls} descriptors")
        # x load uses whole_box_descriptor (only tile_ids uses tl.load).
        loads = code.count("tl.load(")
        self.assertTrueIfInNormalMode(loads == 1, f"{loads} pointer loads")
        # col_idx is proven 16-byte aligned, so no runtime modulo alignment check.
        self.assertNotIn("% 4 == 0", code)

    @skipUnlessTensorDescriptor("TensorDescriptor support is required")
    @skipIfRefEager(
        "reference mode gives hl.arange(tile.block_size) a whole block of a partial tile"
    )
    def test_tensor_descriptor_vector_index_keeps_its_tile_mask(self):
        """``hl.arange(tile.block_size)`` has the tile's lanes: those past a
        partial last tile are masked. A box would store them, and a load of
        them that a reduction reads would hold rows of the tensor."""

        @helion.kernel(autotune_effort="none", static_shapes=True)
        def copy_and_sum(
            x: torch.Tensor,
            out: torch.Tensor,
            shifted: torch.Tensor,
            ended: torch.Tensor,
            sums: torch.Tensor,
        ) -> torch.Tensor:
            for m, n in hl.tile([20, 16], block_size=[16, 16]):
                rows = m.begin + hl.arange(m.block_size)
                out[rows, n] = x[m, n]
                shifted[rows + 1, n] = x[m, n]
                ended[rows, n] = x[m, n]
                sums[m.id, n] = x[rows, n].sum(0)
            return out

        x = torch.randn([32, 16], device=DEVICE)
        out = torch.full([32, 16], -7.0, device=DEVICE)
        # The first 20 rows of a longer buffer: row 19 of the tile is shifted
        # to row 20, past the tensor, where a descriptor drops it.
        buffer = torch.full([24, 16], -7.0, device=DEVICE)
        shifted = buffer[:20]
        # The loop ends with this tensor's 20 rows: the masked lanes lie past
        # it, where a descriptor's bounds drop them, so its store keeps a box.
        ended = torch.full([20, 16], -7.0, device=DEVICE)
        sums = torch.zeros([2, 16], device=DEVICE)
        code, result = code_and_output(
            copy_and_sum,
            (x, out, shifted, ended, sums),
            indexing="tensor_descriptor",
        )

        expected = torch.full([32, 16], -7.0, device=DEVICE)
        expected[:20] = x[:20]
        torch.testing.assert_close(result, expected)
        expected_buffer = torch.full([24, 16], -7.0, device=DEVICE)
        expected_buffer[1:20] = x[:19]
        torch.testing.assert_close(buffer, expected_buffer)
        torch.testing.assert_close(ended, x[:20])
        torch.testing.assert_close(
            sums, torch.stack([x[:16].sum(0), x[16:20].sum(0)]), rtol=1e-4, atol=1e-5
        )
        # The plain tile load still goes through a descriptor.
        self.assertIn("x_desc.load(", code)
        self.assertNotIn("out_desc", code)
        self.assertNotIn("shifted_desc", code)
        self.assertIn("ended_desc.store(", code)

    @skipUnlessTensorDescriptor("TensorDescriptor support is required")
    def test_tensor_descriptor_wide_scalars_narrow_as_the_index(self):
        """PyTorch adds a 0-d tensor to an int32 range, and compares one
        with it, in int32: an int64 scalar is narrowed, and two int8 scalars
        are summed in int32. The box origin and the folded bound follow."""

        @helion.kernel(autotune_effort="none", static_shapes=True)
        def copy_rows(
            x: torch.Tensor, bounds: torch.Tensor, steps: torch.Tensor
        ) -> torch.Tensor:
            out = torch.zeros([16, 16], dtype=x.dtype, device=x.device)
            for _ in hl.tile(1, block_size=1):
                rows = hl.arange(16) + steps[0] + steps[1] + bounds[0]
                cols = hl.arange(16)
                row_end = bounds[1]
                out[hl.arange(16), cols] = hl.load(
                    x, [rows, cols], extra_mask=(rows < row_end)[:, None]
                )
            return out

        x = torch.randn([248, 16], device=DEVICE)
        # 100 + 100 leaves int8.
        steps = torch.tensor([100, 100], dtype=torch.int8, device=DEVICE)
        expected = torch.zeros([16, 16], device=DEVICE)
        expected[:12] = x[216:228]
        config = helion.Config(indexing="tensor_descriptor")
        if self._in_ref_eager_mode:
            runner = copy_rows
        else:
            sample = torch.tensor([16, 228], dtype=torch.int64, device=DEVICE)
            bound = copy_rows.bind((x, sample, steps))
            code = bound.to_triton_code(config)
            self.assertEqual(code.count("x_desc.load("), 1)
            runner = bound.compile_config(config)
        for wrap in (0, 2**32):
            bounds = torch.tensor(
                [wrap + 16, wrap + 228], dtype=torch.int64, device=DEVICE
            )
            torch.testing.assert_close(runner(x, bounds, steps), expected)

    @skipUnlessTensorDescriptor("TensorDescriptor support is required")
    def test_tensor_descriptor_store_and_atomic_values_and_dtypes(self):
        """A descriptor takes a value of its box's shape and dtype, and
        Triton's descriptor atomics take some dtypes: a number, a value of
        fewer dims, with dims of one element ahead of the subscript's or
        with a dim of size 1 is expanded, a float32 value into a bfloat16
        tensor is converted, and a float32 maximum keeps the pointer atomic."""

        @helion.kernel(autotune_effort="none", static_shapes=True)
        def fill(
            out: torch.Tensor,
            counts: torch.Tensor,
            totals: torch.Tensor,
            peak: torch.Tensor,
            row: torch.Tensor,
        ) -> torch.Tensor:
            for m, n in hl.tile([16, 16], block_size=[16, 16]):
                out[m, n] = 1.0
                hl.atomic_add(counts, [m, n], 2.0, sem="relaxed")
                hl.atomic_add(totals, [m, n], row[n], sem="relaxed")
                hl.atomic_max(peak, [m, n], row[n][None, :], sem="relaxed")
            for _ in hl.tile(1, block_size=1):
                r = 16 + hl.arange(16)
                c = hl.arange(16)
                hl.store(out, [r, c], row[c], extra_mask=(r < out.size(0))[:, None])
                below = r + 16
                hl.store(
                    out,
                    [below, c],
                    row[c][None, None, :] * 2,
                    extra_mask=(below < out.size(0))[:, None],
                )
            return out

        out = torch.zeros([48, 16], device=DEVICE)
        counts = torch.zeros([16, 16], device=DEVICE)
        totals = torch.ones([16, 16], device=DEVICE, dtype=torch.bfloat16)
        peak = torch.full([16, 16], 4.5, device=DEVICE)
        row = torch.arange(16, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            fill,
            (out, counts, totals, peak, row),
            indexing="tensor_descriptor",
            atomic_indexing="tensor_descriptor",
        )

        expected = torch.ones([48, 16], device=DEVICE)
        expected[16:32] = row
        expected[32:] = row * 2
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(counts, torch.full([16, 16], 2.0, device=DEVICE))
        torch.testing.assert_close(totals, (row + 1).to(torch.bfloat16).expand(16, 16))
        torch.testing.assert_close(peak, row.clamp(min=4.5).expand(16, 16))
        stores = len(re.findall(r"\bout_desc\w*\.store\(", code))
        self.assertTrueIfInNormalMode(stores == 3, f"{stores} descriptor stores")
        self.assertIn("tl.atomic_max(peak", code)
        self.assertNotIn("peak_desc", code)
        if _get_backend() != "tileir":
            # TileIR takes pointer atomics throughout.
            self.assertIn("counts_desc.atomic_add(", code)
            self.assertIn("totals_desc.atomic_add(", code)

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    def test_host_tensor_descriptor_scaled_subtraction_falls_back(self):
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def gather_shifted(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([16], dtype=x.dtype, device=x.device)
            for row in hl.tile(1, block_size=1):
                lane = hl.arange(16)
                index = torch.sub(lane, -16, alpha=2)
                out[lane] = x[row.begin, index]
            return out

        x = torch.randn([1, 64], device=DEVICE)
        code, result = code_and_output(
            gather_shifted,
            (x,),
            indexing=["tensor_descriptor", "pointer"],
            host_tensor_descriptors=True,
        )

        torch.testing.assert_close(result, x[0, 32:48])
        self.assertNotIn("_helion_tensor_descriptor(", code)

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    @skipIfRefEager("Test checks bound kernel specialization cache")
    def test_host_tensor_descriptor_view_alignment_specialization(self):
        def make_copy(indexing: str):
            @helion.kernel(
                autotune_effort="none",
                static_shapes=True,
                config=helion.Config(
                    block_sizes=[16, 16],
                    indexing=indexing,
                    host_tensor_descriptors=True,
                ),
            )
            def copy_view(x: torch.Tensor) -> torch.Tensor:
                view = x.view(16, 128)
                out = torch.empty_like(view)
                for tile in hl.tile(view.size()):
                    out[tile] = view[tile]
                return out

            return copy_view

        aligned = torch.randn([32, 64], device=DEVICE)
        storage = torch.randn(32 * 64 + 1, device=DEVICE)
        unaligned = storage[1:].view(32, 64)
        self.assertNotEqual(unaligned.data_ptr() % 16, 0)
        offset_storage = torch.randn(32 * 64 + 4, device=DEVICE)
        aligned_offset = offset_storage[4:].view(32, 64)
        self.assertEqual(aligned_offset.data_ptr() % 16, 0)
        self.assertNotEqual(aligned_offset.storage_offset(), 0)

        copy_view = make_copy("tensor_descriptor")
        aligned_code, aligned_result = code_and_output(copy_view, (aligned,))
        torch.testing.assert_close(aligned_result, aligned.view(16, 128))
        self.assertIn("_helion_tensor_descriptor(view", aligned_code)
        aligned_bound = copy_view.bind((aligned,))

        unaligned_code, unaligned_result = code_and_output(copy_view, (unaligned,))
        torch.testing.assert_close(unaligned_result, unaligned.view(16, 128))
        self.assertNotIn("_helion_tensor_descriptor(view", unaligned_code)
        self.assertIsNot(aligned_bound, copy_view.bind((unaligned,)))

        aligned_offset_code, aligned_offset_result = code_and_output(
            copy_view, (aligned_offset,)
        )
        torch.testing.assert_close(aligned_offset_result, aligned_offset.view(16, 128))
        self.assertNotIn("_helion_tensor_descriptor(view", aligned_offset_code)
        self.assertIsNot(aligned_bound, copy_view.bind((aligned_offset,)))

        pointer_copy_view = make_copy("pointer")
        pointer_bound = pointer_copy_view.bind((aligned,))
        torch.testing.assert_close(
            pointer_copy_view(unaligned), unaligned.view(16, 128)
        )
        self.assertIs(pointer_bound, pointer_copy_view.bind((unaligned,)))

    @skipIfRefEager("Test checks generated code and bound kernel specialization")
    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfTileIR("TileIR loads a view past its input's base through pointers")
    def test_tensor_descriptor_on_view_past_input_base(self):
        """A view starting a multiple of 16 bytes past its input shares the
        input's alignment guard and loads through a tensor descriptor; a view
        4 bytes past does not.  An input with a misaligned base binds another
        kernel, which loads the view and the input through pointers; one at a
        storage offset another, which loads only the view through pointers."""

        @helion.kernel(
            config=helion.Config(block_sizes=[16, 16], indexing="tensor_descriptor"),
            static_shapes=True,
        )
        def add_view(x: torch.Tensor, start: hl.constexpr) -> torch.Tensor:
            view = x.view(-1)[start : start + 32 * 64].view(32, 64)
            out = torch.empty_like(view)
            for tile in hl.tile(view.size()):
                out[tile] = view[tile] + x[tile]
            return out

        def add(x: torch.Tensor, start: int) -> int:
            code, result = code_and_output(add_view, (x, start))
            view = x.view(-1)[start : start + 32 * 64].view(32, 64)
            torch.testing.assert_close(result, view + x[:32])
            return code.count(get_tensor_descriptor_fn_name())

        x = torch.randn(33, 64, device=DEVICE)
        # The store and the load of ``x`` go through descriptors; of the views,
        # only the 16-byte offset one does.
        direct = add(x, 1)
        self.assertEqual(add(x, 4), direct + 1)
        bound = add_view.bind((x, 4))
        storage = torch.randn(34 * 64, device=DEVICE)
        for offset, descriptors in ((1, direct - 1), (4, direct)):
            owner = storage[offset : offset + x.numel()].view(33, 64)
            self.assertEqual(add(owner, 4), descriptors)
            self.assertIsNot(bound, add_view.bind((owner, 4)))

    @skipIfRefEager("Test checks generated code and bound kernel specialization")
    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfTileIR("TileIR loads views of inputs through pointers")
    def test_tensor_descriptor_on_views_of_aliased_inputs(self):
        """Two arguments that are row blocks of one tensor (dynamic shapes
        trace them into one storage) each own the views derived from them:
        the views load through tensor descriptors keyed on each argument's
        own base alignment. A binding traced with symbolic offsets also
        serves separate allocations and other aligned offsets. A misaligned
        argument binds another kernel, which loads its view through pointers."""

        @helion.kernel(
            config=helion.Config(block_sizes=[16, 16], indexing="tensor_descriptor"),
            static_shapes=False,
        )
        def add_views(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            hl.specialize(a.size())
            hl.specialize(a.stride())
            hl.specialize(b.size())
            hl.specialize(b.stride())
            va = a.view(a.size(0) * 2, a.size(1) // 2)
            vb = b.view(b.size(0) * 2, b.size(1) // 2)
            out = torch.empty_like(va)
            for tile in hl.tile(va.size()):
                out[tile] = va[tile] + vb[tile]
            return out

        def add(a: torch.Tensor, b: torch.Tensor) -> int:
            code, result = code_and_output(add_views, (a, b))
            torch.testing.assert_close(result, (a + b).view(64, 32))
            return code.count(get_tensor_descriptor_fn_name())

        # PyTorch can specialize an initial zero storage offset even with
        # dynamic sizes. Start both arguments at a nonzero offset to exercise
        # descriptor reuse when their offsets are symbolic.
        weight = torch.randn(72, 64, device=DEVICE)
        aliased = (weight[4:36], weight[36:68])
        # The store and both views' loads go through descriptors.
        self.assertEqual(add(*aliased), 3)
        bound = add_views.bind(aliased)
        shifted = torch.randn(72, 64, device=DEVICE)
        for a, b in (
            (weight[:32], weight[32:64]),
            (torch.randn(32, 64, device=DEVICE), torch.randn(32, 64, device=DEVICE)),
            (shifted[8:40], shifted[40:]),
        ):
            self.assertEqual(add(a, b), 3)
            self.assertIs(add_views.bind((a, b)), bound)
        flat = torch.randn(64 * 64 + 1, device=DEVICE)
        a, b = flat[: 32 * 64].view(32, 64), flat[32 * 64 + 1 :].view(32, 64)
        self.assertNotEqual(b.data_ptr() % 16, 0)
        self.assertEqual(add(a, b), 2)
        self.assertIsNot(add_views.bind((a, b)), bound)

        # Also start at zero. A trace that specializes that zero can rebind
        # for a later offset. The two aligned views still use descriptors.
        add_views.reset()
        zero = (weight[:32], weight[32:64])
        self.assertEqual(add(*zero), 3)
        bound = add_views.bind(zero)
        separate = (torch.randn_like(zero[0]), torch.randn_like(zero[1]))
        self.assertEqual(add(*separate), 3)
        self.assertIs(add_views.bind(separate), bound)
        self.assertEqual(add(shifted[8:40], shifted[40:]), 3)
        self.assertEqual(add(a, b), 2)

    @skipIfRefEager("Test checks generated code and bound kernel specialization")
    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfTileIR("TileIR loads views of inputs through pointers")
    def test_tensor_descriptor_on_view_of_shared_storage_keys_storage_bases(self):
        """A view whose offset names one argument's (``a``) but which host
        code builds over another's (``b``) storage: traced with both in one
        storage, ``a`` owns it, and a later call passing them separately puts
        it in ``b``'s storage.  The binding also keys every candidate storage
        base, so ``b`` in a storage 4 bytes past a 16-byte boundary rebinds
        (the view then loads through pointers), whichever binding the
        signature saw first."""

        def make():
            @helion.kernel(
                config=helion.Config(
                    block_sizes=[16, 16], indexing="tensor_descriptor"
                ),
                static_shapes=False,
            )
            def add_cross(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
                hl.specialize(x.size())
                hl.specialize(x.stride())
                hl.specialize(a.size())
                hl.specialize(a.stride())
                hl.specialize(b.size())
                hl.specialize(b.stride())
                vb = b.as_strided(b.size(), b.stride(), a.storage_offset() + 4)
                out = torch.empty_like(a)
                for tile in hl.tile(a.size()):
                    out[tile] = a[tile] + vb[tile] + x[tile]
                return out

            return add_cross

        def run(kernel, x, a, b) -> int:
            code, result = code_and_output(kernel, (x, a, b))
            vb = b.as_strided(b.size(), b.stride(), a.storage_offset() + 4)
            torch.testing.assert_close(result, a + vb + x)
            return code.count(get_tensor_descriptor_fn_name())

        def rand(*size: int) -> torch.Tensor:
            return torch.randn(*size, device=DEVICE)

        def misaligned() -> torch.Tensor:
            return rand(32 * 64 + 1)[1:].view(32, 64)

        def odd_storage() -> torch.Tensor:
            storage = rand(32 * 64 + 64).untyped_storage()[4:]
            b = torch.empty(0, device=DEVICE).set_(storage, 3, (32, 64), (64, 1))
            self.assertEqual(b.data_ptr() % 16, 0)
            return b

        weight = rand(72, 64)
        # Aliased first: every operand loads through a descriptor.
        kernel = make()
        self.assertEqual(run(kernel, rand(32, 64), weight[:32], weight[32:64]), 4)
        aliased = kernel.bind((rand(32, 64), weight[:32], weight[32:64]))
        args = (rand(32, 64), rand(32, 64), odd_storage())
        self.assertEqual(run(kernel, *args), 3)
        self.assertIsNot(kernel.bind(args), aliased)
        # Separate first; the aliased binding (another key: ``x`` is
        # misaligned) adds the storage-base guards to the signature's key.
        kernel = make()
        # Independent nonzero offsets cannot prove the cross-storage view
        # aligned. A zero offset may be a constant on newer Torch versions.
        self.assertEqual(
            run(kernel, rand(32, 64), rand(40, 64)[1:33], rand(40, 64)[2:34]), 3
        )
        self.assertEqual(run(kernel, rand(32, 64), rand(32, 64), rand(40, 64)[:32]), 3)
        self.assertEqual(run(kernel, misaligned(), weight[:32], weight[32:64]), 3)
        aliased = kernel.bind((misaligned(), weight[:32], weight[32:64]))
        args = (misaligned(), rand(32, 64), odd_storage())
        self.assertEqual(run(kernel, *args), 2)
        self.assertIsNot(kernel.bind(args), aliased)

        # A fresh zero-offset trace may prove the aligned load through b.
        # Passing an odd storage base still requires a pointer for that load.
        kernel = make()
        x, a, b = rand(32, 64), rand(32, 64), rand(40, 64)[:32]
        self.assertIn(run(kernel, x, a, b), (3, 4))
        self.assertEqual(run(kernel, x, a, odd_storage()), 3)

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    @skipIfRefEager("Test checks bound kernel specialization cache")
    def test_host_tensor_descriptor_view_alignment_dynamic_shapes(self):
        # Start at a nonzero offset so it stays symbolic. The view still
        # starts at the input's guarded base.
        @helion.kernel(
            autotune_effort="none",
            static_shapes=False,
            config=helion.Config(
                block_sizes=[16, 16],
                indexing="tensor_descriptor",
                host_tensor_descriptors=True,
            ),
        )
        def copy_view(x: torch.Tensor) -> torch.Tensor:
            hl.specialize(x.size())
            hl.specialize(x.stride())
            view = x.view(16, 128)
            out = torch.empty_like(view)
            for tile in hl.tile(view.size()):
                out[tile] = view[tile]
            return out

        aligned = torch.randn(33, 64, device=DEVICE)[1:]
        storage = torch.randn(32 * 64 + 1, device=DEVICE)
        unaligned = storage[1:].view(32, 64)

        for tensor in (aligned, torch.randn_like(aligned)):
            copy_view.reset()
            aligned_code, aligned_result = code_and_output(copy_view, (tensor,))
            torch.testing.assert_close(aligned_result, tensor.view(16, 128))
            self.assertIn("_helion_tensor_descriptor(view", aligned_code)

        unaligned_code, unaligned_result = code_and_output(copy_view, (unaligned,))
        torch.testing.assert_close(unaligned_result, unaligned.view(16, 128))
        self.assertNotIn("_helion_tensor_descriptor(view", unaligned_code)
        self.assertIsNot(copy_view.bind((aligned,)), copy_view.bind((unaligned,)))

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    @skipIfRefEager("Test checks keyed dispatch specialization")
    def test_keyed_dispatch_rechecks_descriptor_alignment_every_call(self):
        def make_copy(view_input: bool):
            settings = {
                "autotune_effort": "none",
                "static_shapes": False,
                "key": lambda x: x.size(0) > 16,
                "config": helion.Config(
                    block_sizes=[16, 16],
                    indexing=["tensor_descriptor", "pointer"],
                    host_tensor_descriptors=True,
                ),
            }

            @helion.kernel(**settings)
            def copy(x: torch.Tensor) -> torch.Tensor:
                out = torch.empty_like(x)
                for tile in hl.tile(x.size()):
                    out[tile] = x[tile]
                return out

            @helion.kernel(**{**settings, "static_shapes": True})
            def copy_view(x: torch.Tensor) -> torch.Tensor:
                # A view has no direct source: its guard also requires a zero
                # storage offset.
                view = x.view(32, 64)
                out = torch.empty_like(view)
                for tile in hl.tile(view.size()):
                    out[tile] = view[tile]
                return out

            return copy_view if view_input else copy

        aligned = torch.randn([32, 64], device=DEVICE)
        storage = torch.randn(32 * 64 + 4, device=DEVICE)
        unaligned = storage[1 : 32 * 64 + 1].view(32, 64)
        aligned_offset = storage[4:].view(32, 64)
        self.assertNotEqual(unaligned.data_ptr() % 16, 0)
        self.assertEqual(aligned_offset.data_ptr() % 16, 0)
        for view_input in (False, True):
            copy = make_copy(view_input)
            inputs = (aligned, unaligned, aligned_offset)
            # Identical exact metadata: only the base pointer (and storage
            # offset) tells the inputs apart on a warm keyed dispatch.
            for _ in range(3):
                for x in inputs:
                    torch.testing.assert_close(copy(x), x)
            keys = [copy._fast_dispatch_key((x,)) for x in inputs]
            self.assertEqual(len({key[:-1] for key in keys}), 1)
            self.assertEqual(len(copy._fast_dispatch_schemas), 1)
            bounds = [copy._dispatch_cache[key] for key in keys]
            self.assertIsNot(bounds[0], bounds[1])
            self.assertIn(
                "_helion_tensor_descriptor(",
                bounds[0].to_triton_code(bounds[0]._config),
            )
            self.assertNotIn(
                "_helion_tensor_descriptor(",
                bounds[1].to_triton_code(bounds[1]._config),
            )
            # A nonzero storage offset only matters without a direct source.
            self.assertIs(bounds[2], bounds[1] if view_input else bounds[0])

    @skipIfRefEager("Test checks generated code and bound kernel specialization")
    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfTileIR("TileIR loads views of inputs through pointers")
    def test_later_binding_alignment_guards_join_the_dispatch_key(self):
        """Bindings of one signature can key different alignment guards: the
        key does not tell views of one tensor from separate allocations.  A
        later binding's guards join the key, so a call that breaks one of them
        rebinds instead of reusing that binding."""

        @helion.kernel(
            config=helion.Config(block_sizes=[16, 16], indexing="tensor_descriptor"),
            static_shapes=False,
        )
        def add_views(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
            hl.specialize(x.size())
            hl.specialize(x.stride())
            hl.specialize(a.size())
            hl.specialize(a.stride())
            hl.specialize(b.size())
            hl.specialize(b.stride())
            va = a.view(a.size(0) * 2, a.size(1) // 2)
            vb = b.view(b.size(0) * 2, b.size(1) // 2)
            out = torch.empty_like(va)
            for tile in hl.tile(va.size()):
                out[tile] = va[tile] + vb[tile] + x[tile]
            return out

        def run(x, a, b) -> int:
            code, result = code_and_output(add_views, (x, a, b))
            torch.testing.assert_close(result, (a + b).view(64, 32) + x)
            return code.count(get_tensor_descriptor_fn_name())

        def misaligned(*size: int) -> torch.Tensor:
            return torch.randn(32 * 64 + 1, device=DEVICE)[1:].view(*size)

        weight = torch.randn(64, 64, device=DEVICE)
        run(torch.randn(64, 32, device=DEVICE), weight[:32], weight[32:])
        # Another key (``x`` misaligned): a binding whose views load through
        # descriptors.
        separate = (torch.randn(32, 64, device=DEVICE) for _ in range(2))
        args = (misaligned(64, 32), *separate)
        self.assertEqual(run(*args), 3)
        bound = add_views.bind(args)
        args = (
            misaligned(64, 32),
            misaligned(32, 64),
            torch.randn(32, 64, device=DEVICE),
        )
        self.assertEqual(run(*args), 2)
        self.assertIsNot(add_views.bind(args), bound)

    @skipIfRefEager("Test checks generated code and bound kernel specialization")
    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfTileIR("TileIR loads views of inputs through pointers")
    def test_first_binding_alignment_guards_join_a_schema_of_guard_facts(self):
        """A bound kernel that no bind made generates its code, whose
        broadcast of ``row`` is a shape guard: the guard facts become the
        schema of a signature that has none.  The signature's first bind
        adds the alignment guards of its trace to that schema, so a call
        with a misaligned ``x`` rebinds and loads it through pointers."""

        @helion.kernel(
            config=helion.Config(block_sizes=[16, 16], indexing="tensor_descriptor"),
            static_shapes=False,
        )
        def add_row(x: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile(x.size()):
                out[tile_m, tile_n] = x[tile_m, tile_n] + row[tile_m, tile_n]
            return out

        def run(x: torch.Tensor) -> int:
            code, result = code_and_output(add_row, (x, row))
            torch.testing.assert_close(result, x + row)
            return code.count(get_tensor_descriptor_fn_name())

        x = torch.randn(32, 64, device=DEVICE)
        row = torch.randn(1, 64, device=DEVICE)
        direct = BoundKernel(add_row, (x, row))
        self.assertNotIn(direct._base_spec_key, add_row._specialize_extra)
        direct.to_code()
        self.assertTrue(add_row._specialize_extra[direct._base_spec_key])
        self.assertGreater(run(x), 0)
        bound = add_row.bind((x, row))
        misaligned = torch.randn(32 * 64 + 1, device=DEVICE)[1:].view(32, 64)
        self.assertNotEqual(misaligned.data_ptr() % 16, 0)
        # Ahead of the launch: the aligned binding's code on this view is a
        # CUDA misaligned address.
        self.assertIsNot(add_row.bind((misaligned, row)), bound)
        self.assertEqual(run(misaligned), 0)
        self.assertIs(add_row.bind((x, row)), bound)

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    def test_host_tensor_descriptor_dynamic_output_falls_back(self):
        @helion.kernel(
            static_shapes=False,
            autotune_effort="none",
            config=helion.Config(
                block_sizes=[16, 16],
                indexing="tensor_descriptor",
                host_tensor_descriptors=True,
            ),
        )
        def fill(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = 1.0
            return out

        x = torch.randn([32, 64], device=DEVICE)
        code, result = code_and_output(fill, (x,))
        torch.testing.assert_close(result, torch.ones_like(x))
        self.assertNotIn("_helion_tensor_descriptor(", code)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_permutation_when_stride_one_not_last(self):
        """Test that permutation is applied when stride==1 is not the last dimension."""

        @helion.kernel(autotune_effort="none")
        def kernel_with_permutation(x: torch.Tensor) -> torch.Tensor:
            result = torch.zeros_like(x)
            for tile in hl.tile(x.size()):
                result[tile] = x[tile] + 1.0
            return result

        # Create tensor where stride==1 is the first dimension (not last)
        # This should trigger permutation logic
        x_base = torch.randn([8, 16], device=DEVICE, dtype=torch.float32)
        x = x_base.t().contiguous().t()  # This creates stride=[1, 8]

        # Verify the stride pattern we want
        self.assertEqual(x.stride(), (1, 8))
        self.assertEqual(x.stride(0), 1)  # First dimension has stride 1
        self.assertEqual(x.stride(1), 8)  # Second dimension has stride 8

        code, result = code_and_output(
            kernel_with_permutation,
            (x,),
            indexing="tensor_descriptor",
            block_sizes=[8, 8],
        )

        # Check that the result is correct
        expected = x + 1.0
        torch.testing.assert_close(result, expected)

        # Check that the generated code contains permutation calls
        self.assertIn(get_tensor_descriptor_fn_name(), code)
        # The tensor descriptor should be created with permuted dimensions
        # (sizes and strides should be reordered so stride==1 dim is last)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_no_permutation_when_stride_one_already_last(self):
        """Test that no permutation is applied when stride==1 is already last."""

        @helion.kernel(autotune_effort="none")
        def kernel_no_permutation(x: torch.Tensor) -> torch.Tensor:
            result = torch.zeros_like(x)
            for tile in hl.tile(x.size()):
                result[tile] = x[tile] * 2.0
            return result

        # Create tensor where stride==1 is already the last dimension
        x = torch.randn([8, 16], device=DEVICE, dtype=torch.float32)

        # Verify the stride pattern (last dimension should have stride 1)
        self.assertEqual(x.stride(), (16, 1))
        self.assertEqual(x.stride(-1), 1)  # Last dimension has stride 1

        code, result = code_and_output(
            kernel_no_permutation,
            (x,),
            indexing="tensor_descriptor",
            block_sizes=[8, 8],
        )

        # Check that the result is correct
        expected = x * 2.0
        torch.testing.assert_close(result, expected)

        # Check that the generated code contains tensor descriptor
        self.assertIn(get_tensor_descriptor_fn_name(), code)
        # Should not contain permute calls since no permutation needed
        self.assertNotIn("tl.permute", code)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfRefEager("Test checks the code and the bound kernel specialization cache")
    def test_bool_tensor_keeps_pointer_indexing(self):
        """A bool tensor's ``*i1`` pointer has no byte size for a Triton
        descriptor (``make_tensor_descriptor`` counts "256 * 0 = 0 bytes"),
        so a bool mask loads through its pointer while the float operands
        beside it take descriptors, and a misaligned mask reuses the bound
        kernel of an aligned one: their code is the same."""
        config = helion.Config(block_sizes=[1, 32], indexing="tensor_descriptor")

        @helion.kernel(autotune_effort="none", static_shapes=True, config=config)
        def masked_rows(scores: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
            b, q, _ = scores.shape
            out = torch.empty_like(scores)
            for tile_b, tile_q in hl.tile([b, q]):
                mask = keep[tile_b, tile_q, :].to(torch.float32)
                out[tile_b, tile_q, :] = scores[tile_b, tile_q, :] * mask
            return out

        scores = torch.randn([4, 64, 256], device=DEVICE, dtype=torch.float32)
        keep = torch.rand([4, 64, 256], device=DEVICE) > 0.5
        storage = torch.rand(4 * 64 * 256 + 1, device=DEVICE) > 0.5
        unaligned = storage[1:].view(4, 64, 256)
        self.assertNotEqual(unaligned.data_ptr() % 16, 0)
        bound = masked_rows.bind((scores, keep))
        code = bound.to_triton_code(config)
        self.assertIn(f"{get_tensor_descriptor_fn_name()}(scores,", code)
        self.assertNotIn(f"{get_tensor_descriptor_fn_name()}(keep,", code)
        self.assertIs(bound, masked_rows.bind((scores, unaligned)))
        torch.testing.assert_close(masked_rows(scores, keep), scores * keep)
        torch.testing.assert_close(masked_rows(scores, unaligned), scores * unaligned)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_3d_tensor_permutation(self):
        """Test permutation with 3D tensor where stride==1 is in middle."""

        @helion.kernel(autotune_effort="none")
        def kernel_3d_permutation(x: torch.Tensor) -> torch.Tensor:
            result = torch.zeros_like(x)
            for tile in hl.tile(x.size()):
                result[tile] = x[tile] + 10.0
            return result

        # Create 3D tensor where stride==1 is the middle dimension
        # We'll use as_strided to create a tensor with stride pattern [64, 1, 4]
        # This gives byte strides [256, 4, 16] where 256%16==0 and 16%16==0
        storage_size = 4 * 8 * 16  # Enough storage for the tensor
        base_tensor = torch.randn(storage_size, device=DEVICE, dtype=torch.float32)
        x = base_tensor.as_strided([4, 8, 4], [64, 1, 4])

        # Block sizes must not exceed tensor dim sizes — tensor descriptors
        # require boxDim[i] <= tensorDim[i] in every dimension.
        code, result = code_and_output(
            kernel_3d_permutation,
            (x,),
            indexing="tensor_descriptor",
            block_sizes=[4, 8, 4],
        )

        # Check correctness
        expected = x + 10.0
        torch.testing.assert_close(result, expected)

        # Should contain both tensor descriptor and permute operations
        self.assertIn(get_tensor_descriptor_fn_name(), code)
        self.assertIn("tl.permute", code)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_permuted_view_leading_batch_dim(self):
        """A permuted view's leading descriptor dim (block 1) lies outside the
        box's tile dims, so it needs no 16-byte extent."""

        @helion.kernel(autotune_effort="none")
        def kernel_split_rows(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            rows, splits, width = out.size(1), out.size(0), x.size(1) // out.size(0)
            # (split, row, column) view of (row, split * width).
            xs = x.view(rows, splits, width).permute(1, 0, 2)
            for tile_s, tile_r, tile_c in hl.tile([splits, rows, width]):
                out[tile_s, tile_r, tile_c] = xs[tile_s, tile_r, tile_c] * 2
            return out

        x = torch.randn([16, 512], device=DEVICE, dtype=HALF_DTYPE)
        out = torch.empty([2, 16, 256], device=DEVICE, dtype=HALF_DTYPE)
        code, result = code_and_output(
            kernel_split_rows,
            (x, out),
            indexing="tensor_descriptor",
            block_sizes=[1, 16, 64],
        )
        torch.testing.assert_close(result, x.view(16, 2, 256).permute(1, 0, 2) * 2)
        self.assertIn(get_tensor_descriptor_fn_name(), code)
        self.assertNotIn("tl.load(", code)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_matrix_transpose_case(self):
        """Test a common case: transposed matrix operations."""

        @helion.kernel(autotune_effort="none")
        def kernel_transpose_case(x: torch.Tensor) -> torch.Tensor:
            result = torch.zeros_like(x)
            for tile in hl.tile(x.size()):
                result[tile] = x[tile] * x[tile]  # Element-wise square
            return result

        # Create a transposed matrix (common in many GPU kernels)
        x_orig = torch.randn([16, 12], device=DEVICE, dtype=torch.float32)
        x = x_orig.t()  # Transpose: shape=[12, 16], stride=[1, 12]

        # Verify this is the problematic case: stride==1 is first, not last
        self.assertEqual(x.shape, (12, 16))
        self.assertEqual(x.stride(), (1, 12))

        code, result = code_and_output(
            kernel_transpose_case,
            (x,),
            indexing="tensor_descriptor",
            block_sizes=[8, 8],
        )

        # Check correctness
        expected = x * x
        torch.testing.assert_close(result, expected)

        # Should handle the permutation properly
        self.assertIn(get_tensor_descriptor_fn_name(), code)
        self.assertIn("tl.permute", code)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_permutation_with_different_block_sizes(self):
        """Test that permutation works correctly with different block sizes."""

        @helion.kernel(autotune_effort="none")
        def kernel_different_blocks(x: torch.Tensor) -> torch.Tensor:
            result = torch.zeros_like(x)
            for tile in hl.tile(x.size()):
                result[tile] = x[tile] + 5.0
            return result

        # Create tensor where stride==1 is not last
        x_base = torch.randn([12, 24], device=DEVICE, dtype=torch.float32)
        x = x_base.t().contiguous().t()  # stride=[1, 12]

        self.assertEqual(x.stride(), (1, 12))

        code, result = code_and_output(
            kernel_different_blocks,
            (x,),
            indexing="tensor_descriptor",
            block_sizes=[8, 8],
        )

        expected = x + 5.0
        torch.testing.assert_close(result, expected)

        # Should contain permutation and tensor descriptor
        self.assertIn(get_tensor_descriptor_fn_name(), code)
        self.assertIn("tl.permute", code)

        # The block sizes should also be permuted in the tensor descriptor
        # This is important for correctness

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfTileIR("tileir backend will ignore `range_num_stages` hints")
    def test_multistage_range_tensor_descriptor(self):
        @helion.kernel(
            config=helion.Config(
                block_sizes=[4, 256],
                indexing="tensor_descriptor",
                num_stages=4,
                num_warps=4,
                pid_type="flat",
                range_flattens=[None, False],
                range_multi_buffers=[None, False],
                range_num_stages=[0, 4],
                range_unroll_factors=[0, 0],
                range_warp_specializes=[],
            ),
            static_shapes=True,
        )
        def jsd_forward_kernel(
            _input: torch.Tensor,
            target: torch.Tensor,
            shift_labels: torch.Tensor | None = None,
            beta: float = 0.5,
            ignore_index: int = -100,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            BT, V = _input.shape
            assert target.shape == _input.shape, (
                f"Shape mismatch: {target.shape} != {_input.shape}"
            )
            block_size_n = hl.register_block_size(V)
            block_size_m = hl.register_block_size(BT)

            loss = torch.zeros([BT], dtype=torch.float32, device=_input.device)
            dX = torch.empty_like(loss)

            one_minus_beta = 1 - beta

            n_non_ignore = float(BT)
            if shift_labels is not None:
                n_non_ignore = float((shift_labels != ignore_index).sum().item())
                if n_non_ignore == 0:
                    return torch.zeros(
                        [], dtype=_input.dtype, device=_input.device
                    ), torch.zeros_like(_input)

            for tile_bt in hl.tile(BT, block_size=block_size_m):
                if shift_labels is not None:
                    if shift_labels[tile_bt] == ignore_index:
                        for tile_X in hl.tile(V):
                            dX[tile_bt, tile_X] = 0.0
                        continue
                intermediate_loss = hl.zeros(
                    [tile_bt, block_size_n], dtype=torch.float32
                )
                intermediate_dX = hl.zeros([tile_bt, block_size_n], dtype=_input.dtype)
                for tile_v in hl.tile(V, block_size=block_size_n):
                    X = _input[tile_bt, tile_v]
                    Y = target[tile_bt, tile_v]

                    if beta == 0.0:
                        Y_max = torch.amax(Y, dim=0)
                        Y_shift = Y - Y_max
                        Y_prob = torch.exp(Y_shift) * torch.exp(Y_max)
                        intermediate_loss += Y_prob * (Y - X)
                        intermediate_dX += -Y_prob
                    elif beta == 1.0:
                        X_max = torch.amax(X, dim=0)
                        X_shift = X - X_max
                        X_prob = torch.exp(X_shift) * torch.exp(X_max)
                        intermediate_loss += X_prob * (X - Y)
                        intermediate_dX += intermediate_loss + X_prob
                    else:
                        Q = torch.exp(X)
                        P = torch.exp(Y)

                        beta_P = beta * P
                        one_minus_beta_Q = one_minus_beta * Q
                        M = beta_P + one_minus_beta_Q
                        log_M = torch.log(M)
                        x_minus_log_m = X - log_M
                        kl_q_m = one_minus_beta_Q * x_minus_log_m

                        intermediate_loss += beta_P * (Y - log_M) + kl_q_m
                        intermediate_dX += kl_q_m

                scale = 1.0 / n_non_ignore
                loss[tile_bt] = torch.sum(intermediate_loss * scale, dim=1)
                dX[tile_bt] = torch.sum(intermediate_dX * scale, dim=1)

            final_loss = torch.sum(loss)
            return final_loss, dX

        vocab = 512
        batch = 512
        log_q = torch.randn(batch, vocab, device=DEVICE).log_softmax(dim=-1)
        log_p = torch.randn(batch, vocab, device=DEVICE).log_softmax(dim=-1)

        code, (loss, _) = code_and_output(jsd_forward_kernel, (log_q, log_p))
        torch.accelerator.synchronize()

        TorchJSDBaseline = import_example("jsd").TorchJSDBaseline

        baseline = TorchJSDBaseline(beta=0.5, ignore_index=-100).to(DEVICE)
        baseline_loss = baseline(log_q, log_p)

        torch.testing.assert_close(loss, baseline_loss, rtol=5e-2, atol=5e-3)
        self.assertIn(get_tensor_descriptor_fn_name(), code)
        range_stage_values = [
            int(match)
            for line in code.splitlines()
            if "tl.range" in line
            for match in re.findall(r"num_stages=(\d+)", line)
        ]
        # range_num_stages=4 is clamped to 0, so doesn't show up as num_stages in the tl.range call
        self.assertEqual(len(range_stage_values), 0)

        if not supports_host_tensor_descriptor():
            return

        host_config = dict(jsd_forward_kernel.configs[0].config)
        host_config["host_tensor_descriptors"] = True
        host_code, (host_loss, _) = code_and_output(
            jsd_forward_kernel,
            (log_q, log_p),
            **host_config,
        )
        torch.testing.assert_close(host_loss, baseline_loss, rtol=5e-2, atol=5e-3)
        self.assertIn("_helion_tensor_descriptor(", host_code)
        self.assertNotIn(get_tensor_descriptor_fn_name(), host_code)
        host_range_stage_values = [
            int(match)
            for line in host_code.splitlines()
            if "tl.range" in line
            for match in re.findall(r"num_stages=(\d+)", line)
        ]
        self.assertIn(4, host_range_stage_values)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_tiny_matmul_tile_fallback(self) -> None:
        """Tensor descriptor indexing should be rejected when the tile is too small."""

        @helion.kernel(
            config=helion.Config(
                block_sizes=[1, 16, 16],
                indexing="tensor_descriptor",
                l2_groupings=[2],
                loop_orders=[[0, 1]],
                num_stages=4,
                num_warps=1,
                pid_type="persistent_blocked",
                range_flattens=[True, True] if not use_tileir_tunables() else [],
                range_multi_buffers=[False, True] if not use_tileir_tunables() else [],
                range_num_stages=[0, 1] if not use_tileir_tunables() else [],
                range_unroll_factors=[0, 4] if not use_tileir_tunables() else [],
            ),
            static_shapes=True,
        )
        def matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            k2, n = y.size()
            assert k == k2
            out = torch.empty(
                [m, n],
                dtype=torch.promote_types(x.dtype, y.dtype),
                device=x.device,
            )
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc.to(out.dtype)
            return out

        x = torch.randn((64, 64), device=DEVICE, dtype=HALF_DTYPE)
        y = torch.randn((64, 64), device=DEVICE, dtype=HALF_DTYPE)

        code, result = code_and_output(matmul, (x, y))
        torch.accelerator.synchronize()
        expected = torch.matmul(x, y)
        torch.testing.assert_close(result, expected, atol=1e-2, rtol=1e-2)

        # Ensure we fall back to pointer indexing for accesses that would use the
        # 1x16 tile - there should be no tensor descriptor for the x or out tensors.
        self.assertNotIn("x_desc = tl.make_tensor_descriptor", code)
        self.assertNotIn("out_desc = tl.make_tensor_descriptor", code)
        # The K dimension still has a valid tile size, so the column operand can
        # keep using tensor descriptors.
        self.assertIn("y_desc = tl.make_tensor_descriptor", code)

        # A larger tile should still be able to use tensor descriptors
        code_large, result_large = code_and_output(
            matmul,
            (x, y),
            block_sizes=[16, 16, 16],
            indexing="tensor_descriptor",
        )
        torch.accelerator.synchronize()
        torch.testing.assert_close(result_large, expected, atol=1e-2, rtol=1e-2)
        self.assertIn(get_tensor_descriptor_fn_name(), code_large)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_store_operation_permutation(self):
        """Test that store operations also handle permutation correctly."""

        @helion.kernel(autotune_effort="none")
        def kernel_store_permutation(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            # Both tensors might need permutation
            for tile in hl.tile(x.size()):
                y[tile] = x[tile] * 3.0
            return y

        # Create input and output tensors with stride==1 not last
        x_base = torch.randn([8, 12], device=DEVICE, dtype=torch.float32)
        x = x_base.t().contiguous().t()  # stride=[1, 8]

        y_base = torch.zeros([8, 12], device=DEVICE, dtype=torch.float32)
        y = y_base.t().contiguous().t()  # stride=[1, 8]

        self.assertEqual(x.stride(), (1, 8))
        self.assertEqual(y.stride(), (1, 8))

        code, result = code_and_output(
            kernel_store_permutation,
            (x, y),
            indexing="tensor_descriptor",
            block_sizes=[8, 8],
        )

        expected = x * 3.0
        torch.testing.assert_close(result, expected)

        # Should have permutation for both load and store
        self.assertIn(get_tensor_descriptor_fn_name(), code)
        self.assertIn("tl.permute", code)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_attention_tensor_descriptor(self):
        args = (
            torch.randn(1, 16, 512, 64, dtype=HALF_DTYPE, device=DEVICE),
            torch.randn(1, 16, 256, 64, dtype=HALF_DTYPE, device=DEVICE),
            torch.randn(1, 16, 256, 64, dtype=HALF_DTYPE, device=DEVICE),
        )
        check_example(
            "attention",
            args,
            (torch.nn.functional.scaled_dot_product_attention(*args), None),
            emit_code=False,
            block_sizes=[1, 128, 64],
            indexing="tensor_descriptor",
        )

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_attention_td_dynamic(self):
        args = (
            torch.randn(1, 16, 256, 64, dtype=torch.float32, device=DEVICE),
            torch.randn(1, 16, 256, 64, dtype=torch.float32, device=DEVICE),
            torch.randn(1, 16, 256, 64, dtype=torch.float32, device=DEVICE),
        )
        check_example(
            "attention",
            args,
            (torch.nn.functional.scaled_dot_product_attention(*args), None),
            fn_name="attention_dynamic",
            emit_code=False,
            block_sizes=[1, 16, 16],
            indexing="tensor_descriptor",
        )

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_minimum_16_byte_block_size_fallback(self):
        """Test that tensor descriptor falls back when block size is too small."""

        @helion.kernel(autotune_effort="none")
        def kernel_small_block(x: torch.Tensor) -> torch.Tensor:
            result = torch.zeros_like(x)
            for tile in hl.tile(x.size()):
                result[tile] = x[tile] + 1.0
            return result

        # Create a tensor with proper stride alignment
        x = torch.randn([8, 16], device=DEVICE, dtype=torch.float32)

        # Use small block sizes that would result in < 16 bytes in last dimension
        # block_sizes=[4, 2] means last dimension block size = 2
        # 2 * 4 bytes (float32) = 8 bytes < 16 bytes required
        # With the fix, this should fall back to another indexing strategy
        code, result = code_and_output(
            kernel_small_block,
            (x,),
            indexing="tensor_descriptor",  # Request tensor descriptor
            block_sizes=[4, 2],  # Small block size in last dimension
        )

        # Should fall back to block_ptr or pointer indexing instead of tensor descriptor
        # If our fix works, this should NOT contain tensor descriptor
        self.assertNotIn(get_tensor_descriptor_fn_name(), code)

        # But should still work correctly
        expected = x + 1.0
        torch.testing.assert_close(result, expected)

        # Repeat with a 2-byte dtype to ensure the byte-size check scales with
        # dtype, not just element count. block_size=4 gives 4 * 2 = 8 bytes.
        x_half = torch.randn([8, 16], device=DEVICE, dtype=HALF_DTYPE)
        code_half, result_half = code_and_output(
            kernel_small_block,
            (x_half,),
            indexing="tensor_descriptor",
            block_sizes=[4, 4],
        )
        self.assertNotIn(get_tensor_descriptor_fn_name(), code_half)
        torch.testing.assert_close(result_half, x_half + 1.0)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_dynamic_shape_stride_alignment(self):
        """Test that aligned and unaligned strides produce correct results with dynamic shapes.

        When static_shapes=False, _tensor_key buckets sizes to min(s, 2).
        D=1024 and D=2047 both bucket to (2, 2), but D=1024 bf16 has
        16-byte aligned strides while D=2047 does not.  Tensor descriptors
        require 16-byte aligned strides, so these shapes must not share
        a BoundKernel that unconditionally uses tensor descriptors.
        """

        @helion.kernel(
            static_shapes=False,
            autotune_effort="none",
            config=helion.Config(
                block_sizes=[32, 32],
                indexing="tensor_descriptor",
            ),
        )
        def add_one(x: torch.Tensor) -> torch.Tensor:
            result = torch.zeros_like(x)
            for tile in hl.tile(x.size()):
                result[tile] = x[tile] + 1.0
            return result

        # D=1024 bf16: stride(0)=1024, byte_stride=2048, 16-byte aligned
        x_aligned = torch.randn(64, 1024, device=DEVICE, dtype=torch.bfloat16)
        code_aligned, result_aligned = code_and_output(add_one, (x_aligned,))
        torch.testing.assert_close(result_aligned, x_aligned + 1.0)
        self.assertIn(f"x_desc = {get_tensor_descriptor_fn_name()}", code_aligned)

        # D=2047 bf16: stride(0)=2047, byte_stride=4094, NOT 16-byte aligned
        x_unaligned = torch.randn(64, 2047, device=DEVICE, dtype=torch.bfloat16)
        code_unaligned, result_unaligned = code_and_output(add_one, (x_unaligned,))
        torch.testing.assert_close(result_unaligned, x_unaligned + 1.0)
        self.assertNotIn(f"x_desc = {get_tensor_descriptor_fn_name()}", code_unaligned)

        @helion.kernel(
            static_shapes=False,
            autotune_effort="none",
            config=helion.Config(
                block_sizes=[32, 32],
                indexing="tensor_descriptor",
            ),
        )
        def add_one_reverse_order(x: torch.Tensor) -> torch.Tensor:
            result = torch.zeros_like(x)
            for tile in hl.tile(x.size()):
                result[tile] = x[tile] + 1.0
            return result

        code_unaligned_first, result_unaligned_first = code_and_output(
            add_one_reverse_order, (x_unaligned,)
        )
        torch.testing.assert_close(result_unaligned_first, x_unaligned + 1.0)
        self.assertNotIn(
            f"x_desc = {get_tensor_descriptor_fn_name()}", code_unaligned_first
        )

        code_aligned_second, result_aligned_second = code_and_output(
            add_one_reverse_order, (x_aligned,)
        )
        torch.testing.assert_close(result_aligned_second, x_aligned + 1.0)
        self.assertIn(
            f"x_desc = {get_tensor_descriptor_fn_name()}", code_aligned_second
        )

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_dynamic_shape_stride_one_dim_guard(self):
        """Changing stride-one dim within a shape bucket should recompile TD code."""

        @helion.kernel(
            static_shapes=False,
            autotune_effort="none",
            config=helion.Config(
                block_sizes=[8, 8],
                indexing=["tensor_descriptor", "pointer"],
            ),
        )
        def copy_input(x: torch.Tensor) -> torch.Tensor:
            result = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                result[tile] = x[tile]
            return result

        x_contiguous = torch.randn([16, 8], device=DEVICE, dtype=torch.float32)
        x_transposed = torch.randn([8, 16], device=DEVICE, dtype=torch.float32).t()
        self.assertEqual(x_contiguous.stride(), (8, 1))
        self.assertEqual(x_transposed.stride(), (1, 16))

        code_contiguous, result_contiguous = code_and_output(
            copy_input, (x_contiguous,)
        )
        torch.testing.assert_close(result_contiguous, x_contiguous)
        self.assertIn(f"x_desc = {get_tensor_descriptor_fn_name()}", code_contiguous)
        self.assertNotIn("tl.permute", code_contiguous)

        code_transposed, result_transposed = code_and_output(
            copy_input, (x_transposed,)
        )
        torch.testing.assert_close(result_transposed, x_transposed)
        self.assertIn(f"x_desc = {get_tensor_descriptor_fn_name()}", code_transposed)
        self.assertIn("tl.permute", code_transposed)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfRefEager("Test checks bound kernel specialization cache")
    def test_dynamic_tensor_descriptor_reuses_specialization_across_batch_sizes(self):
        """Changing only batch size should not trigger extra dynamic TD specializations."""

        @helion.kernel(
            static_shapes=False,
            autotune_effort="none",
            config=helion.Config(
                block_sizes=[16, 16, 16],
                indexing="tensor_descriptor",
            ),
        )
        def linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            batch, k = x.size()
            k2, n = w.size()
            assert k == k2
            out = torch.empty([batch, n], device=x.device, dtype=x.dtype)
            for tile_b, tile_n in hl.tile([batch, n]):
                acc = hl.zeros([tile_b, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_b, tile_k], w[tile_k, tile_n])
                out[tile_b, tile_n] = acc.to(out.dtype)
            return out

        w = torch.randn([64, 64], device=DEVICE, dtype=HALF_DTYPE)
        xs = [
            torch.randn([32, 64], device=DEVICE, dtype=HALF_DTYPE),
            torch.randn([64, 64], device=DEVICE, dtype=HALF_DTYPE),
            torch.randn([128, 64], device=DEVICE, dtype=HALF_DTYPE),
            torch.randn([32, 64], device=DEVICE, dtype=HALF_DTYPE),
        ]

        code, result = code_and_output(linear, (xs[0], w))
        torch.testing.assert_close(result, xs[0] @ w, atol=1e-1, rtol=1e-2)
        self.assert_tensor_descriptor_used_for(code, "x")
        self.assert_tensor_descriptor_used_for(code, "w")
        self.assertEqual(len(linear._bound_kernels), 1)

        for x in xs[1:]:
            result = linear(x, w)
            torch.testing.assert_close(result, x @ w, atol=1e-1, rtol=1e-2)
            self.assertEqual(len(linear._bound_kernels), 1)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfRefEager("Test checks bound kernel specialization cache")
    def test_pointer_indexing_ignores_tensor_descriptor_layout_specialization(self):
        """Pointer-only configs should not specialize on TD layout predicates."""

        @helion.kernel(
            static_shapes=False,
            autotune_effort="none",
            config=helion.Config(
                block_sizes=[32, 32],
                indexing="pointer",
            ),
        )
        def copy_input(x: torch.Tensor) -> torch.Tensor:
            result = torch.empty(x.size(), device=x.device, dtype=x.dtype)
            for tile in hl.tile(x.size()):
                result[tile] = x[tile]
            return result

        x_aligned = torch.randn([64, 1024], device=DEVICE, dtype=HALF_DTYPE)
        x_unaligned = torch.randn([64, 1025], device=DEVICE, dtype=HALF_DTYPE)[:, :1024]
        self.assertEqual(x_aligned.stride(), (1024, 1))
        self.assertEqual(x_unaligned.stride(), (1025, 1))

        code_aligned, result_aligned = code_and_output(copy_input, (x_aligned,))
        torch.testing.assert_close(result_aligned, x_aligned)
        self.assert_tensor_descriptor_not_used_for(code_aligned, "x")
        bound_aligned = copy_input.bind((x_aligned,))
        self.assertEqual(len(copy_input._bound_kernels), 1)

        result_unaligned = copy_input(x_unaligned)
        torch.testing.assert_close(result_unaligned, x_unaligned)
        self.assertIs(bound_aligned, copy_input.bind((x_unaligned,)))
        self.assertEqual(len(copy_input._bound_kernels), 1)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfRefEager("Test checks bound kernel specialization cache")
    def test_mixed_indexing_only_specializes_tensor_descriptor_operands(self):
        """Mixed configs should only guard tensors used by TD-indexed ops."""

        @helion.kernel(
            static_shapes=False,
            autotune_effort="none",
            config=helion.Config(
                block_sizes=[32, 32],
                indexing=["pointer", "tensor_descriptor", "pointer"],
            ),
        )
        def add_inputs(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            result = torch.empty(x.size(), device=x.device, dtype=x.dtype)
            for tile in hl.tile(x.size()):
                result[tile] = x[tile] + y[tile]
            return result

        x_aligned = torch.randn([64, 1024], device=DEVICE, dtype=HALF_DTYPE)
        x_unaligned = torch.randn([64, 1025], device=DEVICE, dtype=HALF_DTYPE)[:, :1024]
        y_aligned = torch.randn([64, 1024], device=DEVICE, dtype=HALF_DTYPE)
        y_unaligned = torch.randn([64, 1025], device=DEVICE, dtype=HALF_DTYPE)[:, :1024]
        self.assertEqual(x_aligned.stride(), (1024, 1))
        self.assertEqual(x_unaligned.stride(), (1025, 1))
        self.assertEqual(y_aligned.stride(), (1024, 1))
        self.assertEqual(y_unaligned.stride(), (1025, 1))

        code_aligned, result_aligned = code_and_output(
            add_inputs, (x_aligned, y_aligned)
        )
        torch.testing.assert_close(result_aligned, x_aligned + y_aligned)
        self.assert_tensor_descriptor_not_used_for(code_aligned, "x")
        self.assert_tensor_descriptor_used_for(code_aligned, "y")
        bound_aligned = add_inputs.bind((x_aligned, y_aligned))
        self.assertEqual(len(add_inputs._bound_kernels), 1)

        result_x_unaligned = add_inputs(x_unaligned, y_aligned)
        torch.testing.assert_close(result_x_unaligned, x_unaligned + y_aligned)
        self.assertIs(bound_aligned, add_inputs.bind((x_unaligned, y_aligned)))
        self.assertEqual(len(add_inputs._bound_kernels), 1)

        code_y_unaligned, result_y_unaligned = code_and_output(
            add_inputs, (x_aligned, y_unaligned)
        )
        torch.testing.assert_close(result_y_unaligned, x_aligned + y_unaligned)
        self.assert_tensor_descriptor_not_used_for(code_y_unaligned, "y")
        self.assertIsNot(bound_aligned, add_inputs.bind((x_aligned, y_unaligned)))
        self.assertEqual(len(add_inputs._bound_kernels), 2)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfRefEager("Test checks bound kernel specialization cache")
    def test_dynamic_shape_layout_signature_controls_specialization(self):
        """Dynamic TD should specialize on layout predicates but reuse matching layouts."""

        @helion.kernel(
            static_shapes=False,
            autotune_effort="none",
            config=helion.Config(
                block_sizes=[32, 32],
                indexing=["tensor_descriptor", "pointer"],
            ),
        )
        def copy_input(x: torch.Tensor) -> torch.Tensor:
            result = torch.empty(x.size(), device=x.device, dtype=x.dtype)
            for tile in hl.tile(x.size()):
                result[tile] = x[tile]
            return result

        x_aligned = torch.randn([64, 1024], device=DEVICE, dtype=HALF_DTYPE)
        x_aligned_2 = torch.randn([64, 1024], device=DEVICE, dtype=HALF_DTYPE)
        x_unaligned = torch.randn([64, 1025], device=DEVICE, dtype=HALF_DTYPE)[:, :1024]
        x_aligned_3 = torch.randn([64, 1024], device=DEVICE, dtype=HALF_DTYPE)

        self.assertEqual(x_aligned.stride(), (1024, 1))
        self.assertEqual(x_aligned_2.stride(), (1024, 1))
        self.assertEqual(x_unaligned.stride(), (1025, 1))
        self.assertEqual(x_aligned_3.stride(), (1024, 1))

        code_aligned, result_aligned = code_and_output(copy_input, (x_aligned,))
        torch.testing.assert_close(result_aligned, x_aligned)
        self.assert_tensor_descriptor_used_for(code_aligned, "x")
        bound_aligned = copy_input.bind((x_aligned,))
        self.assertEqual(len(copy_input._bound_kernels), 1)

        result_aligned_2 = copy_input(x_aligned_2)
        torch.testing.assert_close(result_aligned_2, x_aligned_2)
        self.assertIs(bound_aligned, copy_input.bind((x_aligned_2,)))
        self.assertEqual(len(copy_input._bound_kernels), 1)

        code_unaligned, result_unaligned = code_and_output(copy_input, (x_unaligned,))
        torch.testing.assert_close(result_unaligned, x_unaligned)
        self.assert_tensor_descriptor_not_used_for(code_unaligned, "x")
        self.assertIsNot(bound_aligned, copy_input.bind((x_unaligned,)))
        self.assertEqual(len(copy_input._bound_kernels), 2)

        result_aligned_3 = copy_input(x_aligned_3)
        torch.testing.assert_close(result_aligned_3, x_aligned_3)
        self.assertIs(bound_aligned, copy_input.bind((x_aligned_3,)))
        self.assertEqual(len(copy_input._bound_kernels), 2)

        storage = torch.randn(64 * 1024 + 1, device=DEVICE, dtype=HALF_DTYPE)
        x_offset = storage[1:].view(64, 1024)
        self.assertEqual(x_offset.stride(), x_aligned.stride())
        self.assertNotEqual(x_offset.data_ptr() % 16, 0)
        code_offset, result_offset = code_and_output(copy_input, (x_offset,))
        torch.testing.assert_close(result_offset, x_offset)
        self.assert_tensor_descriptor_not_used_for(code_offset, "x")
        self.assertEqual(len(copy_input._bound_kernels), 3)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_tensor_descriptor_container_inputs_static_and_dynamic(self):
        """List/tuple element source paths should preserve TD eligibility."""

        def td_config() -> helion.Config:
            return helion.Config(
                block_sizes=[32, 32],
                indexing=["tensor_descriptor", "pointer"],
            )

        @helion.kernel(
            static_shapes=True,
            autotune_effort="none",
            config=td_config(),
        )
        def copy_first_static(xs: list[torch.Tensor]) -> torch.Tensor:
            x = xs[0]
            result = torch.empty(x.size(), device=x.device, dtype=x.dtype)
            for tile in hl.tile(x.size()):
                result[tile] = x[tile]
            return result

        @helion.kernel(
            static_shapes=False,
            autotune_effort="none",
            config=td_config(),
        )
        def copy_first_dynamic(xs: list[torch.Tensor]) -> torch.Tensor:
            x = xs[0]
            result = torch.empty(x.size(), device=x.device, dtype=x.dtype)
            for tile in hl.tile(x.size()):
                result[tile] = x[tile]
            return result

        @helion.kernel(
            static_shapes=False,
            autotune_effort="none",
            config=td_config(),
        )
        def copy_second_dynamic(xs: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
            x = xs[1]
            result = torch.empty(x.size(), device=x.device, dtype=x.dtype)
            for tile in hl.tile(x.size()):
                result[tile] = x[tile]
            return result

        x = torch.randn([64, 1024], device=DEVICE, dtype=HALF_DTYPE)
        unused = torch.randn([64, 1024], device=DEVICE, dtype=HALF_DTYPE)
        cases = [
            ("static_list", copy_first_static, ([x, unused],), x),
            ("dynamic_list", copy_first_dynamic, ([x, unused],), x),
            ("dynamic_tuple", copy_second_dynamic, ((unused, x),), x),
        ]

        for name, kernel, args, expected in cases:
            with self.subTest(case=name):
                code, result = code_and_output(kernel, args)
                torch.testing.assert_close(result, expected)
                self.assertIn(get_tensor_descriptor_fn_name(), code)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_dynamic_tensor_descriptor_dict_input_sources(self):
        """Dictionary inputs participate in TD layout specialization."""

        @helion.kernel(
            static_shapes=False,
            autotune_effort="none",
            config=helion.Config(
                block_sizes=[32, 32],
                indexing=["tensor_descriptor", "pointer"],
            ),
        )
        def copy_dict(xs: dict[str, torch.Tensor]) -> torch.Tensor:
            x = xs["x"]
            result = torch.empty(x.size(), device=x.device, dtype=x.dtype)
            for tile in hl.tile(x.size()):
                result[tile] = x[tile]
            return result

        @helion.kernel(
            static_shapes=False,
            autotune_effort="none",
            config=helion.Config(
                block_sizes=[32, 32],
                indexing=["tensor_descriptor", "pointer"],
            ),
        )
        def copy_int_dict(xs: dict[int, torch.Tensor]) -> torch.Tensor:
            x = xs[0]
            result = torch.empty(x.size(), device=x.device, dtype=x.dtype)
            for tile in hl.tile(x.size()):
                result[tile] = x[tile]
            return result

        x = torch.randn([64, 1024], device=DEVICE, dtype=HALF_DTYPE)
        for kernel, args in (
            (copy_dict, ({"x": x},)),
            (copy_int_dict, ({0: x},)),
        ):
            code, result = code_and_output(kernel, args)
            torch.testing.assert_close(result, x)
            self.assertIn(get_tensor_descriptor_fn_name(), code)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfRefEager("Test checks bound kernel specialization cache")
    def test_dynamic_tensor_descriptor_list_element_layout_specialization(self):
        """Only TD-accessed list elements should contribute layout cache keys."""

        @helion.kernel(
            static_shapes=False,
            autotune_effort="none",
            config=helion.Config(
                block_sizes=[32, 32],
                indexing=["tensor_descriptor", "pointer"],
            ),
        )
        def copy_first(xs: list[torch.Tensor]) -> torch.Tensor:
            x = xs[0]
            result = torch.empty(x.size(), device=x.device, dtype=x.dtype)
            for tile in hl.tile(x.size()):
                result[tile] = x[tile]
            return result

        x_aligned = torch.randn([64, 1024], device=DEVICE, dtype=HALF_DTYPE)
        x_aligned_2 = torch.randn([64, 1024], device=DEVICE, dtype=HALF_DTYPE)
        x_unaligned = torch.randn([64, 1025], device=DEVICE, dtype=HALF_DTYPE)[:, :1024]
        unused_aligned = torch.randn([64, 1024], device=DEVICE, dtype=HALF_DTYPE)
        unused_unaligned = torch.randn([64, 1025], device=DEVICE, dtype=HALF_DTYPE)[
            :, :1024
        ]

        code_aligned, result_aligned = code_and_output(
            copy_first, ([x_aligned, unused_aligned],)
        )
        torch.testing.assert_close(result_aligned, x_aligned)
        self.assertIn(get_tensor_descriptor_fn_name(), code_aligned)
        bound_aligned = copy_first.bind(([x_aligned, unused_aligned],))
        self.assertEqual(len(copy_first._bound_kernels), 1)

        bound_unused_unaligned = copy_first.bind(([x_aligned_2, unused_unaligned],))
        self.assertIs(bound_aligned, bound_unused_unaligned)
        self.assertEqual(len(copy_first._bound_kernels), 1)

        code_unaligned, result_unaligned = code_and_output(
            copy_first, ([x_unaligned, unused_aligned],)
        )
        torch.testing.assert_close(result_unaligned, x_unaligned)
        self.assertNotIn(get_tensor_descriptor_fn_name(), code_unaligned)
        bound_unaligned = copy_first.bind(([x_unaligned, unused_aligned],))
        self.assertIsNot(bound_aligned, bound_unaligned)
        self.assertEqual(len(copy_first._bound_kernels), 2)

    @staticmethod
    def _make_td_matmul(static_shapes: bool):
        @helion.kernel(
            static_shapes=static_shapes,
            autotune_effort="none",
            config=helion.Config(
                block_sizes=[16, 16, 16],
                indexing="tensor_descriptor",
            ),
        )
        def matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            k2, n = y.size()
            assert k == k2
            out = torch.empty([m, n], device=x.device, dtype=x.dtype)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc.to(out.dtype)
            return out

        return matmul

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_matmul_tensor_descriptor_static_and_dynamic(self):
        """Matmul should use TD loads and tl.dot in static and dynamic modes."""

        y = torch.randn([64, 32], device=DEVICE, dtype=HALF_DTYPE)
        cases = [
            (
                "contiguous",
                torch.randn([32, 64], device=DEVICE, dtype=HALF_DTYPE),
                False,
            ),
            (
                "transposed",
                torch.randn([64, 32], device=DEVICE, dtype=HALF_DTYPE).t(),
                True,
            ),
        ]
        static_shape_modes = (True, False)

        for static_shapes in static_shape_modes:
            matmul = self._make_td_matmul(static_shapes)
            for name, x, expect_permute in cases:
                with self.subTest(static_shapes=static_shapes, layout=name):
                    code, result = code_and_output(matmul, (x, y))
                    torch.testing.assert_close(
                        result,
                        x @ y,
                        atol=1e-1,
                        rtol=1e-2,
                    )
                    self.assert_tensor_descriptor_used_for(code, "x")
                    self.assert_tensor_descriptor_used_for(code, "y")
                    self.assertIn("tl.dot", code)
                    if expect_permute:
                        self.assertIn("tl.permute", code)
                    else:
                        self.assertNotIn("tl.permute", code)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_matmul_tensor_descriptor_mixed_fallback_static_and_dynamic(self):
        """Matmul should fall back per input when only one stride layout is valid."""

        cases = [
            (
                "aligned",
                torch.randn([32, 64], device=DEVICE, dtype=HALF_DTYPE),
                torch.randn([64, 32], device=DEVICE, dtype=HALF_DTYPE),
                True,
                True,
            ),
            (
                "x_unaligned",
                torch.randn([32, 63], device=DEVICE, dtype=HALF_DTYPE),
                torch.randn([63, 32], device=DEVICE, dtype=HALF_DTYPE),
                False,
                True,
            ),
            (
                "y_unaligned",
                torch.randn([32, 64], device=DEVICE, dtype=HALF_DTYPE),
                torch.randn([64, 31], device=DEVICE, dtype=HALF_DTYPE),
                True,
                False,
            ),
        ]

        for static_shapes in (True, False):
            matmul = self._make_td_matmul(static_shapes)
            for name, x, y, expect_x_desc, expect_y_desc in cases:
                with self.subTest(static_shapes=static_shapes, layout=name):
                    code, result = code_and_output(matmul, (x, y))
                    torch.testing.assert_close(
                        result,
                        x @ y,
                        atol=1e-1,
                        rtol=1e-2,
                    )
                    if expect_x_desc:
                        self.assert_tensor_descriptor_used_for(code, "x")
                    else:
                        self.assert_tensor_descriptor_not_used_for(code, "x")
                    if expect_y_desc:
                        self.assert_tensor_descriptor_used_for(code, "y")
                    else:
                        self.assert_tensor_descriptor_not_used_for(code, "y")
                    self.assertIn("tl.dot", code)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_dynamic_shape_stride_zero_input(self):
        """Expanded stride-0 dimensions should be TD-eligible with dynamic shapes."""

        @helion.kernel(
            static_shapes=False,
            autotune_effort="none",
            config=helion.Config(
                block_sizes=[16, 16],
                indexing=["tensor_descriptor", "pointer"],
            ),
        )
        def copy_expanded(x: torch.Tensor) -> torch.Tensor:
            result = torch.empty(x.size(), device=x.device, dtype=x.dtype)
            for tile in hl.tile(x.size()):
                result[tile] = x[tile]
            return result

        x = torch.randn([1, 64], device=DEVICE, dtype=HALF_DTYPE).expand(32, 64)
        self.assertEqual(x.stride(), (0, 1))

        code, result = code_and_output(copy_expanded, (x,))
        torch.testing.assert_close(result, x)
        self.assert_tensor_descriptor_used_for(code, "x")

    def assert_uses_tensor_descriptors(self, code: str) -> None:
        self.assertIn(get_tensor_descriptor_fn_name(), code)
        self.assertNotIn("tl.load(", code)
        self.assertNotIn("tl.store(", code)

    def assert_tensor_descriptor_used_for(self, code: str, name: str) -> None:
        self.assertIn(f"{name}_desc = {get_tensor_descriptor_fn_name()}", code)

    def assert_tensor_descriptor_not_used_for(self, code: str, name: str) -> None:
        self.assertNotIn(f"{name}_desc = {get_tensor_descriptor_fn_name()}", code)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfXPU(
        "XPU tensor descriptor path has accuracy issue for scalar SymInt subscripts"
    )
    def test_scalar_symint_subscript_allowlist(self):
        """Known scalar SymInt expressions should still use tensor descriptors."""

        def make_gather_rows(static_shapes: bool):
            @helion.kernel(
                config=helion.Config(
                    block_sizes=[64],
                    indexing="tensor_descriptor",
                ),
                static_shapes=static_shapes,
            )
            def gather_rows(x: torch.Tensor, start: int) -> torch.Tensor:
                _, n = x.size()
                out = torch.empty([4, n], device=x.device, dtype=x.dtype)
                for tile_n in hl.tile(n):
                    out[0, tile_n] = x[3, tile_n]
                    out[1, tile_n] = x[start, tile_n]
                    out[2, tile_n] = x[start + 3, tile_n]
                    out[3, tile_n] = x[start - start + 1, tile_n]
                return out

            return gather_rows

        def make_copy_offset_rows(static_shapes: bool):
            @helion.kernel(
                config=helion.Config(
                    block_sizes=[64],
                    indexing="tensor_descriptor",
                ),
                static_shapes=static_shapes,
            )
            def copy_offset_rows(x: torch.Tensor, start: int) -> torch.Tensor:
                _, n = x.size()
                rows = 4
                out = torch.empty([rows, n], device=x.device, dtype=x.dtype)
                for tile_b in hl.tile(rows, block_size=1):
                    for tile_n in hl.tile(n):
                        out[tile_b.begin, tile_n] = x[start + tile_b.begin, tile_n]
                return out

            return copy_offset_rows

        def make_copy_grid_rows(static_shapes: bool):
            @helion.kernel(
                config=helion.Config(
                    block_sizes=[64],
                    indexing="tensor_descriptor",
                ),
                static_shapes=static_shapes,
            )
            def copy_grid_rows(x: torch.Tensor) -> torch.Tensor:
                _, n = x.size()
                rows = 4
                out = torch.empty([rows, n], device=x.device, dtype=x.dtype)
                for row in hl.grid(rows):
                    for tile_n in hl.tile(n):
                        out[row, tile_n] = x[row, tile_n]
                return out

            return copy_grid_rows

        def make_scalar_noncontiguous_dims(static_shapes: bool):
            @helion.kernel(
                config=helion.Config(
                    block_sizes=[64, 64],
                    indexing="tensor_descriptor",
                ),
                static_shapes=static_shapes,
            )
            def scalar_noncontiguous_dims(x: torch.Tensor) -> torch.Tensor:
                _, _, t, d = x.size()
                out = torch.empty([t, d], device=x.device, dtype=x.dtype)
                for tile_t, tile_d in hl.tile([t, d]):
                    out[tile_t, tile_d] = x[0, 0, tile_t, tile_d]
                return out

            return scalar_noncontiguous_dims

        x = torch.randn(8, 128, device=DEVICE, dtype=torch.float32)
        x4d = torch.randn(2, 4, 128, 64, device=DEVICE, dtype=torch.float32)

        for static_shapes in (True, False):
            cases = [
                (
                    "gather_rows",
                    make_gather_rows(static_shapes),
                    (x, 2),
                    torch.stack([x[3], x[2], x[5], x[1]]),
                ),
                (
                    "copy_offset_rows",
                    make_copy_offset_rows(static_shapes),
                    (x, 2),
                    x[2:6],
                ),
                (
                    "copy_grid_rows",
                    make_copy_grid_rows(static_shapes),
                    (x,),
                    x[:4],
                ),
                (
                    "scalar_noncontiguous_dims",
                    make_scalar_noncontiguous_dims(static_shapes),
                    (x4d,),
                    x4d[0, 0],
                ),
            ]
            for name, kernel, args, expected in cases:
                with self.subTest(static_shapes=static_shapes, case=name):
                    code, result = code_and_output(kernel, args)
                    torch.testing.assert_close(result, expected)
                    self.assert_tensor_descriptor_used_for(code, "x")

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    def test_scalar_symint_subscript_blocklist(self):
        """Unsafe scalar SymInt expressions should fall back for that tensor."""

        def make_read_tile_end(static_shapes: bool):
            @helion.kernel(
                config=helion.Config(
                    block_sizes=[64],
                    indexing="tensor_descriptor",
                ),
                static_shapes=static_shapes,
            )
            def read_tile_end(x: torch.Tensor) -> torch.Tensor:
                _, n = x.size()
                rows = 4
                out = torch.empty([rows, n], device=x.device, dtype=x.dtype)
                for tile_b in hl.tile(rows, block_size=1):
                    for tile_n in hl.tile(n):
                        out[tile_b.begin, tile_n] = x[tile_b.end, tile_n]
                return out

            return read_tile_end

        def make_read_tile_count(static_shapes: bool):
            @helion.kernel(
                config=helion.Config(
                    block_sizes=[64],
                    indexing="tensor_descriptor",
                ),
                static_shapes=static_shapes,
            )
            def read_tile_count(x: torch.Tensor) -> torch.Tensor:
                _, n = x.size()
                rows = 4
                out = torch.empty([rows, n], device=x.device, dtype=x.dtype)
                for tile_b in hl.tile(rows, block_size=1):
                    for tile_n in hl.tile(n):
                        out[tile_b.begin, tile_n] = x[tile_b.count, tile_n]
                return out

            return read_tile_count

        def make_read_tile_id(static_shapes: bool):
            @helion.kernel(
                config=helion.Config(
                    block_sizes=[64],
                    indexing="tensor_descriptor",
                ),
                static_shapes=static_shapes,
            )
            def read_tile_id(x: torch.Tensor) -> torch.Tensor:
                _, n = x.size()
                rows = 4
                out = torch.empty([rows, n], device=x.device, dtype=x.dtype)
                for tile_b in hl.tile(rows, block_size=1):
                    for tile_n in hl.tile(n):
                        out[tile_b.begin, tile_n] = x[tile_b.id, tile_n]
                return out

            return read_tile_id

        def make_read_indirect_rows(static_shapes: bool):
            @helion.kernel(
                config=helion.Config(
                    block_sizes=[64, 64],
                    indexing="tensor_descriptor",
                ),
                static_shapes=static_shapes,
            )
            def read_indirect_rows(
                x: torch.Tensor, indices: torch.Tensor
            ) -> torch.Tensor:
                _, n = x.size()
                rows = indices.size(0)
                out = torch.empty([rows, n], device=x.device, dtype=x.dtype)
                for tile_b, tile_n in hl.tile([rows, n]):
                    idx = indices[tile_b]
                    out[tile_b, tile_n] = x[idx, tile_n]
                return out

            return read_indirect_rows

        def make_scalar_contiguous_dim(static_shapes: bool):
            @helion.kernel(
                config=helion.Config(
                    block_sizes=[64],
                    indexing="tensor_descriptor",
                ),
                static_shapes=static_shapes,
            )
            def scalar_contiguous_dim(g: torch.Tensor) -> torch.Tensor:
                _, t, _ = g.size()
                out = torch.empty([t], device=g.device, dtype=g.dtype)
                for tile_t in hl.tile(t):
                    out[tile_t] = g[0, tile_t, 0]
                return out

            return scalar_contiguous_dim

        x = torch.randn(8, 128, device=DEVICE, dtype=torch.float32)
        g = torch.randn(2, 128, 80, device=DEVICE, dtype=torch.float32)
        indices = torch.tensor([3, 1, 4, 0], device=DEVICE, dtype=torch.int64)

        for static_shapes in (True, False):
            cases = [
                (
                    "read_tile_end",
                    make_read_tile_end(static_shapes),
                    (x,),
                    x[1:5],
                    "x",
                ),
                (
                    "read_tile_count",
                    make_read_tile_count(static_shapes),
                    (x,),
                    x[4].expand(4, 128),
                    "x",
                ),
                (
                    "read_tile_id",
                    make_read_tile_id(static_shapes),
                    (x,),
                    x[:4],
                    "x",
                ),
                (
                    "read_indirect_rows",
                    make_read_indirect_rows(static_shapes),
                    (x, indices),
                    x[indices],
                    "x",
                ),
                (
                    "scalar_contiguous_dim",
                    make_scalar_contiguous_dim(static_shapes),
                    (g,),
                    g[0, :, 0],
                    "g",
                ),
            ]
            for name, kernel, args, expected, tensor_name in cases:
                with self.subTest(static_shapes=static_shapes, case=name):
                    code, result = code_and_output(kernel, args)
                    torch.testing.assert_close(result, expected)
                    self.assert_tensor_descriptor_not_used_for(code, tensor_name)

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    @skipIfCudaCapabilityLessThan(
        (10, 0), reason="range_warp_specialize is offered from Blackwell on"
    )
    @skipIfRefEager("asserts the generated code")
    @skipIfTileIR("tileir backend ignores range_warp_specializes")
    def test_loop_that_rereads_its_store_is_not_warp_specialized(self):
        # ``d`` is stored and read back in one iteration of a loop the config
        # warp-specializes, with descriptor loads feeding the dot and the
        # epilogue.  Triton's partitioner put the epilogue (the ``y`` load,
        # the re-read, the multiply and the ``out`` store) in the load
        # partition and the ``d`` store in the MMA's, and the barrier between
        # them was split per partition: ``out`` came back as ``y`` times the
        # buffer's previous contents.  The loop's range_warp_specializes slot
        # is pinned to None (see intra_loop_raw_reread_block_ids).
        @helion.kernel(
            config=helion.Config(
                block_sizes=[32, 64, 64],
                # Descriptor loads (x, b, y, d); pointer stores (d, out).
                indexing=[
                    "tensor_descriptor",
                    "tensor_descriptor",
                    "pointer",
                    "tensor_descriptor",
                    "tensor_descriptor",
                    "pointer",
                ],
                host_tensor_descriptors=True,
                num_warps=4,
                num_stages=2,
                range_warp_specializes=[None, True, None],
            ),
            static_shapes=True,
        )
        def gate(
            x: torch.Tensor, y: torch.Tensor, b: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, k = x.size()
            n = b.size(1)
            d = torch.empty([m, n], dtype=x.dtype, device=x.device)
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                for tile_n in hl.tile(n):
                    acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                    for tile_k in hl.tile(k):
                        acc = torch.addmm(acc, x[tile_m, tile_k], b[tile_k, tile_n])
                    d[tile_m, tile_n] = torch.sigmoid(acc.to(x.dtype))
                    out[tile_m, tile_n] = y[tile_m, tile_n] * d[tile_m, tile_n]
            return out, d

        m, k, n = 128, 128, 256
        x = torch.randn([m, k], device=DEVICE, dtype=torch.float16)
        y = torch.randn([m, n], device=DEVICE, dtype=torch.float16)
        b = torch.randn([k, n], device=DEVICE, dtype=torch.float16) * 0.1
        # Leave freed blocks of the outputs' size holding 7.0: a stale re-read
        # of ``d`` then shows instead of inheriting an earlier result.
        stale = [
            torch.full([m, n], 7.0, device=DEVICE, dtype=torch.float16)
            for _ in range(2)
        ]
        del stale
        code, (out, d) = code_and_output(gate, (x, y, b))
        self.assertNotIn("warp_specialize", code)
        torch.testing.assert_close(d, torch.sigmoid(x @ b), atol=1e-2, rtol=1e-2)
        self.assertTrue(torch.equal(out, y * d))
        # The grid loop's region holds the pair too; the K loop's does not.
        spec = gate.bind((x, y, b)).config_spec
        self.assertEqual(
            [item.pinned for item in spec.range_warp_specialize], [True, True, False]
        )
        normalized = spec.normalized_config(gate.configs[0])
        self.assertEqual(normalized.range_warp_specializes, [None, None, None])

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfRefEager("asserts the generated code")
    def test_looped_reduction_beside_a_row_iota(self):
        # hl.arange(row.size(1)) lowers the row's size to its extent, which
        # used to stand for the row's block size in its descriptors' block
        # shapes: [_BLOCK_SIZE_0, 200] failed Triton's power-of-two check,
        # [_BLOCK_SIZE_0, 256] the looped reduction's chunks of 64, and with
        # dynamic shapes [_BLOCK_SIZE_0, cols] Triton's constexpr block shape.
        for cols, static_shapes in ((200, True), (256, True), (200, False)):
            with self.subTest(cols=cols, static_shapes=static_shapes):
                kernel = helion.kernel(
                    onehot_row_update,
                    static_shapes=static_shapes,
                    autotune_effort="none",
                )
                # A row stride of cols + 8 elements keeps x's descriptor aligned.
                x = torch.rand(64, cols + 8, device=DEVICE, dtype=torch.bfloat16)
                x = x[:, :cols]
                label = torch.randint(0, cols, (64,), device=DEVICE)
                code, out = code_and_output(
                    kernel,
                    (x, label),
                    block_sizes=[16],
                    reduction_loops=[64],
                    indexing="tensor_descriptor",
                )
                columns = torch.arange(cols, device=DEVICE)
                onehot = torch.where(columns[None, :] == label[:, None], -1.0, 0.0)
                torch.testing.assert_close(
                    out, x.float() + onehot * onehot.sum(-1, keepdim=True)
                )
                self.assertIn("[_BLOCK_SIZE_0, _REDUCTION_BLOCK_1])", code)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfRefEager("asserts the generated code")
    def test_a_box_starts_at_the_chunk_of_a_rolled_loop(self):
        """Each iteration reads the rows of its own chunk."""

        @helion.kernel(autotune_effort="none", static_shapes=True)
        def add_rows(x, part, out, total, there: hl.constexpr):
            for col in hl.tile(x.size(1)):
                rows = hl.arange(x[:, col].size(0), dtype=torch.int32)
                # With 2**31 - 8 this adds 2**32, which is 0 in int32.
                y = hl.load(part, [rows + there + there + 16, col])
                out[:, col] = y + x[:, col]
                total[col] = x[:, col].sum(0)

        @helion.kernel(autotune_effort="none", static_shapes=True)
        def add_none(x, part, out, total, there: hl.constexpr):
            for col in hl.tile(x.size(1)):
                rows = hl.arange(x[:, col].size(0), dtype=torch.int32)
                # Below 0 in each row: the sum wraps before it is widened, behind the
                # first chunk with 2**31 - 8 and inside the second with 2**31 - 12.
                rows = (rows + there).to(torch.int64) - 2147483648
                y = hl.load(part, [rows, col], extra_mask=(rows < 48)[:, None])
                out[:, col] = y + x[:, col]
                total[col] = x[:, col].sum(0)

        x = torch.randn(48, 64, device=DEVICE)
        part = torch.randn(48, 64, device=DEVICE)
        for kernel, there, expected in (
            (add_rows, -8, x + part),
            (add_rows, 2**31 - 8, x + part),
            (add_none, 2**31 - 8, x),
            (add_none, 2**31 - 12, x),
        ):
            with self.subTest(kernel=kernel.name, there=there):
                out = torch.zeros_like(x)
                total = torch.zeros(64, device=DEVICE)
                code, _ = code_and_output(
                    kernel,
                    (x, part, out, total, there),
                    block_sizes=[16],
                    reduction_loops=[8],
                    indexing="tensor_descriptor",
                )
                self.assertIn("for roffset_1 in", code)
                self.assertIn("part_desc.load([", code)
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfRefEager("asserts the generated code")
    @skipIfTileIR(
        "TileIR takes pointer atomics, which write outside of the tensor here"
    )
    def test_a_box_whose_index_wraps_inside(self):
        """The int32 sum wraps at row 12: the rows ahead of it are in the tensor, or those
        behind it.  Each side is loaded, stored and added to by itself."""

        @helion.kernel(autotune_effort="none", static_shapes=True)
        def move_rows(x, part, start, back, out, moved, added):
            for col in hl.tile(x.size(1)):
                rows = hl.arange(16, dtype=torch.int32) + start[0]
                front = rows.to(torch.int64) - 2147483628
                part_front = hl.load(part, [front, col], (front >= 0)[:, None])
                rows = rows.to(torch.int64) + 2147483648 + back[0]
                part_back = hl.load(part, [rows, col], (rows < 48)[:, None])
                out[:, col] = part_front - part_back
                hl.store(moved, [rows, col], x[:, col], (rows < 48)[:, None])
                hl.atomic_add(added, [front, col], x[:, col], sem="relaxed")

        x = torch.randn(16, 64, device=DEVICE)
        part = torch.randn(48, 64, device=DEVICE)
        for back in (0, 16):
            with self.subTest(back=back):
                out, moved, added = (torch.zeros_like(v) for v in (x, part, part))
                start = torch.tensor([2**31 - 12], dtype=torch.int32, device=DEVICE)
                shift = torch.tensor([back], device=DEVICE)
                code, _ = code_and_output(
                    move_rows,
                    (x, part, start, shift, out, moved, added),
                    block_sizes=[16],
                    indexing="tensor_descriptor",
                    atomic_indexing="tensor_descriptor",
                )
                for access in (
                    "part_desc.load(",
                    "moved_desc.store(",
                    "added_desc.atomic_add(",
                ):
                    self.assertIn(access, code)
                loaded = torch.cat((part[8:20], -part[back : back + 4]))
                torch.testing.assert_close(out, loaded, rtol=0, atol=0)
                expected = torch.zeros_like(part)
                expected[back : back + 4] = x[12:]
                torch.testing.assert_close(moved, expected, rtol=0, atol=0)
                expected = torch.zeros_like(part)
                expected[8:20] = x[:12]
                torch.testing.assert_close(added, expected, rtol=0, atol=0)

    @skipUnlessHostTensorDescriptor("Host tensor descriptor support is required")
    @skipIfTileIR("tileir does not take host_tensor_descriptors")
    @skipIfRefEager("checks generated code")
    def test_routed_row_store_skips_dead_boxes(self):
        """A store of a routed row takes the whole-box rule: one descriptor
        store with no branch, whose dead boxes (a row past the tensor, a
        negative one) write nothing."""

        @helion.kernel(autotune_effort="none", static_shapes=True)
        def routed_store(x, ids, out):
            for t in hl.grid(ids.size(0)):
                e = ids[t]
                for k in hl.tile(out.size(1), block_size=16):
                    out[e, k] = x[t, k]

        x = torch.randn(6, 64, device=DEVICE)
        ids = torch.tensor([3, 0, 8, -1, 5, 1], device=DEVICE, dtype=torch.int32)
        out = torch.zeros(8, 64, device=DEVICE)
        code, _ = code_and_output(
            routed_store,
            (x, ids, out),
            indexing="tensor_descriptor",
            host_tensor_descriptors=True,
        )
        expected = torch.zeros_like(out)
        for t, e in enumerate(ids.tolist()):
            if 0 <= e < out.size(0):
                expected[e] = x[t]
        torch.testing.assert_close(out, expected)
        self.assertEqual(code.count("_desc.store("), 1)
        self.assertIn("tl.where(box_live", code)
        self.assertNotRegex(code, r"\n\s+if ")


if __name__ == "__main__":
    unittest.main()
