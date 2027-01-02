from __future__ import annotations

import math
import unittest
from unittest import mock

import torch

import helion
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import onlyBackends
from helion._testing import skipIfFn
from helion._testing import skipIfNotTriton
from helion._testing import skipUnlessChunkLowering
from helion.autotuner.base_search import PopulationBasedSearch
from helion.autotuner.base_search import PopulationMember
from helion.autotuner.differential_evolution import DifferentialEvolutionSearch
from helion.autotuner.external import _FakeEnv
from helion.autotuner.finite_search import FiniteSearch
from helion.exc import InvalidConfig
import helion.language as hl
from helion.runtime.settings import _get_backend


@helion.kernel()
def _test_inner_kernel(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.shape):
        out[tile] = x[tile] * 2
    return out


@helion.kernel()
def _test_outer_kernel_calling_inner(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.shape):
        out[tile] = _test_inner_kernel(x[tile])
    return out


@onlyBackends(["triton", "cute"])
class TestErrors(RefEagerTestDisabled, TestCase):
    def test_autotune_no_valid_configs(self):
        class FakeKernel:
            def __init__(self) -> None:
                self.settings = helion.Settings(
                    autotune_accuracy_check=False,
                    autotune_precompile=False,
                    autotune_log_level=0,
                )
                from helion._compiler.triton.backend import TritonBackend
                from helion.autotuner.config_spec import ConfigSpec

                self.config_spec = ConfigSpec(backend=TritonBackend())
                self.configs: list[helion.Config] = []

            def compile_config(self, config: helion.Config, allow_print: bool = False):
                return lambda *args: None

            def format_kernel_decorator(
                self, config: helion.Config, settings: helion.Settings
            ) -> str:
                return "@helion.kernel(...)"

            def to_triton_code(
                self,
                config: helion.Config,
                *,
                emit_repro_caller: bool = False,
                output_origin_lines: bool | None = None,
            ) -> str:
                return ""

            def supports_subprocess_benchmark(self) -> bool:
                return False

            def written_arg_indices(self, args: object) -> frozenset[int]:
                return frozenset()

            @property
            def env(self):
                return _FakeEnv(device=DEVICE)

        fake_kernel = FakeKernel()
        search = DifferentialEvolutionSearch(fake_kernel, args=())

        def fake_parallel(
            self: PopulationBasedSearch,
            to_check: list[list[object]],
            random_fallback_target: int | None = None,
        ) -> list[PopulationMember]:
            members = []
            for flat_values in to_check:
                cfg = self.config_gen.unflatten(flat_values)
                members.append(
                    PopulationMember(
                        lambda *args: None,
                        [float("inf")],
                        flat_values,
                        cfg,
                    )
                )
            return members

        with (
            mock.patch.object(
                PopulationBasedSearch, "benchmark_flat_batch", fake_parallel
            ),
            self.assertRaises(helion.exc.NoConfigFound),
        ):
            search.autotune()

    def test_shape_mismatch_missing_keepdims(self):
        """Binary op should detect broadcast shape mismatch from reduction without keep_dims.

        This mirrors the softmax pattern where a row-wise reduction loses the
        dimension and is then subtracted from a 2D tile without keep_dims, so the
        reduction's M axis is silently aligned onto the N axis. Helion rejects
        this with ``ShapeMismatch`` on every backend at graph-build time -- the
        correct kernel uses ``keepdim=True`` (see examples/softmax.py).
        """

        # Mirror scratch.py behavior exactly
        @helion.kernel(autotune_effort="none")
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m, _tile_n in hl.tile(out.shape):
                amax = torch.amax(x[tile_m, :], dim=1)
                out_rows = torch.exp(x[tile_m, :] - amax)
                out_rows = out_rows / out_rows.sum(dim=1)
                out[tile_m, :] = out_rows
            return out

        x = torch.randn(32, 64, device=DEVICE)
        with self.assertRaises(helion.exc.ShapeMismatch):
            fn(x)

    def test_tile_unpacking(self):
        @helion.kernel()
        def sum_kernel(x: torch.Tensor) -> torch.Tensor:
            batch, seq_len, hidden = x.size()
            out = x.new_empty(batch, hidden)
            for tile_batch, tile_hidden in hl.tile(batch, hidden):
                out[tile_batch, tile_hidden] = x[tile_batch, :, tile_hidden].sum(1)
            return out

        with self.assertRaises(helion.exc.FailedToUnpackTile):
            code_and_output(sum_kernel, (torch.randn(2, 3, 4, device=DEVICE),))

    def test_tile_single_element_list(self):
        """hl.tile([x]) with a single element should work with load/store."""

        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            batch = x.size(0)
            out = x.new_empty(batch)
            for tile in hl.tile([batch]):
                out[tile] = x[tile, :].sum(1)
            return out

        code, result = code_and_output(fn, (torch.randn(128, 128, device=DEVICE),))
        self.assertIn(".load()" if _get_backend() == "cute" else "tl.load", code)

    def test_tile_invalid_range_unpack(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            m = x.size(0)
            m = hl.specialize(m)
            d = x.size(2)
            for _tile_m, _tile_d in hl.tile(m, d):
                pass
            return x

        with self.assertRaises(helion.exc.FailedToUnpackTile):
            code_and_output(fn, (torch.randn(192, 4, 128, device=DEVICE),))

    def test_tile_invalid_range_single_dim(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            start = hl.specialize(x.size(0))
            end = x.size(2)
            for _tile_m in hl.tile(start, end):
                pass
            return x

        with self.assertRaisesRegex(
            helion.exc.InvalidTileRange,
            r"begin=192, end=128",
        ):
            code_and_output(fn, (torch.randn(192, 4, 128, device=DEVICE),))

    def test_invalid_config_insufficient_block_sizes(self):
        """Test that InvalidConfig shows helpful message for missing block sizes."""

        @helion.kernel(config=helion.Config(block_sizes=[32, 64]))
        def fn(x: torch.Tensor) -> torch.Tensor:
            batch, seq_len, hidden = x.size()
            out = torch.empty_like(x)
            for tile_batch, tile_seq, tile_hidden in hl.tile([batch, seq_len, hidden]):
                out[tile_batch, tile_seq, tile_hidden] = x[
                    tile_batch, tile_seq, tile_hidden
                ]
            return out

        with self.assertRaisesRegex(
            helion.exc.InvalidConfig,
            r"Not enough values for config.*expected 3 block sizes.*got 2.*"
            r"Did you forget to specify block sizes for all your hl\.tile\(\) dimensions\?",
        ):
            code_and_output(
                fn,
                (torch.randn(4, 8, 16, device=DEVICE),),
            )

    def test_rank_mismatch_indexing_too_many(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            batch = x.size(0)
            fill = x.new_empty(batch, batch)
            for tile_batch in hl.tile(batch):
                fill = x[tile_batch, tile_batch]  # 2d index for 1d tensor
            return fill

        with self.assertRaisesRegex(
            helion.exc.RankMismatch,
            r"Expected ndim=1, but got ndim=2.*You have too many indices",
        ):
            code_and_output(fn, (torch.randn(8, device=DEVICE),))

    def test_invalid_device_for_loop(self):
        """Test that InvalidDeviceForLoop is raised for invalid for loops on device."""

        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            batch = x.size(0)
            out = x.new_empty(batch)
            for tile_batch in hl.tile(batch):
                for i in {1: None, 2: None, 3: None}:
                    out[tile_batch] = x[tile_batch] + i
            return out

        with self.assertRaises(helion.exc.InvalidDeviceForLoop):
            code_and_output(fn, (torch.randn(8, device=DEVICE),))

    def test_return_inside_grid_loop(self):
        """Test that return statement inside hl.grid loop raises proper error."""

        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            batch = x.size(0)
            out = x.new_empty(batch)
            for tile_batch in hl.grid(batch):
                if x[tile_batch] > 0:
                    return out  # This should not be allowed
                out[tile_batch] = x[tile_batch] * 2
            return out

        with self.assertRaises(helion.exc.NotAllowedOnDevice):
            code_and_output(fn, (torch.randn(8, device=DEVICE),))

    def test_assign_without_subscript1(self):
        """Test that modifying host variables inside device loops raises proper error."""

        @helion.kernel()
        def bad_fn(x: torch.Tensor) -> torch.Tensor:
            batch = x.size(0)
            result = torch.empty_like(x)
            for tile_batch in hl.tile(batch):
                # shouldn't be able to modify host variables on device
                result = x[tile_batch] * 2
            return result

        with self.assertRaises(helion.exc.CannotModifyHostVariableOnDevice):
            code_and_output(bad_fn, (torch.randn(8, device=DEVICE),))

    def test_assign_local_named_like_builtin(self):
        """A device local may reuse the name of a builtin or module global."""

        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                max = x[tile, :].amax(-1)  # noqa: A001
                out[tile] = max
            return out

        x = torch.randn(8, 16, device=DEVICE)
        _, result = code_and_output(fn, (x,))
        torch.testing.assert_close(result, x.amax(-1))

    def test_assign_without_subscript2(self):
        """Test that reading device variables from host context raises proper error."""

        @helion.kernel()
        def bad_fn(x: torch.Tensor) -> torch.Tensor:
            batch = x.size(0)
            for tile_batch in hl.tile(batch):
                result = x[tile_batch] * 2
            return result  # shouldn't be able to read device variable here

        with self.assertRaises(helion.exc.CannotReadDeviceVariableOnHost):
            code_and_output(bad_fn, (torch.randn(8, device=DEVICE),))

    def test_augmented_assign_without_subscript(self):
        """Test that augmented assignment to host variable in device loop raises proper error."""

        @helion.kernel()
        def bad_fn(grad_out: torch.Tensor) -> torch.Tensor:
            m, n = grad_out.shape
            n = hl.specialize(n)
            grad_block = torch.zeros(n, dtype=torch.float32, device=grad_out.device)

            for tile_m in hl.tile(m):
                dy_m = grad_out[tile_m, :].to(torch.float32)
                # Should use `grad_block[:] += ...` instead
                grad_block += torch.sum(dy_m, dim=0)

            return grad_block

        with self.assertRaises(helion.exc.CannotModifyHostVariableOnDevice):
            code_and_output(bad_fn, (torch.randn(4096, 5632, device=DEVICE),))

    def test_device_tensor_subscript(self):
        @helion.kernel()
        def bad_fn(x: torch.Tensor) -> torch.Tensor:
            batch = x.size(0)
            result = torch.empty_like(x)
            for i in hl.tile(batch):
                tmp = x[i] * 2
                tmp[0] = 1  # This should not be allowed
                result[i] = tmp
            return result

        with self.assertRaises(helion.exc.DeviceTensorSubscriptAssignmentNotAllowed):
            code_and_output(bad_fn, (torch.randn(8, device=DEVICE),))

    def test_boolean_mask_indexing_error(self):
        @helion.kernel()
        def bad_fn(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile(x.shape):
                masked = x[mask]
                out[tile_m, tile_n] = masked.sum()
            return out

        mask = torch.tensor(
            [[True, False], [False, True]], device=DEVICE, dtype=torch.bool
        )
        with self.assertRaises(helion.exc.DataDependentOutputShapeNotSupported):
            code_and_output(
                bad_fn,
                (torch.randn(2, 2, device=DEVICE), mask),
            )

    def test_index_remapping_pointwise_refused(self):
        # torch.flip / torch.rot90 decompose into an element-wise read at
        # reversed positions; device loops lower element-wise ops position by
        # position, which used to compute the identity silently.
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def flip_fn(x: torch.Tensor, dims: hl.constexpr) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile, :] = torch.flip(x[tile, :], dims)
            return out

        @helion.kernel(autotune_effort="none", static_shapes=True)
        def rot90_fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile, :] = torch.rot90(x[tile, :] + 1.0, 2, [0, 1])
            return out

        x = torch.randn([64, 32], device=DEVICE)
        # A full-slice dim, a tile dim, both.
        for dims in ((1,), (0,), (0, 1)):
            with (
                self.subTest(dims=dims),
                self.assertRaisesRegex(
                    helion.exc.UnsupportedIndexRemapping,
                    r"reads its input at other positions than it writes",
                ),
            ):
                code_and_output(flip_fn, (x, dims), block_size=32)
        with self.assertRaises(helion.exc.UnsupportedIndexRemapping):
            code_and_output(rot90_fn, (x,), block_size=32)

    def test_torch_nonzero_device_error(self):
        @helion.kernel()
        def torch_nonzero_in_device_code(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile(x.shape):
                nz = torch.nonzero(x)  # should error in device context
                out[tile_m, tile_n] = nz.size(0)
            return out

        with self.assertRaises(helion.exc.DataDependentOutputShapeNotSupported):
            code_and_output(
                torch_nonzero_in_device_code, (torch.randn(2, 2, device=DEVICE),)
            )

    @skipUnlessChunkLowering
    def test_torch_chunk_unsupported_configuration(self):
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def fn(
            x: torch.Tensor,
            chunks: hl.constexpr,
            dim: hl.constexpr,
            use_method: hl.constexpr,
        ) -> torch.Tensor:
            n, d = x.shape
            out = torch.empty_like(x)
            for tile in hl.tile(n):
                values = hl.zeros([tile, d])
                if use_method:
                    a, b = values.chunk(chunks, dim=dim)
                else:
                    a, b = torch.chunk(values, chunks, dim=dim)
                out[tile, :] = values + a.sum() + b.sum()
            return out

        cases = [
            (64, 3, -1, "chunks=2"),
            (64, 1, -1, "chunks=2"),
            (64, 0, -1, "chunks=2"),
            (64, True, -1, "chunks=2"),
            (5, 2, -1, "positive even"),
            (0, 2, -1, "positive even"),
            (6, 2, -1, "power-of-two"),
            (64, 2, 2, "constant dim"),
            (64, 2, -3, "constant dim"),
            (64, 2, True, "constant dim"),
            (64, 2, 0, "compile-time constant"),
        ]
        for d, chunks, dim, message in cases:
            x = torch.empty((65, d), device=DEVICE)
            for use_method in (False, True):
                with (
                    self.subTest(d=d, chunks=chunks, dim=dim, use_method=use_method),
                    self.assertRaisesRegex(
                        helion.exc.UnsupportedSplitConfiguration, message
                    ),
                ):
                    fn.bind((x, chunks, dim, use_method))

    @skipUnlessChunkLowering
    def test_torch_unbind_unsupported_configuration(self):
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def fn(
            x: torch.Tensor, dim: hl.constexpr, use_method: hl.constexpr
        ) -> torch.Tensor:
            n, d = x.shape
            out = torch.empty_like(x)
            for tile in hl.tile(n):
                values = hl.zeros([tile, d])
                if use_method:
                    a, b = values.unbind(dim=dim)
                else:
                    a, b = torch.unbind(values, dim=dim)
                out[tile, :] = values + a.sum() + b.sum()
            return out

        for d, dim, message in (
            (3, -1, "size 2"),
            (1, -1, "size 2"),
            (0, -1, "size 2"),
            (2, 2, "constant dim"),
            (2, -3, "constant dim"),
            (2, True, "constant dim"),
            (2, 0, "compile-time constant"),
        ):
            x = torch.empty((65, d), device=DEVICE)
            for use_method in (False, True):
                with (
                    self.subTest(d=d, dim=dim, use_method=use_method),
                    self.assertRaisesRegex(
                        helion.exc.UnsupportedSplitConfiguration, message
                    ),
                ):
                    fn.bind((x, dim, use_method))

    @skipIfFn(
        lambda: _get_backend() != "tileir",
        "of this class's backends only TileIR lacks the torch.chunk/torch.unbind "
        "device lowering",
    )
    def test_torch_chunk_unbind_unsupported_backend(self):
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def fn(
            x: torch.Tensor, use_chunk: hl.constexpr, use_method: hl.constexpr
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                values = hl.zeros([tile, x.size(1)])
                if use_chunk:
                    if use_method:
                        a, b = values.chunk(2, dim=-1)
                    else:
                        a, b = torch.chunk(values, 2, dim=-1)
                else:
                    if use_method:
                        a, b = values.unbind(dim=-1)
                    else:
                        a, b = torch.unbind(values, dim=-1)
                out[tile, :] = values + a.sum() + b.sum()
            return out

        # Backend errors take precedence even when the split size is invalid.
        for d in (2, 3):
            x = torch.empty((32, d), device=DEVICE)
            for use_chunk in (False, True):
                for use_method in (False, True):
                    with (
                        self.subTest(d=d, use_chunk=use_chunk, use_method=use_method),
                        self.assertRaisesRegex(
                            helion.exc.BackendUnsupported,
                            r"device lowering.*hl\.split\(\)",
                        ),
                    ):
                        fn.bind((x, use_chunk, use_method))

    @skipIfNotTriton(
        "pins Triton's refusal to permute rank-compacted (flattened) tiles; CuTe "
        "lowers the flattened chunk (test_cute_chunk_unbind)"
    )
    def test_torch_chunk_unbind_reject_flattened_multi_axis_tiles(self):
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def chunk_fn(x: torch.Tensor) -> torch.Tensor:
            m, n, d = x.shape
            out = torch.empty((m, n, d // 2), device=x.device, dtype=x.dtype)
            for tile_m, tile_n in hl.tile([m, n]):
                left, right = torch.chunk(x[tile_m, tile_n, :], 2, dim=-1)
                out[tile_m, tile_n, :] = left + 2 * right
            return out

        x = torch.empty((4, 8, 64), device=DEVICE)
        with self.assertRaisesRegex(
            helion.exc.InvalidConfig,
            "torch.permute does not support rank-compacted tile inputs",
        ):
            code_and_output(chunk_fn, (x,), block_sizes=[2, 8], flatten_loops=[True])

    @skipIfNotTriton(
        "pins the autotuner skipping the flattened candidate Triton rejects; on "
        "CuTe both candidates compile (test_cute_chunk_unbind)"
    )
    def test_torch_chunk_autotune_skips_flattened_candidate(self):
        @helion.kernel(
            static_shapes=True,
            autotune_effort="none",
            configs=[
                helion.Config(block_sizes=[2, 8], flatten_loops=[True]),
                helion.Config(block_sizes=[2, 8], flatten_loops=[False]),
            ],
        )
        def chunk_fn(x: torch.Tensor) -> torch.Tensor:
            m, n, d = x.shape
            out = torch.empty((m, n, d // 2), device=x.device, dtype=x.dtype)
            for tile_m, tile_n in hl.tile([m, n]):
                left, right = torch.chunk(x[tile_m, tile_n, :], 2, dim=-1)
                out[tile_m, tile_n, :] = left + 2 * right
            return out

        x = torch.arange(4 * 8 * 64, device=DEVICE, dtype=torch.float32).reshape(
            4, 8, 64
        )
        bound = chunk_fn.bind((x,))
        compiled_configs: list[helion.Config] = []
        original_compile_config = bound.compile_config

        def compile_config(config, **kwargs):
            compiled_configs.append(config)
            return original_compile_config(config, **kwargs)

        with mock.patch.object(bound, "compile_config", side_effect=compile_config):
            search = FiniteSearch(bound, (x,), configs=chunk_fn.configs)
            best = search.autotune()

        result = bound.compile_config(best)(x)
        expected = x[..., :32] + 2 * x[..., 32:]
        torch.testing.assert_close(result, expected)
        self.assertIn(chunk_fn.configs[0], compiled_configs)
        self.assertIn(chunk_fn.configs[1], compiled_configs)
        self.assertFalse(best.flatten_loops[0])

    def test_torch_split_device_error(self):
        """Test that torch.split raises error in device loops and suggests hl.split()."""

        @helion.kernel(autotune_effort="none", static_shapes=True)
        def kernel_with_split(q: torch.Tensor) -> torch.Tensor:
            _, _, M, D = q.shape
            D = hl.specialize(D)
            M = hl.specialize(M)
            q = q.reshape(-1, D)
            total_rows = q.shape[0]
            block_m = hl.register_block_size(M)
            result = hl.zeros([total_rows, D])
            for tile_m in hl.tile(total_rows, block_size=block_m):
                acc = hl.zeros([tile_m, D])

                for _tile_n in hl.tile(M, block_size=block_m):
                    parts = torch.split(acc, D // 2, dim=-1)
                    acc = torch.cat(parts, dim=-1)
                    acc = acc + 0

                result[tile_m, :] = acc

            return result

        with self.assertRaisesRegex(
            helion.exc.UnsupportedSplitOperation,
            r"torch\.split is not supported in Helion device loops.*hl\.split\(\)",
        ):
            code_and_output(
                kernel_with_split,
                (torch.randn(1, 1, 128, 128, device=DEVICE, dtype=torch.bfloat16),),
            )

    def test_torch_tensor_split_device_error(self):
        """Test that torch.tensor_split raises error in device loops and suggests hl.split()."""

        @helion.kernel(autotune_effort="none", static_shapes=True)
        def kernel_with_tensor_split(q: torch.Tensor) -> torch.Tensor:
            _, _, M, D = q.shape
            D = hl.specialize(D)
            M = hl.specialize(M)
            q = q.reshape(-1, D)
            total_rows = q.shape[0]
            block_m = hl.register_block_size(M)
            result = hl.zeros([total_rows, D])
            for tile_m in hl.tile(total_rows, block_size=block_m):
                acc = hl.zeros([tile_m, D])

                for _tile_n in hl.tile(M, block_size=block_m):
                    parts = torch.tensor_split(acc, 2, dim=-1)
                    acc = torch.cat(parts, dim=-1)
                    acc = acc + 0

                result[tile_m, :] = acc

            return result

        with self.assertRaisesRegex(
            helion.exc.UnsupportedSplitOperation,
            r"torch\.tensor_split is not supported in Helion device loops.*hl\.split\(\)",
        ):
            code_and_output(
                kernel_with_tensor_split,
                (torch.randn(1, 1, 128, 128, device=DEVICE, dtype=torch.bfloat16),),
            )

    def test_closure_fn(self):
        @helion.kernel()
        def bad_fn(x: torch.Tensor) -> torch.Tensor:
            def closure_fn():
                pass

            batch = x.size(0)
            result = torch.empty_like(x)
            for i in hl.tile(batch):
                result[i] = x[i] * 2
            return result

        code_and_output(bad_fn, (torch.randn(8, device=DEVICE),))

    def test_direct_scalar_tensor_in_device_context(self):
        """Test that direct scalar tensor usage gives clear error in device code."""

        @helion.kernel()
        def bad_fn(x: torch.Tensor, scalar_tensor: torch.Tensor) -> torch.Tensor:
            result = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                result[tile] = x[tile] + scalar_tensor  # Error: direct scalar usage
            return result

        with self.assertRaises(helion.exc.HostTensorDirectUsage):
            code_and_output(
                bad_fn,
                (torch.randn(4, 4, device=DEVICE), torch.tensor(3.0, device=DEVICE)),
            )

    def test_control_flow_rank_mismatch_variable_name_and_hints(self):
        @helion.kernel()
        def fn(a: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for ti in hl.tile(a.size(0)):
                if ti.index < 1:
                    x = hl.full([ti], 0.0, dtype=a.dtype)
                else:
                    x = hl.full([ti, ti], 0.0, dtype=a.dtype)
                out[ti] = x.sum()
            return a

        with self.assertRaises(
            helion.exc.ControlFlowTensorMismatch,
        ):
            code_and_output(fn, (torch.randn(4, device=DEVICE),))

    def test_too_many_args(self):
        @helion.kernel()
        def kernel(x: torch.Tensor) -> torch.Tensor:
            result = torch.zeros_like(x)
            for i in hl.tile(x.size()):
                result[i] = x[i]
            return result

        with self.assertRaisesRegex(
            TypeError, r"Too many arguments passed to the kernel, expected: 1 got: 2."
        ):
            a = torch.randn(8, device=DEVICE)
            code_and_output(kernel, (a, a))

    def test_kernel_without_device_loop(self):
        @helion.kernel()
        def bf16_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            # No hl.tile/hl.grid loops — should raise a friendly error
            return x + y

        with self.assertRaises(helion.exc.NoDeviceLoopsInKernel):
            x = torch.randn(4, 4, device=DEVICE)
            y = torch.randn(4, 4, device=DEVICE)
            code_and_output(bf16_add, (x, y))

    def test_tile_with_tile(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile1 in hl.tile(x.size()):
                for tile2 in hl.tile(tile1):
                    out[tile2] = x[tile2] + 1
            return out

        with self.assertRaises(helion.exc.TileOfTile):
            code_and_output(fn, (torch.randn(8, device=DEVICE),))

    def test_nested_kernel_calls(self):
        with self.assertRaisesRegex(
            helion.exc.NestedKernelCallsNotSupported,
            r"Calling a Helion kernel from within another Helion kernel is not supported",
        ):
            code_and_output(
                _test_outer_kernel_calling_inner, (torch.randn(8, device=DEVICE),)
            )

    def test_hl_dot_batch_dim_mismatch(self):
        """Test that hl.dot raises error when batch dimensions don't match."""

        @helion.kernel()
        def kernel_with_dot_mismatch(
            q: torch.Tensor,
            k: torch.Tensor,
        ) -> torch.Tensor:
            m = q.size(0)
            m = hl.specialize(m)
            n = k.size(0)
            n = hl.specialize(n)
            d = q.size(2)

            out = torch.zeros_like(q)
            kT = k.transpose(1, 2)

            for tile_m, tile_d in hl.tile([m, d]):
                q_blk = q[tile_m, :, tile_d]  # [tile_m, H, tile_d]

                for tile_n in hl.tile(n):
                    k_blk = kT[tile_n, tile_d, :]  # [tile_n, tile_d, H]
                    # This will fail: `q_blk` has batch dim `tile_m`, `k_blk` has batch dim `tile_n`
                    qk = hl.dot(q_blk, k_blk)

                out[tile_m, :, tile_d] = qk

            return out

        q = torch.randn(128, 3, 64, dtype=torch.bfloat16, device=DEVICE)
        k = torch.randn(128, 3, 64, dtype=torch.bfloat16, device=DEVICE)

        with self.assertRaisesRegex(
            helion.exc.DotBatchDimensionMismatch,
            r"got \(tile_m \(symbol: u0\)\) from LHS tensor vs\. \(tile_n \(symbol: u3\)\) from RHS tensor",
        ):
            code_and_output(kernel_with_dot_mismatch, (q, k))

    def test_empty_device_loop_after_dce(self):
        @helion.kernel()
        def empty_kernel(x: torch.Tensor) -> torch.Tensor:
            # All computation is dead code
            output = torch.zeros_like(x)
            for _tile in hl.tile(x.size(0)):
                # Do nothing that affects the output
                _a = 1
            return output

        with self.assertRaisesRegex(
            helion.exc.EmptyDeviceLoopAfterDCE,
            r"Device loop is empty after dead-code elimination",
        ):
            code_and_output(empty_kernel, (torch.randn(4, 4, device=DEVICE),))

    def test_nested_function_varargs(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            def foo(*args):
                return args[0]

            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = foo(x[tile])
            return out

        with self.assertRaises(helion.exc.StatementNotSupported):
            code_and_output(fn, (torch.randn(8, device=DEVICE),))

    def test_nested_function_kwargs(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            def foo(**kwargs):
                return kwargs["a"]

            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = foo(a=x[tile])
            return out

        with self.assertRaises(helion.exc.StatementNotSupported):
            code_and_output(fn, (torch.randn(8, device=DEVICE),))

    def test_nested_function_defaults(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            def foo(a, b=1.0):
                return a + b

            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = foo(x[tile])
            return out

        with self.assertRaises(helion.exc.StatementNotSupported):
            code_and_output(fn, (torch.randn(8, device=DEVICE),))

    def test_nested_function_posonly_arg(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            def foo(a, /, b):
                return a + b

            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = foo(x[tile], x[tile])
            return out

        with self.assertRaises(helion.exc.StatementNotSupported):
            code_and_output(fn, (torch.randn(8, device=DEVICE),))

    def test_nested_function_kwonly_arg(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            def foo(a, *, b):
                return a + b

            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = foo(x[tile], b=x[tile])
            return out

        with self.assertRaises(helion.exc.StatementNotSupported):
            code_and_output(fn, (torch.randn(8, device=DEVICE),))

    def test_nested_function_return_in_control_flow(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            def f(a):
                if a.sum() > 0:
                    return a * 2.0
                return a

            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = f(x[tile])
            return out

        with self.assertRaises(helion.exc.StatementNotSupported):
            code_and_output(fn, (torch.randn(8, device=DEVICE),))

    def test_nested_function_recursion(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            def f(a):
                return f(a)

            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = f(x[tile])
            return out

        with self.assertRaises(helion.exc.StatementNotSupported):
            code_and_output(fn, (torch.randn(8, device=DEVICE),))

    def test_nested_function_call_kwarg_on_positional(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            def double(a):
                return a * 2.0

            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = double(a=x[tile])
            return out

        with self.assertRaises(helion.exc.StatementNotSupported):
            code_and_output(fn, (torch.randn(8, device=DEVICE),))

    def test_nested_function_global_nonlocal(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            scale = 2.0

            def f(a):
                nonlocal scale
                return a * scale

            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = f(x[tile])
            return out

        with self.assertRaises(helion.exc.StatementNotSupported):
            code_and_output(fn, (torch.randn(8, device=DEVICE),))

    def test_nested_function_multi_call_diff_dtype(self):
        @helion.kernel()
        def fn(x_int: torch.Tensor, x_float: torch.Tensor):
            out_int = torch.empty_like(x_int)
            out_float = torch.empty_like(x_float)

            def double(a):
                return a * 2

            for tile in hl.tile(x_int.size(0)):
                out_int[tile] = double(x_int[tile])
            for tile in hl.tile(x_float.size(0)):
                out_float[tile] = double(x_float[tile])
            return out_int, out_float

        x_int = torch.randint(0, 10, (128,), device=DEVICE)
        x_float = torch.randn(128, device=DEVICE)
        with self.assertRaises(helion.exc.ControlFlowTensorMismatch):
            code_and_output(fn, (x_int, x_float))

    def test_nested_function_no_return_in_value_context(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            def noop(a):
                b = a * 2.0  # noqa: F841

            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = noop(x[tile])
            return out

        with self.assertRaises(helion.exc.RequiresTensorInAssignment):
            code_and_output(fn, (torch.randn(8, device=DEVICE),))


def _make_fake_kernel():
    """Create a minimal fake kernel for autotuner unit tests."""

    class FakeKernel:
        def __init__(self) -> None:
            self.settings = helion.Settings(
                autotune_accuracy_check=False,
                autotune_precompile=False,
                autotune_log_level=0,
            )
            from helion._compiler.triton.backend import TritonBackend
            from helion.autotuner.config_spec import ConfigSpec

            self.config_spec = ConfigSpec(backend=TritonBackend())
            self.configs: list[helion.Config] = []

        def compile_config(self, config: helion.Config, allow_print: bool = False):
            return lambda *args: None

        def format_kernel_decorator(
            self, config: helion.Config, settings: helion.Settings
        ) -> str:
            return "@helion.kernel(...)"

        def to_triton_code(
            self,
            config: helion.Config,
            *,
            emit_repro_caller: bool = False,
            output_origin_lines: bool | None = None,
        ) -> str:
            return ""

        def supports_subprocess_benchmark(self) -> bool:
            return False

        @property
        def env(self):
            return _FakeEnv(device=DEVICE)

    return FakeKernel()


@onlyBackends(["triton", "cute"])
class TestInvalidConfig(RefEagerTestDisabled, TestCase):
    """Tests for autotuner robustness to InvalidConfig exceptions."""

    def test_make_unbenchmarked_returns_none_on_invalid(self):
        """make_unbenchmarked returns None when unflatten raises InvalidConfig."""
        fake_kernel = _make_fake_kernel()
        search = DifferentialEvolutionSearch(fake_kernel, args=())
        original_unflatten = search.config_gen.unflatten

        def always_invalid(flat_values):
            raise InvalidConfig("test: forced invalid")

        with mock.patch.object(search.config_gen, "unflatten", always_invalid):
            result = search.make_unbenchmarked(search.config_gen.default_flat())
        self.assertIsNone(result)

        # Confirm it still works for valid configs
        result = search.make_unbenchmarked(search.config_gen.default_flat())
        self.assertIsNotNone(result)
        self.assertEqual(
            result.config, original_unflatten(search.config_gen.default_flat())
        )

    def test_benchmark_flat_batch_preserves_length(self):
        """benchmark_flat_batch returns same-length list with inf-perf error
        members for invalid configs."""
        fake_kernel = _make_fake_kernel()
        search = DifferentialEvolutionSearch(fake_kernel, args=())

        default_flat = search.config_gen.default_flat()
        # Build 5 copies of the default flat config
        to_check = [list(default_flat) for _ in range(5)]

        # Make positions 1 and 3 invalid
        invalid_indices = {1, 3}
        original_unflatten = search.config_gen.unflatten
        call_count = 0

        def selective_unflatten(flat_values):
            nonlocal call_count
            idx = call_count
            call_count += 1
            if idx in invalid_indices:
                raise InvalidConfig("test: forced invalid")
            return original_unflatten(flat_values)

        def fake_benchmark_population(members, *, desc="Benchmarking"):
            for m in members:
                m.perfs.append(1.0)
                m.fn = lambda *args: None
                m.status = "ok"
            return members

        with (
            mock.patch.object(search.config_gen, "unflatten", selective_unflatten),
            mock.patch.object(
                search, "benchmark_population", fake_benchmark_population
            ),
        ):
            result = search.benchmark_flat_batch(to_check)

        self.assertEqual(len(result), len(to_check))
        for i, member in enumerate(result):
            if i in invalid_indices:
                self.assertTrue(
                    math.isinf(member.perf), f"index {i} should have inf perf"
                )
                self.assertEqual(member.status, "error")
            else:
                self.assertAlmostEqual(member.perf, 1.0)
                self.assertEqual(member.status, "ok")

    def test_random_config_retries_on_invalid(self):
        """random_config retries up to 64 times, then raises with summary."""
        fake_kernel = _make_fake_kernel()
        search = DifferentialEvolutionSearch(fake_kernel, args=())
        gen = search.config_gen

        # Fail 5 times then succeed
        call_count = 0
        original_unflatten = gen.unflatten

        def fail_then_succeed(flat_values):
            nonlocal call_count
            call_count += 1
            if call_count <= 5:
                raise InvalidConfig("test: forced invalid")
            return original_unflatten(flat_values)

        with mock.patch.object(gen, "unflatten", fail_then_succeed):
            config = gen.random_config()
        self.assertIsNotNone(config)
        self.assertEqual(call_count, 6)  # 5 failures + 1 success

        # Always fail — should raise after 64 attempts
        with (
            mock.patch.object(
                gen, "unflatten", side_effect=InvalidConfig("always bad")
            ),
            self.assertRaisesRegex(InvalidConfig, r"failed to generate.*64 attempts"),
        ):
            gen.random_config()

    def test_random_population_fills_despite_invalid(self):
        """random_population gracefully skips invalid configs and retries."""
        fake_kernel = _make_fake_kernel()
        search = DifferentialEvolutionSearch(fake_kernel, args=())
        gen = search.config_gen

        # Fail every other call
        call_count = 0
        original_unflatten = gen.unflatten

        def intermittent_fail(flat_values):
            nonlocal call_count
            call_count += 1
            if call_count % 2 == 0:
                raise InvalidConfig("test: forced invalid")
            return original_unflatten(flat_values)

        with mock.patch.object(gen, "unflatten", intermittent_fail):
            result = gen.random_population(5)

        # Should still get 5 configs (retries fill the gaps)
        self.assertEqual(len(result), 5)

        # When all fail, should return fewer than requested (graceful degradation)
        with mock.patch.object(
            gen, "unflatten", side_effect=InvalidConfig("always bad")
        ):
            result = gen.random_population(5)
        self.assertEqual(len(result), 0)

    def test_pattern_search_skips_invalid_neighbors(self):
        """Pattern search skips None members from make_unbenchmarked without crashing."""
        from helion.autotuner.pattern_search import PatternSearch

        fake_kernel = _make_fake_kernel()
        search = PatternSearch(fake_kernel, args=())

        # Build a small valid initial population
        default_flat = search.config_gen.default_flat()
        default_config = search.config_gen.unflatten(default_flat)
        initial_member = PopulationMember(
            lambda *args: None, [1.0], default_flat, default_config, status="ok"
        )

        # make_unbenchmarked returns None for all neighbors
        original_make = search.make_unbenchmarked

        def make_only_default(flat_values):
            if flat_values == default_flat:
                return original_make(flat_values)
            return None

        def fake_benchmark_population(members, *, desc="Benchmarking"):
            for m in members:
                if not m.perfs:
                    m.perfs.append(1.0)
                m.fn = lambda *args: None
                m.status = "ok"
            return members

        with (
            mock.patch.object(search, "make_unbenchmarked", make_only_default),
            mock.patch.object(
                search, "benchmark_population", fake_benchmark_population
            ),
            mock.patch.object(
                search, "rebenchmark_population", lambda self, *a, **kw: None
            ),
            mock.patch.object(search, "rebenchmark", lambda *a, **kw: None),
        ):
            # Manually run the initial population phase
            visited: set[helion.Config] = set()
            search.population = []
            for flat_config in search._generate_initial_population_flat():
                member = search.make_unbenchmarked(flat_config)
                if member is not None and member.config not in visited:
                    visited.add(member.config)
                    search.population.append(member)
            fake_benchmark_population(search.population)

            # All population members should be valid
            for m in search.population:
                self.assertIsNotNone(m.config)
                self.assertTrue(math.isfinite(m.perf))

            # Run one generation of pattern search from the default member
            gen_iter = search._pattern_search_from(initial_member, visited)
            candidates = next(gen_iter, None)
            if candidates is not None:
                # Only the starting member should be in candidates
                # (all neighbors returned None)
                self.assertEqual(len(candidates), 1)
                self.assertEqual(candidates[0], initial_member)


if __name__ == "__main__":
    unittest.main()
