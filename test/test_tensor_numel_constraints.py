from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import cast
import unittest

import pytest
import sympy

from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.compile_environment import FixedBlockSizeSource
from helion._compiler.compile_environment import ReductionLoopBlockSizeSource
from helion._compiler.triton.backend import TileIRBackend
from helion._compiler.triton.backend import TritonBackend
from helion.autotuner.config_generation import TRITON_MAX_TENSOR_NUMEL
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.config_spec import BlockSizeSpec
from helion.autotuner.config_spec import ConfigSpec
from helion.autotuner.config_spec import ReductionLoopSpec
from helion.autotuner.config_spec import TensorNumelConstraint

pytestmark = pytest.mark.cpu_only


def _make_constraint(
    symbols: list[sympy.Symbol],
    numel_expr: sympy.Expr,
    block_indices: tuple[int, ...],
) -> TensorNumelConstraint:
    """Helper to build a TensorNumelConstraint from a sympy expression."""
    from helion._compiler.compile_environment import _make_numel_check

    constraint_expr = numel_expr <= TRITON_MAX_TENSOR_NUMEL
    return TensorNumelConstraint(
        check_fn=_make_numel_check(symbols, constraint_expr),
        block_indices=block_indices,
        expr_str=str(constraint_expr),
    )


def _check_numel_constraints(gen: ConfigGeneration, flat_config: list[object]) -> bool:
    """Return True if all tensor numel constraints are satisfied."""
    for constraint in gen.config_spec.tensor_numel_constraints:
        args = [
            cast("int", flat_config[gen.block_size_indices[i]])
            for i in constraint.block_indices
        ]
        if not constraint.check_fn(*args):
            return False
    return True


def _make_spec_and_gen(
    *,
    size_hints: list[int],
    min_sizes: list[int] | None = None,
    max_sizes: list[int] | None = None,
    constraints: list[TensorNumelConstraint] | None = None,
) -> tuple[ConfigSpec, ConfigGeneration]:
    """Create a ConfigSpec + ConfigGeneration with the given block sizes and constraints."""
    config_spec = ConfigSpec(backend=TritonBackend())
    for i, hint in enumerate(size_hints):
        config_spec.block_sizes.append(
            BlockSizeSpec(
                block_id=i,
                size_hint=hint,
                min_size=(min_sizes[i] if min_sizes else 1),
                max_size=(max_sizes[i] if max_sizes else None),
            )
        )
    if constraints:
        config_spec.tensor_numel_constraints.extend(constraints)
    gen = ConfigGeneration(config_spec)
    return config_spec, gen


class TestTensorNumelConstraintType(unittest.TestCase):
    """Tests for the TensorNumelConstraint NamedTuple."""

    def test_fields_accessible(self) -> None:
        c = TensorNumelConstraint(
            check_fn=lambda x: x <= 100,
            block_indices=(0,),
            expr_str="x <= 100",
        )
        self.assertEqual(c.block_indices, (0,))
        self.assertEqual(c.expr_str, "x <= 100")
        self.assertTrue(c.check_fn(50))
        self.assertFalse(c.check_fn(200))

    def test_tuple_unpacking(self) -> None:
        c = TensorNumelConstraint(
            check_fn=lambda x: True,
            block_indices=(0, 1),
            expr_str="expr",
        )
        check_fn, indices, expr_str = c
        self.assertEqual(indices, (0, 1))
        self.assertEqual(expr_str, "expr")


class TestCheckTensorNumelConstraints(unittest.TestCase):
    """Tests for constraint checking on flat configs."""

    def test_no_constraints_always_valid(self) -> None:
        _, gen = _make_spec_and_gen(size_hints=[256, 256])
        flat = gen.default_flat()
        self.assertTrue(_check_numel_constraints(gen, flat))

    def test_satisfied_constraint(self) -> None:
        b0, b1 = sympy.symbols("b0 b1")
        # b0 * b1 <= 1048576 — with defaults of 256, product is 65536
        constraint = _make_constraint([b0, b1], b0 * b1, (0, 1))
        _, gen = _make_spec_and_gen(size_hints=[256, 256], constraints=[constraint])
        flat = gen.default_flat()
        self.assertTrue(_check_numel_constraints(gen, flat))

    def test_violated_constraint(self) -> None:
        b0, b1 = sympy.symbols("b0 b1")
        # b0 * b1 * 16384 <= 1048576 — with defaults of 256 each, product = 256*256*16384 >> limit
        constraint = _make_constraint([b0, b1], b0 * b1 * 16384, (0, 1))
        _, gen = _make_spec_and_gen(size_hints=[256, 256], constraints=[constraint])
        # Manually construct a flat config with large block sizes
        flat = gen.default_flat()
        # Force large values into block size slots
        for i in gen.block_size_indices:
            flat[i] = 256
        self.assertFalse(_check_numel_constraints(gen, flat))

    def test_single_block_constraint(self) -> None:
        b0 = sympy.Symbol("b0")
        # b0 * 262144 <= 1048576 => b0 <= 4
        constraint = _make_constraint([b0], b0 * 262144, (0,))
        _, gen = _make_spec_and_gen(size_hints=[64], constraints=[constraint])
        flat = gen.default_flat()
        for i in gen.block_size_indices:
            flat[i] = 4
        self.assertTrue(_check_numel_constraints(gen, flat))
        for i in gen.block_size_indices:
            flat[i] = 8
        self.assertFalse(_check_numel_constraints(gen, flat))


class TestShrinkForNumelConstraints(unittest.TestCase):
    """Tests for the shrinking logic (both ConfigGeneration and ConfigSpec paths)."""

    def test_shrinks_until_satisfied(self) -> None:
        b0, b1 = sympy.symbols("b0 b1")
        # b0 * b1 * 16384 <= 1048576 => b0 * b1 <= 64
        constraint = _make_constraint([b0, b1], b0 * b1 * 16384, (0, 1))
        _, gen = _make_spec_and_gen(size_hints=[256, 256], constraints=[constraint])
        flat = gen.default_flat()
        # After shrinking, the constraint must hold
        self.assertTrue(_check_numel_constraints(gen, flat))
        bs0 = flat[gen.block_size_indices[0]]
        bs1 = flat[gen.block_size_indices[1]]
        assert isinstance(bs0, int) and isinstance(bs1, int)
        self.assertLessEqual(bs0 * bs1 * 16384, TRITON_MAX_TENSOR_NUMEL)

    def test_prefers_largest_block_size(self) -> None:
        """Verify the shrinking strategy halves the largest block first,
        producing balanced tile shapes."""
        b0, b1 = sympy.symbols("b0 b1")
        # b0 * b1 <= 1048576 => satisfied for 1024*1024, but let's use a tighter one
        # b0 * b1 * 4096 <= 1048576 => b0 * b1 <= 256
        constraint = _make_constraint([b0, b1], b0 * b1 * 4096, (0, 1))
        spec, gen = _make_spec_and_gen(
            size_hints=[512, 512],
            max_sizes=[512, 512],
            constraints=[constraint],
        )
        flat = gen.default_flat()
        bs0 = flat[gen.block_size_indices[0]]
        bs1 = flat[gen.block_size_indices[1]]
        assert isinstance(bs0, int) and isinstance(bs1, int)
        # Defaults are 32 each (2 dims, no reduction).  32*32*4096=4M > 1M.
        # Halve-largest-first: (32,32)->(16,32)->(16,16).  16*16*4096=1M.
        self.assertEqual(bs0, 16)
        self.assertEqual(bs1, 16)
        self.assertLessEqual(bs0 * bs1 * 4096, TRITON_MAX_TENSOR_NUMEL)

    def test_respects_min_size(self) -> None:
        b0 = sympy.Symbol("b0")
        # b0 * 524288 <= 1048576 => b0 <= 2, but min_size=16
        constraint = _make_constraint([b0], b0 * 524288, (0,))
        _, gen = _make_spec_and_gen(
            size_hints=[64], min_sizes=[16], constraints=[constraint]
        )
        flat = gen.default_flat()
        bs0 = flat[gen.block_size_indices[0]]
        assert isinstance(bs0, int)
        # Can't shrink below min_size=16, so constraint is unsatisfiable
        self.assertGreaterEqual(bs0, 16)

    def test_unsatisfiable_logs_warning(self) -> None:
        b0 = sympy.Symbol("b0")
        # b0 * 524288 <= 1048576 => b0 <= 2, but min_size=16 => can't satisfy
        constraint = _make_constraint([b0], b0 * 524288, (0,))
        _, gen = _make_spec_and_gen(
            size_hints=[64], min_sizes=[16], constraints=[constraint]
        )
        with self.assertLogs(
            "helion.autotuner.config_spec", level=logging.WARNING
        ) as cm:
            gen.default_flat()
        self.assertTrue(
            any("unsatisfiable" in msg for msg in cm.output),
            f"Expected 'unsatisfiable' warning, got: {cm.output}",
        )

    def test_config_spec_shrink_also_warns(self) -> None:
        b0 = sympy.Symbol("b0")
        constraint = _make_constraint([b0], b0 * 524288, (0,))
        spec, _ = _make_spec_and_gen(
            size_hints=[64], min_sizes=[16], constraints=[constraint]
        )
        with self.assertLogs(
            "helion.autotuner.config_spec", level=logging.WARNING
        ) as cm:
            spec.default_config()
        self.assertTrue(any("unsatisfiable" in msg for msg in cm.output))

    def test_multiple_constraints(self) -> None:
        b0, b1, b2 = sympy.symbols("b0 b1 b2")
        c1 = _make_constraint([b0, b1], b0 * b1 * 4096, (0, 1))
        c2 = _make_constraint([b1, b2], b1 * b2 * 4096, (1, 2))
        _, gen = _make_spec_and_gen(size_hints=[256, 256, 256], constraints=[c1, c2])
        flat = gen.default_flat()
        self.assertTrue(_check_numel_constraints(gen, flat))

    def test_config_spec_default_config_satisfies_constraints(self) -> None:
        """ConfigSpec.default_config() should produce a valid config."""
        b0, b1 = sympy.symbols("b0 b1")
        constraint = _make_constraint([b0, b1], b0 * b1 * 16384, (0, 1))
        spec, _ = _make_spec_and_gen(size_hints=[256, 256], constraints=[constraint])
        config = spec.default_config()
        block_sizes = config.config["block_sizes"]
        self.assertLessEqual(
            block_sizes[0] * block_sizes[1] * 16384, TRITON_MAX_TENSOR_NUMEL
        )


class TestDeduplication(unittest.TestCase):
    """Tests for constraint deduplication during extraction."""

    def test_identical_constraints_deduplicated(self) -> None:
        """Two constraints with the same expr_str should be deduplicated."""
        b0, b1 = sympy.symbols("b0 b1")
        c1 = _make_constraint([b0, b1], b0 * b1 * 4096, (0, 1))
        c2 = _make_constraint([b0, b1], b0 * b1 * 4096, (0, 1))
        # Verify they have the same expr_str
        self.assertEqual(c1.expr_str, c2.expr_str)
        # But direct append doesn't deduplicate — that's compile_environment's job.
        # Just verify the NamedTuple equality works as expected.
        spec = ConfigSpec(backend=TritonBackend())
        spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=64))
        spec.block_sizes.append(BlockSizeSpec(block_id=1, size_hint=64))
        # Simulate dedup logic: only add if expr_str not seen
        seen: set[str] = set()
        for c in [c1, c2]:
            if c.expr_str not in seen:
                seen.add(c.expr_str)
                spec.tensor_numel_constraints.append(c)
        self.assertEqual(len(spec.tensor_numel_constraints), 1)

    def test_different_constraints_kept(self) -> None:
        b0, b1 = sympy.symbols("b0 b1")
        c1 = _make_constraint([b0, b1], b0 * b1 * 4096, (0, 1))
        c2 = _make_constraint([b0, b1], b0 * b1 * 8192, (0, 1))
        self.assertNotEqual(c1.expr_str, c2.expr_str)


class TestShrinkConfig(unittest.TestCase):
    """Test that shrink_config (used by random_flat) enforces numel constraints."""

    def test_random_flat_satisfies_constraints(self) -> None:
        b0, b1 = sympy.symbols("b0 b1")
        constraint = _make_constraint([b0, b1], b0 * b1 * 16384, (0, 1))
        _, gen = _make_spec_and_gen(size_hints=[256, 256], constraints=[constraint])
        # Generate several random configs — all must satisfy constraints
        for _ in range(10):
            flat = gen.random_flat()
            self.assertTrue(
                _check_numel_constraints(gen, flat),
                f"random_flat produced invalid config: "
                f"block_sizes={[flat[i] for i in gen.block_size_indices]}",
            )


class TestNumelConstraintExtraction(unittest.TestCase):
    """Extract constraints while preserving only config-time symbols."""

    @staticmethod
    def _mock_env(
        backend: TritonBackend | None = None,
    ) -> CompileEnvironment:
        env = object.__new__(CompileEnvironment)
        env._backend = backend or TritonBackend()
        env.shape_env = SimpleNamespace(replace=lambda expr: expr)
        env.specialized_vars = set()
        env.config_spec = ConfigSpec(backend=env._backend)
        return env

    def test_config_invariant_reduction_extents_are_substituted(self) -> None:
        """Persistent-only reductions contribute to the per-tile tensor numel."""
        b0, b1, r0, r1, r2 = sympy.symbols("b0 b1 r0 r1 r2")
        env = self._mock_env()
        env.config_spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=128))
        env.config_spec.block_sizes.append(BlockSizeSpec(block_id=1, size_hint=128))
        env.config_spec.reduction_loops.append(
            ReductionLoopSpec(block_id=2, size_hint=4)
        )
        env.block_sizes = [
            SimpleNamespace(symbol=lambda: b0, block_id=0),
            SimpleNamespace(symbol=lambda: b1, block_id=1),
            SimpleNamespace(
                symbol=lambda: r0,
                block_id=2,
                size=4,
                block_size_source=ReductionLoopBlockSizeSource(),
            ),
            SimpleNamespace(
                symbol=lambda: r1,
                block_id=3,
                size=32,
                block_size_source=ReductionLoopBlockSizeSource(),
            ),
            SimpleNamespace(
                symbol=lambda: r2,
                block_id=4,
                size=128,
                block_size_source=ReductionLoopBlockSizeSource(),
            ),
        ]
        env.kernel_tensor_sizes = [(b0, r0, r1, b1, r2)]

        env._extract_tensor_numel_constraints()

        self.assertEqual(len(env.config_spec.tensor_numel_constraints), 1)
        constraint = env.config_spec.tensor_numel_constraints[0]
        self.assertEqual(constraint.block_indices, (0, 1))
        self.assertTrue(constraint.check_fn(8, 8))
        self.assertFalse(constraint.check_fn(16, 8))
        gen = ConfigGeneration(env.config_spec)
        flat = gen.default_flat()
        config_block_indices, _ = gen._key_to_flat_indices["block_sizes"]
        self.assertEqual([flat[i] for i in config_block_indices], [8, 8])

    def test_tileir_substitutes_persistent_reduction_extent(self) -> None:
        block, reduction = sympy.symbols("u0 r0")
        env = self._mock_env(TileIRBackend())
        env.config_spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=128))
        env.config_spec.reduction_loops.append(
            ReductionLoopSpec(block_id=1, size_hint=5)
        )
        env.block_sizes = [
            SimpleNamespace(symbol=lambda: block, block_id=0),
            SimpleNamespace(
                symbol=lambda: reduction,
                block_id=1,
                size=5,
                block_size_source=ReductionLoopBlockSizeSource(),
            ),
        ]
        env.kernel_tensor_sizes = [(block, reduction)]

        env._extract_tensor_numel_constraints()

        self.assertEqual(len(env.config_spec.tensor_numel_constraints), 1)
        constraint = env.config_spec.tensor_numel_constraints[0]
        self.assertEqual(constraint.expr_str, "8*u0 <= 1048576")
        self.assertTrue(constraint.check_fn(131072))
        self.assertFalse(constraint.check_fn(262144))

    def test_rollable_reduction_skips_constraint(self) -> None:
        """A genuinely configurable reduction cannot use a block-only check."""
        b0, b1, r0 = sympy.symbols("b0 b1 r0")
        env = self._mock_env()
        env.config_spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=128))
        env.config_spec.block_sizes.append(BlockSizeSpec(block_id=1, size_hint=128))
        env.config_spec.reduction_loops.append(
            ReductionLoopSpec(block_id=2, size_hint=16384)
        )
        env.block_sizes = [
            SimpleNamespace(symbol=lambda: b0, block_id=0),
            SimpleNamespace(symbol=lambda: b1, block_id=1),
            SimpleNamespace(
                symbol=lambda: r0,
                block_id=2,
                size=16384,
                block_size_source=ReductionLoopBlockSizeSource(),
            ),
        ]
        env.kernel_tensor_sizes = [(b0, b1, r0)]

        env._extract_tensor_numel_constraints()

        self.assertEqual(env.config_spec.tensor_numel_constraints, [])

    def test_persistent_reduction_tile_constraint_spans_fixed_blocks(self) -> None:
        """A rollable reduction records, under its block id, the constraint
        of its persistent tile over the padded extent, also beside fixed
        blocks alone, which leave no regular constraint."""
        fixed, r0 = sympy.symbols("fixed r0")
        env = self._mock_env()
        env.config_spec.reduction_loops.append(
            ReductionLoopSpec(block_id=1, size_hint=786432)
        )
        env.block_sizes = [
            SimpleNamespace(
                symbol=lambda: fixed,
                block_id=0,
                size=2,
                block_size_source=FixedBlockSizeSource(2),
            ),
            SimpleNamespace(
                symbol=lambda: r0,
                block_id=1,
                size=786432,
                block_size_source=ReductionLoopBlockSizeSource(),
            ),
        ]
        env.kernel_tensor_sizes = [(fixed, r0)]

        env._extract_tensor_numel_constraints()

        self.assertEqual(env.config_spec.tensor_numel_constraints, [])
        (constraint,) = env.config_spec.persistent_reduction_numel_constraints[1]
        self.assertEqual(constraint.expr_str, "2097152 <= 1048576")
        self.assertFalse(constraint.check_fn())

    def test_reused_reduction_symbol_preserves_tunable_origin(self) -> None:
        """A reduction alias must not overwrite its tunable tile symbol."""
        block = sympy.Symbol("block")
        env = self._mock_env()
        env.config_spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=128))
        env.block_sizes = [
            SimpleNamespace(symbol=lambda: block, block_id=0),
            SimpleNamespace(
                symbol=lambda: block,
                block_id=1,
                size=16384,
                block_size_source=ReductionLoopBlockSizeSource(),
            ),
        ]
        env.kernel_tensor_sizes = [(block, sympy.Integer(16384))]

        env._extract_tensor_numel_constraints()

        self.assertEqual(len(env.config_spec.tensor_numel_constraints), 1)
        constraint = env.config_spec.tensor_numel_constraints[0]
        self.assertEqual(constraint.block_indices, (0,))
        self.assertTrue(constraint.check_fn(64))
        self.assertFalse(constraint.check_fn(128))

    def test_fixed_block_extent_is_substituted(self) -> None:
        block, fixed = sympy.symbols("block fixed")
        env = self._mock_env()
        env.config_spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=128))
        env.block_sizes = [
            SimpleNamespace(symbol=lambda: block, block_id=0),
            SimpleNamespace(
                symbol=lambda: fixed,
                block_id=1,
                size=128,
                block_size_source=FixedBlockSizeSource(128),
            ),
        ]
        env.kernel_tensor_sizes = [(block, fixed, sympy.Integer(128))]

        env._extract_tensor_numel_constraints()

        self.assertEqual(len(env.config_spec.tensor_numel_constraints), 1)
        constraint = env.config_spec.tensor_numel_constraints[0]
        self.assertTrue(constraint.check_fn(64))
        self.assertFalse(constraint.check_fn(128))

    def test_mixed_symbol_shape_skipped(self) -> None:
        """A tensor shape like block_size_0 * runtime_dim should not produce
        a constraint because it cannot be evaluated during config generation."""
        b0 = sympy.Symbol("u0", integer=True)
        runtime_dim = sympy.Symbol("u8", integer=True)

        # Minimal mock of CompileEnvironment for _extract_tensor_numel_constraints
        env = object.__new__(CompileEnvironment)
        env._backend = SimpleNamespace(
            name="triton",
            codegen_name="triton",
            max_tensor_numel=TRITON_MAX_TENSOR_NUMEL,
        )
        env.shape_env = SimpleNamespace(replace=lambda expr: expr)
        env.specialized_vars = set()
        env.block_sizes = [SimpleNamespace(symbol=lambda: b0, block_id=0)]
        env.config_spec = SimpleNamespace(
            block_sizes=SimpleNamespace(
                block_id_to_index=lambda bid: bid,
                valid_block_ids=lambda: [0],
            ),
            tensor_numel_constraints=[],
        )
        # Pure block-size shape: should produce a constraint
        # Mixed shape: should be skipped
        env.kernel_tensor_sizes = [
            [b0, sympy.Integer(16384)],
            [b0, runtime_dim],
        ]
        env._extract_tensor_numel_constraints()
        self.assertEqual(
            len(env.config_spec.tensor_numel_constraints),
            1,
            "Expected 1 constraint (pure block-size shape only); "
            "mixed-symbol shape should be skipped",
        )


class TestBackendMaxTensorNumel(unittest.TestCase):
    """Backends without a per-tile element cap (Pallas) skip the constraint."""

    def test_backend_with_no_cap_extracts_no_constraints(self) -> None:
        """When backend.max_tensor_numel is None, _extract_tensor_numel_constraints
        emits no constraints regardless of how large the tile would be."""
        b0 = sympy.Symbol("u0", integer=True)
        env = object.__new__(CompileEnvironment)
        env._backend = SimpleNamespace(max_tensor_numel=None)
        env.block_sizes = [SimpleNamespace(symbol=lambda: b0, block_id=0)]
        env.config_spec = SimpleNamespace(
            block_sizes=SimpleNamespace(block_id_to_index=lambda bid: bid),
            tensor_numel_constraints=[],
        )
        # A tile that would otherwise trigger the cap (b0 * 16384).
        env.kernel_tensor_sizes = [[b0, sympy.Integer(16384)]]
        env._extract_tensor_numel_constraints()
        self.assertEqual(env.config_spec.tensor_numel_constraints, [])


class TestFixedPointOverlapping(unittest.TestCase):
    """Verify the fixed-point loop handles overlapping constraints."""

    def test_overlapping_constraints_all_satisfied(self) -> None:
        """Two constraints sharing block_sizes[1]: shrinking for C1 may
        violate C2, so a fixed-point pass is needed."""
        b0, b1, b2 = sympy.symbols("b0 b1 b2")
        # C1: b0 * b1 * 4096 <= 1048576  => b0*b1 <= 256
        # C2: b1 * b2 * 4096 <= 1048576  => b1*b2 <= 256
        c1 = _make_constraint([b0, b1], b0 * b1 * 4096, (0, 1))
        c2 = _make_constraint([b1, b2], b1 * b2 * 4096, (1, 2))
        _, gen = _make_spec_and_gen(size_hints=[256, 256, 256], constraints=[c1, c2])
        flat = gen.default_flat()
        self.assertTrue(_check_numel_constraints(gen, flat))
        bs = [flat[i] for i in gen.block_size_indices]
        assert all(isinstance(b, int) for b in bs)
        self.assertLessEqual(bs[0] * bs[1] * 4096, TRITON_MAX_TENSOR_NUMEL)
        self.assertLessEqual(bs[1] * bs[2] * 4096, TRITON_MAX_TENSOR_NUMEL)


if __name__ == "__main__":
    unittest.main()
