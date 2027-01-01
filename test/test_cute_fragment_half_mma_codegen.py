"""CPU source and search-surface coverage for computed half-precision dots."""

from __future__ import annotations

import ast
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute import target_facts
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_fast_weights import fast_weights
from helion._testing.cute_fast_weights import fast_weights_operands
from helion._testing.cute_half_mma import batched_dot
from helion._testing.cute_half_mma import cast_dot
from helion._testing.cute_half_mma import computed_dot
from helion._testing.cute_repeated_axes import full_slice_tiled_dot
import helion.language as hl

pytestmark = pytest.mark.cpu_only
KEY = "cute_fragment_half_mma"


def _args(dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty(2, 24, 19, dtype=dtype),
        torch.empty(2, 19, 11, dtype=dtype),
        torch.empty(2, 24, 11, dtype=torch.float32),
    )


def test_complete_fragment_cannot_pack_two_root_tiles_in_one_cta() -> None:
    with cpu_target():
        bound = cpu_bind(computed_dot, _args(torch.bfloat16))
        config = dict(bound.config_spec.default_config()) | {
            KEY: True,
            "cute_tiles_per_block": 2,
        }
        with pytest.raises(
            helion.exc.InvalidConfig, match="packed grid tiles cannot share"
        ):
            bound.to_code(helion.Config.from_dict(config))

        # The same non-scalar dot also needs the full CTA with implicit MMA.
        implicit = dict(bound.config_spec.default_config()) | {
            "cute_tiles_per_block": 2
        }
        with pytest.raises(
            helion.exc.InvalidConfig, match="packed grid tiles cannot share"
        ):
            bound.to_code(helion.Config.from_dict(implicit))
        ordinary = cpu_bind(batched_dot, _args(torch.bfloat16)[:2])
        scalar = dict(ordinary.config_spec.default_config()) | {
            "cute_tiles_per_block": 2
        }
        packed = ordinary.to_code(helion.Config.from_dict(scalar))
        assert "fragment_thread =" not in packed


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_mma_is_searchable_and_predicates_partial_tiles(
    dtype: torch.dtype,
) -> None:
    with cpu_target():
        bound = cpu_bind(computed_dot, _args(dtype))
        spec = bound.config_spec
        assert spec.cute_fragment_half_mma_root_ids
        assert KEY in spec._flat_fields()
        assert KEY not in spec.default_config()
        assert any(
            group.key == KEY and any(w.value is True for w in group.witnesses)
            for group in spec.compiler_coverage_groups
        )
        config = dict(spec.default_config()) | {KEY: True}
        code = bound.to_code(helion.Config.from_dict(config))
        kind = "bf16" if dtype == torch.bfloat16 else "f16"
        assert f"_helion_fragment_mma.mma_{kind}(" in code
        assert code.count(f"_helion_fragment_mma.pack_{kind}x2(") == 6
        assert "for fragment_mma_step in cutlass.range_constexpr(2):" in code
        assert "< 24" in code and "< 19" in code and "< 11" in code
        assert "for fragment_k in" not in code
        simt = bound.to_code(
            helion.Config.from_dict(
                dict(spec.default_config()) | {"cute_fragment_register_lanes": 0}
            )
        )
        assert "for fragment_k in" in simt
        assert f"_helion_fragment_mma.mma_{kind}(" not in simt


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=str)
@pytest.mark.parametrize(("steps", "whole"), [(256, True), (250, False)])
def test_chunks_that_divide_the_steps_use_the_tensor_cores(
    dtype: torch.dtype, steps: int, whole: bool
) -> None:
    with cpu_target():
        args = fast_weights_operands(dtype, 32, 16, torch.device("cpu"), steps)
        bound = cpu_bind(fast_weights, args)
        mode = {KEY: True} if dtype == torch.bfloat16 else {"cute_fp32_dot": "tf32_mma"}
        # (The default of whole chunks is a register-MMA program.)
        config = dict(bound.config_spec.default_config()) | mode
        code = bound.to_code(helion.Config.from_dict(config | {"cute_mma_dag": "off"}))
    # One product contracts the keys, the other the steps of a chunk; the last
    # chunk of 250 steps is partial.
    kind = "bf16" if dtype == torch.bfloat16 else "tf32"
    assert code.count(f"_helion_fragment_mma.mma_{kind}(") == (2 if whole else 1)
    assert code.count("for fragment_k in") == (0 if whole else 1)


def test_chunks_whose_padded_copies_do_not_fit_keep_the_scalar_loop() -> None:
    x = torch.empty(2, 64, 512)
    config = helion.Config(
        block_sizes=[1, 256], cute_fragment_threads=64, cute_fp32_dot="tf32_mma"
    )
    sources = []
    with cpu_target():
        bound = cpu_bind(full_slice_tiled_dot, (x, x.clone(), False))
        # The operands, the carry and the product take 163,840 bytes, and the padded
        # copies that the tensor cores read another 140,288.
        for capacity in (331_776, 232_448):
            with patch.object(
                target_facts, "per_cta_smem_capacity_bytes", return_value=capacity
            ):
                sources.append(bound.to_code(config))
    roomy, tight = sources
    assert "_helion_fragment_mma.mma_tf32(" in roomy
    assert "for fragment_k in" not in roomy
    assert "_helion_fragment_mma" not in tight
    assert "for fragment_k in range(256):" in tight


@helion.kernel(backend="cute", static_shapes=True)
def _staged_columns(x, a, fragment_buffer_8, c, d, e, copies, out):
    a_out, b_out, c_out, d_out, e_out = copies
    for rows in hl.tile(x.size(0), block_size=16):
        staged_x = x[rows, :]
        out[rows.id, :, :] = hl.dot(staged_x.T, staged_x) + 1
        # Each column block is staged until its successor is loaded.
        staged_a = a[rows, :]
        staged_b = fragment_buffer_8[rows, :]
        a_out[rows, :] = staged_a
        staged_c = c[rows, :]
        b_out[rows, :] = staged_b
        staged_d = d[rows, :]
        c_out[rows, :] = staged_c
        staged_e = e[rows, :]
        d_out[rows, :] = staged_d
        e_out[rows, :] = staged_e
    return out


def test_the_scalar_loop_is_what_it_is_without_the_attempt() -> None:
    # The scalar root shares the memory of its buffers and just fits: ties in that
    # placement go by name, and an argument can have the name of a buffer.
    columns = tuple(
        torch.empty(64, width, dtype=dtype)
        for width, dtype in (
            (16, torch.float32),
            (32, torch.float16),
            (32, torch.bfloat16),
            (32, torch.int16),
            (4, torch.int32),
        )
    )
    copies = tuple(torch.empty_like(column) for column in columns)
    args = (torch.empty(64, 16), *columns, copies, torch.empty(4, 16, 16))
    sources = []
    with cpu_target():
        bound = cpu_bind(_staged_columns, args)
        for product, capacity in (("tf32_mma", 0), ("tf32_mma", 2048), ("simt", 2048)):
            config = helion.Config(cute_fragment_threads=64, cute_fp32_dot=product)
            with patch.object(
                target_facts, "per_cta_smem_capacity_bytes", return_value=capacity
            ):
                sources.append(bound.to_code(config).replace(product, "PRODUCT"))
    roomy, tight, scalar = sources
    assert "_helion_fragment_mma" in roomy
    assert "fragment_arena" in tight
    assert tight == scalar


@pytest.mark.parametrize("capability", [(7, 5), None])
def test_half_mma_requires_a_supported_target(
    capability: tuple[int, int] | None,
) -> None:
    with cpu_target():
        bound = cpu_bind(computed_dot, _args(torch.bfloat16), capability=capability)
        assert not bound.config_spec.cute_fragment_half_mma_root_ids
        assert KEY not in bound.config_spec._flat_fields()
        config = dict(bound.config_spec.default_config()) | {KEY: True}
        with pytest.raises(helion.exc.InvalidConfig, match="FP16/BF16"):
            bound.config_spec.normalize(config)


def test_half_mma_does_not_capture_fp32_dots() -> None:
    with cpu_target():
        bound = cpu_bind(computed_dot, _args(torch.float32))
        assert not bound.config_spec.cute_fragment_half_mma_root_ids
        assert KEY not in bound.config_spec._flat_fields()


def test_half_mma_predicates_each_half_of_the_last_k_word() -> None:
    with cpu_target():
        bound = cpu_bind(
            batched_dot,
            (
                torch.empty(2, 19, 19, dtype=torch.bfloat16),
                torch.empty(2, 19, 11, dtype=torch.bfloat16),
            ),
        )
        config = dict(bound.config_spec.default_config()) | {KEY: True}
        code = bound.to_code(helion.Config.from_dict(config))
        assert "_helion_fragment_mma.mma_bf16(" in code
        assert "+ 1 < 19" in code
        assert "fragment_mma_operand = cutlass.Float32(0)" in code


def test_partial_cast_recipes_read_shared_memory_inside_the_guard() -> None:
    with cpu_target():
        bound = cpu_bind(
            cast_dot,
            (
                torch.empty(2, 8, 8, dtype=torch.bfloat16),
                torch.empty(2, 8, 8, dtype=torch.float16),
            ),
        )
        config = dict(bound.config_spec.default_config()) | {KEY: True}
        code = bound.to_code(helion.Config.from_dict(config))
    loops = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id.startswith("fragment_mma_step")
    ]
    assert loops
    reads = 0

    def check(node: ast.AST, guarded: bool = False) -> None:
        nonlocal reads
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id.startswith("fragment_buffer")
        ):
            reads += 1
            assert guarded, ast.unparse(node)
        for child in ast.iter_child_nodes(node):
            check(child, guarded or isinstance(node, ast.If))

    for loop in loops:
        check(loop)
    assert reads


def test_tf32_cast_keeps_its_original_operand_lane_stride() -> None:
    with cpu_target():
        bound = cpu_bind(
            cast_dot,
            (
                torch.empty(2, 16, 12, dtype=torch.bfloat16),
                torch.empty(2, 12, 8, dtype=torch.float32),
            ),
        )
        config = dict(bound.config_spec.default_config()) | {
            "cute_fp32_dot": "tf32_mma"
        }
        code = bound.to_code(helion.Config.from_dict(config))
    assert "_helion_fragment_mma.mma_tf32(" in code
    # The cast reads the 16x12 BF16 A tile in place because its 24-byte rows
    # are conflict-free for TF32 lanes; it needs no corresponding FP32 copy.
    assert "allocate_tensor(cutlass.BFloat16, cute.make_layout((192,))" in code
    assert "allocate_tensor(cutlass.Float32, cute.make_layout((192,))" not in code
