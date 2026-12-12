from __future__ import annotations

import ast
import dataclasses
import importlib
import itertools
import unittest
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compat import supports_torch_compile_template_lowering
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing.cute_fixed_token_rank1 import fixed_rank1
from helion._testing.cute_fixed_token_rank1 import fixed_rank1_inputs
from helion._testing.cute_fixed_token_rank1 import precise_fixed_rank1
from helion._testing.cute_source import transform_kernel

pytestmark = pytest.mark.cpu_only

pytest.importorskip("cutlass")
pytest.importorskip("cutlass.cute")
_fixed_token_rank1_recurrence = importlib.import_module(
    "helion._compiler.cute.fixed_token_rank1_recurrence"
)
_MAX_TOKENS = _fixed_token_rank1_recurrence._MAX_TOKENS
_MIN_TOKENS = _fixed_token_rank1_recurrence._MIN_TOKENS


def _config(
    block_v: int = 32,
    *,
    num_warps: int = 2,
    loop_order: list[int] | None = None,
) -> helion.Config:
    return helion.Config(
        block_sizes=[block_v],
        loop_orders=None if loop_order is None else [loop_order],
        num_warps=num_warps,
        num_stages=1,
        indexing="pointer",
        pid_type="flat",
    )


class _SequenceScalar(ast.NodeTransformer):
    """``sequence = sequence_tile.id`` with another scalar of that tile."""

    def __init__(self, scalar: str) -> None:
        self.scalar = scalar
        self.rewrites = 0

    def visit_Assign(self, node: ast.Assign) -> ast.Assign:
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id == "sequence":
            assert isinstance(node.value, ast.Attribute)
            assert node.value.attr == "id"
            node.value.attr = self.scalar
            self.rewrites += 1
        return node


def _fixed_rank1_reading_sequence(scalar: str) -> helion.Kernel:
    transform = _SequenceScalar(scalar)
    kernel = transform_kernel(
        fixed_rank1,
        transform,
        name=f"_fixed_rank1_body_sequence_{scalar}",
        filename=f"<fixed rank1 sequence tile {scalar}>",
        namespace=fixed_rank1.fn.__globals__,
        static_shapes=False,
        fast_math=True,
    )
    assert transform.rewrites == 1
    return kernel


# unittest runners see neither pytest marks nor the conftest path gate.
@onlyBackends(["cute"])
class TestCuteFixedTokenRank1Recurrence(unittest.TestCase):
    def _code(
        self,
        token_count: int = 3,
        *,
        epsilon: float = 1.0e-6,
        subtract_projection: bool = True,
        beta_is_logit: bool = False,
        reverse_checkpoints: bool = False,
        width: int = 128,
        state_dtype: torch.dtype = torch.bfloat16,
        block_v: int = 32,
        num_warps: int = 2,
        loop_order: list[int] | None = None,
        capability: tuple[int, int] = (10, 3),
        fast_math: bool = True,
        shrink_sequence_axis: bool = False,
        dynamic_graph_tuning: bool = False,
        kernel: helion.Kernel | None = None,
    ) -> str:
        with (
            cpu_render_target(capability=capability, fake_device_sm_count=148),
            patch(
                "helion.language.loops._supports_warp_specialize",
                return_value=capability >= (10, 0),
            ),
            patch(
                "helion._compat._supports_tensor_descriptor",
                return_value=capability >= (9, 0),
            ),
            patch("helion._compat._min_dot_size", return_value=(16, 16, 16)),
        ):
            if kernel is None:
                kernel = fixed_rank1 if fast_math else precise_fixed_rank1
            bound = kernel._bind_isolated(
                (
                    *fixed_rank1_inputs(
                        token_count, width=width, state_dtype=state_dtype
                    ),
                    token_count,
                    epsilon,
                    subtract_projection,
                    beta_is_logit,
                    reverse_checkpoints,
                    shrink_sequence_axis,
                )
            )
            config = _config(
                block_v,
                num_warps=num_warps,
                loop_order=loop_order,
            )
            if dynamic_graph_tuning:
                from helion._compiler._inductor.template_buffer import (
                    inductor_call_facts,
                )

                # What the lowering's tuner compiles for a dynamic-shape
                # graph: the binding's code, from its example inputs, under
                # the graph's facts.
                with inductor_call_facts(bound, symbolic_input_layouts=True):
                    return bound.to_code(config)
            return bound.to_code(config)

    def test_structural_match_emits_grouped_two_phase_kernel(self) -> None:
        code = self._code()
        self.assertIn("fixed_rank1_codegen_abi_version = 3", code)
        self.assertIn("fixed_rank1_rank1_helper_abi_version = 4", code)
        self.assertIn("fixed_rank1_key_split = 2", code)
        self.assertIn("fixed_rank1_value_split = 4", code)
        self.assertIn("fixed_rank1_decay_smem", code)
        self.assertIn("fixed_rank1_checkpoint_slots", code)
        self.assertIn("fixed_rank1_prediction_left", code)
        self.assertIn("fixed_rank1_prediction_right", code)
        self.assertIn("fixed_rank1_projected_left", code)
        self.assertIn("fixed_rank1_projected_right", code)
        self.assertIn("for fixed_rank1_token in cutlass.range_constexpr(3)", code)
        self.assertIn("cute.arch.sync_threads()", code)
        self.assertIn("block=(64, 1, 1)", code)
        self.assertNotIn("_helion_cute_preferred_smem_carveout", code)
        self.assertIn("alignment=16", code)
        self.assertIn(
            "fixed_rank1_value_head = cutlass.Int32(cute.arch.block_idx()[0])",
            code,
        )
        self.assertIn(
            "fixed_rank1_sequence = cutlass.Int32(cute.arch.block_idx()[1])",
            code,
        )
        self.assertIn(
            "fixed_rank1_value_split_id = cutlass.Int32(cute.arch.block_idx()[2])",
            code,
        )
        self.assertIn("(4, 2, (128 + _BLOCK_SIZE_2 - 1) // _BLOCK_SIZE_2)", code)
        self.assertNotIn("fixed_rank1_work =", code)

    @unittest.skipUnless(
        supports_torch_compile_template_lowering(),
        "this PyTorch build lacks Helion's Inductor template lowering",
    )
    def test_dynamic_graph_tuning_compiles_the_generic_lowering(self) -> None:
        # The schedule bakes the binding's exact sizes into the kernel, which
        # a dynamic-shape graph's calls need not have.  Its render has no
        # example input to plan from and takes the generic lowering; the
        # tuner compiles from its binding's example inputs, and takes it too
        # rather than timing a schedule the render never emits.
        self.assertNotIn(
            "fixed_rank1_codegen_abi_version",
            self._code(dynamic_graph_tuning=True),
        )

    def test_num_warps_selects_key_split_and_launcher_block(self) -> None:
        for num_warps, key_split, threads in ((2, 2, 64), (4, 4, 128)):
            with self.subTest(num_warps=num_warps):
                code = self._code(num_warps=num_warps)
                self.assertIn(f"fixed_rank1_key_split = {key_split}", code)
                self.assertIn("fixed_rank1_value_split = 4", code)
                self.assertIn(f"block=({threads}, 1, 1)", code)
                if key_split == 4:
                    self.assertIn(
                        "fixed_rank1_prediction, 2",
                        code,
                        msg="KS4 must emit its second cross-key butterfly",
                    )
                else:
                    self.assertNotIn("fixed_rank1_prediction, 2", code)

    def test_loop_order_controls_all_xyz_axis_permutations(self) -> None:
        extent = {
            0: "2",
            1: "4",
            2: "(128 + _BLOCK_SIZE_2 - 1) // _BLOCK_SIZE_2",
        }
        logical_name = {0: "sequence", 1: "value_head", 2: "value_split_id"}
        for order in itertools.permutations(range(3)):
            with self.subTest(order=order):
                code = self._code(num_warps=4, loop_order=list(order))
                for logical_axis, name in logical_name.items():
                    self.assertIn(
                        f"fixed_rank1_{name} = cutlass.Int32("
                        f"cute.arch.block_idx()[{order.index(logical_axis)}])",
                        code,
                    )
                grid = ", ".join(extent[logical_axis] for logical_axis in order)
                self.assertIn(f"({grid})", code)
                self.assertIn("block=(128, 1, 1)", code)

    def test_unsupported_warp_count_fails_closed(self) -> None:
        code = self._code(num_warps=8)
        self.assertNotIn("fixed_rank1_codegen_abi_version", code)

    def test_compiler_seed_exposes_winning_ks4_schedule(self) -> None:
        capability = (10, 3)
        with (
            cpu_render_target(capability=capability, fake_device_sm_count=148),
            patch("helion.language.loops._supports_warp_specialize", return_value=True),
            patch("helion._compat._supports_tensor_descriptor", return_value=True),
            patch("helion._compat._min_dot_size", return_value=(16, 16, 16)),
        ):
            bound = fixed_rank1._bind_isolated(
                (*fixed_rank1_inputs(3), 3, 1.0e-6, True, False, False, False)
            )
            self.assertIn(
                "cute_fixed_token_rank1",
                bound.config_spec.autotuner_heuristics,
            )
            matching = [
                seed
                for seed in bound.config_spec.compiler_seed_configs
                if seed.config.get("block_sizes") == [32]
                and seed.config.get("num_warps") == 4
                and seed.config.get("num_stages") == 1
                and seed.config.get("indexing") == "pointer"
                and seed.config.get("pid_type") == "flat"
                and "loop_orders" not in seed.config
            ]
            self.assertEqual(len(matching), 1)
            code = bound.to_code(matching[0])
        self.assertIn("fixed_rank1_key_split = 4", code)
        self.assertIn("fixed_rank1_value_split = 4", code)
        self.assertIn("block=(128, 1, 1)", code)
        self.assertIn(
            "fixed_rank1_value_head = cutlass.Int32(cute.arch.block_idx()[0])",
            code,
        )
        self.assertIn(
            "fixed_rank1_sequence = cutlass.Int32(cute.arch.block_idx()[1])",
            code,
        )

    def test_negative_state_slots_use_predicated_unsigned_bounds(self) -> None:
        code = self._code()
        self.assertIn(
            "_cute_rank1_load_u32x4_if_valid(",
            code,
        )
        self.assertIn(
            "fixed_rank1_initial_slot, cutlass.Int64(8)",
            code,
        )
        self.assertIn(
            "_cute_rank1_store_u32x4_if_valid(",
            code,
        )
        self.assertIn(
            "fixed_rank1_checkpoint_slot, cutlass.Int64(8)",
            code,
        )
        self.assertNotIn(
            "if cutlass.Uint32(fixed_rank1_initial_slot)",
            code,
        )
        self.assertNotIn(
            "if cutlass.Uint32(fixed_rank1_checkpoint_slot)",
            code,
        )

    def test_accepted_count_subtraction_preserves_int64_semantics(self) -> None:
        code = self._code()
        self.assertIn(
            "fixed_rank1_accepted_index = cutlass.Int64(",
            code,
        )
        self.assertIn(
            ") - cutlass.Int64(1)",
            code,
        )
        self.assertIn(
            "cutlass.Int32(fixed_rank1_accepted_index)",
            code,
        )

    def test_oversized_linear_offsets_fail_closed(self) -> None:
        with patch(
            "helion._compiler.cute.fixed_token_rank1_recurrence._linear_offsets_fit_i32",
            return_value=False,
        ):
            code = self._code()
        self.assertNotIn("fixed_rank1_codegen_abi_version", code)

    def test_unsafe_physical_xyz_grid_fails_closed(self) -> None:
        with patch(
            "helion._compiler.cute.fixed_token_rank1_recurrence._xyz_grid_fits",
            return_value=False,
        ):
            code = self._code()
        self.assertNotIn("fixed_rank1_codegen_abi_version", code)

    def test_generated_locals_do_not_shadow_tensor_arguments(self) -> None:
        from helion._compiler.cute import fx_matcher

        original = fx_matcher._host_tensor_ref

        def colliding_name(node: object) -> object:
            ref = original(node)
            if ref is not None and ref.name == "first_vector":
                return dataclasses.replace(ref, name="fixed_rank1_value_head")
            return ref

        with patch.object(
            fx_matcher,
            "_host_tensor_ref",
            side_effect=colliding_name,
        ):
            code = self._code()
        self.assertIn("fixed_rank1_value_head,", code)
        self.assertIn(
            "fixed_rank1_value_head_1 = cutlass.Int32(cute.arch.block_idx()[0])",
            code,
        )
        self.assertIn("fixed_rank1_value_head[", code)
        self.assertNotIn(
            "fixed_rank1_value_head = cutlass.Int32(cute.arch.block_idx()[0])",
            code,
        )
        self.assertNotIn("fixed_rank1_value_head_1[", code)

    def test_token_range_is_admitted(self) -> None:
        for token_count in (2, 6):
            with self.subTest(token_count=token_count):
                code = self._code(token_count)
                self.assertIn(f"cutlass.range_constexpr({token_count})", code)

    def test_outside_token_range_fails_closed(self) -> None:
        self.assertEqual((_MIN_TOKENS, _MAX_TOKENS), (2, 6))
        code = self._code(1)
        self.assertNotIn("fixed_rank1_codegen_abi_version", code)

    def test_changed_recurrence_sign_fails_closed(self) -> None:
        code = self._code(subtract_projection=False)
        self.assertNotIn("fixed_rank1_codegen_abi_version", code)

    def test_beta_logits_fail_closed(self) -> None:
        code = self._code(beta_is_logit=True)
        self.assertNotIn("fixed_rank1_codegen_abi_version", code)

    def test_changed_norm_epsilon_is_preserved(self) -> None:
        code = self._code(epsilon=1.0e-5)
        self.assertIn("fixed_rank1_codegen_abi_version", code)
        self.assertIn("cutlass.Float32(1e-05)", code)

    def test_changed_checkpoint_order_fails_closed(self) -> None:
        code = self._code(reverse_checkpoints=True)
        self.assertNotIn("fixed_rank1_codegen_abi_version", code)

    def test_non_128_width_fails_closed(self) -> None:
        code = self._code(width=64)
        self.assertNotIn("fixed_rank1_codegen_abi_version", code)

    def test_non_bf16_state_fails_closed(self) -> None:
        code = self._code(state_dtype=torch.float32)
        self.assertNotIn("fixed_rank1_codegen_abi_version", code)

    def test_wrong_value_tile_fails_closed(self) -> None:
        code = self._code(block_v=64)
        self.assertNotIn("fixed_rank1_codegen_abi_version", code)

    def test_pre_blackwell_target_fails_closed(self) -> None:
        code = self._code(capability=(9, 0))
        self.assertNotIn("fixed_rank1_codegen_abi_version", code)

    def test_precise_math_policy_fails_closed(self) -> None:
        code = self._code(fast_math=False)
        self.assertNotIn("fixed_rank1_codegen_abi_version", code)

    def test_mismatched_logical_grid_extent_fails_closed(self) -> None:
        code = self._code(shrink_sequence_axis=True)
        self.assertNotIn("fixed_rank1_codegen_abi_version", code)

    def test_only_a_task_coordinate_takes_the_plan(self) -> None:
        # The plan reads the sequence off the launch grid.  The begin of the
        # unit sequence tile is that coordinate.  Its end is one more, and
        # took the plan by naming the same block: the rendered kernel was the
        # one of ``sequence_tile.id``.
        begin = self._code(kernel=_fixed_rank1_reading_sequence("begin"))
        self.assertIn("fixed_rank1_codegen_abi_version", begin)
        end = self._code(kernel=_fixed_rank1_reading_sequence("end"))
        self.assertNotIn("fixed_rank1_codegen_abi_version", end)


@pytest.mark.parametrize(
    "key,value", [("cute_fragment_threads", 32), ("cute_fragment_reduction", "warp")]
)
def test_planned_root_rejects_competing_fragment_schedule(key, value):
    def config(*args, **kwargs):
        result = original(*args, **kwargs)
        result.config[key] = value
        return result

    original = _config
    with (
        patch(
            "test.test_cute_fixed_token_rank1_recurrence._config", side_effect=config
        ),
        pytest.raises(helion.exc.InvalidConfig, match="planned root cannot share"),
    ):
        TestCuteFixedTokenRank1Recurrence()._code()


if __name__ == "__main__":
    unittest.main()
