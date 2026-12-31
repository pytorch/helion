from __future__ import annotations

import ast
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
import unittest
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.passes import pipeline
from helion._compiler.cute.passes.pipeline import DEVICE_BODY_PASSES
from helion._compiler.cute.passes.pipeline import DEVICE_BODY_PROLOGUE
from helion._compiler.cute.passes.pipeline import KERNEL_DEF_PASSES
from helion._compiler.cute.passes.pipeline import DeviceBodyPass
from helion._compiler.cute.passes.pipeline import PassContext
from helion._compiler.cute.passes.pipeline import _check_pass_order
from helion._testing.cute_codegen import cpu_bind
from helion._testing.stored_row_kernels import random_rows_into

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only

# The inline call sequence of ``DeviceFunction.codegen_function_def`` as it was
# when the pipeline moved to its tables.  Later passes recognize the shapes
# earlier passes leave behind and the autotune cache key covers the rendered
# source, so an accidental reorder changes generated code; appending or
# removing an entry is a deliberate, render-checked change that updates this
# list.  The fact derivations of the inline sequence (float scalar names,
# constexpr values, the raw launch shape, tensor dtypes, disjoint pairs, reload
# modes) are the ``PassContext`` built ahead of the prologue;
# ``freeze_pass_context`` seals the launch shape and the block-grid dims the
# prologue decided.
DEVICE_BODY_PROLOGUE_NAMES = [
    "guard_atomics_on_later_thread_axes",
    "lower_uniform_comparisons",
    "lower_collective_matmul",
    "lower_simt_gemm",
    "extend_gathered_mma_tma_launch",
    "adopt_owned_block_dims",
    "bounded_cache_prepare",
    "freeze_pass_context",
]

DEVICE_BODY_PASS_NAMES = [
    "expand_packet_scans",
    "insert_deferred_barriers",
    "finalize_shared_reduce_groups",
    "hoist_indexed_row_bases",
    "fuse_two_pass_loads",
    "unroll_proved_warp_rows",
    "drop_scratch_stores",
    "vectorize_branch_local_persistent_fragments",
    "hoist_warp_reduce_from_vloop",
    "eliminate_duplicate_cluster_maxima",
    "bounded_cache_cache",
    "peel_vector_tails",
    "vectorize_affine_tile_lanes",
    "pack_lane_adds",
    "merge_literal_offset_loads",
    "fuse_fp4_pair_dot",
    "merge_sibling_v_loops",
    "optimize_vector_reductions",
    "hoist_lane_invariant_reductions",
    "hoist_lane_invariant_loads",
    "hoist_factored_reductions",
    "fuse_fp8_pair_decode",
    "hoist_loop_invariant_recips",
    "fuse_fma",
    "ring_mma_dot",
    "fragment_mma_dot",
    "plan_lane_unroll",
    "unroll_lane_loads",
    "fold_lane_reductions",
    "stash_sibling_lane_loads",
    "split_lane_loads",
    "prefetch_reduction_packets",
    "pipeline_inner_loads",
    "pipeline_state_loads",
    "pack_fp32_constexpr_loops",
    "hoist_packed_factored_reductions",
    "pack_bf16_recurrences",
    "divide_vector_bases",
    "peel_partial_chunks",
    "simplify_proven_loop_bounds",
    "merge_unproven_peels",
    "simplify_proven_bounds",
    "fuse_cluster_online_pair",
    "lower_register_row_reduction",
    "fuse_rolled_cluster_online_pair",
    "split_rolled_vector_sums",
    "apply_exp2_fastmath",
    "validate_cluster_reduce_placement",
    "bounded_cache_finalize",
    "lower_full_tile_bounds",
    "enable_fp32_warp_redux",
    "lower_scalar_epilogue",
    "lower_philox_packets",
    "hoist_exact_invariant_divisions",
    "cut_carried_values",
    "jam_grid_lanes",
    "issue_packets_first",
]

KERNEL_DEF_PASS_NAMES = [
    "lower_online_chunk_reduction",
    "reassociate_boolean_guards",
    "lower_published_scalars",
    "lower_register_producers",
    "validate_thread_axis_accesses",
    "lower_scalar_policy_loads",
    "lower_packet_store_policy",
    "validate_shared_arenas",
    # Ahead of the pairing, whose numbering of the lanes the hoist does not match; a
    # config that stages or guards its lanes has it after those passes, below.
    "hoist_vector_broadcast_loads",
    "pack_half_extremum_folds",
    "pair_lane_math",
    "stage_indexed_row_tiles",
    "select_native_warp_reductions",
    "stage_cta_loads",
    "stage_cta_stores",
    "hoist_transposed_vector_loads",
    "guard_lanes",
    # After ``guard_lanes`` and ahead of the element-load policy passes: hoist
    # straddling broadcast scalar loads out of flattened vector loops.
    "hoist_vector_broadcast_loads",
    # Ahead of the hints: the masked element loads of
    # ``cute_predicated_element_loads``.
    "predicate_element_loads",
    # After the table: the element hints of ``cute_scalar_load_hints``, on
    # the loads every earlier pass left plain.
    "hint_element_loads",
    # After every pass that rewrites a load: a row-invariant operand of
    # several row groups, staged through shared memory once per CTA from the
    # final load calls.
    "share_row_invariant_operands",
    # After every pass that rewrites a load, before the shared-memory check:
    # a row loop's packets copied one trip ahead (``cute_row_lookahead_stages``).
    "stage_row_lookahead",
    "validate_parallel_row_sum",
    # A check of the finished kernel (``cute_mixed_tile_order``): no reader of
    # the block index outside the grid's coordinates.
    "check_mixed_tile_order",
    # Last, over final names: the sine and the cosine of one value.
    "share_sincos",
]


class TestCutePassPipeline(unittest.TestCase):
    def test_pass_context_compares_by_identity(self) -> None:
        # One context per render; a frozen dataclass with the default
        # ``eq=True`` would synthesize ``__eq__``/``__hash__`` over ``fn``,
        # ``env`` and the dict fields.
        self.assertIs(PassContext.__eq__, object.__eq__)
        self.assertIs(PassContext.__hash__, object.__hash__)

    def test_pass_order_is_pinned(self) -> None:
        self.assertEqual(
            [entry.name for entry in DEVICE_BODY_PROLOGUE], DEVICE_BODY_PROLOGUE_NAMES
        )
        self.assertEqual(
            [entry.name for entry in DEVICE_BODY_PASSES], DEVICE_BODY_PASS_NAMES
        )
        self.assertEqual(
            [entry.name for entry in KERNEL_DEF_PASSES], KERNEL_DEF_PASS_NAMES
        )

    def test_the_broadcast_hoist_runs_once(self) -> None:
        """Ahead of ``pair_lane_math``, but behind the passes that stage or guard a
        packet's own loads and stores where one of their options is on."""
        names = [entry.name for entry in KERNEL_DEF_PASSES]
        name = "hoist_vector_broadcast_loads"
        first, second = (at for at, entry in enumerate(names) if entry == name)
        self.assertLess(first, names.index("pair_lane_math"))
        self.assertGreater(second, names.index("guard_lanes"))
        for option, place in {
            "cute_pair_lane_math": first,
            "cute_staged_indexed_rows": second,
            "cute_staged_load": second,
            "cute_staged_store": second,
            "cute_guarded_lanes": second,
        }.items():
            state: Any = SimpleNamespace(ctx=SimpleNamespace(config={option: True}))
            runs = [at for at in (first, second) if KERNEL_DEF_PASSES[at].gate(state)]
            self.assertEqual(runs, [place], option)

    def test_requires_provides_form_a_dag(self) -> None:
        # The import-time check accepted the tables; a reorder that breaks a
        # declared edge is rejected.  The caller's input set is left as is.
        inputs = {"pass_context", "renamed"}
        _check_pass_order(
            (
                ("prologue", DEVICE_BODY_PROLOGUE),
                ("body", DEVICE_BODY_PASSES),
                ("kernel_def", KERNEL_DEF_PASSES),
            ),
            inputs,
        )
        self.assertEqual(inputs, {"pass_context", "renamed"})
        swapped = list(DEVICE_BODY_PASSES)
        state_loads = next(
            i for i, e in enumerate(swapped) if e.name == "pipeline_state_loads"
        )
        fp32_packing = next(
            i for i, e in enumerate(swapped) if e.name == "pack_fp32_constexpr_loops"
        )
        swapped[state_loads], swapped[fp32_packing] = (
            swapped[fp32_packing],
            swapped[state_loads],
        )
        with self.assertRaisesRegex(AssertionError, "state_loads_pipelined"):
            _check_pass_order(
                (("prologue", DEVICE_BODY_PROLOGUE), ("body", tuple(swapped))),
                {"pass_context"},
            )
        with self.assertRaisesRegex(AssertionError, "twice"):
            _check_pass_order(
                (
                    (
                        "body",
                        (
                            DeviceBodyPass(
                                "a", lambda s: True, lambda s: None, provides=("x",)
                            ),
                            DeviceBodyPass(
                                "b", lambda s: True, lambda s: None, provides=("x",)
                            ),
                        ),
                    ),
                ),
                set(),
            )


@pytest.mark.cpu_render
def test_every_entry_is_handed_statements_that_unparse() -> None:
    """The passes print the statements they are handed through
    ``ast.unparse``, which raises on an assignment or a loop without a
    location.  The Philox packet lowering builds the assignments of its
    packets with ``ast`` constructors and handed them on as they were, to
    ``cut_carried_values`` and to the post-rename stage; the stages now give
    such statements a location after every entry."""
    bound = cpu_bind(random_rows_into, (torch.zeros(64, 1024), 123))
    config = bound.config_spec.normalized_config(
        helion.Config(
            block_sizes=[4, 128],
            num_threads=[0, 32],
            cute_vector_widths=[1, 4],
            cute_rng_packet=True,
        )
    )
    handed: dict[str, str] = {}

    def printing(entry: Any, statements: Callable[[Any], list[ast.stmt]]) -> Any:
        def run(state: Any) -> None:
            handed[entry.name] = ast.unparse(ast.Module(statements(state), []))
            entry.run(state)

        return entry._replace(run=run)

    def tables(names: tuple[str, ...], statements: Any) -> dict[str, Any]:
        return {
            name: tuple(
                printing(entry, statements) for entry in getattr(pipeline, name)
            )
            for name in names
        }

    with patch.multiple(
        pipeline,
        **tables(
            ("DEVICE_BODY_PROLOGUE", "DEVICE_BODY_PASSES"),
            lambda state: state.kernel_body,
        ),
        **tables(
            ("KERNEL_DEF_PASSES",),
            lambda state: [state.definition, *state.prefix],
        ),
    ):
        code = bound.to_code(config)
    assert "philox_packet_" in code
    # The entries after the Philox lowering, one of each stage.
    assert "philox_lanes_" in handed["cut_carried_values"]
    assert "philox_lanes_" in handed["reassociate_boolean_guards"]


if __name__ == "__main__":
    unittest.main()
