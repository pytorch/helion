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
from helion._compiler.cute.share_row_invariant_operands import (
    share_row_invariant_operands,
)
from helion._compiler.cute.widen_lane_words import widen_lane_words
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
    "refuse_reductions_outside_their_lanes",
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
    "stage_sweep_packets",
    "plan_lane_unroll",
    "unroll_lane_loads",
    "fold_lane_reductions",
    "stash_sibling_lane_loads",
    "split_lane_loads",
    "complete_carried_folds",
    "prefetch_reduction_packets",
    "pipeline_inner_loads",
    "pipeline_state_loads",
    "pack_fp32_constexpr_loops",
    "hoist_packed_factored_reductions",
    "pack_bf16_recurrences",
    # Behind the passes that read a load phase of the lane unroll, ahead of
    # the proofs over lane offsets: the phase's lanes as packets
    # (``cute_unrolled_lane_packets``).
    "pack_unrolled_lane_loads",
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
    # Last of the rewrites: the condition and the copy for valid lanes of
    # ``cute_fold_valid_groups``, as ``complete_carried_folds`` wrote them.
    "guard_valid_copies",
    # A check of the statements that the rewrites above leave.
    "refuse_reductions_left_in_their_lanes",
    "bounded_cache_decline_lane_partials",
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
    # Ahead of every pass that rewrites an element load: the fp64 deviation
    # sums of ``cute_fixed_point_sums``.
    "fixed_point_sums",
    # Behind it: the fp64 sums of fp32 terms it left, in fp32 registers
    # (``cute_compensated_sums``).
    "compensated_sums",
    # By the shuffle folds' names, so ahead of the native warp reductions:
    # the quotient pairs of ``cute_lane_quotients``.
    "lane_quotients",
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
    # Last of the passes that match a packet's 16-bit lanes: the bf16 lanes
    # of ``cute_pair_lane_math`` widened from their packet's words.
    "widen_lane_words",
    # After every pass that rewrites a load, ``widen_lane_words`` among them
    # (a packet that loads as words keeps its loads): a row-invariant operand
    # of several row groups, staged through shared memory once per CTA from
    # the final load calls.
    "share_row_invariant_operands",
    # Behind the passes above that rewrite a loop's statements, ahead of the
    # row lookahead: a loop copied under a condition it does not change
    # (``cute_unswitch_selects``).
    "unswitch_selects",
    # Behind it, for the same reason: the statements behind a shifted row's
    # whole-chunk predicate, once whole and once by element
    # (``cute_realign_reduction_rows``).
    "whole_chunk_arms",
    # After every pass that rewrites a load, before the shared-memory check:
    # a row loop's packets copied one trip ahead (``cute_row_lookahead_stages``).
    "stage_row_lookahead",
    "validate_parallel_row_sum",
    # A check of the finished kernel (``cute_mixed_tile_order``): no reader of
    # the block index outside the grid's coordinates.
    "check_mixed_tile_order",
    # A reload's read-after-write barrier leaves the loops that store nothing
    # it orders, behind every pass that gave the reload its form.
    "hoist_reload_barriers",
    # The statements behind a cross-warp fold on the fold's owner lanes
    # (``cute_owner_epilogue``), with the barriers a section replaces.
    "owner_epilogue",
    # The conversion of a cell's fixed-point sums and its two folds as
    # one fold in integers (``cute_fixed_point_fold``), behind the pass that
    # reads the kernel's folds and marks the ones only their owners read.
    "fixed_point_fold",
    # After every pass that knows ``cute.arch.atomic_add`` by name.
    "lower_half_atomics",
    # A barrier among the lanes of a packet, run once for all: behind every pass that
    # reads these lanes as one loop.
    "split_lanes_at_barriers",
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


# One 16-byte bf16 packet of ``in2`` a lane, read by a packed fp32 pair in
# the form ``pair_lane_math`` leaves, behind a row's first load and a loop
# (the body of ``test_cute_shared_row_invariant_operands.py``).
_PAIRED_OPERAND = """
def k(in0, in2, out0):
    reduction_lane_base_1 = cutlass.Int32(cute.arch.thread_idx()[0]) * 8
    row = cute.arch.load(in0.iterator + reduction_lane_base_1, ir.VectorType.get([8], cutlass.Uint16.mlir_type))
    for i in cutlass.range_constexpr(2):
        acc = row
    w0 = _cute_load_v16b_if(in2.iterator + cutlass.Int32(reduction_lane_base_1 + cutlass.Int32(0)) * cutlass.Int32(in2.layout.stride[0]), reduction_lane_base_1 + cutlass.Int32(0) < 256, ir.VectorType.get([8], cutlass.Uint16.mlir_type))
    for v_pair in cutlass.range_constexpr(4):
        load = cutlass.Uint16(w0[2 * v_pair]).bitcast(cutlass.BFloat16)
        x = cutlass.Float32(load)
        load_b = cutlass.Uint16(w0[2 * v_pair + 1]).bitcast(cutlass.BFloat16)
        x_b = cutlass.Float32(load_b)
        y, y_b = cute.arch.mul_packed_f32x2((x, x_b), (x, x_b))
"""


def test_a_packet_widened_to_words_keeps_its_loads_in_every_row_group() -> None:
    """``widen_lane_words`` and ``share_row_invariant_operands`` both end
    the post-rename stage, and both match a LayerNorm's weight packets
    (under ``cute_pair_lane_math``, which a kernel that offers it has on,
    and ``cute_share_invariant_operands``).  The table has the widening
    first: a packet that loads as 32-bit words is no carrier as wide as its
    tensor's elements, and the share pass leaves that operand its global
    loads in every row group.  The other order would load the words from an
    image of 16-bit carriers.  So the widening stays out of the CTAs the
    share pass stages in (``_widen_lane_words_on``;
    test_the_widening_stays_out_of_a_cta_whose_operands_are_staged in
    test_cute_shared_row_invariant_operands.py)."""
    names = [entry.name for entry in KERNEL_DEF_PASSES]
    assert names.index("widen_lane_words") < names.index("share_row_invariant_operands")

    def staged(definition: ast.FunctionDef) -> bool:
        return share_row_invariant_operands(
            definition,
            thread_block_dims=(32, 2, 1),
            constexpr_values={},
            uniform_names=frozenset(),
            tensor_element_bytes={"in0": 2, "in2": 2, "out0": 2},
            proven_tensor_stride_values={("in2", 0): 1},
            proven_disjoint_tensor_pairs={
                frozenset(pair)
                for pair in (("in0", "in2"), ("in0", "out0"), ("in2", "out0"))
            },
            footprint=lambda definition: (0, 0),
            smem_budget=lambda: 232448,
        )

    (plain,) = ast.parse(_PAIRED_OPERAND).body
    assert isinstance(plain, ast.FunctionDef)
    # The 16-bit packet alone is one the share pass stages.
    assert staged(plain) and "_shr_img_" in ast.unparse(plain)

    (definition,) = ast.parse(_PAIRED_OPERAND).body
    assert isinstance(definition, ast.FunctionDef)
    definition.body = widen_lane_words(
        definition.body, target_device_capability=(10, 0)
    )
    widened = ast.unparse(definition)
    assert "ir.VectorType.get([4], cutlass.Uint32.mlir_type)" in widened
    assert not staged(definition)
    assert ast.unparse(definition) == widened


if __name__ == "__main__":
    unittest.main()
