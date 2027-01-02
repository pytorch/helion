"""Pure-AST unit tests for ``hoist_warp_reduce_from_vloop``'s running-sum
handling (and for ``validate_cluster_reduce_placement``'s trip counts, at the
end).

The pass hoists a ``cute.arch.warp_reduction_*`` out of a constexpr V-loop.
How it hoists depends on the reduce input:

  (a) a FRESH per-lane value (softmax / layernorm ``amax``/``sum``): build a
      ``_helion_vfold_acc`` and fold each lane in, then ONE warp reduce.
  (b) a matmul-fallback PER-THREAD RUNNING SUM, flagged authoritatively by the
      producer via ``running_sum_accumulators``: keep the self-accumulating
      ``acc = acc + product`` def in the loop and reduce its FINAL value ONCE
      (folding it again would double-count the already-accumulated sum).
  (c) loop-carried (its in-loop def reads itself) but NOT a flagged running sum
      (a rescaled recurrence, ``di = di * alpha + ...``): neither (a) nor (b)
      is valid, so leave the V-loop untouched.

The (b) decision is driven by the producer's flag — NOT by re-deriving the
shape from the AST — so these tests pass the running-sum set explicitly.

Each test inlines its own kernel and snapshots the full rewritten output via
``assertExpectedJournal`` (run with ``EXPECTTEST_ACCEPT=1`` to update).  These
run the pass directly on parsed ASTs — no CUDA.
"""

from __future__ import annotations

import ast
import textwrap

import pytest

from helion import exc
from helion._compiler.cute.hoist_warp_reduce import KernelTensors
from helion._compiler.cute.hoist_warp_reduce import _is_side_computation
from helion._compiler.cute.hoist_warp_reduce import element_store
from helion._compiler.cute.hoist_warp_reduce import hoist_warp_reduce_from_vloop
from helion._compiler.cute.hoist_warp_reduce import validate_cluster_reduce_placement
from helion._compiler.cute.lane_memory_order import MemoryFacts
from helion._testing import TestCase

# Pure-AST tests: they run on every backend row.
pytestmark = pytest.mark.cpu_only


def _run(
    src: str,
    running_sums: set[str] | None = None,
    input_dtypes: dict[str, str | None] | None = None,
    tensors: KernelTensors | None = None,
    memory: MemoryFacts | None = None,
) -> str:
    body = hoist_warp_reduce_from_vloop(
        ast.parse(textwrap.dedent(src)).body,
        running_sum_accumulators=running_sums,
        reduce_input_dtypes=input_dtypes,
        tensors=tensors,
        memory=memory,
    )
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def test_the_fold_loops_hold_no_statement_in_common() -> None:
    """The passes behind this one rewrite statements in place."""
    body = ast.parse(
        textwrap.dedent("""
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = cutlass.Float32(_v0[vec_lane_1])
            s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=32))
            m = cutlass.Float32(cute.arch.warp_reduction_max(v, threads_in_group=32))
        """)
    ).body
    loops = [
        stmt for stmt in hoist_warp_reduce_from_vloop(body) if isinstance(stmt, ast.For)
    ]
    first, second = ({id(stmt) for stmt in loop.body} for loop in loops)
    assert first and second and first.isdisjoint(second)


class TestHoistWarpReduceRunningSum(TestCase):
    # ---- (b) flagged running sum -> reduce-once, no V-fold ----

    def test_flagged_running_sum_reduced_once(self) -> None:
        # matmul SIMT fallback: ``dot_acc`` is a per-thread running sum flagged
        # by the producer.  Expect the self-accumulating update to stay in the
        # loop and a single warp reduce hoisted to AFTER it (no V-fold).
        src = """
        dot_acc_base = acc
        dot_acc = cutlass.Float32(0)
        for vec_lane_1 in cutlass.range_constexpr(4):
            load = cutlass.Uint8(_v0 >> 8 * vec_lane_1 & 255)
            load_1 = cutlass.Uint8(_v1 >> 8 * vec_lane_1 & 255)
            dot_product_0 = cutlass.Float32(_dec(load) * _dec(load_1))
            dot_acc = dot_acc + dot_product_0
            acc = dot_acc_base + cutlass.Float32(cute.arch.warp_reduction_sum(dot_acc, threads_in_group=32))
        """
        self.assertExpectedJournal(_run(src, running_sums={"dot_acc"}))

    def test_flagged_running_sum_grouped_add(self) -> None:
        # Grouped accumulate ``dot_acc = dot_acc + (a + b)`` (paired-decode
        # product).  Driven by the flag, not an AST shape match, so it is
        # handled identically: reduce-once, no V-fold.
        src = """
        dot_acc_base = acc
        dot_acc = cutlass.Float32(0)
        for vec_lane_1 in cutlass.range_constexpr(4):
            dot_acc = dot_acc + (px0 * py0 + px1 * py1)
            acc = dot_acc_base + cutlass.Float32(cute.arch.warp_reduction_sum(dot_acc, threads_in_group=32))
        """
        self.assertExpectedJournal(_run(src, running_sums={"dot_acc"}))

    # ---- (a) fresh per-lane sum -> keeps the V-fold ----

    def test_fresh_sum_keeps_vfold(self) -> None:
        # Not flagged and not loop-carried: the input ``p`` is recomputed each
        # lane, so the original V-fold path applies (a ``_helion_vfold_acc``
        # accumulator + one warp reduce after the loop).  The emitter says
        # which dtype the direct reduce combines in.
        src = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            values = cutlass.Float32(_v0[vec_lane_1])
            p = cute.math.exp2(values)
            s = cutlass.Float32(cute.arch.warp_reduction_sum(p, threads_in_group=32))
            di = di + s
        """
        self.assertExpectedJournal(
            _run(src, running_sums=set(), input_dtypes={"p": "cutlass.Float32"})
        )

    def test_a_minimum_folds_like_a_maximum(self) -> None:
        # CuTe has no warp_reduction_min: the emitters pass the minimum to
        # cute.arch.warp_reduction. Left in the loop, its result is the
        # minimum of one element of each thread, and each lane's.
        src = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = cutlass.Float32(_v0[vec_lane_1])
            amin = cutlass.Float32(cute.arch.warp_reduction(v, _cute_nan_min, threads_in_group=32))
            acc_1 = acc + amin
        """
        body = ast.parse(_run(src, input_dtypes={"v": "cutlass.Float32"})).body
        (loop,) = [n for n in body if isinstance(n, ast.For)]
        self.assertNotIn("warp_reduction", ast.unparse(loop))
        self.assertIn("_helion_vfold_acc_0 = cute.arch.fmin(", ast.unparse(loop))
        reduce, add = [ast.unparse(n) for n in body[body.index(loop) + 1 :]]
        self.assertEqual(
            reduce,
            "amin = cutlass.Float32(cute.arch.warp_reduction("
            "_helion_vfold_acc_0, _cute_nan_min, threads_in_group=32))",
        )
        self.assertEqual(add, "acc_1 = acc + amin")

    def test_a_product_folds_over_the_lanes(self) -> None:
        src = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = cutlass.Float32(_v0[vec_lane_1])
            prod = cutlass.Float32(cute.arch.warp_reduction(v, lambda a, b: a * b, threads_in_group=32))
            acc_1 = acc * prod
        """
        body = ast.parse(_run(src, input_dtypes={"v": "cutlass.Float32"})).body
        text = [ast.unparse(n) for n in body]
        self.assertEqual(text[0], "_helion_vfold_acc_0 = cutlass.Float32(1)")
        self.assertIn("_helion_vfold_acc_0 = _helion_vfold_acc_0 * ", text[1])
        self.assertNotIn("warp_reduction", text[1])
        self.assertIn("warp_reduction(_helion_vfold_acc_0, lambda a, b: a * b", text[2])
        self.assertEqual(text[3], "acc_1 = acc * prod")

    def test_an_integer_sum_over_several_warps_folds_as_int64(self) -> None:
        # The input is a conversion there, which only fp32 ones took.
        src = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = cutlass.Int32(_v0[vec_lane_1])
            total = cutlass.Int64(_cute_grouped_reduce_shared_two_stage(cutlass.Int64(v), 'sum', cutlass.Int64(0), lane, lane, 0, pre=1, group_span=128))
            acc_1 = acc + total
        """
        init, loop, reduce, _add = (ast.unparse(n) for n in ast.parse(_run(src)).body)
        acc = init.split(" = ")[0]
        self.assertEqual(init, f"{acc} = cutlass.Int64(0)")
        self.assertIn(f"{acc} = {acc} + cutlass.Int64(v)", loop)
        self.assertNotIn("reduce", loop)
        self.assertIn(f"shared_two_stage({acc}, 'sum'", reduce)

    def test_an_any_folds_its_mask_as_int32(self) -> None:
        # The emitter records Int32 for the mask of a direct reduce. A grouped
        # one converts it by name.
        direct = "cute.arch.warp_reduction(m, lambda a, b: a | b, threads_in_group=32)"
        grouped = (
            "_cute_grouped_reduce_shared_two_stage(cutlass.Int32(m), 'any', "
            "cutlass.Int32(0), lane, lane, 0, pre=1, group_span=128)"
        )
        for call in (direct, grouped):
            src = f"""
            for vec_lane_1 in cutlass.range_constexpr(4):
                m = cutlass.Boolean(_v0[vec_lane_1])
                any_1 = cutlass.Boolean({call})
                acc_1 = acc + any_1
            """
            body = ast.parse(_run(src, input_dtypes={"m": "cutlass.Int32"})).body
            init, loop, reduce, _add = (ast.unparse(n) for n in body)
            acc = init.split(" = ")[0]
            self.assertEqual(init, f"{acc} = cutlass.Int32(0)")
            self.assertIn(f"{acc} = {acc} | cutlass.Int32(", loop)
            self.assertNotIn("reduc", loop)
            self.assertIn(f"({acc}, ", reduce)

    def test_store_elements_ride_in_the_fold_loop(self) -> None:
        # A where's result stored after the loop and summed: the elements of
        # the store are computed in the fold loop, in their order, and the
        # sum is reduced once after it (it stayed per element, and the config
        # failed in fold_lane_reductions).
        src = """
        _tile_store_vals_1_0 = []
        for vec_lane_1 in cutlass.range_constexpr(4):
            tmp3 = cutlass.Float32(s) if m[vec_lane_1] else cutlass.Float32(_v0[vec_lane_1])
            v_2 = cutlass.BFloat16(tmp3)
            _tile_store_vals_1_0.append(cutlass.BFloat16(v_2).bitcast(cutlass.Uint16))
            _mask_to = cutlass.Float32(tmp3)
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(_mask_to, threads_in_group=32))
            v_3 = acc + sum_1
        _cute_store_u16_vec(out0.iterator, _tile_store_vals_1_0)
        """
        out = _run(src, input_dtypes={"_mask_to": "cutlass.Float32"})
        module = ast.parse(out)
        (loop,) = [n for n in module.body if isinstance(n, ast.For)]
        body = ast.unparse(loop)
        self.assertIn("_tile_store_vals_1_0.append(", body)
        self.assertIn("_helion_vfold_acc_0 = _helion_vfold_acc_0 + ", body)
        self.assertNotIn("warp_reduction_sum", body)
        after = ast.unparse(
            ast.Module(body=module.body[module.body.index(loop) + 1 :], type_ignores=[])
        )
        self.assertIn("warp_reduction_sum(_helion_vfold_acc_0", after)
        self.assertIn("v_3 = acc + sum_1", after)

    def test_store_elements_between_two_reductions_keep_the_loop(self) -> None:
        # An element appended between two reductions belongs to no fold loop;
        # hoisted, the append was dropped and the store wrote an empty list.
        src = """
        _tile_store_vals_1_0 = []
        for vec_lane_1 in cutlass.range_constexpr(4):
            a = cutlass.Float32(_v0[vec_lane_1])
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(a, threads_in_group=32))
            b = cutlass.Float32(_v1[vec_lane_1])
            _tile_store_vals_1_0.append(cutlass.BFloat16(b).bitcast(cutlass.Uint16))
            c = cutlass.Float32(_v2[vec_lane_1])
            sum_2 = cutlass.Float32(cute.arch.warp_reduction_sum(c, threads_in_group=32))
            v_3 = acc + sum_1 + sum_2
        _cute_store_u16_vec(out0.iterator, _tile_store_vals_1_0)
        """
        out = _run(src, input_dtypes={"a": "cutlass.Float32", "c": "cutlass.Float32"})
        self.assertIn("_tile_store_vals_1_0.append(", out)
        self.assertNotIn("_helion_vfold_acc", out)

    def test_store_elements_take_their_values_into_the_fold_loop(self) -> None:
        # The append ahead of both reductions runs in the first fold loop, and
        # so must the value it stores, which only the second reduction reads:
        # without it the first loop appended a ``b`` it had not defined.
        src = """
        _tile_store_vals_1_0 = []
        for vec_lane_1 in cutlass.range_constexpr(4):
            a = cutlass.Float32(_v0[vec_lane_1])
            b = cutlass.Float32(_v1[vec_lane_1])
            _tile_store_vals_1_0.append(cutlass.BFloat16(b).bitcast(cutlass.Uint16))
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(a, threads_in_group=32))
            sum_2 = cutlass.Float32(cute.arch.warp_reduction_sum(b, threads_in_group=32))
            v_3 = acc + sum_1 + sum_2
        _cute_store_u16_vec(out0.iterator, _tile_store_vals_1_0)
        """
        out = _run(src, input_dtypes={"a": "cutlass.Float32", "b": "cutlass.Float32"})
        loops = [n for n in ast.parse(out).body if isinstance(n, ast.For)]
        self.assertEqual(len(loops), 2)
        first = [ast.unparse(stmt) for stmt in loops[0].body]
        append = next(i for i, text in enumerate(first) if ".append(" in text)
        self.assertIn("b = cutlass.Float32(_v1[vec_lane_1])", first[:append])
        self.assertNotIn(".append(", ast.unparse(loops[1]))

    def test_element_stores_ride_in_the_fold_loop_of_one_reduction(self) -> None:
        # An r-vectorized copy and sum over r whose output the sink leaves per
        # element: the stores, masked or not, run in the fold loop after the
        # values they store, and the sum is reduced once after it (it stayed
        # per element, and the config failed in fold_lane_reductions).
        src = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)
            mask_1 = indices_1 < 100
            tmp3 = cutlass.Float32(_v0[vec_lane_1])
            v_1 = cutlass.BFloat16(tmp3)
            (out0.iterator + cutlass.Int32(indices_1) * 64).store(cutlass.BFloat16(v_1))
            if mask_1:
                (out1.iterator + cutlass.Int32(indices_1) * 64).store(cutlass.Float32(tmp3))
            else:
                pass
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(tmp3, threads_in_group=32))
            v_3 = acc + sum_1
        """
        out = _run(src, input_dtypes={"tmp3": "cutlass.Float32"})
        module = ast.parse(out)
        (loop,) = [n for n in module.body if isinstance(n, ast.For)]
        body = [ast.unparse(stmt) for stmt in loop.body]
        stores = [i for i, text in enumerate(body) if ".store(" in text]
        self.assertEqual(len(stores), 2)
        self.assertLess(body.index("v_1 = cutlass.BFloat16(tmp3)"), stores[0])
        self.assertTrue(body[stores[1]].startswith("if mask_1:"))
        self.assertNotIn("warp_reduction_sum", ast.unparse(loop))
        after = ast.unparse(
            ast.Module(body=module.body[module.body.index(loop) + 1 :], type_ignores=[])
        )
        self.assertIn("warp_reduction_sum(_helion_vfold_acc_0", after)
        self.assertIn("v_3 = acc + sum_1", after)

    def test_a_store_ahead_of_two_reductions_keeps_the_loop(self) -> None:
        # The second fold loop would load its elements after every store of
        # the first: a buffer updated in place would read the stored values.
        src = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            a = cutlass.Float32(_v0[vec_lane_1])
            (out0.iterator + vec_lane_1).store(cutlass.BFloat16(a))
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(a, threads_in_group=32))
            c = cutlass.Float32((in0.iterator + vec_lane_1).load())
            sum_2 = cutlass.Float32(cute.arch.warp_reduction_sum(c, threads_in_group=32))
            v_3 = acc + sum_1 + sum_2
        """
        out = _run(src, input_dtypes={"a": "cutlass.Float32", "c": "cutlass.Float32"})
        self.assertNotIn("_helion_vfold_acc", out)

    def test_a_store_with_an_effect_in_its_value_keeps_the_loop(self) -> None:
        # Only stores whose address, value and mask make no call with an
        # effect move: an atomic in the stored value keeps the loop.
        src = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            tmp3 = cutlass.Float32(_v0[vec_lane_1])
            (out0.iterator + vec_lane_1).store(cute.arch.atomic_add(ptr, tmp3))
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(tmp3, threads_in_group=32))
            v_3 = acc + sum_1
        """
        out = _run(src, input_dtypes={"tmp3": "cutlass.Float32"})
        self.assertNotIn("_helion_vfold_acc", out)

    # ---- the lanes' memory writes: their barriers, and once each ----

    def _order(self, src: str, memory: MemoryFacts | None = None) -> list[str]:
        """The accesses, barriers and reductions of what ``src`` becomes, those in
        its lane loop indented."""
        kinds = (".load(", "x[", ".store(", "atomic_add(", "sync_threads", "_smem[")
        return [
            "  " * line.startswith(" ") + kind.strip(".([")
            for line in _run(src, memory=memory).splitlines()
            for kind in (*kinds, "warp_reduction")
            if kind in line and "_helion_vfold_acc_0 = " not in line
        ]

    def test_a_barrier_stays_between_an_elements_load_and_a_write(self) -> None:
        # An update in place, ``v = x[r, y + 1]; x[r, y] = v``: another thread writes
        # what this one loads.  A gather loads by a subscript.
        load = (
            "v = cutlass.Float32((x.iterator + vec_lane_1 * 64 + 1).load())",
            "load",
        )
        gather = ("v = cutlass.Float32(x[vec_lane_1, picked])", "x")
        store = ("(x.iterator + vec_lane_1 * 64).store(cutlass.Float32(v))", "store")
        atomic = (
            "old = cute.arch.atomic_add((x.iterator + vec_lane_1 * 64).llvm_ptr, val=v, sem='relaxed')",
            "atomic_add",
        )
        for (first, one), (second, other) in (
            (load, store),
            (gather, store),
            (store, load),
            (load, atomic),
            (atomic, load),
        ):
            src = f"""
            v = old = cutlass.Float32(0)
            for vec_lane_1 in cutlass.range_constexpr(4):
                {first}
                cute.arch.sync_threads()
                {second}
                w = cutlass.Float32(v + old)
                sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(w, threads_in_group=32))
            """
            # Without facts the two tensors of a kernel may share memory: then the
            # barrier also runs ahead of the loop, as ahead of any other fold loop.
            # So it does where two rows of ``x`` may be one.
            inside = [f"  {one}", "  sync_threads", f"  {other}", "warp_reduction"]
            x = frozenset({"x"})
            rows_may_overlap = MemoryFacts(x, written=x)
            for memory in (None, rows_may_overlap):
                self.assertEqual(self._order(src, memory), ["sync_threads", *inside])
            apart = MemoryFacts(x, written=x, rows_apart=x)
            self.assertEqual(self._order(src, apart), inside)

    def test_an_accumulator_takes_no_name_of_the_kernel(self) -> None:
        # An argument may be called as the first accumulator would be, in the loop or
        # under the name that the final rename gives it.
        src = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = cutlass.Float32((x.iterator + vec_lane_1).load())
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=32))
        """
        taken = "_helion_vfold_acc_0"
        self.assertIn(f"{taken} = cutlass.Float32(0)", _run(src))
        self.assertNotIn(
            f"{taken} = ", _run(src.replace("x.iterator", f"{taken}.iterator"))
        )
        body = ast.parse(textwrap.dedent(src)).body
        renamed = hoist_warp_reduce_from_vloop(body, rename_groups={"x": taken})
        self.assertNotIn(taken, ast.unparse(ast.Module(body=renamed, type_ignores=[])))

    def test_a_barrier_ahead_of_the_loop_parts_what_stands_there(self) -> None:
        # A barrier that the lanes need in the loop stays ahead of it too, for a
        # statement behind it that accesses memory.
        src = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            (y.iterator + 0).store(total)
            v = cutlass.Float32((x.iterator + vec_lane_1 + 1).load())
            cute.arch.sync_threads()
            t = (y.iterator + 1).load()
            (x.iterator + vec_lane_1).store(cutlass.Float32(v + t))
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=32))
        """
        names = frozenset({"x", "y"})
        memory = MemoryFacts(names, [names], written=names, rows_apart=names)
        self.assertEqual(
            self._order(src, memory),
            [
                "store",
                "sync_threads",
                "load",
                "  load",
                "  sync_threads",
                "  store",
                "warp_reduction",
            ],
        )

    def test_a_barrier_stays_between_the_lanes_of_two_reductions(self) -> None:
        # The first reduction reads the load, the second one the atomic: each fold loop
        # runs its own, and the barrier stands ahead of both.
        src = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = cutlass.Float32((x.iterator + vec_lane_1 + 1).load())
            cute.arch.sync_threads()
            old = cute.arch.atomic_add((x.iterator + vec_lane_1).llvm_ptr, val=one, sem='relaxed')
            w = cutlass.Float32(old)
            max_1 = cutlass.Float32(cute.arch.warp_reduction_max(v, threads_in_group=32))
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(w, threads_in_group=32))
        """
        self.assertEqual(
            self._order(src),
            [
                "sync_threads",
                "  load",
                "sync_threads",
                "warp_reduction",
                "  atomic_add",
                "warp_reduction",
            ],
        )

    def test_a_barrier_that_no_access_of_the_lanes_needs_stays_ahead(self) -> None:
        # The value that one thread left in shared memory, read behind the barrier that
        # follows its write.  In the lane loop the barrier would keep
        # ``fold_lane_reductions`` from folding several packets.
        names = frozenset({"x", "y", "out"})
        pairs = [names - {name} for name in names]
        src = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = cutlass.Float32((x.iterator + vec_lane_1).load())
            cute.arch.sync_threads()
            a = cutlass.Float32(_smem[0])
            w = cutlass.Float32(v + (y.iterator + vec_lane_1).load())
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(w, threads_in_group=32))
        """
        self.assertEqual(
            self._order(src, MemoryFacts(names, pairs, written=frozenset({"out"}))),
            ["sync_threads", "_smem", "  load", "  load", "warp_reduction"],
        )
        # The elements of a packet that is loaded ahead of the loop, and a load of
        # another tensor than the one that is stored.
        for ahead, value, order in (
            (
                "_v0 = cute.arch.load(x.iterator, ir.VectorType.get([4], cutlass.Float32.mlir_type))",
                "_v0[vec_lane_1]",
                ["load", "sync_threads", "  store", "warp_reduction"],
            ),
            (
                "pass",
                "(y.iterator + vec_lane_1).load()",
                ["sync_threads", "  load", "  store", "warp_reduction"],
            ),
        ):
            src = f"""
            {ahead}
            for vec_lane_1 in cutlass.range_constexpr(4):
                v = cutlass.Float32({value})
                cute.arch.sync_threads()
                (x.iterator + vec_lane_1).store(cutlass.Float32(v))
                sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=32))
            """
            memory = MemoryFacts.of(
                ast.parse(textwrap.dedent(src)).body, names, pairs, frozenset({"x"})
            )
            self.assertEqual(self._order(src, memory), order)

    def test_an_atomic_whose_result_is_reduced_runs_once(self) -> None:
        # The fold adds the bound name: the atomic written out in it again would update
        # each element twice.
        src = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            old = cute.arch.atomic_add((x.iterator + vec_lane_1).llvm_ptr, val=one, sem='relaxed')
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(old, threads_in_group=32))
        """
        out = _run(src, input_dtypes={"old": "cutlass.Float32"})
        self.assertEqual(out.count("atomic_add"), 1)
        self.assertIn("_helion_vfold_acc_0 + cutlass.Float32(old)", out)

    def test_two_reductions_that_would_repeat_or_reorder_an_atomic_are_refused(
        self,
    ) -> None:
        # Each fold loop runs what its reduction reads: the atomic in both, or the load
        # behind the atomic that stood ahead of it.
        atomic = "old = cute.arch.atomic_add((x.iterator + vec_lane_1).llvm_ptr, val=one, sem='relaxed')"
        load = "v = cutlass.Float32((x.iterator + vec_lane_1).load())"
        for first, second, reduced in (
            (atomic, load, ("old", "old")),
            (load, atomic, ("old", "v")),
            (atomic, load, ("v", "old")),
        ):
            src = f"""
            for LANE in cutlass.range_constexpr(4):
                {first.replace("vec_lane_1", "LANE")}
                {second.replace("vec_lane_1", "LANE")}
                sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum({reduced[0]}, threads_in_group=32))
                max_1 = cutlass.Float32(cute.arch.warp_reduction_max({reduced[1]}, threads_in_group=32))
            """
            dtypes = dict.fromkeys(("old", "v"), "cutlass.Float32")
            with self.assertRaisesRegex(exc.BackendUnsupported, "run an atomic"):
                _run(src.replace("LANE", "vec_lane_1"), input_dtypes=dtypes)
            # Another constexpr loop reduces once an iteration, as it is written.
            kept = textwrap.dedent(src.replace("LANE", "token"))
            self.assertEqual(
                _run(kept, input_dtypes=dtypes), ast.unparse(ast.parse(kept))
            )
        # In their order, or on tensors that lie apart, the two fold.
        for tensor, reduced in (("x", ("v", "old")), ("y", ("old", "v"))):
            src = f"""
            for vec_lane_1 in cutlass.range_constexpr(4):
                {load.replace("x.", tensor + ".")}
                {atomic}
                sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum({reduced[0]}, threads_in_group=32))
                max_1 = cutlass.Float32(cute.arch.warp_reduction_max({reduced[1]}, threads_in_group=32))
            """
            names = frozenset({"x", "y"})
            tensors = KernelTensors(names, frozenset({names}))
            memory = MemoryFacts(names, [names], written=frozenset({"x"}))
            out = _run(
                src,
                input_dtypes=dict.fromkeys(("old", "v"), "cutlass.Float32"),
                tensors=tensors,
                memory=memory,
            )
            self.assertEqual(out.count("atomic_add"), 1)
            self.assertIn("_helion_vfold_acc_1", out)

    def test_a_fence_orders_the_accesses_of_every_tensor(self) -> None:
        # ``sem="release"``: the lanes' stores of ``y`` come first, on every thread.
        # A relaxed atomic leaves them to what follows the loop.
        names = frozenset({"x", "y"})
        memory = MemoryFacts(names, [names], written=names, rows_apart=names)
        fence = "old = cute.arch.atomic_add((x.iterator + vec_lane_1).llvm_ptr, val=one, sem='{}')"
        src = f"""
        for vec_lane_1 in cutlass.range_constexpr(4):
            (y.iterator + vec_lane_1).store(one)
            cute.arch.sync_threads()
            {fence}
            v = cutlass.Float32(old)
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=32))
        """
        dtypes = dict.fromkeys(("old", "v"), "cutlass.Float32")
        self.assertEqual(
            self._order(src.format("release"), memory),
            ["  store", "  sync_threads", "  atomic_add", "warp_reduction"],
        )
        self.assertEqual(
            self._order(src.format("relaxed"), memory),
            [
                "sync_threads",
                "  store",
                "  atomic_add",
                "sync_threads",
                "warp_reduction",
            ],
        )
        # The load of ``y`` that follows an acquire may not be folded ahead of it.
        src = f"""
        for vec_lane_1 in cutlass.range_constexpr(4):
            {fence}
            v = cutlass.Float32((y.iterator + vec_lane_1).load())
            max_1 = cutlass.Float32(cute.arch.warp_reduction_max(v, threads_in_group=32))
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(old, threads_in_group=32))
        """
        with self.assertRaisesRegex(exc.BackendUnsupported, "run an atomic"):
            _run(src.format("acquire"), input_dtypes=dtypes, memory=memory)
        self.assertIn(
            "_helion_vfold_acc_1",
            _run(src.format("relaxed"), input_dtypes=dtypes, memory=memory),
        )
        # So it is where the pair is not proven for each call of the code
        # (``pairs_proven_for_the_calls``), though it is for the one that was bound.
        with self.assertRaisesRegex(exc.BackendUnsupported, "run an atomic"):
            _run(
                src.format("relaxed"),
                input_dtypes=dtypes,
                tensors=KernelTensors(names, frozenset({names})),
                memory=MemoryFacts(names, (), written=names),
            )

    def test_assembly_that_is_not_pure_runs_once(self) -> None:
        asm = "old = _cute_inline_asm_elementwise((v,), asm='mov.f32 $0, $1;', constraints='=f,f', dtype=cutlass.Float32, is_pure=False)"
        src = f"""
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = cutlass.Float32(_v0[vec_lane_1])
            {asm}
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(old, threads_in_group=32))
        """
        dtypes: dict[str, str | None] = {"old": "cutlass.Float32"}
        out = _run(src, input_dtypes=dtypes)
        self.assertEqual(out.count("_cute_inline_asm_elementwise"), 1)
        self.assertIn("_helion_vfold_acc_0 + cutlass.Float32(old)", out)
        src += "    max_1 = cutlass.Float32(cute.arch.warp_reduction_max(old, threads_in_group=32))"
        with self.assertRaisesRegex(exc.BackendUnsupported, "assembly that is not"):
            _run(src, input_dtypes=dtypes)

    def test_a_barrier_stays_where_a_tensors_name_is_bound_again(self) -> None:
        # ``x`` is ``out`` in the loop, and nothing is proven of the two names.
        src = """
        x = out
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = cutlass.Float32((x.iterator + vec_lane_1 + 1).load())
            cute.arch.sync_threads()
            (out.iterator + vec_lane_1).store(v)
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=32))
        """
        names = frozenset({"x", "out"})
        body = ast.parse(textwrap.dedent(src)).body
        memory = MemoryFacts.of(body, names, [names], frozenset({"out"}))
        self.assertIsNone(memory.written)
        self.assertEqual(
            self._order(src, memory),
            ["sync_threads", "  load", "  sync_threads", "  store", "warp_reduction"],
        )

    def test_a_barrier_follows_the_loop_for_what_comes_next(self) -> None:
        # The barrier follows the store of ``y``, which the lanes load, and serves the
        # last store as well: it comes after every thread's load of ``x``.  In the next
        # tile it would be the store that comes first.
        src = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = cutlass.Float32((x.iterator + vec_lane_1).load())
            (y.iterator + 0).store(total)
            cute.arch.sync_threads()
            w = cutlass.Float32(v + (y.iterator + vec_lane_1).load())
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(w, threads_in_group=32))
            (TENSOR.iterator + 0).store(total)
        """
        names = frozenset({"x", "y", "z"})
        pairs = [names - {name} for name in names]
        for tensor, kept in (("x", ["sync_threads"]), ("z", [])):
            memory = MemoryFacts(names, pairs, written=frozenset({"y", tensor}))
            self.assertEqual(
                self._order(src.replace("TENSOR", tensor), memory),
                [
                    "store",
                    "sync_threads",
                    "  load",
                    "  load",
                    *kept,
                    "warp_reduction",
                    "store",
                ],
            )

    def test_the_fence_of_an_acquire_follows_the_loop(self) -> None:
        # Whatever is loaded behind it, on every thread.
        src = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            old = cute.arch.atomic_add((x.iterator + vec_lane_1).llvm_ptr, val=one, sem='{}')
            cute.arch.sync_threads()
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(old, threads_in_group=32))
        v = (y.iterator + 0).load()
        """
        names = frozenset({"x", "y"})
        memory = MemoryFacts(names, [names], written=frozenset({"x"}))
        out = _run(
            src.format("acquire"),
            input_dtypes={"old": "cutlass.Float32"},
            memory=memory,
        )
        lines = out.splitlines()
        (reduction,) = [i for i, line in enumerate(lines) if "warp_reduction" in line]
        self.assertEqual(lines[reduction - 1], "cute.arch.sync_threads()")

    def test_a_release_in_a_later_fold_loop_comes_behind_the_loads(self) -> None:
        # Also behind those of a tensor that nothing writes, on every thread.  A relaxed
        # atomic is not held to them.
        src = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = cutlass.Float32((y.iterator + vec_lane_1).load())
            cute.arch.sync_threads()
            old = cute.arch.atomic_add((x.iterator + vec_lane_1).llvm_ptr, val=one, sem='{}')
            w = cutlass.Float32(old)
            max_1 = cutlass.Float32(cute.arch.warp_reduction_max(v, threads_in_group=32))
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(w, threads_in_group=32))
        """
        names = frozenset({"x", "y"})
        memory = MemoryFacts(names, [names], written=frozenset({"x"}))
        for sem, fence in (("release", ["sync_threads"]), ("relaxed", [])):
            self.assertEqual(
                self._order(src.format(sem), memory),
                [
                    "sync_threads",
                    "  load",
                    *fence,
                    "warp_reduction",
                    "  atomic_add",
                    "warp_reduction",
                ],
            )

    def test_each_of_several_barriers_is_kept_where_it_is_needed(self) -> None:
        # The next tile stores ``s``, which the lanes load between the last two barriers:
        # what stands ahead of the last one counts.  Nothing writes ``y``, so their load
        # ahead of the second one needs no barrier.
        src = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            (x.iterator + 0).store(total)
            cute.arch.sync_threads()
            v = cutlass.Float32((y.iterator + vec_lane_1).load())
            (s.iterator + 0).store(total)
            cute.arch.sync_threads()
            w = cutlass.Float32(v + (s.iterator + vec_lane_1).load())
            cute.arch.sync_threads()
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(w, threads_in_group=32))
        """
        names = frozenset({"x", "y", "s"})
        pairs = [names - {name} for name in names]
        memory = MemoryFacts(names, pairs, written=frozenset({"x", "s"}))
        self.assertEqual(
            self._order(src, memory),
            [
                *("store", "sync_threads") * 2,
                "sync_threads",
                "  load",
                "  load",
                "sync_threads",
                "warp_reduction",
            ],
        )
        # An atomic that releases and acquires, behind a store: a barrier on each side.
        src = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            (y.iterator + vec_lane_1).store(one)
            cute.arch.sync_threads()
            old = cute.arch.atomic_add((x.iterator + vec_lane_1).llvm_ptr, val=one, sem='acq_rel')
            cute.arch.sync_threads()
            v = cutlass.Float32(old)
            sum_1 = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=32))
        """
        stored = frozenset({"x", "y"})
        memory = MemoryFacts(names, pairs, written=stored, rows_apart=stored)
        self.assertEqual(
            self._order(src, memory),
            [
                "sync_threads",
                "  store",
                "  sync_threads",
                "  atomic_add",
                "sync_threads",
                "warp_reduction",
            ],
        )

    # ---- (c) loop-carried but unflagged -> untouched ----

    def test_loop_carried_rescale_unflagged_untouched(self) -> None:
        # ``di = di * alpha + p`` reads ``di`` in its def (loop-carried) but is
        # NOT a flagged running sum: V-folding would fold the carried value and
        # reduce-once's sum identity doesn't hold, so leave the loop exactly as
        # written.
        src = """
        for vec_lane_1 in cutlass.range_constexpr(4):
            p = cutlass.Float32(_v0[vec_lane_1])
            s = cutlass.Float32(cute.arch.warp_reduction_sum(di, threads_in_group=32))
            di = di * alpha + p
        """
        self.assertExpectedJournal(_run(src, running_sums=set()))

    def test_running_sum_unflagged_untouched(self) -> None:
        # The matmul running-sum kernel but WITHOUT flagging ``dot_acc``: it is
        # loop-carried, so case (c) applies and the loop is left untouched (no
        # double-count V-fold, no reduce-once).  Contrast with
        # ``test_flagged_running_sum_reduced_once`` (same input, flagged).
        src = """
        dot_acc_base = acc
        dot_acc = cutlass.Float32(0)
        for vec_lane_1 in cutlass.range_constexpr(4):
            load = cutlass.Uint8(_v0 >> 8 * vec_lane_1 & 255)
            load_1 = cutlass.Uint8(_v1 >> 8 * vec_lane_1 & 255)
            dot_product_0 = cutlass.Float32(_dec(load) * _dec(load_1))
            dot_acc = dot_acc + dot_product_0
            acc = dot_acc_base + cutlass.Float32(cute.arch.warp_reduction_sum(dot_acc, threads_in_group=32))
        """
        self.assertExpectedJournal(_run(src, running_sums=set()))


@pytest.mark.parametrize(
    ("spelling", "trips"),
    [
        ("cutlass.range_constexpr(1, 3)", 2),
        ("cutlass.range_constexpr(2, 3)", 1),
        ("cutlass.range_constexpr(N)", 1),
        ("range(1, -1, -1)", 2),
    ],
)
def test_cluster_reduce_placement_counts_any_range_spelling(
    spelling: str, trips: int
) -> None:
    """A cluster reduce must run once per kernel, so the check counts the
    trips of the loops around it the way the lane passes do (``_loop_trips``),
    whatever the range's spelling.  It read a ``range_constexpr``'s first
    argument as its trip count (``(1, 3)`` once, ``(2, 3)`` twice) and took a
    bound named by a constexpr value as unknown."""
    body = ast.parse(f"for i in {spelling}:\n    x = _cute_grouped_reduce_cluster(y)\n")
    if trips > 1:
        with pytest.raises(exc.BackendUnsupported, match="exactly once per kernel"):
            validate_cluster_reduce_placement(body.body, {"N": 1})
    else:
        validate_cluster_reduce_placement(body.body, {"N": 1})


def test_cluster_reduce_placement_refuses_a_while() -> None:
    """A device ``while`` repeats its body a number of times only the run
    knows, so a cluster reduce inside one is refused like one in a ``for``
    of several trips."""
    body = ast.parse(
        "while again:\n    x = _cute_grouped_reduce_cluster(y)\n    again = x < 0\n"
    )
    with pytest.raises(exc.BackendUnsupported, match="exactly once per kernel"):
        validate_cluster_reduce_placement(body.body, None)


if __name__ == "__main__":
    import unittest

    unittest.main()


@pytest.mark.parametrize(
    ("source", "matches"),
    [
        ("(out0.iterator + i).store(v)", True),
        ("if m:\n    (out0.iterator + i).store(v)", True),
        # A branch with an else, or two statements, is no element store.
        ("if m:\n    (out0.iterator + i).store(v)\nelse:\n    w = 1", False),
        # A mask that calls what may have an effect.
        ("if side_effect(m):\n    (out0.iterator + i).store(v)", False),
        # Not one value through ``ptr.store``: two arguments, or a flush.
        ("(out0.iterator + i).store(v, w)", False),
        ("_cute_store_u16_vec(out0.iterator + i, [v])", False),
        # A value that calls what may have an effect.
        ("(out0.iterator + i).store(side_effect(v))", False),
    ],
    ids=[
        "plain",
        "masked",
        "else-branch",
        "effectful-mask",
        "two-arguments",
        "flush",
        "effectful-value",
    ],
)
def test_an_element_store_is_one_value_through_a_pointer(
    source: str, matches: bool
) -> None:
    (statement,) = ast.parse(source).body
    assert (element_store(statement) is not None) is matches


def test_an_element_store_into_two_tensor_arguments_keeps_the_loop() -> None:
    # ``store_keeps_loads`` needs one written tensor argument per store.
    tensors = KernelTensors(
        frozenset({"in0", "out0", "out1"}),
        frozenset({frozenset({"in0", "out0"}), frozenset({"in0", "out1"})}),
    )
    one = ast.parse("(out0.iterator + i).store(v)").body
    two = ast.parse("(out0.iterator + out1.layout.stride[0] * i).store(v)").body
    assert tensors.store_keeps_loads(one, [0])
    assert not tensors.store_keeps_loads(two, [0])


@pytest.mark.parametrize(
    ("source", "side"),
    [
        ("v = cutlass.Float32(x)", True),
        ("vals.append(cutlass.Float32(x))", True),
        # An attribute target, or an effectful value, is no side value.
        ("self.v = cutlass.Float32(x)", False),
        ("vals.append(side_effect(x))", False),
    ],
    ids=["assignment", "append", "attribute-target", "effectful-append"],
)
def test_a_side_computation_is_a_register_value(source: str, side: bool) -> None:
    (statement,) = ast.parse(source).body
    assert _is_side_computation(statement) is side
