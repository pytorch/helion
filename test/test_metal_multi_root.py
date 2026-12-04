"""Metal kernels with several roots, without a GPU: the store guards that keep
the surplus threads of a root laid out in fewer threads than the launch from
writing (``metal/multi_root.py``).  Binds CPU tensors only;
``test_metal.py`` runs the same kernels (``TestMetalMultiRoot``)."""

from __future__ import annotations

import ast
import textwrap
import unittest

import pytest
import torch

import helion
from helion import exc
from helion._compiler.metal.lane_fold import is_store
from helion._compiler.metal.lane_fold import pointer_base
from helion._compiler.metal.mpp_matmul import _cross_thread
from helion._compiler.metal.multi_root import guard_surplus_stores
from helion._compiler.metal.multi_root import store_reads
from helion._compiler.metal.multi_root import write_updates_once
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
from helion._testing.metal_multi_root import argmax_bump
from helion._testing.metal_multi_root import grid_beside_row
from helion._testing.metal_multi_root import matmul_then_scale
from helion._testing.metal_multi_root import scale_beside_update_then_read
from helion._testing.metal_multi_root import scale_then_accumulate_then_tile
from helion._testing.metal_multi_root import scale_then_add_masked_rowsum
from helion._testing.metal_multi_root import scale_then_add_rowsum
from helion._testing.metal_multi_root import scale_then_copy_then_tile
from helion._testing.metal_multi_root import scale_then_round_trip_then_tile
from helion._testing.metal_multi_root import scale_then_toggle_then_tile
from helion._testing.metal_multi_root import scale_then_update_then_tile
from helion._testing.metal_multi_root import scatter_beside_scale
from helion._testing.metal_multi_root import update_beside_rowsum
from helion._testing.metal_multi_root import update_then_read_in_tiles
from helion._testing.metal_multi_root import update_then_scale
from helion._testing.metal_multi_root import write_then_read_back
import helion.language as hl

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=True)
def carried_rowsum_tested(x: torch.Tensor) -> torch.Tensor:
    """A row sum a loop carries into each step's collective, then a store
    under a test of another collective's result."""
    m, n = x.size()
    out = torch.zeros([m], dtype=x.dtype, device=x.device)
    for tm in hl.tile(m):
        acc = hl.zeros([tm], dtype=x.dtype)
        for tn in hl.tile(n):
            acc = (x[tm, tn] + acc[:, None]).sum(-1)
        if acc.sum() > 0:
            out[tm] = acc
    return out


class TestMultiRootCodegen(unittest.TestCase):
    def test_surplus_threads_dont_write(self) -> None:
        """The first root, laid out in one thread, runs on all 64 the second
        needs: only its own thread stores, or the in-place update of ``x``
        could land once per SIMD group.  The second root takes every
        thread, so its store needs no guard.  A persistent launch, whose
        loop holds the root dispatch, guards the same store."""
        x, y = torch.randn(1 << 12), torch.randn(1 << 12)
        for pid_type in ("flat", "persistent_interleaved"):
            with self.subTest(pid_type=pid_type):
                msl = render_msl(
                    update_then_scale,
                    (x, y),
                    helion.Config(block_sizes=[1, 64], pid_type=pid_type),
                )
                self.assertRegex(msl, r"if \(\(tid\[0\] < 1\)\) \{\s*x\[\w+\] = ")
                self.assertRegex(msl, r"\n *out\[\w+\] = ")
                self.assertNotIn("tid[0] < 64", msl)

    def test_reduction_beside(self) -> None:
        """A row sum over 1024 threads beside an update one thread walks in
        lanes.  Every root runs the sum's setup, which records the update as
        1024 threads wide and leaves a read of ``tid[0]`` no store depends
        on in its body.  The update's stores depend on no thread, so they
        take ``tid[0] < 1``."""
        y, x = torch.randn(4096), torch.randn(64, 1024)
        config = helion.Config(block_sizes=[16, 1], num_warps=32)
        msl = render_msl(update_beside_rowsum, (y, x), config)
        self.assertIn("required_threads_per_threadgroup(1024, 1, 1)", msl)
        self.assertRegex(msl, r"if \(\(tid\[0\] < 1\)\) \{\s*y\[\w+\] = ")
        self.assertRegex(msl, r"\n *s\[\w+\] = ")

    def test_equal_layouts_unguarded(self) -> None:
        """Roots laid out in the same threads leave none surplus."""
        x, y = torch.randn(1 << 12), torch.randn(1 << 12)
        msl = render_msl(update_then_scale, (x, y), helion.Config(block_sizes=[64, 64]))
        self.assertNotRegex(msl, r"tid\[\d\] < \d")

    def test_narrow_matmul_root_kept(self) -> None:
        """An MPP matmul spreads its result over the launch's SIMD groups and
        writes it through its own markers, which no store guard reaches: its
        root, laid out in 8 x 16 threads of a 64 x 16 launch, keeps its
        stores, as before.  The elementwise root beside it lays out no
        threads along y, so its store takes ``tid[1] < 1``."""
        x, y = torch.randn(64, 64, dtype=torch.float16), torch.randn(1 << 12)
        config = helion.Config(block_sizes=[32, 32, 32, 64])
        code = matmul_then_scale.bind((x, x.clone(), y)).to_code(config)
        self.assertIn("_block_dims=(64, 16, 1)", code)
        self.assertIn("_helion_mpp_run(", code)
        self.assertRegex(
            code, r"tl\.store\(out \+ [^\n]*, acc, mask_\d+(?: & mask_\d+)?[,)]"
        )
        self.assertRegex(
            code, r"tl\.store\(ys \+ [^\n]*, tid\[1\] < 1(?: and mask_\d+)?\)"
        )

    def test_phased_repeated_update_refused(self) -> None:
        """A barrier kernel's second phase updates an element of ``c`` in
        place, then lays ``y``'s tiles out on threads: 64 of them, or 2 that
        walk 32 lanes each, would repeat the update, so codegen refuses it.
        With the tiles walked in lanes by one thread, both stores take
        ``tid[0] < 1``."""
        x, c, y = torch.randn(1 << 12), torch.randn(64), torch.randn(1 << 12)
        args = (x, c, y)
        for num_threads in ([0, 0, 64], [0, 0, 0]):
            with self.subTest(num_threads=num_threads):
                threads = helion.Config(
                    block_sizes=[64, 1, 64], num_threads=num_threads, pid_type="flat"
                )
                with self.assertRaisesRegex(exc.BackendUnsupported, "in-place update"):
                    scale_then_update_then_tile.bind(args).to_code(threads)
        lanes = helion.Config(
            block_sizes=[64, 1, 64], num_threads=[0, 0, 1], pid_type="flat"
        )
        msl = render_msl(scale_then_update_then_tile, args, lanes)
        self.assertRegex(msl, r"if \(\(tid\[0\] < 1\)\) \{\s*c\[\w+\] = ")
        self.assertRegex(msl, r"if \(\(tid\[0\] < 1\)\) \{\s*out\[\w+\] = ")

    def test_phased_update_of_reduction_refused(self) -> None:
        """A barrier kernel's second phase adds a row sum into an element of
        ``s``, unmasked or masked by the sum.  The store's pointer depends on
        no thread, though its value and mask read the sum, which all 1024
        threads of the reduction get: each would apply the update, so
        codegen refuses it."""
        y, x, s = torch.randn(1 << 12), torch.randn(64, 1024), torch.randn(64)
        config = helion.Config(block_sizes=[64, 1], num_warps=32, pid_type="flat")
        for kernel in (scale_then_add_rowsum, scale_then_add_masked_rowsum):
            with (
                self.subTest(kernel.fn.__name__),
                self.assertRaisesRegex(exc.BackendUnsupported, "in-place update"),
            ):
                kernel.bind((y, x, s)).to_code(config)

    def test_phased_update_by_test_scratch_or_loop_refused(self) -> None:
        """Barrier kernels whose second phase rewrites an element of ``c`` on
        all 64 threads of ``y``'s tiles: a sign flip by a test of the element
        (its stores write constants), an update through a scratch tensor
        written and read back on the way, and one carried through a loop.
        Stores the threads repeat load what such stores write, so codegen
        refuses all three."""
        x, y = torch.randn(1 << 12), torch.randn(1 << 12)
        c, tmp = torch.randn(64), torch.randn(64)
        cases = (
            (
                scale_then_toggle_then_tile,
                (x, c, y),
                helion.Config(
                    block_sizes=[64, 64], num_threads=[0, 64], pid_type="flat"
                ),
            ),
            (
                scale_then_round_trip_then_tile,
                (x, c, tmp, y),
                helion.Config(
                    block_sizes=[64, 1, 64], num_threads=[0, 0, 64], pid_type="flat"
                ),
            ),
            (
                scale_then_accumulate_then_tile,
                (x, c, y),
                helion.Config(
                    block_sizes=[64, 1, 4, 64],
                    num_threads=[0, 0, 1, 64],
                    pid_type="flat",
                ),
            ),
        )
        for kernel, args, config in cases:
            with (
                self.subTest(kernel.fn.__name__),
                self.assertRaisesRegex(exc.BackendUnsupported, "in-place update"),
            ):
                kernel.bind(args).to_code(config)

    def test_aliased_update_refused_at_call(self) -> None:
        """A barrier kernel's second phase copies an element of ``d`` into
        ``c`` on the 64 threads of ``y``'s tiles, unguarded: separate tensors
        make every thread write the same value.  Called with ``c`` and ``d``
        one tensor, the copy is an in-place update each of those threads
        would apply, which shows only at the call: metal_jit refuses it."""
        x, y = torch.randn(1 << 12), torch.randn(1 << 12)
        c, d = torch.randn(64), torch.randn(64)
        config = helion.Config(
            block_sizes=[64, 1, 64], num_threads=[0, 0, 64], pid_type="flat"
        )
        msl = render_msl(scale_then_copy_then_tile, (x, c, d, y), config)
        self.assertRegex(msl, r"\n *c\[\w+\] = ")
        with self.assertRaisesRegex(exc.BackendUnsupported, "c overlaps d in memory"):
            render_msl(
                scale_then_copy_then_tile, (x, c, d, y), config, run_args=(x, c, c, y)
            )

    def test_repeated_updates(self) -> None:
        """An in-place update whose pointer depends on no thread is guarded
        when no store of its root reads a thread, and reported when the
        threads of a tiled store or of a matmul would repeat it, or those of
        a reduction whose result its value, mask, test or pointer reads; so
        are a flip by a test of the element and an update through a scratch
        tensor.  Repeated stores that load other tensors are recorded with
        them, for the check at the call, beside an update too."""
        update = """
            load = tl.load(c + 0, None, other=0)
            v = load * 2.0
            tl.store(c + 0, v, None)
        """
        tiled = """
            load_y = tl.load(y + tid[0], None, other=0)
            tl.store(out + tid[0], load_y, None)
        """
        matmul = """
            acc = _helion_mpp_acc(x)
        """
        reduced = """
            load_x = tl.load(x + tid[0], None, other=0)
            r = helion_red.group_sum(site, partials, load_x, tid, 0, 64, 64, 1, 1)
        """
        adds_result = """
            load = tl.load(c + 0, None, other=0)
            tl.store(c + 0, r + load, None)
        """
        masked_by_result = """
            load = tl.load(c + 0, None, other=0)
            tl.store(c + 0, load * 2.0, r > 0)
        """
        tests_result = """
            if r > 0:
                load = tl.load(c + 0, None, other=0)
                tl.store(c + 0, load * 2.0, None)
        """
        at_result = """
            i = helion_red.group_argmax(s, p, q, load_x, tid[0], tid, 0, 64, 64, 1, 1)
            load = tl.load(c + i, None, other=0)
            tl.store(c + i, load + 1.0, None)
        """
        copy = """
            load_d = tl.load(d + 0, None, other=0)
            tl.store(c + 0, load_d * 2.0, None)
        """
        flipped = """
            load = tl.load(c + 0, None, other=0)
            if load > 0:
                tl.store(c + 0, -1.0, None)
        """
        round_trip = """
            load_c = tl.load(c + 0, None, other=0)
            tl.store(tmp + 0, load_c + 1.0, None)
            load_tmp = tl.load(tmp + 0, None, other=0)
            tl.store(c + 0, load_tmp * 2.0, None)
        """
        tested_copy = """
            load_d = tl.load(d + 0, None, other=0)
            if load_d > 0:
                tl.store(c + 0, 1.0, None)
        """
        other_copy = """
            load_a = tl.load(a + 0, None, other=0)
            tl.store(e + 0, load_a * 3.0, None)
        """
        frame = (64, 1, 1)
        for name, parts, repeated, reads, guard in (
            ("alone", (update,), [], {}, "tid[0] < 1"),
            ("before a tiled store", (update, tiled), [0], {}, "None"),
            ("beside a matmul", (update, matmul), [0], {}, "None"),
            ("adding a reduction's result", (reduced, adds_result), [0], {}, "None"),
            ("masked by it", (reduced, masked_by_result), [0], {}, "r > 0"),
            ("under a test of it", (reduced, tests_result), [0], {}, "None"),
            ("at an index it gives", (reduced, at_result), [0], {}, "None"),
            ("copy before a tiled store", (copy, tiled), [], {"c": {"d"}}, "None"),
            # Another store's target could alias what the test reads.
            ("flipped by a test of it", (flipped, tiled), [0], {"out": {"c"}}, "None"),
            ("through a scratch tensor", (round_trip, tiled), [0], {}, "None"),
            ("copied by a test", (tested_copy, tiled), [], {"c": {"d"}}, "None"),
            (
                "beside a copy",
                (update, other_copy, tiled),
                [0],
                {"e": {"a", "c"}},
                "None",
            ),
        ):
            with self.subTest(name):
                body = ast.parse("".join(textwrap.dedent(p) for p in parts)).body
                result = guard_surplus_stores([body], [frame], [frame], body, {})
                self.assertEqual(result.repeated_updates, repeated)
                self.assertEqual(result.repeated_reads, reads)
                (store,) = [
                    node
                    for node in ast.walk(ast.Module(body=body, type_ignores=[]))
                    if is_store(node) and pointer_base(node.args[0]) == "c"
                ]
                self.assertEqual(ast.unparse(store.args[2]), guard)

    def test_repeated_updates_written_once(self) -> None:
        """An in-place update the threads of its own root repeat is stored by
        the thread at position 0 of each axis they repeat it along, between
        device barriers, in a kernel with one root and in one with two; under
        a test of a reduction's result too, which every thread takes alike,
        but not under a test of the thread's position."""
        c, y = torch.zeros(64), torch.randn(64, 1024)
        for kernel, args, config in (
            (
                update_then_read_in_tiles,
                (c, y),
                helion.Config(block_sizes=[1, 1024], num_warps=32),
            ),
            (
                scale_beside_update_then_read,
                (torch.randn(4096), c, y),
                helion.Config(
                    block_sizes=[1024, 1, 1024],
                    num_threads=[1024, 1, 1024],
                    num_warps=32,
                ),
            ),
        ):
            with self.subTest(kernel=kernel.name):
                code = kernel.bind(args).to_code(config)
                lines = [
                    line.strip()
                    for line in code.splitlines()
                    if not line.strip().startswith("#")
                ]
                (index,) = [i for i, line in enumerate(lines) if "tl.store(c" in line]
                self.assertIn("tid[0] == 0", lines[index])
                self.assertEqual(lines[index - 1], "helion_device_barrier()")
                self.assertEqual(lines[index + 1], "helion_device_barrier()")
                msl = render_msl(kernel, args, config)
                self.assertEqual(
                    msl.count("threadgroup_barrier(mem_flags::mem_device);"), 2
                )
        # A collective's result varies over the threads it doesn't combine:
        # each row, on tid[1], bumps the element its argmax picks, and only
        # the argmax's own axis, tid[0], takes one writer.
        x, bins = torch.randn(4, 8), torch.zeros(8)
        for config in (
            helion.Config(block_sizes=[4]),
            helion.Config(block_sizes=[4], num_threads=[4]),
        ):
            with self.subTest(config=config):
                code = argmax_bump.bind((x, bins)).to_code(config)
                (store,) = [line for line in code.splitlines() if "tl.store(y" in line]
                self.assertIn("tid[0] == 0", store)
                self.assertNotIn("tid[1]", store)
        update = """
            load = tl.load(c + 0, None, other=0)
            v = load * 2.0
            tl.store(c + 0, v, None)
        """
        tiled = """
            load_y = tl.load(y + tid[0], None, other=0)
            tl.store(out + tid[0], load_y, None)
        """
        tests_result = """
            load_x = tl.load(x + tid[0], None, other=0)
            r = helion_red.group_sum(site, partials, load_x, tid, 0, 64, 64, 1, 1)
            if r > 0:
                load = tl.load(c + 0, None, other=0)
                tl.store(c + 0, load * 2.0, None)
        """
        tests_one_thread_axis = """
            if tid[1] < 1:
                load = tl.load(c + 0, None, other=0)
                tl.store(c + 0, load * 2.0, None)
        """
        tests_position = """
            if tid[0] < 32:
                load = tl.load(c + 0, None, other=0)
                tl.store(c + 0, load * 2.0, None)
        """
        frame = (64, 1, 1)
        for name, parts in (
            ("before a tiled store", (update, tiled)),
            ("under a test of a reduction's result", (tests_result, tiled)),
            # tid[1] is 0 on every thread of the frame's one-thread axis.
            ("under a test of an axis of one thread", (tests_one_thread_axis, tiled)),
        ):
            with self.subTest(name):
                body = ast.parse("".join(textwrap.dedent(p) for p in parts)).body
                result = guard_surplus_stores([body], [frame], [frame], body, {})
                write_updates_once([body], result)
                source = ast.unparse(ast.Module(body=body, type_ignores=[]))
                self.assertIn(
                    "helion_device_barrier()\n"
                    + ("    " if "test" in name else "")
                    + "tl.store(c + 0",
                    source,
                )
                self.assertIn("tid[0] == 0)", source)
        # A while loop's test is the store's control too: a test of a
        # reduction's result keeps one writer inside the loop, and one that
        # loads what the loop stores is refused.
        while_result = tests_result.replace("if r > 0", "while r > 0")
        body = ast.parse(textwrap.dedent(while_result) + textwrap.dedent(tiled)).body
        result = guard_surplus_stores([body], [frame], [frame], body, {})
        write_updates_once([body], result)
        source = ast.unparse(ast.Module(body=body, type_ignores=[]))
        self.assertIn(
            "while r > 0:\n"
            "    load = tl.load(c + 0, None, other=0)\n"
            "    helion_device_barrier()\n"
            "    tl.store(c + 0, load * 2.0, tid[0] == 0)\n"
            "    helion_device_barrier()\n",
            source,
        )
        tests_its_store = """
            while tl.load(c + 0, None, other=0) < 3.0:
                load = tl.load(c + 0, None, other=0)
                tl.store(c + 0, load + 1.0, None)
        """
        # A mask that reads the axis the update collapses may leave out the
        # thread at position 0 of it.
        masked = """
            load = tl.load(c + 0, None, other=0)
            tl.store(c + 0, load * 2.0, tid[0] == 5)
        """
        for name, refused in (
            ("under a test of the thread's position", tests_position),
            ("under a while loop's test of what it stores", tests_its_store),
            ("under a mask of the thread's position", masked),
        ):
            with self.subTest(name):
                source = textwrap.dedent(refused) + textwrap.dedent(tiled)
                body = ast.parse(source).body
                result = guard_surplus_stores([body], [frame], [frame], body, {})
                with self.assertRaisesRegex(
                    exc.BackendUnsupported, "in-place update of c"
                ):
                    write_updates_once([body], result)

    def test_collective_thread_axes(self) -> None:
        """A store's address reads the thread axes of what a collective's
        inputs read, whichever operand the walk meets first; and a
        collective's result is shared along its axis, whose whole launched
        extent its group combines, so the update it indexes takes one
        writer."""
        source = textwrap.dedent("""
            a = tid[0]
            b = a * 2
            c = helion_red.group_max(s, p, b, tid, 0, 64, 64, 1, 1)
            f = b + 1
            e = {expr}
            tl.store(out + e, 1.0, None)
        """)
        for expr in ("f + c", "c + f"):
            with self.subTest(expr=expr):
                body = ast.parse(source.format(expr=expr)).body
                (store,) = store_reads(body, body, {})
                self.assertEqual(store.address_axes, {0})
        update = textwrap.dedent("""
            load_x = tl.load(x + tid[0], None, other=0)
            i = helion_red.group_argmax(s, p, q, load_x, tid[0], tid, 0, 64, 64, 1, 1)
            load = tl.load(y + i, None, other=0)
            tl.store(y + i, load + 1.0, None)
        """)
        body = ast.parse(update).body
        result = guard_surplus_stores([body], [(64, 1, 1)], [(128, 1, 1)], body, {})
        self.assertEqual(result.repeated_updates, [0])
        write_updates_once([body], result)
        (store,) = [
            node
            for node in ast.walk(ast.Module(body=body, type_ignores=[]))
            if is_store(node)
        ]
        self.assertEqual(ast.unparse(store.args[2]), "tid[0] == 0 and tid[0] < 64")

    def test_collective_of_a_carried_value(self) -> None:
        """A store's dependencies through a collective whose input a loop
        carries reach that collective's own definition: the walk ends there
        rather than recursing."""
        code = carried_rowsum_tested.bind((torch.randn(32, 64),)).to_code(
            helion.Config(block_sizes=[16, 32])
        )
        self.assertIn("tl.store(out", code)

    def test_loop_carried_address_unguarded(self) -> None:
        """A root as wide as the launch whose scatter reaches its row's
        thread only through a sum the loop carries: the store depends on
        that thread, so it takes no guard and every row scatters.  Inside the
        loop the sum is a temporary that takes the name ``acc`` only when
        the kernel is emitted."""
        x = torch.zeros(256, 32, dtype=torch.int64)
        out, y = torch.zeros(256), torch.randn(1 << 12)
        config = helion.Config(block_sizes=[64, 8, 64], num_threads=[64, 1, 64])
        code = scatter_beside_scale.bind((x, out, y)).to_code(config)
        (scatter,) = [line for line in code.splitlines() if "tl.store(out" in line]
        self.assertNotIn("tid[", scatter)

    def test_loop_carried_update(self) -> None:
        """An update that loads its element only inside a loop, into a value
        the loop carries, is seen under the names the kernel is emitted with
        (``DeviceFunction.merge_variable_names``), and missed without them."""
        source = textwrap.dedent("""
            acc = 0.0
            for k in range(4):
                load = tl.load(c + 0, None, other=0)
                v_1 = acc + load
            tl.store(c + 0, acc, None)
            load_y = tl.load(y + tid[0], None, other=0)
            tl.store(out + tid[0], load_y, None)
        """)
        frame = (64, 1, 1)
        for renames, repeated in (({}, []), ({"v_1": "acc"}, [0])):
            with self.subTest(renames=renames):
                body = ast.parse(source).body
                result = guard_surplus_stores([body], [frame], [frame], body, renames)
                self.assertEqual(result.repeated_updates, repeated)

    def test_written_row_read_back(self) -> None:
        """A row of ``s`` written, then read back by every thread of a tile
        laid out in 8 x 16 threads of a 64 x 16 launch: the row's store
        depends on no column thread, but the root's other store reads every
        thread, so both take the guard that keeps the root's 8 x 16 threads,
        and each thread reads back its own write.  The other root, laid out
        in 64 threads, takes ``tid[1] < 1``."""
        x, s_src, s = torch.randn(64, 64), torch.randn(64), torch.randn(64)
        y = torch.randn(1 << 12)
        config = helion.Config(block_sizes=[16, 16, 64])
        code = write_then_read_back.bind((x, s_src, s, y)).to_code(config)
        self.assertIn("_block_dims=(64, 16, 1)", code)
        self.assertRegex(code, r"tl\.store\(s \+ [^\n]*, tid\[0\] < 8 and mask_\d+\)")
        self.assertRegex(
            code,
            r"tl\.store\(out \+ [^\n]*, tid\[0\] < 8 and mask_\d+(?: & mask_\d+)?\)",
        )
        self.assertRegex(
            code, r"tl\.store\(out_y \+ [^\n]*, tid\[1\] < 1(?: and mask_\d+)?\)"
        )

    def test_launch_past_threadgroup_refused(self) -> None:
        """Roots laid out in 8 x 32 and 512 threads would share a 512 x 32
        launch, more than a threadgroup's 1024 threads: refused at codegen."""
        x, y = torch.randn(64, 64), torch.randn(1 << 12)
        config = helion.Config(block_sizes=[8, 32, 512], num_warps=32)
        with self.assertRaisesRegex(exc.BackendUnsupported, "1024 threads"):
            grid_beside_row.bind((x, y)).to_code(config)

    def test_device_barrier_crosses_threads(self) -> None:
        """The barriers around a single-writer update order threads, so the
        lane-loop passes that run after it (``elementize``) treat them as
        cross-thread statements, as they do a reduction's combine."""
        barrier = ast.parse("helion_device_barrier()").body[0]
        self.assertTrue(_cross_thread(barrier, frozenset()))
        self.assertFalse(_cross_thread(ast.parse("x = y + 1").body[0], frozenset()))

    def test_update_at_a_reduction_beside_a_wider_root(self) -> None:
        """A reduction's result is the same on every thread along its axis,
        whatever the roots beside it launch: a group reduction combines the
        whole launched axis.  An update at an argmax stays one writer's
        beside a wider row-sum root, as it is alone."""
        args = (torch.randn(64, 16), torch.randn(64, 64), torch.zeros(16))
        config = helion.Config(block_sizes=[1, 1], num_warps=32)
        code = render_msl(argmax_bump_beside_row_sum, args, config)
        self.assertIn("tid[0] == 0", code)
        self.assertIn(
            "_METAL_REPEATED_READS",
            argmax_bump_beside_row_sum.bind(args).to_code(config),
        )

    def test_barrier_under_a_process_group(self) -> None:
        """A barrier kernel keeps its flat launch in a process with a process
        group: Metal runs the phases in order itself, so the persistent pid
        types a cross-rank barrier needs don't apply (none were left, and
        binding failed on a bare assertion)."""
        torch.distributed.init_process_group(
            "gloo", store=torch.distributed.HashStore(), rank=0, world_size=1
        )
        try:
            args = (torch.randn(64), torch.randn(16), torch.randn(32))
            bound = scale_then_update_then_tile.bind(args)
            self.assertEqual(bound.config_spec.allowed_pid_types, ("flat",))
        finally:
            torch.distributed.destroy_process_group()

    def test_update_under_a_test_of_what_it_stores(self) -> None:
        """An update under a test of a tensor the kernel stores is refused:
        another threadgroup may change it between the threads' loads, so
        some would skip the update's barriers."""
        args = (torch.ones(1), torch.randn(64))
        with self.assertRaisesRegex(
            exc.BackendUnsupported, "loads what the kernel stores"
        ):
            drain_while_positive.bind(args).to_code(
                helion.Config(block_sizes=[64], num_warps=2)
            )


@helion.kernel(backend="metal", static_shapes=True)
def drain_while_positive(c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Each program doubles its tile of ``s`` and takes 1 off ``c[0]``
    while it is positive."""
    out = torch.empty_like(s)
    for tile in hl.tile(s.size(0)):
        out[tile] = s[tile] * 2.0
        if c[0] > 0:
            c[0] = c[0] - 1.0
    return out


@helion.kernel(backend="metal", static_shapes=True)
def argmax_bump_beside_row_sum(
    x: torch.Tensor, w: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """Each row adds 1 to ``y`` at its argmax, beside a root summing rows of
    ``w``, wider than ``x``'s."""
    out = torch.empty([w.size(0)], dtype=w.dtype, device=w.device)
    for tm in hl.tile(x.size(0)):
        i = torch.argmax(x[tm, :], dim=1)
        y[i] = y[i] + 1.0
    for tm in hl.tile(w.size(0)):
        out[tm] = w[tm, :].sum(-1)
    return out


if __name__ == "__main__":
    unittest.main()
