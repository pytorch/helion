"""``hl.barrier()`` on Metal without a GPU: what codegen plans for ticketed
phases (``metal/ticketed_phases.py``) and which buffers it makes coherent
(``metal/msl_phases.py``).  Binds CPU tensors only; ``test_metal_phases.py``
runs the same kernels."""

from __future__ import annotations

import ast
import dataclasses
import re
from types import SimpleNamespace
from typing import cast
import unittest

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import helion
from helion import exc
from helion._compiler.metal.metal_jit import _grid_dims
from helion._compiler.metal.metal_jit import _shared_storage
from helion._compiler.metal.metal_launcher import tile_counters
from helion._compiler.metal.msl_phases import PHASE_ACCESS_GLOBAL
from helion._compiler.metal.msl_phases import coherent_buffers
from helion._compiler.metal.msl_phases import coherent_param_prologue
from helion._compiler.metal.search_surface import kernel_facts
from helion._compiler.metal.ticketed_phases import launch_dims
from helion._compiler.metal.tile_completion import TILE_COMPLETION_GLOBAL
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_code_and_msl
from helion._testing.metal import render_msl
from helion._testing.metal_export import add_one
from helion._testing.metal_fragment import fragment_atom
from helion._testing.metal_phases import bounded_by_tensor
from helion._testing.metal_phases import copy_through_one
from helion._testing.metal_phases import matmul_then_read
from helion._testing.metal_phases import matvec_then_norm
from helion._testing.metal_phases import pingpong
from helion._testing.metal_phases import row_sums_then_scale
from helion._testing.metal_phases import rows_through_new_axis
from helion._testing.metal_phases import scale_by_first
from helion._testing.metal_phases import scale_then_matmul
from helion._testing.metal_phases import scale_then_reverse
from helion._testing.metal_phases import shift_through
from helion._testing.metal_phases import split_attention
from helion._testing.metal_phases import split_k_mm
from helion._testing.metal_phases import split_rows_then_flip
from helion._testing.metal_phases import split_rows_then_sum
from helion._testing.metal_phases import split_rows_then_top
from helion._testing.metal_phases import three_phases
from helion._testing.metal_phases import tile_topk_then_scale
from helion._testing.metal_phases import two_phase_matmuls
from helion._testing.metal_phases import two_roots_then_add
from helion._testing.metal_phases import write_then_matmul
from helion._testing.metal_phases import write_then_scaled_matmul
from helion.runtime import capture_metal_launches

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

#: ``split_rows_then_sum`` compiled with dynamic shapes, shared by the tests
#: that read its code and export it.
_DYNAMIC_SUMS = helion.kernel(
    split_rows_then_sum.fn, backend="metal", static_shapes=False
)

Access = dict[str, tuple[tuple[int, ...], tuple[int, ...]]]


def _phase_access(code: str) -> Access:
    """The phases that read and that store each argument, as the generated
    module records them."""
    (line,) = [
        line
        for line in code.splitlines()
        if line.startswith(f"{PHASE_ACCESS_GLOBAL} = ")
    ]
    return ast.literal_eval(line.split(" = ", 1)[1])


def _coherent(access: Access, shared: tuple[str, ...] = ()) -> set[str]:
    """The coherent buffers when only the ``shared`` arguments share a
    storage."""
    storages = {name: 0 if name in shared else i + 1 for i, name in enumerate(access)}
    return coherent_buffers(access, storages)


def _names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


class TestMetalPhaseCodegen(unittest.TestCase):
    def test_tickets_waits_arrivals(self) -> None:
        """One ticket per threadgroup; every phase but the first waits and
        every phase but the last arrives.  ``a`` and ``b`` are each written
        by one phase and read by the next, so both are coherent."""
        a = torch.randn(4096)
        code = pingpong.bind((a, torch.empty_like(a))).to_code(
            helion.Config(block_sizes=[64] * 4, pid_type="flat")
        )
        self.assertEqual(code.count("helion_phase.ticket("), 1)
        self.assertEqual(code.count("helion_phase.wait("), 3)
        self.assertEqual(code.count("helion_phase.arrive("), 3)
        self.assertEqual(_coherent(_phase_access(code)), {"a", "b"})

    def test_roots_and_views(self) -> None:
        """One arrival per root of the first phase, one wait in the second;
        an intermediate written through one view and read through another
        is one buffer, coherent through both."""
        x = torch.randn(64, 96)
        code = row_sums_then_scale.bind((x,)).to_code(
            helion.Config(block_sizes=[1, 128, 4, 32], pid_type="flat")
        )
        self.assertEqual(code.count("helion_phase.arrive("), 2)
        self.assertEqual(code.count("helion_phase.wait("), 1)
        access = _phase_access(code)
        self.assertEqual(access["y"], ((1,), ()))
        self.assertEqual(access["y2"], ((), (0,)))
        self.assertEqual(_coherent(access, shared=("y", "y2")), {"s", "y", "y2"})

    def test_reduction_widens_no_root(self) -> None:
        """The row sums' reduction over x widens the layout recorded for every
        root, but the stores of the root that writes ``y2`` depend only on
        y: its surplus threads along x don't write either."""
        x = torch.randn(64, 96)
        msl = render_msl(
            row_sums_then_scale,
            (x,),
            helion.Config(block_sizes=[1, 128, 4, 32], pid_type="flat"),
        )
        self.assertRegex(
            msl,
            r"if \(\(?\(\(tid\[0\] < 1\) && \(tid\[2\] < 1\)\)(?: && mask_\d+\))?\) "
            r"\{\s*y2__coherent\[",
        )

    def test_root_layouts(self) -> None:
        """Roots with different thread layouts (32 x 8 and 256) share one flat
        256-thread launch, each laying it out its own way."""
        x = torch.randn(4, 512)
        w = torch.randn(1024, 512)
        code = matvec_then_norm.bind((x, w)).to_code(
            helion.Config(
                block_sizes=[32, 256, 4, 8, 1],
                num_threads=[32, 256, 1, 8, 1],
                num_warps=8,
                pid_type="flat",
            )
        )
        self.assertIn("_block_dims=(256, 1, 1)", code)
        self.assertEqual(code.count("helion_phase.layout("), 2)

    def test_topk_root_layout(self) -> None:
        """A ``torch.topk`` in a root laid out 4 x 64 beside one laid out
        256 x 1 selects in its root's layout: its helpers read ``tid`` as
        4 x 64 and keep one bound per row of 4, not the launch's 256."""
        x = torch.randn(16, 128)
        y = torch.randn(1024)
        msl = render_msl(
            tile_topk_then_scale,
            (x, y),
            helion.Config(block_sizes=[256], num_warps=8, pid_type="flat"),
        )
        self.assertIn("helion_phase::layout(_phase_lin, 4, 64)", msl)
        self.assertIn("helion_phase::layout(_phase_lin, 256, 1)", msl)
        (row,) = re.findall(r"inline uint _topk_row\(uint3 tid\) \{[^}]*\}", msl)
        self.assertIn("tid.x + 4u * (tid.y + 64u * tid.z)", row)
        self.assertIn("threadgroup uint _topk_tg_bound[4];", msl)

    def test_empty_phase_branches(self) -> None:
        """Task counts known only at run time: phase 2 waits for phase 1 when
        it has tasks and else for phase 0 when that has any, and phase 1
        waits for phase 0 when it has tasks.  A phase without tasks raises no
        flag (an empty input, an MoE expert without tokens)."""
        code = three_phases.bind((torch.randn(64), torch.randn(32))).to_code(
            helion.Config(block_sizes=[64, 64, 64], pid_type="flat")
        )
        fn = next(
            node
            for node in ast.walk(ast.parse(code))
            if isinstance(node, ast.FunctionDef) and node.name == "_helion_three_phases"
        )
        waits = {
            ast.unparse(node.body[0]): node
            for node in ast.walk(fn)
            if isinstance(node, ast.If)
            and len(node.body) == 1
            and "helion_phase.wait(" in ast.unparse(node.body[0])
        }
        wait_1 = waits["helion_phase.wait(_helion_phase_state, 3, 1, tid)"]
        self.assertIn("m", _names(wait_1.test))
        (wait_0,) = wait_1.orelse
        assert isinstance(wait_0, ast.If)
        self.assertEqual(
            ast.unparse(wait_0.body[0]),
            "helion_phase.wait(_helion_phase_state, 3, 0, tid)",
        )
        self.assertIn("n", _names(wait_0.test))
        self.assertEqual(wait_0.orelse, [])
        self.assertEqual(code.count("helion_phase.wait("), 3)

    def test_task_counts(self) -> None:
        """A phase's task count, which ``arrive`` takes as a ``uint``: its
        roots' static counts summed at codegen, and run-time counts each
        widened to ``uint`` before the sum, so 2**31 tasks or more do not
        overflow an ``int``.  The wait on a phase of run-time counts tests
        each root's count alone, which no sum can wrap negative."""

        def calls(code: str, name: str) -> list[ast.Call]:
            return [
                node
                for node in ast.walk(ast.parse(code))
                if isinstance(node, ast.Call)
                and ast.unparse(node.func) == f"helion_phase.{name}"
            ]

        x = torch.randn(64, 96)
        code = row_sums_then_scale.bind((x,)).to_code(
            helion.Config(block_sizes=[1, 128, 4, 32], pid_type="flat")
        )
        self.assertEqual(len(calls(code, "arrive")), 2)
        for arrive in calls(code, "arrive"):
            count = arrive.args[3]
            self.assertIsInstance(count, ast.Constant)
            assert isinstance(count, ast.Constant)
            self.assertIsInstance(count.value, int)
        code = two_roots_then_add.bind((torch.randn(64), torch.randn(32))).to_code(
            helion.Config(block_sizes=[64, 64, 64], pid_type="flat")
        )
        self.assertEqual(len(calls(code, "arrive")), 2)
        for arrive in calls(code, "arrive"):
            count = ast.unparse(arrive.args[3])
            self.assertEqual(count.count("static_cast(uint, "), 2)
            self.assertTrue(count.startswith("static_cast(uint, "))
        (guard,) = [
            node.test
            for node in ast.walk(ast.parse(code))
            if isinstance(node, ast.If)
            and "helion_phase.wait(" in ast.unparse(node.body[0])
        ]
        self.assertIsInstance(guard, ast.BoolOp)
        assert isinstance(guard, ast.BoolOp)
        self.assertIsInstance(guard.op, ast.Or)
        self.assertEqual(len(guard.values), 2)
        # The roots' boundaries and program ids are int sums of threadgroup
        # counts: a launch of 2**31 threadgroups or more is refused.
        self.assertEqual(_grid_dims((2**31 - 1,)), (2**31 - 1, 1, 1))
        with self.assertRaisesRegex(exc.BackendUnsupported, "threadgroups"):
            _grid_dims((2**31, 1))
        # A capture holds such a grid as data; exporting it refuses it.
        (launch,) = capture_metal_launches(add_one, (torch.randn(64),), None)
        big = dataclasses.replace(launch, grid=(2**31, 1, 1))
        with self.assertRaisesRegex(exc.BackendUnsupported, "threadgroups"):
            big.to_mlx(init_value=None)

    def test_coherent_buffers(self) -> None:
        """A buffer is coherent when a phase writes it and a later phase reads
        or writes it: not when it is only read, only read before its
        writes, or written by the last phase that touches it."""
        access: Access = {
            "inputs": ((0, 1, 2), ()),
            "read_then_written": ((0,), (1,)),
            "handed_on": ((1,), (0,)),
            "rewritten": ((), (0, 2)),
            "updated_in_place": ((0, 2), (0,)),
            "output": ((), (2,)),
            "scratch": ((1,), (1,)),
        }
        handed_on = {"handed_on", "rewritten", "updated_in_place"}
        self.assertEqual(_coherent(access), handed_on)
        # Views of one storage are one buffer: written last, it stays plain;
        # written by two phases through two views, or handed on and read
        # through another view, every view is coherent.
        self.assertEqual(_coherent(access, shared=("inputs", "output")), handed_on)
        self.assertEqual(
            _coherent(access, shared=("read_then_written", "output")),
            handed_on | {"read_then_written", "output"},
        )
        self.assertEqual(
            _coherent(access, shared=("handed_on", "inputs")), handed_on | {"inputs"}
        )

    def test_partial_lines(self) -> None:
        """``x``, updated in place in phase 0, and ``y``, written there, are
        both read by phase 1: both coherent, ``out`` not."""
        x = torch.randn(1 << 12)
        code = scale_then_reverse.bind((x, torch.empty_like(x))).to_code(
            helion.Config(block_sizes=[16, 16], pid_type="flat")
        )
        self.assertEqual(_coherent(_phase_access(code)), {"x", "y"})

    def test_coherent_scalar_tensor(self) -> None:
        """A 0-d tensor that a phase writes and a later phase reads is read
        through its coherent alias, cast from its pointer, after the wait."""
        msl = render_msl(
            scale_by_first,
            (torch.randn(64), torch.ones(())),
            helion.Config(block_sizes=[1, 64], pid_type="flat"),
        )
        self.assertIn("device float* scale [[buffer(", msl)
        self.assertIn(
            "device coherent(device) float* scale__coherent = "
            "reinterpret_cast<device coherent(device) float*>(scale);",
            msl,
        )
        self.assertNotIn("_buf_scale", msl)

    def test_surplus_threads_dont_write(self) -> None:
        """Phase 0's root, laid out in one thread, runs on all 64 of the
        launch phase 1 needs: only its own thread stores, or the in-place
        update of ``x`` could land once per SIMD group.  Phase 1's root
        takes every thread, so its store needs no guard."""
        x = torch.randn(1 << 12)
        msl = render_msl(
            scale_then_reverse,
            (x, torch.empty_like(x)),
            helion.Config(block_sizes=[1, 64], pid_type="flat"),
        )
        for name in ("x", "y"):
            self.assertRegex(
                msl, rf"if \(\(tid\[0\] < 1\)\) \{{\s*{name}__coherent\[\w+\] = "
            )
        self.assertNotIn("tid[0] < 64", msl)
        self.assertNotRegex(msl, r"if \(\(tid\[0\] < 1\)\) \{\s*helion_phase::")

    def test_oversized_launch_refused(self) -> None:
        """Roots that each fit a threadgroup (512 x 1 and 32 x 8 threads)
        can share a per-axis maximum (512 x 8) past Metal's 1024 threads: the
        config is refused at codegen, not when Metal builds the pipeline."""
        x, w = torch.randn(4, 512), torch.randn(1024, 512)
        with self.assertRaisesRegex(
            exc.BackendUnsupported, "more than 1024 threads per threadgroup"
        ):
            matvec_then_norm.bind((x, w)).to_code(
                helion.Config(
                    block_sizes=[32, 512, 4, 8, 1],
                    num_threads=[32, 512, 1, 8, 1],
                    num_warps=32,
                    pid_type="flat",
                )
            )

    def test_narrow_matmul_roots(self) -> None:
        """An MPP matmul's result spreads over every SIMD group of the
        launch, so a phase whose matmul root lays out fewer threads than the
        launch compiles.  The split-K example at its default config: an MPP
        root of one thread beside a 128-thread sum, whose partials the
        matmul's element loop stores (only the later phase reads them).  And
        an 8 x 16 matmul root
        in a 64 x 16 launch, whose result is stored through the matmul's
        element loop, beside an elementwise root that lays out no threads
        along y and so takes ``tid[1] < 1``."""
        split_k_matmul = import_example("split_k_barrier").split_k_matmul
        a, b = torch.randn(16, 4096), torch.randn(4096, 16)
        code, msl = render_code_and_msl(
            split_k_matmul,
            (a, b),
            helion.Config(
                block_sizes=[16, 16, 16, 1, 1],
                reduction_loops=[1024],
                split_k=64,
                pid_type="flat",
            ),
        )
        self.assertIn("_block_dims=(128, 1, 1)", code)
        self.assertRegex(code, r"tl\.store\(tmp \+ [^\n]*, acc, None\)\n")
        # The reduction steps past split_k by a whole block. MSL spells
        # signed saturating addition addsat, including for a step of 128.
        self.assertRegex(
            msl,
            r"roffset_(\d+) < split_k; roffset_\1 = "
            r"metal::addsat\(roffset_\1, int\(_REDUCTION_BLOCK_\1\)\)",
        )
        x = torch.randn(64, 64, dtype=torch.float16)
        code = scale_then_matmul.bind((x, x.clone())).to_code(
            helion.Config(block_sizes=[1, 64, 32, 32, 32], pid_type="flat")
        )
        self.assertIn("_block_dims=(64, 16, 1)", code)
        self.assertRegex(
            code, r"tl\.store\(out \+ [^\n]*, acc, mask_\d+ & mask_\d+[,)]"
        )
        self.assertRegex(
            code, r"tl\.store\(xs \+ [^\n]*, tid\[1\] < 1 and mask_\d+ & mask_\d+\)"
        )

    def test_alias_names(self) -> None:
        """Each coherent alias is named apart from every parameter and body
        name, and is cast from its own buffer."""
        body = [ast.parse("tl.store(a + i, tl.load(a__coherent + i))").body[0]]
        renamed, decls = coherent_param_prologue(
            body,
            {"a", "a__coherent"},
            {"a": "float", "a__coherent": "float", "a__coherent1": "float"},
            ["a", "a__coherent", "a__coherent1", "i"],
        )
        self.assertEqual(
            decls,
            [
                (
                    "device coherent(device) float* a__coherent2 = "
                    "reinterpret_cast<device coherent(device) float*>(a);"
                ),
                (
                    "device coherent(device) float* a__coherent__coherent = "
                    "reinterpret_cast<device coherent(device) float*>(a__coherent);"
                ),
            ],
        )
        self.assertEqual(
            ast.unparse(renamed[0]),
            "tl.store(a__coherent2 + i, tl.load(a__coherent__coherent + i))",
        )

    def test_only_flat(self) -> None:
        """The search keeps only the flat launch: a static persistent split
        would need every threadgroup co-resident."""
        a = torch.randn(256)
        spec = pingpong.bind((a, torch.empty_like(a))).config_spec
        self.assertEqual(spec.allowed_pid_types, ("flat",))

    def test_flat_ruled_out(self) -> None:
        """A data-dependent loop bound rules out the flat launch, the only
        one Metal runs phases in: binding refuses the kernel rather than
        leave it no pid type."""
        with self.assertRaisesRegex(
            exc.BackendUnsupported, "pid_type='flat' ruled out"
        ):
            bounded_by_tensor.bind((torch.randn(100), torch.tensor(77)))

    def test_non_flat_pid_type(self) -> None:
        """A config naming another pid type is refused with one naming
        flat, the only one Metal orders phases under."""
        a = torch.randn(256)
        bound = pingpong.bind((a, torch.empty_like(a)))
        for pid_type in ("xyz", "persistent_blocked", "persistent_interleaved"):
            with (
                self.subTest(pid_type=pid_type),
                self.assertRaisesRegex(
                    exc.InvalidConfig, rf"use pid_type='flat' \(got '{pid_type}'\)"
                ),
            ):
                bound.to_code(helion.Config(block_sizes=[64] * 4, pid_type=pid_type))

    def test_coherent_view_refused(self) -> None:
        """Bound with separate tensors, the matmul views ``a`` in place; a
        call passing ``y`` as ``a`` makes it coherent, which a view can't
        read through, so the shader is refused rather than miscompiled: an
        MPP run's operand, a register run's, a fragment tile copy's, and a
        tile store's target that a later phase reads through another
        argument."""
        x, w = (
            torch.randn(32, 64, dtype=torch.float16),
            torch.randn(64, 32, dtype=torch.float16),
        )
        y = torch.empty_like(x)
        mpp = helion.Config(
            block_sizes=[16, 16, 16, 16, 16], metal_matmul="mpp", pid_type="flat"
        )
        render_msl(write_then_matmul, (x, y, x.clone(), w), mpp)
        with self.assertRaisesRegex(
            exc.BackendUnsupported, "an MPP matmul operand viewed in place in a"
        ):
            render_msl(
                write_then_matmul, (x, y, x.clone(), w), mpp, run_args=(x, y, y, w)
            )
        o = torch.empty(32, 32)
        for kernel, args, run_args, config in (
            (
                write_then_scaled_matmul,
                (x, y, x.clone(), w),
                (x, y, y, w),
                helion.Config(
                    block_sizes=[16, 16, 16, 32, 64],
                    num_threads=[4, 8, 4, 8, 1],
                    pid_type="flat",
                ),
            ),
            (
                write_then_matmul,
                (x, y, x.clone(), w),
                (x, y, y, w),
                helion.Config(
                    block_sizes=[16, 16, 16, 16, 16],
                    metal_matmul="fragment",
                    metal_fragment_stage=True,
                    pid_type="flat",
                ),
            ),
            (matmul_then_read, (x, w, o, o.clone()), (x, w, o, o), mpp),
        ):
            with self.subTest(kernel=kernel.name):
                render_msl(kernel, args, config)
                with self.assertRaisesRegex(
                    exc.BackendUnsupported, "a matmul's view in place of"
                ):
                    render_msl(kernel, args, config, run_args=run_args)

    @pytest.mark.m5
    def test_coherent_fragment_view_reads_through_its_alias(self) -> None:
        """On the 16x16 atom a fragment run reads a view four elements at a
        time, but not a buffer that phases hand on, which the body reads
        through its coherent alias: bound apart, ``a``'s elements load as
        vectors; called with ``y`` as ``a``, one at a time through the
        alias.  Half and bfloat, with K whole and with a K tail (65), whose
        masked reads are guarded."""
        config = helion.Config(
            block_sizes=[16, 16, 16, 16, 32],
            metal_matmul="fragment",
            metal_fragment_stage=False,
            pid_type="flat",
        )
        vector = (
            r"(reinterpret_cast<device const packed_\w+\*>|_helion_packed4<\w+>)\(a \+ "
        )
        for dtype in (torch.float16, torch.bfloat16):
            for k in (64, 65):
                x = torch.randn(32, k, dtype=dtype)
                w = torch.randn(k, 32, dtype=dtype)
                args = (x, torch.empty_like(x), x.clone(), w)
                with self.subTest(dtype=dtype, k=k), fragment_atom(True):
                    apart = render_msl(write_then_matmul, args, config)
                    self.assertRegex(apart, vector)
                    shared = render_msl(
                        write_then_matmul,
                        args,
                        config,
                        run_args=(x, args[1], args[1], w),
                    )
                    self.assertNotRegex(shared, vector)
                    self.assertRegex(shared, r"\ba__coherent\[")

    def test_capture_marks_the_counters(self) -> None:
        """A captured phased launch records its ticket counters as written,
        not read.  to_mlx makes them an output that MLX's init_value fills
        with the zeros each call starts from: 0, from None too; another fill
        is refused."""
        x, y, z = torch.randn(16, 32), torch.randn(32, 16), torch.randn(32, 16)
        config = helion.Config(block_sizes=[16, 16, 16] * 2, pid_type="flat")
        (launch,) = capture_metal_launches(two_phase_matmuls, (x, y, z), config)
        (state,) = [a for a in launch.arguments if a.counters]
        self.assertEqual((state.written, state.read), (True, False))
        self.assertFalse(state.handed_on)
        for init_value in (None, 0.0, -0.0):
            with self.subTest(init_value=init_value):
                k = launch.to_mlx(init_value=init_value)
                self.assertEqual(k.init_value, 0.0)
                i = k.output_names.index(state.name)
                self.assertEqual(k.output_dtypes[i], torch.int32)
                self.assertEqual(
                    k.output_shapes[i], tuple(cast("torch.Tensor", state.value).shape)
                )
        for init_value in (7.0, float("nan")):
            with (
                self.subTest(init_value=init_value),
                self.assertRaisesRegex(exc.BackendUnsupported, "start each call at 0"),
            ):
                launch.to_mlx(init_value=init_value)

    def test_handed_on_buffers(self) -> None:
        """A buffer that a phase writes before any phase reads it is handed
        on, and to_mlx makes it an output: split-key attention's partials
        (an argument) and log-sum-exps, split-K row sums' partials, per tile
        and ticketed, and ping-pong's ``b``, which its phases write and read
        in turn.  One that a phase reads before any phase writes it is read
        and written, which to_mlx still refuses: ping-pong's ``a``, whose
        first phase reads what the host put in it."""
        q, kv = torch.randn(32, 64), torch.randn(512, 64)
        attention = (q, kv, kv.clone(), torch.empty(4, 32, 64))
        rows = (torch.randn(64, 256), torch.empty(64), 4)
        for kernel, args, config, handed_on in (
            (
                split_attention,
                attention,
                helion.Config(
                    block_sizes=[16, 64, 32],
                    num_threads=[16, 8, 8],
                    metal_matmul="scalar",
                    pid_type="flat",
                ),
                {"o", "lse"},
            ),
            (
                split_rows_then_sum,
                rows,
                helion.Config(block_sizes=[16, 64], pid_type="flat"),
                {"part"},
            ),
            (
                split_rows_then_sum,
                rows,
                helion.Config(
                    block_sizes=[16, 64], pid_type="flat", metal_barrier="ticketed"
                ),
                {"part"},
            ),
        ):
            with self.subTest(kernel=kernel.name, config=config):
                (launch,) = capture_metal_launches(kernel, args, config)
                marked = {a.name for a in launch.arguments if a.handed_on}
                self.assertEqual(marked, handed_on)
                for a in launch.arguments:
                    if a.name in handed_on:
                        self.assertEqual((a.read, a.written), (True, True))
                k = launch.to_mlx(init_value=None)
                self.assertLessEqual(handed_on, set(k.output_names))
                self.assertEqual(k.init_value, 0.0)
        a = torch.randn(256)
        config = helion.Config(block_sizes=[64] * 4, pid_type="flat")
        (launch,) = capture_metal_launches(pingpong, (a, torch.empty_like(a)), config)
        self.assertEqual({arg.name for arg in launch.arguments if arg.handed_on}, {"b"})
        with self.assertRaisesRegex(
            exc.BackendUnsupported, "buffer a is read and written"
        ):
            launch.to_mlx(init_value=None)

    def test_dynamic_phased_export(self) -> None:
        """A phased launch of a kernel compiled with dynamic shapes reads its
        sizes at run time: its counters' shape is one more than the per-tile
        launch's row tiles (an expression of the input's size), or the
        ticketed launch's fixed words, and its partials' rows the input's."""
        args = (torch.randn(256, 1000), torch.empty(256), 5)
        # per tile: 19 row tiles of 300 rows, and one; ticketed: (2 * 2 - 1) * 32
        for barrier, words in (("per_tile", -(-300 // 16) + 1), ("ticketed", 96)):
            config = helion.Config(
                block_sizes=[16, 64], pid_type="flat", metal_barrier=barrier
            )
            with self.subTest(barrier=barrier):
                (launch,) = capture_metal_launches(_DYNAMIC_SUMS, args, config)
                k = launch.to_mlx(init_value=None)
                self.assertEqual(k.init_value, 0.0)
                assert k.runtime_sizes is not None
                _, _, shapes = k.runtime_sizes.at({"x": (300, 700), "out": (300,)})
                outputs = dict(zip(k.output_names, shapes, strict=True))
                self.assertEqual(outputs["_helion_phase_state"], (words,))
                self.assertEqual(outputs["part"], (5, 300))

    def test_no_simdgroup_split(self) -> None:
        """SIMD groups don't split a phased kernel's fragment K loops: each
        threadgroup's first thread takes its ticket, wait and arrival, and
        each split SIMD group would have its own first thread.  The search
        keeps one SIMD group, and a config asking for two is refused."""
        x = torch.randn(16, 64, dtype=torch.float16)
        y = torch.randn(64, 32, dtype=torch.float16)
        bound = two_phase_matmuls.bind((x, y, y.clone()))
        self.assertFalse(kernel_facts(bound.config_spec).fragment_splits)
        config = helion.Config(
            block_sizes=[16] * 6, metal_matmul="fragment", num_warps=1, pid_type="flat"
        )
        bound.to_code(config)
        with self.assertRaisesRegex(
            exc.BackendUnsupported,
            r"split over 2 SIMD groups \(num_warps=2\): the kernel has "
            r"hl.barrier\(\) phases; use num_warps=1",
        ):
            bound.to_code(helion.Config(**{**config.config, "num_warps": 2}))

    def test_per_tile_completion(self) -> None:
        """Split-K row sums whose phase 1 reads only its own row tile's
        partials: the launch has phase 0's tasks only, one counter per row
        tile, and no ticket; the last arriver of a tile runs its phase-1
        task.  ``chunks`` is a scalar argument, so a call with none launches
        phase 1's tasks alone (``or``).  The counters are the kernel's own,
        zeroed once (``metal_launcher.tile_counters``)."""
        x = torch.randn(256, 1000)
        code = split_rows_then_sum.bind((x, torch.empty(256), 5)).to_code(
            helion.Config(block_sizes=[16, 64], pid_type="flat")
        )
        self.assertNotIn("helion_phase.ticket(", code)
        self.assertNotIn("helion_phase.wait(", code)
        self.assertEqual(code.count("helion_phase.arrive_tile("), 1)
        self.assertRegex(
            code,
            r"_launcher\(_helion_split_rows_then_sum, \(chunks \* [^\n]* or 16,\), "
            r"_metal_tile_counters\(_helion_split_rows_then_sum, 16 \+ 1, x\.device\)",
        )
        self.assertIn(
            f"{TILE_COMPLETION_GLOBAL} = {{'kept_apart': ['out', 'part'], ", code
        )

    def test_barrier_knob(self) -> None:
        """``metal_barrier`` is searched where an ``hl.barrier()`` separates
        two roots, and left out of the default config and of kernels without
        a barrier."""
        x = torch.randn(256, 1000)
        spec = split_rows_then_sum.bind((x, torch.empty(256), 5)).config_spec
        self.assertIn("metal_barrier", spec._flat_fields())
        self.assertNotIn("metal_barrier", spec.default_config().config)
        for kernel, args in (
            (add_one, (x,)),
            (three_phases, (torch.randn(64), torch.randn(32))),
        ):
            spec = kernel.bind(args).config_spec
            self.assertNotIn("metal_barrier", spec._flat_fields())
        with self.assertRaisesRegex(exc.InvalidConfig, "metal_barrier must be one of"):
            split_rows_then_sum.bind((x, torch.empty(256), 5)).to_code(
                helion.Config(block_sizes=[16, 64], metal_barrier="grid")
            )

    def test_per_tile_needs_its_own_tile(self) -> None:
        """A phase 1 that reads another row tile's partials, or a config
        whose phase-1 tiles differ from phase 0's, keeps the ticketed grid
        barrier."""
        x = torch.randn(256, 1000)
        config = helion.Config(block_sizes=[16, 64], pid_type="flat")
        code = split_rows_then_flip.bind((x, 5)).to_code(config)
        self.assertIn("helion_phase.ticket(", code)
        self.assertNotIn("arrive_tile", code)
        y = torch.randn(32, 64)
        w = torch.randn(48, 64)
        bound = matvec_then_norm.bind((y, w))
        for block_sizes, per_tile in (
            ([16, 16, 8, 16, 8], True),
            ([16, 16, 8, 16, 4], False),
        ):
            with self.subTest(block_sizes=block_sizes):
                code = bound.to_code(
                    helion.Config(block_sizes=block_sizes, pid_type="flat")
                )
                self.assertEqual("arrive_tile" in code, per_tile)

    def test_per_tile_refusals(self) -> None:
        """The ticketed launch stays where the proof can't see the tiles: a
        subscript with ``None`` (its positions are not dimensions), a matched
        dimension of size 1 (codegen drops its subscript), static or a
        run-time size that is 1, and a ``torch.topk`` when phase 0 may have no
        tasks (phase 1's case then stays beside the completing task's copy,
        and a selection runs once per kernel body).  Each was per-tile
        before."""
        cases = [
            (
                rows_through_new_axis,
                (torch.randn(128, 128),),
                helion.Config(block_sizes=[16, 16, 16], pid_type="flat"),
            ),
            (
                copy_through_one,
                (torch.randn(128), torch.randn(1)),
                helion.Config(block_sizes=[1], pid_type="flat"),
            ),
            (
                split_rows_then_top,
                (torch.randn(64, 64), torch.empty(64), 4),
                helion.Config(block_sizes=[16, 64], num_warps=32, pid_type="flat"),
            ),
        ]
        dynamic = helion.kernel(
            copy_through_one.fn, backend="metal", static_shapes=False
        )
        cases.append((dynamic, cases[1][1], cases[1][2]))
        for kernel, args, config in cases:
            with self.subTest(kernel=kernel.name):
                code = kernel.bind(args).to_code(config)
                self.assertIn("helion_phase.ticket(", code)
                self.assertNotIn("arrive_tile", code)
        render_msl(*cases[2])
        # The dynamic split-K kernel, whose partials span the rows, stays
        # per-tile.
        code = _DYNAMIC_SUMS.bind(
            (torch.randn(256, 1000), torch.empty(256), 5)
        ).to_code(helion.Config(block_sizes=[16, 64], pid_type="flat"))
        self.assertIn("arrive_tile", code)

    def test_capture_gets_its_own_counters(self) -> None:
        """A capture of a per-tile launch holds zeros of its own, not the
        compiled kernel's counters, which its later launches keep using."""
        x, out = torch.randn(256, 1000), torch.empty(256)
        config = helion.Config(block_sizes=[16, 64], pid_type="flat")
        values = []
        for _ in range(2):
            (launch,) = capture_metal_launches(split_rows_then_sum, (x, out, 5), config)
            (state,) = [a for a in launch.arguments if a.counters]
            assert isinstance(state.value, torch.Tensor)
            values.append(state.value)
        values[0].fill_(1)
        self.assertEqual(values[1].count_nonzero().item(), 0)
        self.assertNotEqual(values[0].data_ptr(), values[1].data_ptr())

    def test_tile_counters_kept_per_stream(self) -> None:
        """One counter buffer per device and stream, grown for a launch of
        more groups and sliced for one of fewer; under fake tensors the
        counters are fresh and nothing is kept."""
        kernel = SimpleNamespace(tile_counters={})
        device = torch.device("cpu")
        first = tile_counters(kernel, 4, device)
        self.assertEqual(first.shape, (4,))
        grown = tile_counters(kernel, 8, device)
        self.assertEqual(tile_counters(kernel, 2, device).data_ptr(), grown.data_ptr())
        self.assertEqual(list(kernel.tile_counters), [("cpu", None)])
        self.assertEqual(kernel.tile_counters["cpu", None].numel(), 8)
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            groups = shape_env.create_unbacked_symint()
            fake = tile_counters(kernel, groups, device)
        self.assertIsInstance(fake.shape[0], torch.SymInt)
        self.assertEqual(kernel.tile_counters["cpu", None].numel(), 8)

    def test_per_tile_buffers_kept_apart(self) -> None:
        """The proof saw ``out`` apart from ``x``: a call writing the sums
        into a view of ``x`` runs every phase-1 task in the launch's last
        phase-0 task instead, counting the launch's arrivals on the counter
        past the groups'."""
        x = torch.randn(256, 1000)
        config = helion.Config(block_sizes=[16, 64], pid_type="flat")
        apart = render_msl(split_rows_then_sum, (x, torch.empty(256), 5), config)
        self.assertNotIn("_tile_key_each", apart)
        shared = render_msl(
            split_rows_then_sum,
            (x, torch.empty(256), 5),
            config,
            run_args=(x, x.view(-1)[:256], 5),
        )
        self.assertIn(
            "helion_phase::arrive_tile(_helion_phase_state, _tile_slot, 16, (chunks * ",
            shared,
        )
        self.assertIn(
            "for (int _tile_key_each = 0; _tile_key_each < 16; _tile_key_each += 1)",
            shared,
        )
        self.assertIn("helion_phase::sync_threadgroup();", shared)

    def test_per_tile_view_overlapping_itself(self) -> None:
        """A handed-on argument whose view overlaps itself (``scratch[i, 1]``
        is ``scratch[i + 1, 0]``) runs phase 1 after all of phase 0, though
        it shares its storage with no other argument."""
        x = torch.randn(256)
        config = helion.Config(block_sizes=[16], pid_type="flat")
        apart = render_msl(shift_through, (x, torch.zeros(256, 2)), config)
        self.assertIn("helion_phase::arrive_tile(_helion_phase_state", apart)
        self.assertNotIn("_tile_key_each", apart)
        overlapping = torch.zeros(257).as_strided((256, 2), (1, 1))
        shared = render_msl(shift_through, (x, overlapping), config)
        self.assertIn("_tile_key_each", shared)

    def test_matmul_result_handed_on(self) -> None:
        """An MPP result that only a later phase reads is stored through the
        matmul's element loop: the barrier orders the threads that wrote and
        read it."""
        a = torch.randn(64, 256, dtype=torch.float16)
        b = torch.randn(256, 64, dtype=torch.float16)
        code = split_k_mm.bind((a, b, 4)).to_code(
            helion.Config(block_sizes=[16, 16, 16], metal_matmul="mpp", pid_type="flat")
        )
        self.assertRegex(code, r"tl\.store\(part \+ [^\n]*, acc, None\)\n")
        self.assertIn("arrive_tile", code)

    def test_coherent_lane_loads_vectorized(self) -> None:
        """Phase 1 reads the partials through a coherent alias, eight lanes
        of D per thread: each four lanes from an index the compiler proves a
        multiple of 4 become one ``load4``, which their masks guard."""
        q, k, v = torch.randn(32, 64), torch.randn(512, 64), torch.randn(512, 64)
        o = torch.empty(4, 32, 64)
        config = helion.Config(
            block_sizes=[16, 64, 32],
            num_threads=[16, 8, 8],
            metal_matmul="scalar",
            pid_type="flat",
        )
        msl = render_msl(split_attention, (q, k, v, o), config)
        loads = re.findall(r"helion_phase::load4\(o__coherent, [^;]*;", msl)
        self.assertEqual(len(loads), 2)
        self.assertTrue(all("mask_" in load for load in loads))
        self.assertNotRegex(msl, r"auto load_\d+__lane[1-7] = [^;]*o__coherent\[")


class TestMetalPhasePlan(unittest.TestCase):
    """Launch and shader-key decisions."""

    def test_mpp_roots_keep_the_axis_maximum(self) -> None:
        """Roots laid out differently in the same thread count share one flat
        axis, unless the kernel has MPP matmuls, which run on the launch's own
        axes: then they share the per-axis maximum, as roots of different
        thread counts always do."""
        dims = [(32, 4, 1), (128, 1, 1)]
        self.assertEqual(launch_dims(dims, matmuls_own_axes=False), (128, 1, 1))
        self.assertEqual(launch_dims(dims, matmuls_own_axes=True), (128, 4, 1))
        self.assertEqual(
            launch_dims([(32, 4, 1), (64, 1, 1)], matmuls_own_axes=False), (64, 4, 1)
        )

    def test_shader_key_records_the_storage_grouping(self) -> None:
        """Which arguments share storage with which is part of the shader
        key: a phased kernel's coherent buffers depend on the grouping."""
        p, q = torch.zeros(8), torch.zeros(8)
        self.assertNotEqual(
            _shared_storage((p, q, p, q)), _shared_storage((p, p, q, q))
        )
        self.assertEqual(_shared_storage((p, q)), ())


if __name__ == "__main__":
    unittest.main()
