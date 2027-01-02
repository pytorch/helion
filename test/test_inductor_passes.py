from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import dataclasses
import functools
import importlib.metadata
import itertools
import operator
import os
import pathlib
import pickle
import re
import subprocess
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING
import unittest
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import sympy
import torch
from torch._dynamo.backends.registry import lookup_backend
from torch._dynamo.source import ConstantSource
from torch._higher_order_ops.foreach_map import foreach_map
from torch._inductor import config
from torch._inductor import ir
from torch._inductor import lowering as inductor_lowering
from torch._inductor.codecache import PyCodeCache
from torch._inductor.codegen import common
from torch._inductor.codegen.mps import MetalScheduling
from torch._inductor.compile_fx import compile_fx
from torch._inductor.custom_graph_pass import CustomGraphModulePass
from torch._inductor.custom_graph_pass import CustomGraphPass
from torch._inductor.custom_graph_pass import get_custom_graph_passes
from torch._inductor.decomposition import select_decomp_table
from torch._inductor.exc import InductorError
from torch._inductor.fx_passes import pad_mm
from torch._inductor.fx_passes import post_grad as inductor_post_grad
from torch._inductor.graph import GraphLowering
from torch._inductor.lowering import lowerings
from torch._inductor.lowering import make_pointwise
from torch._inductor.runtime.benchmarking import benchmarker
from torch._inductor.utils import fresh_cache
from torch._inductor.virtualized import V
from torch._inductor.virtualized import ops as inductor_ops
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import DimDynamic
import torch.nn.functional as F
from torch.testing._internal.common_utils import set_default_dtype
from torch.utils import _pytree as pytree

from helion._compat import requires_torch_version
from helion._compiler import backend_registry
from helion._compiler import inductor_lowering_extra
from helion._compiler.cute import inductor_plan
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.inductor_matmul import MatmulFacts
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing import in_ref_eager_mode
from helion._testing import skipIfPallasTpu
from helion._testing import skipUnlessBackends
from helion._testing import skipUnlessCuteAvailable
from helion._testing import skipUnlessPackageMetadata
from helion._testing.cute_codegen import cpu_bind
from helion._testing.inductor_cpu import FAKE_MODE
from helion._testing.inductor_cpu import SOURCE_RE
from helion._testing.inductor_cpu import cuda_tensor
from helion._testing.inductor_cpu import fake_cuda
from helion._testing.inductor_cpu import helion_output_code
from helion._testing.inductor_cpu import helion_sources
from helion._testing.inductor_cpu import restored_triton_libdevice
from helion._testing.inductor_cpu import stock_inductor_fusion
from helion._testing.inductor_cpu import symbolic_size
from helion._testing.metal import render_msl

if not requires_torch_version("2.16"):
    pytest.skip("helion.inductor needs torch 2.16", allow_module_level=True)

from itertools import starmap

from helion.autotuner.benchmark_prelude import PreludeRefused
import helion.inductor
from helion.inductor import config as helion_config
from helion.inductor import tuner
from helion.inductor.choices import HelionChoices
from helion.inductor.choices import gradient_sum_of_normalize
from helion.inductor.choices import gradient_sums_stay_whole
from helion.inductor.choices import memory_order
from helion.inductor.choices import normalize_region
from helion.inductor.choices import normalized_by
from helion.inductor.choices import rdim_operand_bytes
from helion.inductor.choices import reads_masked_parts
from helion.inductor.choices import sum_reduced_dims
from helion.inductor.choices import sums_16bit_reads
from helion.inductor.codegen import scheduling
from helion.inductor.codegen.kernel import partials_sum_source
from helion.inductor.codegen.scheduling import LIST_BYTES_A_LAUNCH
from helion.inductor.codegen.scheduling import GroupForeach
from helion.inductor.codegen.scheduling import HelionScheduling
from helion.inductor.codegen.scheduling import Unsupported
from helion.inductor.codegen.scheduling import backend_ops
from helion.inductor.codegen.scheduling import register_foreach
from helion.inductor.codegen.scheduling import sum_partials
from helion.inductor.fusion_plan import register_fusion_plan
from helion.inductor.fx_passes import post_grad
from helion.inductor.fx_passes.cat_reductions import pointwise
from helion.inductor.fx_passes.cat_reductions import split_cat_reductions
from helion.inductor.fx_passes.index_puts import index_puts_to_adds
from helion.inductor.fx_passes.post_grad import HelionPostGradPass
from helion.inductor.fx_passes.post_grad import HelionPostGradPrePass
from helion.inductor.lowering import register_lowerings
from helion.inductor.lowering.division_modes import DIV_MODES
from helion.inductor.lowering.division_modes import lowering_of_division_modes
from helion.inductor.lowering.in_place_copies import COPY
from helion.inductor.lowering.max_pool_gradient import SCATTER_ADD
from helion.inductor.lowering.max_pool_gradient import max_pool_gradient
from helion.inductor.lowering.max_pool_gradient import pool_of
from helion.inductor.lowering.max_pool_gradient import positive_zero
from helion.inductor.lowering.max_pool_gradient import window_count
from helion.inductor.lowering.mm import _read_past
from helion.inductor.lowering.mm import _slices_keep
from helion.inductor.lowering.mm import _zero_pad_source
from helion.inductor.lowering.mm import computed_in_kernel
from helion.inductor.lowering.padded_softmax import ONLINE
from helion.inductor.lowering.reduction_order import REDUCTIONS
from helion.inductor.lowering.reduction_order import memory_order_permutation
from helion.inductor.lowering.softmax_division import DIV
from helion.inductor.lowering.transposed_pads import PAD
from helion.inductor.lowering.transposed_pads import lowering_of_pads
from helion.inductor.support import MIX_ORDER_FINISHES
from helion.inductor.support import MIX_ORDER_LAYOUTS
from helion.inductor.support import split_k_reduction
from helion.inductor.support import splits_partials_sum
from helion.runtime.cute.structural_config import select_structural_policy
from helion.runtime.ref_mode import RefMode
from helion.runtime.settings import Settings

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _stock_inductor_fusion() -> Iterator[None]:
    # The tests expect Inductor's fusion at its open-source defaults, which
    # fbcode's builds of PyTorch change (stock_inductor_fusion()).
    with stock_inductor_fusion():
        yield


aten = torch.ops.aten


class Recorder(CustomGraphModulePass):
    def __init__(self, uuid: object = "recorder") -> None:
        self.graphs: list[torch.fx.GraphModule] = []
        self._uuid = uuid

    def __call__(self, gm: torch.fx.GraphModule) -> None:
        self.graphs.append(gm)

    def uuid(self) -> object:
        return self._uuid


class Keywords(CustomGraphPass):
    """A post-grad pass that passes the arguments after the first of each
    call of `target` as the keywords `names`, as some of Inductor's passes
    write a node (normalization_aten_pass's aten.cat)."""

    def __init__(self, target: torch._ops.OpOverload, *names: str) -> None:
        self.target = target
        self.names = names

    def __call__(self, graph: torch.fx.Graph) -> None:
        for node in graph.find_nodes(op="call_function", target=self.target):
            node.kwargs = dict(zip(self.names, node.args[1:], strict=True))
            node.args = node.args[:1]

    def uuid(self) -> object:
        return None


class TestSourceHash(TestCase):
    def test_covers_subpackages(self):
        # _source_hash, in Inductor's FX graph cache key, hashes every module of
        # helion.inductor: a change to the codegen in codegen/, to a pass in
        # fx_passes/ or to a lowering in lowering/ misses the cache, as one to a
        # module at the top does.
        package = pathlib.Path(helion.inductor.__file__).parent
        hashed = {
            path.relative_to(package).as_posix()
            for path in helion_config._source_files()
        }
        expected = {
            "codegen/kernel.py",
            "codegen/overrides.py",
            "codegen/scheduling.py",
            "fx_passes/cat_reductions.py",
            "fx_passes/online_softmax.py",
            "fx_passes/post_grad.py",
            "lowering/mm.py",
            "lowering/reduction_order.py",
        }
        self.assertLessEqual(expected, hashed)

    def test_covers_shared_division_lowering(self):
        # The FX graph cache must miss when a change to the shared floor
        # algorithm changes the generated kernel, e.g. the cast before floor.
        shared = pathlib.Path(inductor_lowering_extra.__file__)
        read_bytes = pathlib.Path.read_bytes

        def changed(path):
            return read_bytes(path) + (b"# changed" if path == shared else b"")

        with patch.object(pathlib.Path, "read_bytes", changed):
            self.assertNotEqual(
                helion_config._hash_sources(), helion_config._source_hash
            )

    def test_covers_backend_rules(self):
        # So does a change to any registered backend's matmul rules
        # (Backend.inductor_rules_key()), as CuteBackend hashes its rule modules.
        for backend in (CuteBackend, backend_registry.get_backend_class("pallas")):
            with patch.object(backend, "inductor_rules_key", return_value="new"):
                self.assertNotEqual(
                    helion_config._hash_sources(), helion_config._source_hash
                )
        rule_modules = {module.__name__ for module in inductor_plan.RULE_MODULES}
        expected = {
            "helion._compiler.cute.cp_async_operand",
            "helion._compiler.cute.cute_mma_dag",
            "helion._compiler.cute.cute_warp_mma_gemm",
            "helion._compiler.cute.dense_aligned_n",
            "helion._compiler.cute.emitters.lane_packets",
            "helion._compiler.cute.inductor_plan",
            "helion._compiler.cute.stage_aligned_operands",
            "helion._compiler.cute.tcgen05.search_plan",
            "helion._compiler.cute.tcgen05_constants",
        }
        self.assertLessEqual(expected, rule_modules)


class TestDynamoBackend(TestCase):
    @skipUnlessPackageMetadata("the entry point is in helion's package metadata")
    def test_entry_point(self):
        # pyproject.toml registers backend="helion" as a torch_dynamo_backends
        # entry point, which torch.compile loads by its name.
        entry_points = importlib.metadata.entry_points(group="torch_dynamo_backends")
        self.assertIn(
            "helion",
            entry_points.names,
            "pip install -e . registers it in a checkout installed before it",
        )
        self.assertEqual(entry_points["helion"].value, "helion.inductor:dynamo_backend")
        self.assertIs(lookup_backend("helion"), helion.inductor.dynamo_backend)

    @pytest.mark.slow
    @skipUnlessPackageMetadata("the entry point is in helion's package metadata")
    def test_entry_point_without_import(self):
        # A fresh interpreter finds backend="helion" without importing helion:
        # torch.compile looks the name up through the entry point, which imports
        # helion.inductor.
        code = (
            "import sys, torch\n"
            "torch.compile(torch.exp, backend='helion')\n"
            "print('helion.inductor' in sys.modules)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "True")

    def test_default_backend(self):
        # helion.inductor's kernels are CuTe's unless HELION_BACKEND names
        # another backend, where a @helion.kernel without backend= is Triton's.
        for env, backend in (
            (None, "cute"),
            ("", "cute"),
            ("cute", "cute"),
            ("triton", "triton"),
            ("tileir", "triton"),
            ("metal", "triton"),
        ):
            with patch.dict(os.environ):
                os.environ.pop("HELION_BACKEND", None)
                if env is not None:
                    os.environ["HELION_BACKEND"] = env
                self.assertEqual(helion_config._default_backend(), backend, env)
        with (
            patch.dict(os.environ, {"HELION_BACKEND": "triton_typo"}),
            self.assertRaisesRegex(ValueError, "HELION_BACKEND must be one of"),
        ):
            helion_config._default_backend()


class TestMpsScheduling(TestCase):
    """The MPS device's scheduling under helion.inductor (_register_mps()),
    and what HelionScheduling refuses where Inductor's MetalScheduling would."""

    def test_follows_the_options(self):
        # Helion's kernels under cuda_backend "helion" and helion.backend
        # "metal", else Inductor's Metal kernels; a class either way, which
        # is_triton() asks of an MPS scheduling.
        scheduling = common.get_scheduling_for_device("mps")
        for cuda_backend, backend, expected in (
            ("helion", "metal", HelionScheduling),
            ("helion", "triton", MetalScheduling),
            ("triton", "metal", MetalScheduling),
        ):
            with (
                self.subTest(cuda_backend=cuda_backend, backend=backend),
                config.patch(cuda_backend=cuda_backend),
                helion_config.patch(backend=backend),
            ):
                self.assertIsInstance(scheduling(None), expected)
                self.assertFalse(ir.is_triton("mps"))

    def test_keeps_another_backends_scheduling(self):
        # Only Inductor's own MetalScheduling is replaced.
        class Other(MetalScheduling):
            pass

        for registered, expected in (
            (MetalScheduling, helion.inductor._MpsScheduling),
            (Other, Other),
        ):
            with (
                patch.dict(common.device_codegens),
                patch.dict(common.custom_backend_passes),
                patch.dict(common.custom_backend_codegen_configs),
            ):
                stock = common.device_codegens["mps"]
                common.register_backend_for_device(
                    "mps", registered, stock.wrapper_codegen
                )
                helion.inductor._register_mps()
                self.assertIs(common.get_scheduling_for_device("mps"), expected)

    def test_template_needs_the_python_wrapper(self):
        # Refused before the template renders: rendering is where a
        # @helion.kernel autotunes.
        for wrapper in ("cpp_wrapper", "fx_wrapper"):
            graph = SimpleNamespace(cpp_wrapper=False, fx_wrapper=False)
            setattr(graph, wrapper, True)
            with (
                self.subTest(wrapper),
                V.set_graph_handler(graph),
                self.assertRaisesRegex(Unsupported, wrapper),
            ):
                HelionScheduling(None).codegen_template(SimpleNamespace(), [], [])


class TestTunerProcess(TestCase):
    """helion.inductor.tuner's parts that need no tuner process (a search in
    one: test_inductor_backend.py)."""

    def test_structural_policy(self):
        # The tuner process runs default_autotuner_fn's search, so a CuTe
        # kernel that names its autotuner_fn keeps the structural policy the
        # default autotuner gets, where another autotuner_fn gets none.
        def policy(**settings):
            # (no reference mode, effort "none" or AOT cache, which take the
            # policy away from every kernel, whatever the environment says)
            settings = Settings(
                backend="cute",
                ref_mode=RefMode.OFF,
                autotune_effort="quick",
                autotune_cache="LocalAutotuneCache",
                **settings,
            )
            return select_structural_policy(settings, [])[2]

        default = policy()
        self.assertIsNotNone(default)
        self.assertEqual(policy(autotuner_fn=tuner.autotuner_fn), default)
        self.assertIsNone(policy(autotuner_fn=lambda *args, **kwargs: None))

        # An autotuner_fn that does not hash, compared by identity.
        @dataclasses.dataclass
        class Unhashable:
            def __call__(self, *args, **kwargs):
                return None

        self.assertIsNone(policy(autotuner_fn=Unhashable()))

    def test_failure(self):
        # An exception of the tuner process's search is raised again here, of
        # its own class (kernel_sequence tunes a kernel alone on a
        # PreludeRefused), with its message, its traceback there the cause.
        try:
            raise PreludeRefused("the prelude cannot reach the benchmark worker")
        except PreludeRefused as error:
            failed = tuner._Failed.capture(error)
            message = str(error)
        restored = failed.restore()
        self.assertIs(type(restored), PreludeRefused)
        self.assertEqual(str(restored), message)
        self.assertIn("raise PreludeRefused(", str(restored.__cause__))

        # One that does not pickle is a RuntimeError naming it.
        class Unpicklable(Exception):
            pass

        restored = tuner._Failed.capture(Unpicklable("lost")).restore()
        self.assertIs(type(restored), RuntimeError)
        self.assertRegex(str(restored), r"Unpicklable: lost$")

    def test_lost_context(self):
        # A launch of the search ended the process's CUDA context, which the next use
        # of the context reports: the parent gets the error, an earlier one if there is
        # one, and starts another process for the next search.
        lost = RuntimeError("CUDA error: device-side assert triggered")
        search = tuner._Search(
            *("key", "path", "kernel", "job"),
            0,
            0,
            "pci",
            {},
            torch.float32,
            {},
            "",
            None,
            False,
            False,
            {},
        )
        for reply, message in (
            (tuner._Found(helion.Config()), "device-side assert"),
            (tuner._Failed.capture(ValueError("no config")), "no config"),
        ):
            replies: list[object] = []
            connection = SimpleNamespace(
                # It takes one search.
                poll=Mock(side_effect=[True]),
                recv=lambda: search,
                send=replies.append,
            )
            with (
                patch.object(tuner, "Connection", return_value=connection),
                patch.object(tuner, "_set_pdeathsig"),
                patch.object(tuner, "_in_tuner", False),
                patch.object(tuner, "_reply", return_value=reply),
                patch.object(torch.cuda, "synchronize", side_effect=lost),
            ):
                tuner.serve(0)
            (failed,) = replies
            self.assertIsInstance(failed, tuner._Failed)
            self.assertIn(message, str(failed.restore()))

    def test_out_of_memory(self):
        # Behind another call, copies of that call's arguments may be what does
        # not fit, as they load or as the baseline runs beside them: a refused
        # prelude, on which kernel_sequence tunes the kernel alone. Alone, the
        # error is the search's own.
        loading = torch.OutOfMemoryError("CUDA out of memory.")
        baseline = helion.exc.InvalidConfig("the reference config failed")
        baseline.__cause__ = loading
        for error in (loading, baseline):
            for behind in (1, 0):
                search = SimpleNamespace(
                    behind=behind,
                    environ=dict(os.environ),
                    default_dtype=torch.get_default_dtype(),
                )
                with patch.object(tuner, "_search", side_effect=error):
                    restored = tuner._reply(search).restore()
                self.assertIs(type(restored), PreludeRefused if behind else type(error))
                self.assertIn("CUDA out of memory.", str(restored.__cause__))
        # Any other failure behind a call is the kernel's own.
        search = SimpleNamespace(
            behind=1,
            environ=dict(os.environ),
            default_dtype=torch.get_default_dtype(),
        )
        with patch.object(tuner, "_search", side_effect=helion.exc.InvalidConfig("x")):
            restored = tuner._reply(search).restore()
        self.assertIs(type(restored), helion.exc.InvalidConfig)


class TestPostGradPass(TestCase):
    def test_chain(self):
        # The pass registered before it still runs, also for cuda_backend
        # "triton", and its uuid stays in the FX graph cache key.
        inner = Recorder()
        helion_pass = HelionPostGradPass(inner)
        gm = torch.fx.symbolic_trace(lambda x: x + 1)
        with config.patch(cuda_backend="triton"):
            helion_pass(gm)
        self.assertEqual(inner.graphs, [gm])
        self.assertEqual(helion_pass.uuid()[1], "recorder")
        # An inner pass that asks to skip caching (uuid None) still does.
        self.assertIsNone(HelionPostGradPass(Recorder(uuid=None)).uuid())

    def test_pre_pass(self):
        # The cat pass runs ahead of Inductor's pattern passes, for
        # cuda_backend "helion" only, also with online softmax off, which only
        # the softmax rewrite reads; the post-grad pass no longer runs it.
        gm = torch.fx.symbolic_trace(lambda x: x + 1)
        graphs = []
        with patch.object(post_grad, "split_cat_reductions", side_effect=graphs.append):
            with config.patch(cuda_backend="helion", online_softmax=False):
                HelionPostGradPrePass()(gm.graph)
                HelionPostGradPass(None)(gm)
            with config.patch(cuda_backend="triton"):
                HelionPostGradPrePass()(gm.graph)
        self.assertEqual(graphs, [gm.graph])

    def test_pre_pass_registration(self):
        # helion.inductor's import adds the pre-pass to Inductor's post-grad
        # custom pre-passes. Registering it again adds it once, after the
        # passes set before it, which keep running.
        def user_pass(graph: torch.fx.Graph) -> None:
            pass

        self.assertTrue(
            any(
                isinstance(p, HelionPostGradPrePass)
                for p in get_custom_graph_passes(config.post_grad_custom_pre_pass)
            )
        )
        with config.patch(post_grad_custom_pre_pass=user_pass):
            post_grad.register_pre_pass()
            post_grad.register_pre_pass()
            passes = config.post_grad_custom_pre_pass
        self.assertEqual(len(passes), 2)
        self.assertIs(passes[0], user_pass)
        self.assertIsInstance(passes[1], HelionPostGradPrePass)

    def test_pre_pass_runs_before_the_pattern_passes(self):
        # An online softmax rewrite in Inductor's pattern passes would leave
        # the softmax over a cat nothing that split_cat_reductions() splits
        # (HelionPostGradPrePass), so the split comes first. x.t() compiles
        # to no kernel, so no C++ compiler runs.
        events = []
        patterns = inductor_post_grad.pass_patterns[0]

        def apply(graph: torch.fx.Graph) -> int:
            events.append("pattern pass")
            return type(patterns).apply(patterns, graph)

        def split(graph: torch.fx.Graph) -> bool:
            events.append("split_cat_reductions")
            return False

        with (
            patch.object(post_grad, "split_cat_reductions", side_effect=split),
            patch.object(patterns, "apply", apply),
            config.patch(cuda_backend="helion", force_disable_caches=True),
        ):
            torch.compile(lambda x: x.t(), backend="inductor")(torch.randn(8, 4))
        self.assertEqual(events, ["split_cat_reductions", "pattern pass"])

    def test_uuid_keys_the_split_k_flags(self):
        # Inductor's key lacks allow_bf16_reduced_precision_reduction's _split_k half,
        # which split_k_reduction reads; the pass's uuid holds it (for cuda_backend
        # "helion" only).
        matmul = torch.backends.cuda.matmul
        saved = (
            matmul.allow_bf16_reduced_precision_reduction,
            matmul.allow_bf16_reduced_precision_reduction_split_k,
        )
        helion_pass = HelionPostGradPass(None)
        uuids = []
        try:
            for flags in ((False, True), (False, False)):
                matmul.allow_bf16_reduced_precision_reduction = flags
                with config.patch(cuda_backend="helion"):
                    uuids.append(helion_pass.uuid())
                with config.patch(cuda_backend="triton"):
                    self.assertIsNone(helion_pass.uuid()[2])
        finally:
            matmul.allow_bf16_reduced_precision_reduction = saved
        self.assertNotEqual(uuids[0], uuids[1])


@torch.library.custom_op("helion_test_inductor_passes::strided_copy", mutates_args=())
def strided_copy(x: torch.Tensor, size: list[int], stride: list[int]) -> torch.Tensor:
    """The elements of x's storage that x.as_strided(size, stride) views,
    which can lie past x's own: a custom op that reads past its operand."""
    return x.as_strided(size, stride).clone()


@strided_copy.register_fake
def _strided_copy_fake(
    x: torch.Tensor, size: list[int], stride: list[int]
) -> torch.Tensor:
    return x.new_empty(size)


@torch.library.custom_op("helion_test::conjugate", mutates_args=())
def _conjugate(x: torch.Tensor) -> torch.Tensor:
    return x.clone().conj()


@_conjugate.register_fake
def _conjugate_fake(x: torch.Tensor) -> torch.Tensor:
    return x.clone().conj()


class TestStridedValues(TestCase):
    def check(self, fn, *args, values, tracing_mode="fake", others=()):
        """`values`: what the views are taken of behind the pass."""
        gm = make_fx(fn, tracing_mode=tracing_mode)(*args)
        post_grad.take_as_strided_of_values(gm.graph)
        gm.graph.lint()
        gm.recompile()
        copies = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.as_strided_copy.default
        )
        # Inductor does not give their input eager's strides.
        self.assertEqual(copies, [])
        views = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.as_strided.default
        )
        self.assertEqual({str(view.args[0].target) for view in views}, values)
        for inputs in (args, *others):
            for got, want in zip(gm(*inputs), fn(*inputs), strict=True):
                self.assertEqual(got.tolist(), want.tolist())
                # A later as_strided() of the result counts in its strides.
                self.assertEqual(got.stride(), want.stride())

    def test_a_view_counts_from_the_start_of_the_value(self):
        # A buffer with y[20:] alone, as Inductor would store it, has no y[1].
        def fn(x):
            y = x * 2
            return [
                y[20:].as_strided((4,), (3,), 1),
                y[20:].as_strided((4,), (3,)),
                y.split(8)[3][2:].as_strided((4,), (1,), 60),
                y.view(4, 16).unbind(0)[2].as_strided((2, 3), (5, 2), 7),
                y[:8].unsqueeze(1).expand(8, 3).as_strided((3,), (9,), 11),
                torch.as_strided_copy(y[20:], (4,), (3,), 1),
                torch.as_strided_copy(y, (3, 4), (1, 3), 1),
            ]

        self.check(fn, torch.arange(64.0), values={"aten.mul.Tensor"})

    def test_views_with_other_elements_than_the_value(self):
        # Their offsets count elements of 2, 4 or 8 bytes.
        def fn(x, z):
            y, w = x * 2, z * 2
            return [
                y[4:].view(torch.int32)[2:].as_strided((4,), (1,), 1),
                y[4:].view(torch.int16).as_strided((4,), (3,), 1),
                w.t()[1:].as_strided((4,), (1,), 0),
                w.conj()[1:].as_strided((4,), (1,), 1),
                w.conj().imag[1:].as_strided((4,), (2,), 1),
                # The storage holds four pairs and a half.
                torch.cat([y, y[:1]])[2:6].view(torch.int64).as_strided((4,), (1,), 0),
            ]

        x = torch.arange(8.0)
        values = {"aten.mul.Tensor", "aten.view.dtype", "aten.cat.default"}
        self.check(fn, x, (x + 1j).view(2, 4), values=values)

    def test_a_value_that_is_a_conjugate_itself(self):
        # Only an op outside of ATen computes one. Views of it as floats clear the bit.
        def fn(x):
            y = _conjugate(x)
            return [
                y[1:].as_strided((4,), (1,), 0),
                y.real[1:].as_strided((4,), (2,), 0),
                y.imag[1:].as_strided((4,), (2,), 1),
            ]

        x = torch.complex(torch.arange(8.0), torch.arange(1.0, 9.0))
        values = {"helion_test.conjugate.default", "aten.view.dtype"}
        self.check(fn, x, values=values)

    def test_a_part_at_a_dynamic_offset(self):
        def fn(x):
            return [(x * 2)[x.size(0) // 2 :: 2].as_strided((8,), (1,))]

        self.check(
            fn,
            torch.arange(64.0),
            values={"aten.mul.Tensor"},
            tracing_mode="symbolic",
            others=[(torch.arange(80.0),), (torch.arange(20.0),)],
        )

    def test_a_part_of_an_input_stays(self):
        # It has no buffer of its own.
        def fn(x):
            return [x[4:].as_strided((4,), (1,), 0)]

        self.check(fn, torch.arange(8.0), values={"aten.slice.Tensor"})


class TestReductionOrder(TestCase):
    def test_reduced_dims_in_memory_order(self):
        # The permutation that puts the reduced dims of the input in the order
        # of their strides, at their own positions: a sum over N, H and W of a
        # channels-last [128, 160, 28, 28] whose H and W are swapped in memory
        # (strides [125440, 1, 160, 4480]) reduces over N, W and H.
        def strided(size, stride):
            return torch.empty_strided(size, stride, dtype=torch.bfloat16)

        swapped = strided((128, 160, 28, 28), (125440, 1, 160, 4480))
        self.assertEqual(memory_order_permutation(swapped, [0, 2, 3]), [0, 1, 3, 2])
        self.assertEqual(memory_order_permutation(swapped, [-1, -2]), [0, 1, 3, 2])
        # Kept dims stay where they are, whatever their strides: over C and H,
        # H (stride 160) comes first, then C (stride 1).
        self.assertEqual(memory_order_permutation(swapped, [1, 2]), [0, 2, 1, 3])
        # Reduced dims in memory order already: NCHW, channels-last.
        nchw = strided((128, 160, 28, 28), (125440, 784, 28, 1))
        self.assertIsNone(memory_order_permutation(nchw, [0, 2, 3]))
        nhwc = strided((128, 160, 28, 28), (125440, 1, 4480, 160))
        self.assertIsNone(memory_order_permutation(nhwc, [0, 2, 3]))
        # A transposed 2-D tensor reduced over every dim (dims None or []).
        transposed = strided((48, 40), (1, 48))
        self.assertEqual(memory_order_permutation(transposed, None), [1, 0])
        self.assertEqual(memory_order_permutation(transposed, []), [1, 0])
        # aten.any.dims keeps every dim for [] (the others reduce them all):
        # nothing to permute.
        self.assertIsNone(
            memory_order_permutation(transposed, [], empty_reduces_all=False)
        )
        self.assertEqual(
            memory_order_permutation(transposed, None, empty_reduces_all=False), [1, 0]
        )
        self.assertEqual(
            tuple(aten.any.dims(torch.ones(2, 3, dtype=torch.bool), []).shape), (2, 3)
        )
        # A dim of one element has no place in memory.
        single = strided((1, 6, 5), (1, 1, 6))
        self.assertIsNone(memory_order_permutation(single, [0, 2]))
        # Three reduced dims, a kept dim between them: [8, 3, 5, 7] stored as
        # [7, 3, 8, 5].
        mixed = strided((8, 3, 5, 7), (5, 40, 1, 120))
        self.assertEqual(memory_order_permutation(mixed, [0, 2, 3]), [3, 1, 0, 2])
        # A 0-dim tensor, which a sum over dim 0 or -1 reduces too.
        scalar = torch.tensor(1.0)
        for dims in ([0], [-1], None):
            self.assertIsNone(memory_order_permutation(scalar, dims))

    def test_registering_again_keeps_one_wrapper(self):
        # helion.inductor._register() runs again in tests: a second wrapper
        # would apply a lowering twice, and permute a reduction's input twice,
        # which undoes a swap of two dims.
        ops = [*REDUCTIONS, SCATTER_ADD, PAD, ONLINE, DIV, *DIV_MODES, COPY]
        before = {op: inductor_lowering.user_lowerings.get(op) for op in ops}
        register_lowerings()
        after = {op: inductor_lowering.user_lowerings.get(op) for op in ops}
        self.assertEqual(after, before)


class TestInPlaceCopies(TestCase):
    """x.copy_(value), of a value that is computed from x."""

    def calls(self, fn):
        """The buffers that each kernel launch of `fn` takes."""
        code = helion_output_code(fn, cuda_tensor(512, 512), cuda_tensor(512, 512))
        launches = re.findall(r"^ +helion_\w+\((.*)\)$", code, re.MULTILINE)
        return [re.findall(r"\b(?:arg|buf)\d+", launch) for launch in launches]

    def test_no_kernel_stores_to_a_tensor_that_it_reads_elsewhere(self):
        # One kernel loaded in0 = x.t() and stored to out0 = x. Its CTAs loaded
        # elements that others had stored.
        def transpose(x, z):
            x.copy_(x.t() + 1)

        def shift(x, z):
            x[1:].copy_((x * 2)[:-1])

        def broadcast(x, z):
            x.copy_(x[:1] * 2)

        def transpose_and_keep(x, z):
            value = x.t() + 1
            x.copy_(value)
            return value @ z

        for fn, kernels in (
            (transpose, 2),
            (shift, 2),
            (broadcast, 2),
            (transpose_and_keep, 3),
        ):
            with self.subTest(fn=fn.__name__):
                calls = self.calls(fn)
                self.assertEqual(len(calls), kernels)
                for buffers in calls:
                    self.assertEqual(len(set(buffers)), len(buffers))

    def test_a_kernel_updates_a_tensor_in_place(self):
        for fn in (
            lambda x, z: x.copy_(x * 2 + z),
            lambda x, z: x.copy_((x * 2).view(-1).view(512, 512)),
            lambda x, z: x.copy_((z + 1).t()),
        ):
            self.assertEqual(len(self.calls(fn)), 1)

    def test_a_target_without_a_buffer(self):
        # diagonal_scatter() copies z.t()[0] to a view of a clone of x that no
        # kernel has stored yet. Asking for its name raised.
        self.calls(lambda x, z: torch.diagonal_scatter(x, z.t()[0]) + 1)

    def test_another_lowering_that_declines(self):
        # Inductor's own lowering then has to copy the buffer, not the view.
        with patch.dict(inductor_lowering.user_lowerings, {COPY: lambda *args: None}):
            register_lowerings()
            (value, copy) = self.calls(lambda x, z: x[1:].copy_((x * 2)[:-1]))
        self.assertEqual(value[1], copy[0])


class TestMaxPoolGradient(TestCase):
    def test_window_count(self):
        # The most windows one input position lies in: one where they do not
        # overlap (kernel 2 and stride 2, kernel 3 and stride 3), two per dim
        # for kernel 3 and stride 2 (four in 2-D), and kernel per dim at
        # stride 1.
        self.assertEqual(window_count([2, 2], [2, 2]), 1)
        self.assertEqual(window_count([3, 3], [2, 2]), 4)
        self.assertEqual(window_count([3, 3], [3, 3]), 1)
        self.assertEqual(window_count([3, 2], [1, 2]), 3)
        self.assertEqual(window_count([7, 7], [1, 1]), 49)

    def test_pool_of(self):
        # The offsets-to-indices node behind the scatter_add's index, through a
        # contiguous clone, views and the unbatched form's unsqueeze; None for
        # an index of any other source.
        def fn(offsets, unbatched, src):
            to_indices = torch.ops.prims._low_memory_max_pool_offsets_to_indices.default
            indices = to_indices(offsets, [2, 2], [8, 8], [2, 2], [0, 0], [1, 1])
            index = indices.contiguous().view(32, 16)
            indices = to_indices(unbatched, [2, 2], [8, 8], [2, 2], [0, 0], [1, 1])
            unsqueezed = indices.unsqueeze(0).contiguous().view(16, 16)
            full = torch.zeros(32, 64)
            return (
                torch.scatter_add(full, 1, index, src),
                torch.scatter_add(full[:16], 1, unsqueezed, src[:16]),
                torch.scatter_add(full, 1, index % 7, src),
            )

        offsets = torch.randint(0, 4, (2, 16, 4, 4), dtype=torch.int8)
        unbatched = torch.randint(0, 4, (16, 4, 4), dtype=torch.int8)
        gm = make_fx(fn)(offsets, unbatched, torch.randn(32, 16))
        pooled, unsqueezed, other = [
            n for n in gm.graph.nodes if n.target is SCATTER_ADD
        ]
        pool = pool_of(pooled.args[2])
        self.assertIsNotNone(pool)
        self.assertEqual(pool.args[1:], ([2, 2], [8, 8], [2, 2], [0, 0], [1, 1]))
        self.assertIsNotNone(pool_of(unsqueezed.args[2]))
        self.assertIsNone(pool_of(other.args[2]))

    def test_positive_zero(self):
        # The fills the gather may drop: 0 and +0.0. A -0.0 keeps its sign
        # where no window adds, and False is no int fill.
        self.assertTrue(positive_zero(0))
        self.assertTrue(positive_zero(0.0))
        self.assertFalse(positive_zero(-0.0))
        self.assertFalse(positive_zero(False))
        self.assertFalse(positive_zero(1.0))

    def test_inert_without_the_helion_backend(self):
        # Other backends' compiles (stock Inductor beside helion.inductor in
        # one process) never reach the gather: it declines before it looks at
        # the graph.
        with config.patch(cuda_backend="triton"):
            self.assertIsNone(max_pool_gradient(None, 1, None, None))

    @staticmethod
    def gradient(width):
        """The scatter_add of a 2 x 2 max pool's gradient into [32, width]
        planes, of 8 x 8 inputs where `width` is 64."""
        to_indices = torch.ops.prims._low_memory_max_pool_offsets_to_indices.default

        def fn(offsets, src):
            indices = to_indices(offsets, [2, 2], [8, 8], [2, 2], [0, 0], [1, 1])
            full = torch.zeros(32, width, device=src.device)
            return torch.scatter_add(full, 1, indices.contiguous().view(32, 16), src)

        return fn

    def test_gathers_the_pools_own_planes(self):
        # A gather in one kernel, with no atomic add; planes that are not
        # the pool's input (65 wide) keep the scatter.
        for width, gathered in ((64, True), (65, False)):
            with self.subTest(width=width):
                sources = helion_sources(
                    self.gradient(width),
                    cuda_tensor(2, 16, 4, 4, dtype=torch.int8),
                    cuda_tensor(32, 16),
                    backend="triton",
                    assert_indirect_indexing=False,
                )
                self.assertEqual(not any("atomic" in s for s in sources), gathered)

    def test_dynamic_batch_declines(self):
        # A pool over a dynamic batch: helion.inductor declines its dynamic
        # size with Unsupported, where int() of a symbolic size would fail.
        to_indices = torch.ops.prims._low_memory_max_pool_offsets_to_indices.default

        def fn(offsets, src):
            indices = to_indices(offsets, [2, 2], [8, 8], [2, 2], [0, 0], [1, 1])
            full = torch.zeros(offsets.shape[0] * 16, 64, device=src.device)
            return torch.scatter_add(full, 1, indices.contiguous().view(-1, 16), src)

        mode, s0 = symbolic_size(2)
        offsets = cuda_tensor(s0, 16, 4, 4, dtype=torch.int8, mode=mode)
        src = cuda_tensor(s0 * 16, 16, mode=mode)
        with self.assertRaisesRegex(Exception, "Unsupported: dynamic_shape"):
            helion_sources(
                fn, offsets, src, backend="triton", assert_indirect_indexing=False
            )

    def test_keyword_arguments_decline(self):
        # A scatter_add, or the pool's offsets_to_indices, whose arguments a
        # post-grad pass passes as keywords keeps the scatter, where the
        # pool's arguments read by position would fail ("ValueError: not
        # enough values to unpack (expected at least 5, got 4)").
        to_indices = torch.ops.prims._low_memory_max_pool_offsets_to_indices.default
        names = ("kernel_size", "input_size", "stride", "padding", "dilation")
        for keywords in (
            Keywords(SCATTER_ADD, "dim", "index", "src"),
            Keywords(to_indices, *names),
        ):
            with self.subTest(str(keywords.target)):
                sources = helion_sources(
                    self.gradient(64),
                    cuda_tensor(2, 16, 4, 4, dtype=torch.int8),
                    cuda_tensor(32, 16),
                    backend="triton",
                    assert_indirect_indexing=False,
                    post_grad_custom_post_pass=keywords,
                )
                self.assertTrue(any("atomic" in s for s in sources))

    def test_keeps_a_cpu_scatter(self):
        # A CPU graph that cuda_backend "helion" compiles keeps Inductor's
        # scatter; the compile stops once its output code is written. Inductor
        # falls back to aten's scatter_reduce_ on the CPU only with
        # cpp.fallback_scatter_reduce_sum on and where more than one thread may
        # run (use_scatter_fallback()), which an xdist worker given one OpenMP
        # thread (test/conftest.py) is not: the patch keeps the fallback there.
        codes = []

        def capture(code):
            codes.append(code)
            raise RuntimeError("written")

        offsets = torch.randint(0, 4, (2, 16, 4, 4), dtype=torch.int8)
        src = torch.randn(32, 16)
        gm = make_fx(self.gradient(64), tracing_mode="fake")(offsets, src)
        with (
            fresh_cache(),
            patch.object(GraphLowering, "save_output_code", capture),
            config.patch(
                {
                    "cuda_backend": "helion",
                    "cpp.dynamic_threads": True,
                    "cpp.fallback_scatter_reduce_sum": True,
                }
            ),
            self.assertRaisesRegex(Exception, "written"),
        ):
            compile_fx(gm, [offsets, src])
        (code,) = codes
        self.assertIn("aten.scatter_reduce_", code)


# The copy of a pad's transpose (helion.inductor.lowering.transposed_pads):
# one load of the stored pad, one store.
TRANSPOSED_COPY = re.compile(r"tmp0 = in0\[tile_y, tile_x\][^\n]*\n\s+out0\[")


def pad_value(*x):
    """A pointwise value of six inputs, which Inductor stores for its pads."""
    return x[0] + x[1] * x[2] - x[3] / (1 + x[4].abs()) + x[5]


class TestTransposedPads(TestCase):
    """A pad and its transposes of one value, compiled on the CPU: the value
    computed into the pad and the transposes copying it, or the declines."""

    def sources(self, fn, *shapes):
        args = list(starmap(cuda_tensor, shapes))
        return helion_sources(fn, *args, backend="triton")

    def test_computed_into_the_pad(self):
        def fn(*x):
            z = pad_value(*x)
            return F.pad(z.t(), (0, 0, 0, 3)), F.pad(z, (0, 3))

        sources = self.sources(fn, *[(16, 37)] * 6)
        self.assertEqual(len(sources), 3)
        self.assertTrue(any(TRANSPOSED_COPY.search(s) for s in sources))

    def test_another_reader_keeps_the_stored_value(self):
        # z read by z.sum(-1) too, or the parent of the view the pads read:
        # z stays stored beside its sum, and one kernel writes both pads
        # from it, where computing z into the pad takes three kernels.
        def summed(*x):
            z = pad_value(*x)
            return F.pad(z.t(), (0, 0, 0, 3)), F.pad(z, (0, 3)), z.sum(-1)

        def viewed(*x):
            z = pad_value(*x)
            v = z.reshape(2, 8, 37)
            return F.pad(v.permute(0, 2, 1), (0, 3)), F.pad(v, (0, 0, 0, 3)), z.sum(-1)

        for fn in (summed, viewed):
            with self.subTest(fn.__name__):
                sources = self.sources(fn, *[(16, 37)] * 6)
                self.assertEqual(len(sources), 2)
                self.assertIn("torch.sum(", sources[0])

    def test_other_padding_pads_its_own(self):
        # A transpose padded by 2 beside the pad by 3: its own pad of the
        # stored value, [39, 16], not a copy of the pad's [40, 16].
        def fn(*x):
            z = pad_value(*x)
            return F.pad(z.t(), (0, 0, 0, 2)), F.pad(z, (0, 3))

        sources = self.sources(fn, *[(16, 37)] * 6)
        self.assertFalse(any(TRANSPOSED_COPY.search(s) for s in sources))
        self.assertTrue(any("hl.tile([39, 16])" in s for s in sources))

    def test_a_transpose_read_by_a_matmul(self):
        # z.t() read by a matmul, not a pad: no pad of it is copied.
        def fn(*args):
            *x, w = args
            z = pad_value(*x)
            return F.pad(z, (0, 3)), z.t() @ w

        sources = self.sources(fn, *[(16, 37)] * 6, (16, 8))
        self.assertFalse(any(TRANSPOSED_COPY.search(s) for s in sources))

    def test_a_keyword_dim_of_a_view(self):
        # z.unsqueeze(0) padded and transposed copies the pad; with its dim
        # a keyword, as a post-grad pass may pass it, the pads decline, where
        # the view lowered again without its dim would fail ("TypeError:
        # unsqueeze() missing 1 required positional argument: 'dim'").
        def fn(*x):
            z = pad_value(*x).unsqueeze(0)
            return F.pad(z.permute(0, 2, 1), (0, 0, 0, 3)), F.pad(z, (0, 3))

        args = [cuda_tensor(16, 37) for _ in range(6)]
        for keywords in (None, Keywords(aten.unsqueeze.default, "dim")):
            sources = helion_sources(
                fn, *args, backend="triton", post_grad_custom_post_pass=keywords
            )
            copied = any(TRANSPOSED_COPY.search(s) for s in sources)
            self.assertEqual(copied, keywords is None)

    def test_a_declined_pad_goes_to_the_replaced_lowering(self):
        # A user's lowering of aten.constant_pad_nd that this one replaced
        # lowers every pad it declines (all of them for another backend).
        calls = []

        def users(*args):
            calls.append(args)
            return "padded"

        graph = GraphLowering(torch.fx.symbolic_trace(lambda x: x + 1))
        with V.set_graph_handler(graph), config.patch(cuda_backend="triton"):
            self.assertEqual(lowering_of_pads(users)("x", [0, 3]), "padded")
        self.assertEqual(calls, [("x", [0, 3])])


class TestComplexOutputs(TestCase):
    def test_a_real_value_converted_to_complex_is_stored_by_its_producer(self):
        # A residual LayerNorm whose output the graph returns as it is and as
        # complex64 (GoogleFnet's): the LayerNorm's kernel stores the complex
        # output through its real view, the real part and a zero imaginary
        # part, where Inductor's copy fallback read the output again in a pass
        # of its own (buf4.copy_(buf3)).
        def fnet(x, res, w, b):
            y = F.layer_norm(x + res, (768,), w, b, 1e-12)
            return y, y.to(torch.complex64)

        args = [cuda_tensor(64, 768), cuda_tensor(64, 768)]
        args += [cuda_tensor(768), cuda_tensor(768)]
        code = helion_output_code(fnet, *args)
        (source,) = helion_sources(fnet, *args)
        self.assertIn("out1[tile_x, :, 0] = tmp20", source)
        self.assertIn("out1[tile_x, :, 1] = torch.zeros_like(tmp20)", source)
        self.assertNotIn("cute_ptxas_opt_level", source)
        self.assertIn("torch.view_as_real(buf", code)
        self.assertNotIn(".copy_(", code)

    def test_other_conversions_keep_the_copy(self):
        # Declines: an integer value, and a complex one (a copy of complex
        # values), keep Inductor's lowering.
        def to_complex(x):
            return (x + 1).to(torch.complex64)

        for dtype in (torch.int32, torch.complex64):
            with self.subTest(dtype=dtype):
                code = helion_output_code(to_complex, cuda_tensor(64, 32, dtype=dtype))
                self.assertNotIn("view_as_real", code)
        # So does a value of one element, 0-d or with every dim of size 1,
        # whose store has no tile beside the part.
        for one in (
            lambda x: x.sum().to(torch.complex64),
            lambda x: x.sum().reshape(1).to(torch.complex64),
            lambda x: x.sum(0, keepdim=True).reshape(1, 1).to(torch.complex64),
        ):
            code = helion_output_code(one, cuda_tensor(64))
            self.assertNotIn("view_as_real", code)
            self.assertNotIn("[(), ", code)


class TestExplicitCasts(TestCase):
    @staticmethod
    def sources(fn, x, **options):
        # Through Dynamo, whose source for the conversion that softmax makes of
        # its input is the softmax. The make_fx of helion_sources() alone has it
        # as a cast.
        gm = torch._dynamo.export(fn)(torch.empty(x.shape, dtype=x.dtype)).graph_module
        with torch.fx.traceback.preserve_node_meta():
            return helion_sources(torch.fx.Interpreter(gm).run, x, **options)

    def test_every_spelling_rounds(self):
        dtype = torch.bfloat16
        explicit = {
            "to": lambda x: x.to(dtype),
            "type": lambda x: x.type(dtype),
            "as_tensor": lambda x: torch.as_tensor(x, dtype=dtype),
            "asarray": lambda x: torch.asarray(x, dtype=dtype),
            "tensor": lambda x: torch.tensor(x, dtype=dtype),
            "overload": lambda x: torch.ops.aten.to.dtype(x, dtype),
            "packet": lambda x: torch.ops.prims.convert_element_type(x, dtype),
        }
        implicit = {
            "softmax": lambda x: torch.softmax(x, -1, dtype=dtype),
            "sum": lambda x: torch.sum(x, -1, dtype=dtype),
        }
        for name, fn in {**explicit, **implicit}.items():
            with self.subTest(name):
                (code,) = self.sources(
                    lambda x, fn=fn: fn(x).float() * 256.0, cuda_tensor(32, 128)
                )
                self.assertEqual(".to(torch.bfloat16)" in code, name in explicit, code)

    def test_the_body_of_a_foreach_map_rounds(self):
        # The cast in the body, not the conversion that ends its silu.
        for fn in (lambda t: t.half() * 2, lambda t: F.silu(t.half()) * 2):
            (code,) = self.sources(
                lambda x, fn=fn: torch.isnan(foreach_map(fn, [x])[0]), cuda_tensor(32)
            )
            self.assertEqual(code.count(".to(torch.float16)"), 1, code)

    def test_a_power_of_two_scale_rounds_to_fp16(self):
        # (on Triton: CuTe refuses the bit cast that decodes it)
        (code,) = self.sources(
            lambda x: x.view(torch.float8_e8m0fnu).half().float(),
            cuda_tensor(32, dtype=torch.uint8),
            backend="triton",
        )
        self.assertEqual(code.count(".to(torch.float16)"), 1, code)

    def test_a_graph_without_dynamo_rounds(self):
        # The cast of a make_fx graph, not the conversion that ends silu.
        def doubled(x):
            return torch.isnan(x.half() * 2)

        def prim(x):
            y = torch.ops.prims.convert_element_type.default(x, torch.float16)
            return torch.isnan(y * 2)

        def silu(x):
            return torch.isnan(F.silu(x.half()) * 2)

        def mapped(x):
            return torch.isnan(foreach_map(lambda t: F.silu(t.half()) * 2, [x])[0])

        # (make_fx does not trace a foreach_map of a Python function)
        gm = torch._dynamo.export(mapped)(torch.empty(32)).graph_module
        for fn in (doubled, prim, silu, torch.fx.Interpreter(gm).run):
            (code,) = helion_sources(fn, cuda_tensor(32))
            self.assertEqual(code.count(".to(torch.float16)"), 1, code)

    def test_a_store_rounds_the_cast(self):
        def direct(x):
            return x.bfloat16()

        def select(x):
            return torch.where(x > 0, x.bfloat16(), -1.0)

        def pad(x):
            return F.pad(x.bfloat16().T, (0, 3))

        def summed(x):
            y = x.bfloat16()
            return y, y.float().sum(0)

        def returned(x):
            y = x.bfloat16()
            return y, y.float()

        # HelionKernel.store_rounds(): the store rounds, unless another node
        # of the kernel reads what it stores.
        x = cuda_tensor(32, 128)
        for fn, casts in (direct, 0), (select, 0), (pad, 0), (summed, 1), (returned, 1):
            with self.subTest(fn=fn.__name__):
                (code,) = self.sources(fn, x)
                cast = r"tmp\d+ = tmp\d+\.to\(torch\.bfloat16\)\n"
                self.assertEqual(len(re.findall(cast, code)), casts, code)
                self.assertRegex(code, r"out0\[.+\] = tmp\d+\.to\(torch\.bfloat16\)")

    def test_a_cast_to_an_integer_stays(self):
        # Under emulation Inductor lowers x.to(torch.int32) for a bf16 x as it
        # does a downcast. Left to the store, torch.where(m, x, y) would round
        # an int32 y of 16777217 to fp32.
        (code,) = helion_sources(
            lambda x, m, y: torch.where(m, x.to(torch.int32), y),
            cuda_tensor(32, dtype=torch.bfloat16),
            cuda_tensor(32, dtype=torch.bool),
            cuda_tensor(32, dtype=torch.int32),
            emulate_precision_casts=True,
        )
        self.assertRegex(code, r"tmp\d+ = tmp\d+\.to\(torch\.int32\)")

    def test_a_pad_fuses_into_the_cast(self):
        # restore_conversions(): the sum and the padded sum, no kernel for the
        # pad's zeros.
        sources = self.sources(
            lambda x: F.pad(x.sum(0), (0, 3)).bfloat16(), cuda_tensor(32, 128)
        )
        self.assertEqual(len(sources), 2)

    def test_another_copy_calls_aten(self):
        # lower_to_copy() is in Inductor's table for the compiles of every
        # backend. No decomposition replaces this copy.
        def copy(x):
            channels_last = torch.channels_last
            return torch.ops.aten._to_copy.default(x, memory_format=channels_last)

        x = torch.randn(2, 3, 4, 5)
        result = compile_fx(make_fx(copy)(x), [x], decompositions={})(x)
        self.assertTrue(torch.equal(result, x))
        self.assertTrue(result.is_contiguous(memory_format=torch.channels_last))


class TestPaddedSoftmax(TestCase):
    """A padded softmax compiled on the CPU
    (helion.inductor.lowering.padded_softmax): one kernel over the padded
    rdims, or the two of the declines."""

    def sources(self, fn, *shapes, dtype=torch.float32):
        return helion_sources(fn, *(cuda_tensor(*s, dtype=dtype) for s in shapes))

    def test_swin_softmax_pad(self):
        # Swin's windowed attention: the softmax over rdims of 10 of scores a
        # bias and a mask are added to, made bfloat16, its batch dims merged
        # and padded to 13 x 12: one kernel over rdims of 13.
        def fn(scores, bias, mask):
            x = scores[:, :, :10, :10] + bias + mask[:, None]
            p = torch.softmax(x.float(), -1).to(torch.bfloat16)
            return F.pad(p.reshape(-1, 10, 10), [0, 3, 0, 2])

        (source,) = self.sources(
            fn, (6, 4, 12, 12), (4, 10, 10), (6, 10, 10), dtype=torch.bfloat16
        )
        self.assertIn("torch.amax(", source)
        self.assertIn("out0[tile_z, tile_y, tile_x, :]", source)

    def test_pad_value_and_dims(self):
        # A pad of the rdim alone, of the leading dims alone, at both ends,
        # with another value, through an expand to its own shape; over fp16.
        for pads, value in (([0, 4], 0.0), ([0, 0, 2, 1], -1.5), ([1, 2, 3, 0], 2.0)):
            fn = functools.partial(self.padded, pads, value)
            with self.subTest(pads=pads):
                self.assertEqual(len(self.sources(fn, (3, 7, 9))), 1)
        half = functools.partial(self.padded, [0, 3], 0.0)
        self.assertEqual(len(self.sources(half, (3, 7, 9), dtype=torch.float16)), 1)

    @staticmethod
    def padded(pads, value, x):
        p = torch.softmax(x, -1).expand(x.shape)
        return F.pad(p, pads, value=value)

    @staticmethod
    def shared(x):
        p = torch.softmax(x, -1)
        return F.pad(p, [0, 2]), p * 2

    def test_a_complex_conversion_has_the_strides_of_the_pad(self):
        # With those of the unpadded probabilities, (24, 8, 1), the two padded
        # elements of a row would be the first two of the next one.
        def fn(x):
            p = torch.softmax(x, -1).to(torch.complex64).to(torch.float32)
            return F.pad(p, [0, 2])

        code = helion_output_code(fn, cuda_tensor(2, 3, 8))
        buffer = "empty_strided_cuda((2, 3, 10), (30, 10, 1), torch.complex64)"
        self.assertIn(buffer, code)

    def test_declines(self):
        # A crop (negative pad), a softmax over another dim than the last,
        # a softmax another op reads too, a view that merges the rdim, and
        # probabilities made integers: the reductions' kernel and the pad's.
        fns = [
            lambda x: F.pad(torch.softmax(x, -1), [0, -2]),
            lambda x: F.pad(torch.softmax(x, 1), [0, 2]),
            self.shared,
            lambda x: F.pad(torch.softmax(x, -1).reshape(4, 48), [0, 2]),
            lambda x: F.pad(torch.softmax(x, -1).to(torch.int64), [0, 2], value=3),
        ]
        for i, fn in enumerate(fns):
            with self.subTest(i):
                self.assertGreater(len(self.sources(fn, (4, 6, 8))), 1)

    def test_scores_written_into_decline(self):
        # Scores something writes into before the pad (an index_put into them
        # after the softmax, in place), and scores a scatter computed (it
        # writes into the buffer it stores): the padded softmax would read
        # that buffer, so the pad pads the lowered softmax (no masked load).
        def written_after(x, v):
            s = x * 2
            p = torch.softmax(s, -1)
            s[torch.arange(0, 4, 2, device=x.device)] = v
            return F.pad(p, [0, 3]), s

        def scattered(x, v):
            idx = torch.arange(0, 4, 2, device=x.device)
            s = (x * 2).index_put((idx,), v)
            return F.pad(torch.softmax(s, -1), [0, 3]), s

        for fn in (written_after, scattered):
            with self.subTest(fn.__name__):
                sources = self.sources(fn, (4, 6, 8), (6, 8))
                self.assertNotIn("extra_mask", "\n".join(sources))


class TestInductorDivisionModes(TestCase):
    def test_float_floor_takes_out_the_remainder(self):
        def fn(x, y):
            return x // y, torch.div(x, 0.1, rounding_mode="floor")

        for backend in ("triton", "cute"):
            with self.subTest(backend=backend):
                x = cuda_tensor(3, 17, dtype=torch.bfloat16).t()
                y = cuda_tensor(3, dtype=torch.float32)
                (source,) = helion_sources(fn, x, y, backend=backend)
                self.assertIn("torch.fmod(", source)
                self.assertIn("hl._div_rn(", source)
                self.assertIn("hl._mul_rn(", source)

    def test_tensor_quotient_rounds_before_truncation(self):
        def fn(x, y):
            return torch.div(x, y, rounding_mode="trunc")

        x = cuda_tensor(3, 17, dtype=torch.float16).t()
        y = cuda_tensor(3, dtype=torch.float16)
        (source,) = helion_sources(fn, x, y)
        self.assertRegex(
            source, r"(?s)hl\._div_rn\(.*\.to\(torch\.float16\).*torch\.trunc\("
        )

    def test_symbolic_operand_declines(self):
        for fn in (lambda x: x // x.shape[1], lambda x: x.shape[1] // x):
            mode, size = symbolic_size(4)
            x = cuda_tensor(8, size, mode=mode)
            with self.assertRaisesRegex(Exception, "Unsupported: dynamic_shape"):
                helion_sources(fn, x, backend="triton")

    def test_other_divisions_go_to_the_replaced_lowering(self):
        def replaced(a, b, *, rounding_mode):
            return a, b, rounding_mode

        lowering = lowering_of_division_modes(replaced)
        for backend, mode in (("triton", "floor"), ("helion", None)):
            with config.patch(cuda_backend=backend):
                self.assertEqual(lowering(1, 2, rounding_mode=mode), (1, 2, mode))


class TestSoftmaxDivision(TestCase):
    """A softmax's division by its sum compiled on the CPU
    (helion.inductor.lowering.softmax_division): the product with the sum's
    reciprocal, or the division where it declines."""

    def sources(self, fn, *shapes, dtype=torch.float32):
        tensors = (cuda_tensor(*s, dtype=dtype) for s in shapes)
        return "\n".join(helion_sources(fn, *tensors))

    def assertNormalized(self, source):
        """The softmax in `source` multiplies by its sum's reciprocal, as a
        softmax over [7, 100] does on an NVIDIA build:

            tmp5 = torch.sum(tmp4, -1)
            tmp6 = torch.reciprocal(tmp5)
            tmp7 = tmp6.reshape([tile_x, 1])
            tmp8 = tmp4 * tmp7

        A ROCm build keeps the division (reciprocal_applies()): its float32 /
        is not div.full, it rounds the quotient once where the product rounds
        twice, so there the same softmax reads

            tmp5 = torch.sum(tmp4, -1)
            tmp6 = tmp5.reshape([tile_x, 1])
            tmp7 = tmp4 / tmp6

        So does ref eager mode (HELION_INTERPRET=1, ieee_division()), whose
        kernels run in eager PyTorch."""
        if torch.version.hip is None and not in_ref_eager_mode():
            self.assertIn("torch.reciprocal(", source)
            self.assertNotIn(" / ", source)
        else:
            self.assertNotIn("torch.reciprocal(", source)
            self.assertIn(" / ", source)

    def test_softmax_multiplies_by_the_reciprocal(self):
        # One block over an rdim of 100, which is no power of 2; a loop
        # over an rdim of 40000; a softmax over dim 1 of a 3-D transposed
        # input; bf16 scores made float32 and back; Swin's padded softmax: the
        # sum's reciprocal, and no division left (the division on a ROCm
        # build, assertNormalized()).
        def padded(x):
            return F.pad(torch.softmax(x, -1).to(torch.bfloat16), [0, 3, 0, 2])

        cases = [
            (lambda x: torch.softmax(x, -1), (7, 100), torch.float32),
            (lambda x: torch.softmax(x, -1), (3, 40000), torch.float32),
            (lambda x: torch.softmax(x.transpose(1, 2), 1), (2, 9, 30), torch.float32),
            (
                lambda x: torch.softmax(x.float(), -1).to(torch.bfloat16),
                (5, 3, 49),
                torch.bfloat16,
            ),
            (padded, (4, 10, 10), torch.float32),
        ]
        for i, (fn, shape, dtype) in enumerate(cases):
            with self.subTest(i):
                self.assertNormalized(self.sources(fn, shape, dtype=dtype))

    def test_one_block_has_no_guards(self):
        # A softmax over one block: its max and its sum of exps, with no
        # select of an rdim of -inf (whose sum is NaN without one).
        source = self.sources(lambda x: torch.softmax(x, -1), (7, 100))
        self.assertNotIn("torch.where(", source)
        self.assertNotIn('float("-inf")', source)

    def test_ieee_division_keeps_the_division(self):
        # Helion's IEEE division of CuTe kernels (HELION_CUTE_EXACT_DIVISION)
        # rounds the quotient once: the CuTe softmax keeps it, the Triton one
        # (which the setting leaves alone) takes the reciprocal (keeps the
        # division on a ROCm build, assertNormalized()), and the setting is
        # part of the FX graph cache key.
        softmax = lambda x: torch.softmax(x, -1)  # noqa: E731

        def uuid(exact, backend):
            # Ref eager mode keeps the division whatever the setting.
            env = {
                "HELION_CUTE_EXACT_DIVISION": "1" if exact else "0",
                "HELION_INTERPRET": "0",
            }
            with (
                patch.dict(os.environ, env),
                config.patch(cuda_backend="helion"),
                helion_config.patch(backend=backend),
            ):
                return HelionPostGradPass(None).uuid()

        with patch.dict(os.environ, {"HELION_CUTE_EXACT_DIVISION": "1"}):
            cute = self.sources(softmax, (7, 100))
            triton = "\n".join(
                helion_sources(softmax, cuda_tensor(7, 100), backend="triton")
            )
        self.assertNotIn("torch.reciprocal(", cute)
        self.assertIn(" / ", cute)
        self.assertNormalized(triton)
        self.assertNotEqual(uuid(True, "cute"), uuid(False, "cute"))
        self.assertEqual(uuid(True, "triton"), uuid(False, "triton"))

    def test_ref_eager_mode_keeps_the_division(self):
        # Ref eager mode (HELION_INTERPRET=1) runs the kernels in eager
        # PyTorch, whose float32 division rounds the quotient once: the
        # softmax keeps it on either backend, and the mode is part of the FX
        # graph cache key.
        softmax = lambda x: torch.softmax(x, -1)  # noqa: E731

        def uuid(interpret):
            with (
                patch.dict(os.environ, {"HELION_INTERPRET": "1" if interpret else "0"}),
                config.patch(cuda_backend="helion"),
                helion_config.patch(backend="triton"),
            ):
                return HelionPostGradPass(None).uuid()

        with patch.dict(os.environ, {"HELION_INTERPRET": "1"}):
            for backend in ("cute", "triton"):
                with self.subTest(backend):
                    source = "\n".join(
                        helion_sources(softmax, cuda_tensor(7, 100), backend=backend)
                    )
                    self.assertNotIn("torch.reciprocal(", source)
                    self.assertIn(" / ", source)
        self.assertNotEqual(uuid(True), uuid(False))

    def test_division_reads_the_kernels_backend(self):
        # ieee_division() reads the settings of helion.inductor's own backend:
        # HELION_BACKEND=tileir has it write Triton kernels
        # (config._default_backend()), which need no ENABLE_TILE, and their
        # softmax takes the reciprocal (keeps the division on a ROCm build,
        # assertNormalized()).
        env = {"HELION_BACKEND": "tileir", "ENABLE_TILE": "0", "HELION_INTERPRET": "0"}
        with patch.dict(os.environ, env):
            sources = helion_sources(
                lambda x: torch.softmax(x, -1), cuda_tensor(7, 100), backend="triton"
            )
            self.assertNormalized("\n".join(sources))

    def test_declines(self):
        # A float64 softmax and exps over a sum without the max subtracted:
        # the division stays.
        def unnormalized(x):
            e = x.exp()
            return e / e.sum(-1, keepdim=True)

        for i, (fn, dtype) in enumerate(
            [
                (lambda x: torch.softmax(x, -1), torch.float64),
                (unnormalized, torch.float32),
            ]
        ):
            with self.subTest(i):
                source = self.sources(fn, (7, 100), dtype=dtype)
                self.assertNotIn("torch.reciprocal(", source)
                self.assertIn(" / ", source)

    def test_int64_indexed_softmax_keeps_the_division(self):
        # Scores of 2**31 elements make Helion index the kernel with Int64:
        # its one block keeps the division and the -inf guards (the NaN
        # where() after the sum).  At 2**31 - 1 elements (a prime, so one
        # dim, a split) the kernel is indexed with Int32 and takes the
        # reciprocal, and so does one block just under the boundary, without
        # the guards (on a ROCm build both keep the division,
        # assertNormalized(), and the block drops its guards all the same).
        def softmax(x):
            return torch.softmax(x.float(), -1).to(torch.bfloat16)

        wide = self.sources(softmax, (16384, 131072), dtype=torch.bfloat16)
        self.assertNotIn("torch.reciprocal(", wide)
        self.assertIn(" / ", wide)
        self.assertIn('float("nan")', wide)
        split = self.sources(softmax, (2**31 - 1,), dtype=torch.bfloat16)
        self.assertNormalized(split)
        block = self.sources(softmax, (16383, 131072), dtype=torch.bfloat16)
        self.assertNormalized(block)
        self.assertNotIn('float("nan")', block)


@unittest.skipIf(torch.version.hip is not None, "AMD's GPUs keep the fp64 quotient")
class TestRoundedQuotients(TestCase):
    """An fp64 quotient that is rounded to fp32, compiled on the CPU
    (helion.inductor.lowering.rounded_quotients)."""

    def source(self, fn, *dtypes, backend="cute"):
        args = (cuda_tensor(37, 130, dtype=dtype) for dtype in dtypes)
        (source,) = helion_sources(fn, *args, backend=backend)
        return source

    def test_scale_divides_in_fp32(self):
        def fn(x):
            return (448.0 / torch.clamp(x.double(), min=1e-12)).float()

        for backend in ("cute", "triton"):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(backend=backend, dtype=dtype):
                    source = self.source(fn, dtype, backend=backend)
                    self.assertNotIn("float64", source)
                    self.assertRegex(
                        source,
                        r"(?s)(tmp\d+) = 448\.0\n"
                        r" +(tmp\d+) = hl\.full\(\[\], \1, dtype=torch\.float32\)\n"
                        r" +(tmp\d+) = hl\._div_rn\(\2, (tmp\d+)\)\n"
                        # The fp32 number next to 1e-12 is below it.
                        r" +(tmp\d+) = 9\.999999960041972e-13\n"
                        r" +(tmp\d+) = \4 <= \5\n"
                        # The fp32 number next to 448 / 1e-12.
                        r" +(tmp\d+) = 447999985582080\.0\n"
                        r" +(tmp\d+) = torch\.where\(\6, \7, \3\)\n"
                        r" +(tmp\d+) = torch\.isnan\(\4\)\n"
                        r" +tmp\d+ = torch\.where\(\9, \4, \8\)",
                    )

    def test_forms(self):
        def both_bounds(x):
            return (3.0 / torch.clamp(x.double(), 0.25, 1e12)).float()

        def of_a_tensor(x):
            return (torch.full((), 0.75, dtype=torch.float64) / x.double()).float()

        source = self.source(both_bounds, torch.float32)
        self.assertNotIn("float64", source)
        # 0.25 is an fp32 number. The one next to 1e12 is below it.
        self.assertRegex(source, r"= 0\.25\n(.*\n)? +tmp\d+ = torch\.maximum\(")
        self.assertRegex(source, r"= 999999995904\.0\n +tmp\d+ = tmp\d+ > tmp\d+")
        # Without a reciprocal the dividend may be less than one.
        source = self.source(of_a_tensor, torch.float32)
        self.assertNotIn("float64", source)
        self.assertNotIn("torch.where(", source)
        self.assertIn("hl._div_rn(", source)
        # Below 1e-30 the divisor is -1e-30.
        source = self.source(
            lambda x: (2.0 / -torch.clamp(x.double().abs(), 1e-30, 8.0)).float(),
            torch.float32,
        )
        self.assertNotIn("float64", source)
        self.assertRegex(source, r"= -2\.0000000\d+e\+30\n")
        # fp32 has an infinity for this bound, and 0 for the quotient there.
        largest = torch.finfo(torch.float64).max
        source = self.source(
            lambda x: (2.0 / torch.clamp(x.double(), max=largest)).float(),
            torch.float32,
        )
        self.assertNotIn("float64", source)
        self.assertRegex(source, r'= float\("inf"\)\n +tmp\d+ = tmp\d+ >= tmp\d+')
        # Both operands are values, one of them a row's. An integer is no NaN.
        for dtype in (torch.bfloat16, torch.int16):
            (source,) = helion_sources(
                lambda x, y: (x.double() / torch.clamp(y.double(), min=0.5)).float(),
                cuda_tensor(37, 130),
                cuda_tensor(37, 1, dtype=dtype),
            )
            self.assertNotIn("float64", source)
            self.assertIn("hl._div_rn(", source)
            for op in ("torch.isnan(", "torch.where("):
                self.assertEqual(source.count(op), int(dtype.is_floating_point))

    def test_a_host_that_flushes_subnormal_numbers(self):
        def source(flush):
            if not torch.set_flush_denormal(flush):
                self.skipTest("the host has no such mode")
            return self.source(
                lambda x: (1.0 / torch.clamp(x.double(), min=1e-38)).float(),
                torch.float32,
            )

        # The mode is the thread's. The one of this test ends with it.
        with ThreadPoolExecutor(max_workers=1) as thread:
            usual, flushing = [thread.submit(source, x).result() for x in (False, True)]
        # An _fp32() that rounds through a CPU tensor gives 0 for the bound on such a host,
        # and the lowering would take the program there only.
        self.assertIn("float64", usual)
        self.assertEqual(flushing, usual)

    def test_views_between_the_steps(self):
        # A view of an fp64 value, a transpose or an expand is no op of the kernel.
        def fn(x):
            divisor = torch.clamp(x.double().view(-1, 10), min=1e-12).t()
            return (448.0 / divisor)[:, None, :].expand(-1, 3, -1).float()

        for backend in ("cute", "triton"):
            with self.subTest(backend):
                source = self.source(fn, torch.float32, backend=backend)
                self.assertNotIn("float64", source)
                self.assertIn("hl._div_rn(", source)

    def test_declines(self):
        def kept(x):
            quotient = 448.0 / x.double()
            return quotient.float(), quotient

        cases = {
            # No fp32 number.
            "dividend": (lambda x: (448.1 / x.double()).float(), torch.float32),
            # 147 * 2**-30 / (49 * 2**120) depends on the rounding of the reciprocal.
            "reciprocal": (lambda x: (0.5 / x.double()).float(), torch.float32),
            # A product with 1 / 98, which is no fp64 number.
            "divisor": (lambda x: (x.double() / 98.0).float(), torch.float32),
            "another reader": (kept, torch.float32),
            "another dtype": (lambda x: (448.0 / x.double()).half(), torch.float32),
            "beyond the bound": (
                lambda x: (x.double() / torch.clamp(x.double(), min=1e-12)).float(),
                torch.float32,
            ),
            "beyond the dividend's bound": (
                lambda x: (torch.clamp(x.double(), max=1e-12) / x.double()).float(),
                torch.float32,
            ),
            # A host that flushes subnormal numbers can write 0 for these three.
            "subnormal bound": (
                lambda x: (1.0 / torch.clamp(x.double(), min=2.0**-127)).float(),
                torch.float32,
            ),
            "subnormal quotient at a bound": (
                lambda x: (1.5 / torch.clamp(x.double(), min=3.3e38)).float(),
                torch.float32,
            ),
            "subnormal dividend": (
                lambda x: (
                    torch.full((), 2.0**-127, dtype=torch.float64) / x.double()
                ).float(),
                torch.float32,
            ),
            # Such a host takes 1e-310 for a zero, and 0 / 0 is a NaN.
            "dividend of zero": (
                lambda x: (
                    torch.full((), 0.0, dtype=torch.float64) / x.double()
                ).float(),
                torch.float32,
            ),
            "no fp32 divisor": (
                lambda x: (448.0 / (x.double() + 1)).float(),
                torch.float32,
            ),
            "integers": (lambda x: (448.0 / x.double()).float(), torch.int32),
            # A GPU's maximum of -0.0 and 0.0 is either.
            "bound of zero": (
                lambda x: (448.0 / torch.clamp(x.double(), min=0.0)).float(),
                torch.float32,
            ),
        }
        for name, (fn, dtype) in cases.items():
            with self.subTest(name):
                self.assertIn("float64", self.source(fn, dtype))

    def test_a_stored_fp64_value_is_read(self):
        # Inductor stores an fp64 value that leaves the graph, as it does ahead of a write
        # to what the value reads. From there on only the stored one is the program's.
        def fn(x):
            wide = x.double()
            return (448.0 / wide).float(), wide

        source = self.source(fn, torch.float32)
        self.assertIn("torch.reciprocal(", source)
        self.assertNotIn("_div_rn", source)


class TestRdimParts(TestCase):
    def test_weight_before_parts(self):
        def fn(a, b, w):
            return (w * torch.cat((a, b), -1).float()).sum(-1)

        # Each half of w is a parameter of its own, whose rdim is a part's: w[:],
        # read first, would name an rdim of 2304 elements. CuTe loads w[0:1152]
        # an element at a time where Helion rolls the rdim, and in0[:] in packets.
        (source,) = helion_sources(
            fn,
            cuda_tensor(37, 1152, dtype=torch.bfloat16),
            cuda_tensor(37, 1152, dtype=torch.bfloat16),
            cuda_tensor(2304),
            backend="cute",
        )
        self.assertIn(" = in0[:]\n", source)
        self.assertIn(" = in2[:]\n", source)
        self.assertIn("rdim = in0[:].size(0)", source)

    def test_reduce_flattened_cat(self):
        def fn(a, b, wa, wb):
            t = torch.cat((a.float() + wa.float(), b.float() + wb.float()), -2)
            t = t.flatten(-2)
            m = t.abs().amax(-1, keepdim=True)
            return t * m, m + 1

        # r // 16 < 72 cuts the rdim at 1152. Not a literal power of two,
        # so hl.arange(1152) would not share the dim of in0[tile_x, :].
        for backend in ("cute", "triton"):
            args = [
                cuda_tensor(*shape, dtype=torch.float16)
                for shape in ((37, 72, 16), (37, 72, 16), (16,), (16,))
            ]
            (source,) = helion_sources(fn, *args, backend=backend)
            self.assertNotIn("extra_mask=", source)
            self.assertNotIn("torch.where", source)
            self.assertIn("rdim = in0[tile_x, :].size(1)", source)
            self.assertEqual(source.count("torch.maximum("), 1)
            self.assertEqual(source.count("torch.amax("), 1)
            self.assertEqual(source.count("out0[tile_x, :] ="), 1)
            self.assertEqual(source.count("out1[tile_x, :] ="), 1)
            self.assertEqual(source.count("out2[tile_x] ="), 1)

    def test_shared_statistics(self):
        def fn(a, b):
            t = torch.cat((a, b), -1).float()
            v, m = torch.var_mean(t, -1, correction=0, keepdim=True)
            return (t - m) * torch.rsqrt(v + 1e-5)

        def parts(k):
            return cuda_tensor(37, k, dtype=torch.bfloat16)

        (source,) = helion_sources(fn, parts(96), parts(96))
        self.assertNotIn("extra_mask=", source)
        # Both Welford nodes use the same two statistics, each one sum of
        # a + b: a sum per part would cross the threads twice as often. There
        # is one denominator for the whole rdim, never a mean of the two
        # variances.
        self.assertEqual(source.count("torch.sum("), 2)
        self.assertIn(" = 192.0", source)
        self.assertNotIn(" = 96.0", source)
        self.assertEqual(source.count("torch.rsqrt("), 1)
        (unequal,) = helion_sources(fn, parts(64), parts(96))
        self.assertEqual(unequal.count("extra_mask="), 2)

    def test_multiple_parts(self):
        def fn(*parts):
            return torch.cat(parts, -1).amax(-1)

        parts = [cuda_tensor(37, 96, dtype=torch.float16) for _ in range(5)]
        (three,) = helion_sources(fn, *parts[:3])
        self.assertNotIn("extra_mask=", three)
        self.assertEqual(three.count("torch.maximum("), 2)
        self.assertEqual(three.count("torch.amax("), 1)
        # Inductor reads a buffer of four inputs from memory, once written: a
        # cat of five is computed first, for the reductions to read whole.
        (five,) = helion_sources(fn, *parts)
        self.assertEqual(five.count("extra_mask="), 5)
        self.assertEqual(five.count("torch.amax("), 1)

    def test_every_reduction_takes_its_parts_together(self):
        def reduced(reduce, a, b):
            return reduce(torch.cat((a, b), -1), -1)

        def softmax(a, b):
            return torch.cat((a, b), -1).softmax(-1)

        for reduce, combine, dtype in (
            (torch.sum, r"tmp\d+ \+ tmp", torch.int32),
            (torch.prod, r"tmp\d+ \* tmp", torch.float32),
            (torch.any, r"torch\.logical_or\(", torch.bool),
        ):
            pair = [cuda_tensor(37, 96, dtype=dtype) for _ in range(2)]
            (source,) = helion_sources(functools.partial(reduced, reduce), *pair)
            self.assertNotIn("extra_mask=", source)
            self.assertEqual(len(re.findall(combine, source)), 1)
            self.assertEqual(source.count(f"torch.{reduce.__name__}("), 1)
        # One max of both parts, and one sum of the exps under it.
        (source,) = helion_sources(softmax, *[cuda_tensor(37, 96) for _ in range(2)])
        self.assertNotIn("extra_mask=", source)
        self.assertEqual(source.count("torch.amax("), 1)
        self.assertEqual(source.count("torch.sum("), 1)

    def test_a_cat_of_a_cat(self):
        # The outer cat masks r < 128, the inner one r < 64 too.
        def fn(a, b, c):
            t = torch.cat((torch.cat((a, b), -1), c), -1)
            return t - t.mean(-1, keepdim=True)

        (source,) = helion_sources(fn, *[cuda_tensor(37, 64) for _ in range(3)])
        self.assertNotIn("extra_mask=", source)
        self.assertEqual(source.count("torch.sum("), 1)

    def test_short_parts(self):
        # No factory's dim names twelve elements: rdim is the dim of a part.
        def fn(a, b):
            t = torch.cat((a, b), -1)
            return t - t.mean(-1, keepdim=True)

        (source,) = helion_sources(fn, *[cuda_tensor(37, 12) for _ in range(2)])
        self.assertNotIn("extra_mask=", source)
        self.assertIn("rdim = in0[tile_x, :].size(1)", source)

    def test_a_result_takes_over_the_buffer_of_another(self):
        # The square root takes over the buffer of the sum.
        def fn(a, b):
            return torch.cat((a, b), -1).square().sum(-1).sqrt()

        (source,) = helion_sources(fn, *[cuda_tensor(37, 64) for _ in range(2)])
        self.assertNotIn("extra_mask=", source)
        self.assertEqual(source.count("torch.sum("), 1)

    def test_long_parts_stay_one_block(self):
        # No input has the rdim of 4096, but its parts name theirs.
        def fn(a, b):
            return torch.cat((a, b), -1).amax(-1), torch.cat((a, b), -1).amin(-1)

        args = [cuda_tensor(37, 2048, dtype=torch.bfloat16) for _ in range(2)]
        (source,) = helion_sources(fn, *args, backend="cute")
        self.assertNotIn("tile_r", source)
        self.assertNotIn("extra_mask=", source)
        self.assertIn("rdim = in0[tile_x, :].size(1)", source)

    def test_part_broadcast_over_x(self):
        def fn(a, b):
            return torch.cat((a.expand_as(b), b), -1).sum(-1)

        # a[:] does not span the tile: the reduction of the selected values
        # keeps its form.
        (source,) = helion_sources(
            fn,
            cuda_tensor(1, 31, dtype=torch.float64),
            cuda_tensor(101, 31, dtype=torch.float64),
        )
        self.assertEqual(source.count("extra_mask="), 2)
        self.assertEqual(source.count("torch.sum("), 1)

    def test_parts_read_through_an_index(self):
        def gather(a, b, ids):
            return torch.cat((a[ids].float(), b.float()), -1).sum(-1)

        (source,) = helion_sources(
            gather,
            *(cuda_tensor(37, 96, dtype=torch.float16) for _ in range(2)),
            cuda_tensor(37, dtype=torch.int64),
            assert_indirect_indexing=False,
        )
        self.assertNotIn("extra_mask=", source)
        self.assertEqual(source.count("torch.sum("), 1)

    def test_decline_other_masks(self):
        def stats(a, b):
            t = torch.cat((a, b), -1)
            return t.amax(-1), t.argmax(-1)

        a, b = (cuda_tensor(37, 96, dtype=torch.float16) for _ in range(2))
        (indices,) = helion_sources(stats, a, b)
        self.assertIn("extra_mask=", indices)
        # r < 96 partitions this pad, but its other half has no load.
        (pad,) = helion_sources(
            lambda a: torch.nn.functional.pad(a, (0, 96)).float().sum(-1), a
        )
        self.assertIn("extra_mask=", pad)

    def test_parts_without_a_live_load(self):
        # Each where drops t on its half of r. The segments would reduce
        # x[tile_x] and x[tile_x] + 1 expanded over the rdim. Keep the
        # whole reduction when neither segment reads along its reduction
        # dimension. With an x of one rdim, x[:] would span r alone.
        def fn(x, a, b):
            r = torch.arange(32, device=x.device)
            t = torch.cat((a, b), -1)
            return torch.where(r < 16, x, torch.where(r >= 16, x + 1, t)).amax(-1)

        parts = [cuda_tensor(48, 16) for _ in range(2)]
        for x in (cuda_tensor(48, 1), cuda_tensor(32)):
            for backend in ("cute", "triton"):
                (source,) = helion_sources(fn, x, *parts, backend=backend)
                self.assertNotIn(".expand(", source)
                self.assertIn("torch.where(", source)

        # With t on one half the kernel reads its part there directly.
        def one_half(x, a, b):
            r = torch.arange(32, device=x.device)
            return torch.where(r < 16, x, torch.cat((a, b), -1)).amax(-1)

        for backend in ("cute", "triton"):
            (source,) = helion_sources(
                one_half, cuda_tensor(48, 1), *parts, backend=backend
            )
            self.assertNotIn("extra_mask=", source)
            self.assertIn("in1[tile_x, :]", source)

    def test_an_input_names_the_rdim_of_the_parts(self):
        # The view of a half of w or of a is a dim that Helion rolls, and one that
        # hl.arange() shares: hl.zeros([tile_x, 12]).size(1) is the number 12.
        def weighted(w, *parts):
            return (w * torch.cat([part.flip(-1) for part in parts], -1)).sum(-1)

        def swapped(a, part):
            r = torch.arange(2 * part, device=a.device)
            return (torch.cat((a[:, part:], a[:, :part]), -1) * r).sum(-1)

        for backend in ("cute", "triton"):
            for part in (12, 2**21):
                halves = [cuda_tensor(2, part) for _ in range(2)]
                for name, fn, args in (
                    ("in0[:].size(0)", weighted, (cuda_tensor(2 * part), *halves)),
                    (
                        "in0[tile_x, :].size(1)",
                        swapped,
                        (cuda_tensor(2, 2 * part), part),
                    ),
                ):
                    with self.subTest(backend, name=name, part=part):
                        (source,) = helion_sources(
                            fn, *args, backend=backend, split_reductions=False
                        )
                        self.assertIn(f"rdim = {name}\n", source)
                        self.assertNotIn("extra_mask=", source)

    def test_a_result_over_a_buffer_that_is_read(self):
        # The reductions read y, or the buffer of the convolution that the result
        # takes over, along the rdim: the whole rdim, at the elements that the kernel
        # stores.
        def updated(y, a, b):
            t = torch.cat((a, b), -1) + y
            return y.copy_(t - t.mean(-1, keepdim=True))

        def taken_over(x, w, a, b):
            y = torch.nn.functional.conv2d(x, w, padding=1).view(32, 192)
            t = torch.cat((a, b), -1) + y
            return t - t.mean(-1, keepdim=True)

        # Here only what follows the reduction reads y.
        def added(y, a, b):
            t = torch.cat((a, b), -1)
            return y.add_(t - t.mean(-1, keepdim=True))

        halves = [cuda_tensor(32, 96) for _ in range(2)]
        image, weight = cuda_tensor(1, 1, 32, 192), cuda_tensor(1, 1, 3, 3)
        for fn, args, masked in (
            (updated, (cuda_tensor(32, 192), *halves), True),
            (taken_over, (image, weight, *halves), True),
            (added, (cuda_tensor(32, 192), *halves), False),
        ):
            (source,) = helion_sources(fn, *args)
            self.assertEqual("extra_mask=" in source, masked, fn.__name__)

    def test_parts_without_a_name_for_the_rdim(self):
        # Flipped parts are flat loads. A factory's dim is a block of the part's
        # size, which Helion cannot roll, or of 12 elements a number.
        def fn(a, b):
            return torch.cat((a.flip(-1), b.flip(-1)), -1).amax(-1)

        for part, masked in ((12, True), (16, False), (1024, True), (2**21, True)):
            args = [cuda_tensor(2, part) for _ in range(2)]
            for backend in ("cute", "triton"):
                (source,) = helion_sources(
                    fn, *args, backend=backend, split_reductions=False
                )
                self.assertEqual("extra_mask=" in source, masked, (backend, part))

    def test_a_split_softmax_keeps_its_weights(self):
        # Its first kernel reduces (x, 1), chunks of 8192 with two parts each.
        def fn(a, b):
            return torch.cat((a, b), -1).flatten(1).softmax(-1)

        args = [cuda_tensor(2, 8, 4096) for _ in range(2)]
        options = {"online_softmax": True, "split_reductions": True}
        for backend in ("cute", "triton"):
            first, *_ = helion_sources(
                fn, *args, backend=backend, **options, **{"triton.multi_kernel": 1}
            )
            self.assertIn("extra_mask=", first)

    def test_a_variance_keeps_its_loop(self):
        # No input names the rdim of 2048. Its loop scales each term and merges the
        # blocks with their rounding, where the parts would be one block. The bf16
        # values of a binade sum exactly: on CuTe the whole rdim is one block, and so
        # are the parts. A mean takes them for any dtype.
        def var(a, b):
            return torch.var_mean(torch.cat((a, b), -1).float(), -1, correction=0)

        def mean(a, b):
            return torch.cat((a, b), -1).float().mean(-1)

        options = {"split_reductions": False, "triton.multi_kernel": 1}
        for backend, fn, dtype, loops in (
            ("cute", var, torch.float32, True),
            ("cute", var, torch.bfloat16, False),
            ("cute", mean, torch.float32, False),
            ("triton", var, torch.float32, True),
            ("triton", mean, torch.float32, False),
        ):
            with self.subTest(backend, fn=fn.__name__, dtype=dtype):
                args = [cuda_tensor(37, 1024, dtype=dtype) for _ in range(2)]
                (source,) = helion_sources(fn, *args, backend=backend, **options)
                self.assertEqual("for tile_r in hl.tile(2048):" in source, loops)
                self.assertEqual("extra_mask=" in source, loops)

    @skipUnlessBackends(["cute"])
    def test_a_very_long_variance_is_corrected_over_its_parts(self):
        # w names the rdim of 24576, which stock would loop over: CuTe keeps it one
        # block with four sums, of the scaled values, their squares, the deviations
        # and the squared ones, each over both parts.
        def norm(a, b, w):
            return torch.nn.functional.layer_norm(torch.cat((a, b), -1), w.shape, w)

        args = [cuda_tensor(16, 12288) for _ in range(2)]
        options = {"backend": "cute", "split_reductions": False}
        (source,) = helion_sources(norm, *args, cuda_tensor(24576), **options)
        self.assertNotIn("extra_mask=", source)
        self.assertNotIn("tile_r", source)
        self.assertEqual(source.count("torch.sum("), 4)

    @skipUnlessBackends(["cute"])
    def test_long_parts_keep_a_dim_that_helion_rolls(self):
        # No input names the rdim. Helion pads a dim of 3072 and can roll it,
        # but the dim of a part is one block of 1024 lanes, which CuTe runs as
        # well for the amax of a bf16 value.
        def largest(*parts):
            return torch.cat([part.flip(-1) for part in parts], -1).amax(-1)

        args = [cuda_tensor(2, 1024, dtype=torch.bfloat16) for _ in range(3)]
        (source,) = helion_sources(
            largest, *args, backend="cute", split_reductions=False
        )
        self.assertIn("hl.zeros([tile_x, 3072])", source)

    def test_a_part_names_the_rdim_that_helion_rolls(self):
        # Helion can roll the rdim of 1536, and so it can its parts of 768,
        # whose index r has the dim of a load, not of hl.zeros([tile_x, 768]).
        def fn(a, b, w):
            r = torch.arange(1536, device=a.device)
            return (torch.cat((a, b), -1) * torch.sin(r * w)).sum(-1)

        args = [cuda_tensor(16384, 768), cuda_tensor(16384, 768), cuda_tensor(1)]
        (source,) = helion_sources(fn, *args, backend="cute")
        self.assertIn("rdim = in0[tile_x, :].size(1)", source)

    def test_parts_fit_the_metal_buffer_slots(self):
        # 3 inputs and 15 outputs. With a view of each half of w and of each output
        # but the sum the kernel would bind 33 buffers, and Metal has 31 slots.
        def fn(a, b, w, count):
            s = (w * torch.cat((a, b), -1)).sum(-1, True)
            return s, *(w * i + s for i in range(1, count))

        args = [cuda_tensor(256, n) for n in (32, 32, 64)]
        for count, buffers in ((14, 31), (15, 18)):
            (source,) = helion_sources(fn, *args, count, backend="metal")
            self.assertEqual(source.count(": torch.Tensor"), buffers)

    @patch.object(torch.version, "hip", None)
    @patch.dict(os.environ, HELION_FAST_MATH="0")
    def test_an_argmax_reads_a_long_rdim_as_one_block(self):
        # Each program meets another clause of argmax_takes_block() or block_products(),
        # which ask for the backend only in rounds_products().
        fp32, bf16 = torch.float32, torch.bfloat16

        def peaks(x, *, stored):
            z = x * 0.7
            t = z + 1.5
            return *([z] if stored else []), t == t.amax(-1, True), t.argmax(-1)

        def of_softmax(x, *, stored):
            z = x * 0.7
            p = torch.softmax(z + 1.5, -1)
            return *([z] if stored else []), p, p.argmax(-1)

        def two_sums(x):
            # (Inductor writes the product into both reductions.)
            z = x * 0.7
            return z.sum(-1), (z + 1.5).argmax(-1)

        def negated(x):
            z = x * 0.7
            return z, (1.5 + -z).argmax(-1), x.amax(-1)

        def to_integer(x):
            z = x * 0.7
            return z, (z + 1.5).int(), x.argmax(-1)

        def hard(x):
            p = torch.softmax(x, -1)
            i = p.argmax(-1)
            return p, F.one_hot(i, 4096).to(p.dtype) - p + p

        def padded(x):
            z = x * 0.7
            return z, F.pad(z[:, 4:] + 1.5, (4, 0)).argmax(-1), x.amax(-1)

        def again(x, *, rank):
            z = x * 0.7
            c = z - x.mean(-1, True)
            return z, c, (c if rank else x).argmax(-1)

        def sum_again(x):
            # A later loop loads t, and computes z for another reader.
            t = x * 0.7 + 1.5
            return t, (t == t.amax(-1, True)) & (x * 0.7 > -9), t.argmax(-1)

        def selected(x):
            # The loops read z in two passes, one block in its last.
            z = x * 0.7
            t = z + 1.5
            m, i = t.max(-1, True)
            return t, torch.where(t == m, z, 0.0), i

        def scaled(x):
            # The max and the min of z run first, but may share a z with the next pass.
            z = x * 0.7
            least = z.amin(-1, True)
            t = (z - least) / (z.amax(-1, True) - least)
            return t == t.amax(-1, True), t.argmax(-1)

        def rms_norm(x):
            # (One sum of a product an rdim runs between the passes, in both forms.)
            return x / (x.pow(2).mean(-1, True) + 1e-6).sqrt(), x.argmax(-1)

        def exp_beside_any(x):
            z = x * 0.7
            return (z > 2).any(-1), (z + 1.5).exp().argmax(-1)

        def over_least_product(x):
            z = x * 0.7
            return (z - z.amin(-1, True)).argmax(-1)

        def of_temperature(x, *, returned):
            z = x / 0.7
            p = torch.softmax(z, -1)
            return returned(x, z, p), p.argmax(-1)

        def of_tensor_temperature(x):
            p = torch.softmax(x * x[0, 0], -1)
            return p, p.argmax(-1)

        def of_function(x):
            p = torch.softmax(x.sigmoid(), -1)
            return p, p.argmax(-1)

        def over_difference(x, *, ahead):
            # (The comparison feeds a reduction only.)
            z = x * 0.7
            m = z.amax(-1, True)
            return (z == m).sum(-1), ahead(x, z - m), x.argmax(-1)

        def beside_sum(x):
            z = x * 0.7
            return z.sum(-1), (z + 1.5).exp().argmax(-1)

        def minus(x):
            z = -(x * x[:1])
            return z, (z - z.amax(-1, True)).int().argmin(-1)

        def two_places(x):
            z = x * 0.7
            return z + x[1:2, :1], (z + x[1:2]).int().argmax(-1)

        def peaks_of_pad(x):
            # (Only the sum reads the product, but in the branch of the pad.)
            t = F.pad(x[:, 4:] * 0.7 + 1.5, (4, 0))
            return t == t.amax(-1, True), t.argmax(-1)

        def over_least(x):
            # q stays in a register, in both forms.
            q = x.amin(-1, True) + 128.0
            return q, (x - q).argmax(-1)

        def indexed(x):
            # The sum and the index of the gather read the product.
            z = x * 0.7
            t = z - 2.5
            m, i = t.max(-1, True)
            return t, torch.where(t == m, x.gather(1, z.long().clamp(0, 3)), 0.0), i

        def index_of_sum(x):
            z = x * 0.7
            picked = x[0][(z - 2.5).long().clamp(0, 9)]
            return z * x[:1], picked.argmax(-1)

        def less_ranges(x):
            z = x * 0.7
            r = torch.arange(4097, device=x.device)
            t = z - r[:-1]
            return z - r[1:], t, t == t.amax(-1, True), t.argmax(-1)

        def two_indices(x):
            i, j = (x[k].long().clamp(0, 9) for k in (0, 1))
            z = x * 0.7
            t = z - x[2][i]
            return z - x[2][j], t, t == t.amax(-1, True), t.argmax(-1)

        def above_scaled_sum(x):
            # (So a mean with its factor in a tensor.)
            return (x - x.sum(-1, True) * x[:, :1]) > 0, x.argmax(-1)

        def row_above_mean(x):
            return (x[:1] - x.mean(-1, True)) > 0, x.argmax(-1)

        def gathered_above_mean(x):
            picked = x.gather(1, x.long().clamp(0, 9))
            return (picked - x.mean(-1, True)) > 0, x.argmax(-1)

        def below_mean(x):
            m = x.mean(-1, True)
            return x - m, x[:1] > m - 0.75, x.argmax(-1)

        def expanded(x):
            # z has one value an rdim, but the loop that stores it ends before its reader's.
            z = x.amin(-1, True).expand_as(x) + 128.0
            q = (x - z).amax(-1, True)
            return z, ((z - 256.0) * (x - q)).argmax(-1)

        def above_mean(x):
            # (The mean is a product of which an rdim has one.)
            return (x - x.mean(-1, True)) > 0, x.argmax(-1)

        def between_loops(x):
            # q has one element an rdim, so a loop over tile_r ends before it.
            m = x.amin(-1, True)
            z = x + m
            q = m + 128.0
            return z, q, (z - q).argmax(-1)

        def added_again(x):
            s = x[1:] + x[:-1]
            c = s - s.mean(-1, True)
            return s, c, c.argmax(-1)

        partial = functools.partial
        for name, fn, dtype, block in (
            ("alone", lambda x: x.argmax(-1), fp32, True),
            ("peaks", partial(peaks, stored=False), fp32, True),
            ("softmax", partial(of_softmax, stored=False), fp32, True),
            # (two maxes, a temperature, and p computed for a third loop)
            ("gumbel", lambda x: F.gumbel_softmax(x, tau=0.7, hard=True), fp32, True),
            ("gumbel", lambda x: F.gumbel_softmax(x, tau=0.7, hard=True), bf16, True),
            ("one_hot - p + p", hard, fp32, True),
            # A later loop loads z, and only the output reads the sum.
            ("loaded product", partial(again, rank=False), fp32, True),
            ("loaded sum", added_again, fp32, False),
            # Loops round z, which has two readers.
            ("stored, peaks", partial(peaks, stored=True), fp32, False),
            ("stored, softmax", partial(of_softmax, stored=True), fp32, False),
            ("two reductions", two_sums, fp32, False),
            ("negated", negated, fp32, False),
            ("cast", to_integer, fp32, False),
            ("padded", padded, fp32, False),
            ("loaded, ranked", partial(again, rank=True), fp32, False),
            ("loaded, compared", sum_again, fp32, False),
            ("loaded, selected", selected, fp32, False),
            ("scaled", scaled, fp32, False),
            ("scaled, ranked", over_least_product, fp32, False),
            (
                "temperature",
                partial(of_temperature, returned=lambda x, z, p: p),
                fp32,
                True,
            ),
            (
                "temperature, sum",
                partial(of_temperature, returned=lambda x, z, p: z.sum(-1)),
                fp32,
                False,
            ),
            (
                "temperature, max",
                partial(of_temperature, returned=lambda x, z, p: p.amax(-1)),
                fp32,
                False,
            ),
            (
                "temperature, peaks",
                partial(of_temperature, returned=lambda x, z, p: p == p.amax(-1, True)),
                fp32,
                False,
            ),
            (
                "temperature, stored",
                partial(of_temperature, returned=lambda x, z, p: z),
                fp32,
                False,
            ),
            (
                "temperature, used",
                partial(of_temperature, returned=lambda x, z, p: z * x[:1]),
                fp32,
                False,
            ),
            (
                "temperature, index",
                partial(
                    of_temperature,
                    returned=lambda x, z, p: x.gather(1, z.long().clamp(0, 3)),
                ),
                fp32,
                False,
            ),
            (
                "temperature, weight",
                partial(of_temperature, returned=lambda x, z, p: p * x[:1]),
                fp32,
                True,
            ),
            ("tensor temperature", of_tensor_temperature, fp32, True),
            ("exp beside any", exp_beside_any, fp32, False),
            ("rms norm", rms_norm, fp32, True),
            ("exp beside a sum", beside_sum, fp32, False),
            ("negated product", minus, fp32, False),
            ("two places", two_places, fp32, False),
            ("two ranges", less_ranges, fp32, False),
            ("index", indexed, fp32, False),
            ("index of a sum", index_of_sum, fp32, False),
            ("two indices", two_indices, fp32, False),
            ("one product an rdim", above_mean, fp32, False),
            ("one factor an rdim", above_scaled_sum, fp32, False),
            ("sum of one product an rdim", below_mean, fp32, False),
            ("one row", row_above_mean, fp32, False),
            ("gathered", gathered_above_mean, fp32, False),
            ("product of one row", lambda x: (x + x[:1] * 0.7).argmax(-1), fp32, True),
            (
                "divisor behind an exp",
                partial(over_difference, ahead=lambda x, d: x / (d.exp() - 1)),
                fp32,
                False,
            ),
            (
                "factor behind an exp",
                partial(over_difference, ahead=lambda x, d: (d.exp() - 1) * 1e30),
                fp32,
                False,
            ),
            (
                "another sum as a divisor",
                partial(
                    over_difference, ahead=lambda x, d: x / (d + d).exp().sum(-1, True)
                ),
                fp32,
                False,
            ),
            # A function can end in a product, which nothing rounds.
            ("softmax of a function", of_function, fp32, False),
            (
                "exp as a divisor",
                partial(over_difference, ahead=lambda x, d: x / d.exp()),
                fp32,
                False,
            ),
            (
                "softmax's sum",
                partial(over_difference, ahead=lambda x, d: d),
                fp32,
                True,
            ),
            (
                "divisor",
                partial(over_difference, ahead=operator.truediv),
                fp32,
                False,
            ),
            (
                "factor",
                partial(over_difference, ahead=lambda x, d: d * 1e30),
                fp32,
                False,
            ),
            (
                "factor in an exp",
                partial(over_difference, ahead=lambda x, d: (d * 1e30).exp()),
                fp32,
                False,
            ),
            ("expanded", expanded, bf16, False),
            ("between loops", between_loops, bf16, False),
            ("value between loops", over_least, bf16, True),
            ("sum in a branch", peaks_of_pad, fp32, False),
            # Loops load what they stored in bf16.
            ("one_hot - p + p", hard, bf16, False),
            ("loaded sum", added_again, bf16, False),
            ("64 bits", lambda x: x.argmax(-1), torch.float64, False),
            ("strided", lambda x: x.argmax(0), fp32, False),
        ):
            with self.subTest(name, dtype=dtype):
                (source,) = helion_sources(
                    fn,
                    cuda_tensor(4096, 4096, dtype=dtype),
                    split_reductions=False,
                    assert_indirect_indexing=False,
                )
                self.assertEqual("for tile_r" not in source, block)
        # The last axis of the mask's node holds 512 rdims: w has one value for all of them.
        (source,) = helion_sources(
            lambda x, w: ((x - w * 0.7) > 0, x.argmax(-1)),
            cuda_tensor(8, 512, 4096, dtype=fp32),
            cuda_tensor(8, 1, 1, dtype=fp32),
            split_reductions=False,
        )
        self.assertIn("for tile_r", source)
        # A factor of its argmax is where(size == 0, 0, alpha), with a Python number.
        sources = helion_sources(
            lambda x, samples: torch.ops.aten.fractional_max_pool2d.default(
                x, [1, 64], [4, 8], samples
            ),
            cuda_tensor(2, 3, 8, 128, dtype=fp32),
            cuda_tensor(2, 3, 2, dtype=fp32),
            split_reductions=False,
            assert_indirect_indexing=False,
        )
        self.assertTrue(sources)
        # A block of chunks of 4096 would end at 2**31, where the counter of CuTe's loop
        # does.
        (source,) = helion_sources(
            lambda x: x.argmax(-1), cuda_tensor(1, 2**31 - 2048, dtype=torch.int8)
        )
        self.assertIn("for tile_r", source)
        # Past 2**32 elements an argmax takes two passes.
        (source,) = helion_sources(
            lambda x: x.argmax(-1),
            cuda_tensor(1, 2**32 + 1, dtype=fp32),
            backend="triton",
        )
        self.assertIn("for tile_r", source)
        self.assertRegex(source, r"tmp\d+ == ")

    @patch.object(torch.version, "hip", None)
    @patch.dict(os.environ, HELION_FAST_MATH="0")
    def test_one_block_rounds_the_product_of_a_softmax(self):
        """With an infinity in the rdim, a softmax of t = x * 0.7 reads t - t.amax(-1, True),
        whose product some passes fused and others did not: of two equal elements of x, the
        second one could get the larger probability, and the argmax took it."""

        def sample(x, *, of):
            p = torch.softmax(of(x), -1)
            return p, p.argmax(-1)

        def above_least(x):
            # (A newer Inductor writes the softmax of x * 0.7 as that of (x - max) * 0.7.)
            z = x * 0.7
            return z - z.amin(-1, True), x.argmax(-1)

        of = functools.partial
        for name, fn, rounded in (
            ("product", above_least, "hl._mul_rn("),
            ("quotient", of(sample, of=lambda x: x / x[0, 0]), "hl._div_rn("),
            ("loaded", of(sample, of=lambda x: x), None),
            # (Only the sum reads this product.)
            ("sum", lambda x: (x * 0.7 + 1.5).argmax(-1), None),
        ):
            for elements in (1000, 4096):
                with self.subTest(name, elements=elements):
                    (source,) = helion_sources(
                        fn,
                        cuda_tensor(4096, elements, dtype=torch.float32),
                        split_reductions=False,
                    )
                    self.assertNotIn("for tile_r", source)
                    found = {
                        op for op in ("hl._mul_rn(", "hl._div_rn(") if op in source
                    }
                    self.assertEqual(found, {rounded} - {None})
                    if fn is above_least:  # hl._mul_rn takes no Python number
                        factor = re.search(r"hl\._mul_rn\(tmp\d+, (tmp\d+)\)", source)[
                            1
                        ]
                        self.assertIn(f"{factor} = hl.full([], ", source)
        # An integer product rounds nothing, and Triton would compute it in fp32.
        for backend in ("cute", "triton"):
            (source,) = helion_sources(
                lambda x: (x * 3 - (x * 3).amin(-1, True), x.argmax(-1)),
                cuda_tensor(4096, 1000, dtype=torch.int32),
                backend=backend,
                split_reductions=False,
            )
            self.assertNotIn("_rn(", source)
        # Nothing rounds the product on Metal, on ROCm or on CuTe with fast_math.
        for backend, elements, fast, hip, looped, rounded in (
            ("metal", 64, "0", None, False, False),
            ("triton", 4096, "0", "6.4", True, False),
            ("cute", 4096, "1", None, True, False),
            ("triton", 4096, "1", None, False, True),
        ):
            with (
                self.subTest(backend, fast=fast, hip=hip),
                patch.dict(os.environ, HELION_FAST_MATH=fast),
                patch.object(torch.version, "hip", hip),
            ):
                (source,) = helion_sources(
                    of(sample, of=lambda x: x / x[0, 0]),
                    cuda_tensor(256, elements, dtype=torch.float32),
                    backend=backend,
                    split_reductions=False,
                )
                self.assertEqual("for tile_r" in source, looped)
                self.assertEqual("hl._div_rn(" in source, rounded)
                self.assertEqual("fast_math=True" in source, fast == "1")

    def test_an_argmax_of_a_sum_on_metal(self):
        # One pass for the max and its index (HelionKernel.arg_reduce()), in 64 bits in
        # the shader, too.
        def fn(x):
            scaled = x * 700 + 1.5
            return scaled.argmax(-1), scaled.to(torch.int32).argmin(-1)

        (source,) = helion_sources(fn, cuda_tensor(256, 100), backend="metal")
        self.assertEqual(source.count("torch.amin("), 2)
        self.assertNotIn("torch.amax(", source)
        out = torch.empty(256, dtype=torch.int64)
        args = torch.empty(256, 100), out, out
        kernel = PyCodeCache.load(source).kernel
        # Under HELION_INTERPRET=1 no code is generated, and Metal refuses
        # HELION_DEBUG_DTYPE_ASSERTS=1.
        kernel.settings.ref_mode = RefMode.OFF
        kernel.settings.debug_dtype_asserts = False
        shader = render_msl(kernel, args, helion.Config(block_sizes=[4]))
        self.assertEqual(shader.count("static_cast<long>(helion_red::group_min("), 2)


class TestIndexPuts(TestCase):
    def ops(self, fn, *args):
        """fn traced with Inductor's decompositions, after index_puts_to_adds(): the
        targets of its ops, and its result on args against fn(*args)'s."""
        gm = make_fx(fn, select_decomp_table(), tracing_mode="fake")(*args)
        index_puts_to_adds(gm.graph, devices=("cpu",))
        gm.graph.lint()
        gm.recompile()
        torch.testing.assert_close(gm(*args), fn(*args), rtol=0, atol=0)
        return [
            node.target.__name__
            for node in gm.graph.nodes
            if node.op == "call_function"
        ]

    def test_the_only_row(self):
        def put(*dims):
            def fn(x, v, *rows):
                picked = dict(zip(dims, rows, strict=True))
                indices = [picked.get(dim) for dim in range(max(dims) + 1)]
                return aten.index_put.default(x, indices, v, True)

            return fn

        zero, last = torch.tensor([0]), torch.tensor([-1])
        for x, dims, rows, v, view in [
            ((1, 5, 7), (0,), (zero,), (1, 5, 7), False),
            ((1, 5, 7), (0,), (last,), (5, 1), False),
            ((1, 5, 7), (0,), (last.int(),), (), False),
            ((1, 5, 7), (0,), (last[0],), (5, 7), False),
            ((1, 5, 7), (0,), (last[None],), (1, 1, 5, 7), True),
            # Neighbors: the dims of the rows come where the indexed ones are.
            ((5, 1, 7), (1,), (last,), (5, 1, 7), False),
            ((5, 1, 7), (1,), (last[0],), (5, 7), True),
            ((5, 1, 1, 7), (1, 2), (zero, last), (5, 1, 7), True),
            # Apart from each other: they come in front.
            ((1, 5, 1, 7), (0, 2), (zero, last), (1, 5, 7), True),
        ]:
            with self.subTest(x=x, dims=dims, v=v):
                ops = self.ops(put(*dims), torch.randn(x), torch.randn(v), *rows)
                self.assertEqual(ops, ["view.default"] * view + ["add.Tensor"])
        x = torch.arange(35, dtype=torch.int32).view(1, 5, 7)
        self.assertEqual(self.ops(put(0), x, x + 1, zero), ["add.Tensor"])
        # A stride of the only row means nothing.
        x = torch.randn(5, 1, 7).transpose(0, 1)
        v = torch.randn(1, 5, 7)
        self.assertEqual(self.ops(put(0), x, v, zero), ["add.Tensor"])

    def test_other_rows(self):
        def put(x, i, v):
            return x.index_put((i,), v, accumulate=True)

        def store(x, i, v):
            return x.index_put((i,), v)

        x, v, zero = torch.randn(1, 5), torch.randn(1, 5), torch.tensor([0])
        for fn, *args in [
            (put, x, torch.tensor([0, 0]), v),
            (put, x.expand(2, 5), zero, v),
            (put, x, torch.tensor([True]), v[:, :1]),
            (store, x, zero, v),
            # aten.index_put_ computes these, and checks the index.
            (put, zero[:, None], zero, zero),
            (put, x > 0, zero, v > 0),
            (put, x.to(torch.complex64), zero, v.to(torch.complex64)),
            # The strides of an add with an expanded x are those of v.
            (put, x[..., None].expand(1, 5, 3), zero, torch.randn(1, 3, 5).mT),
        ]:
            self.assertIn("index_put.default", self.ops(fn, *args))

    def test_operands_that_an_add_would_not_take(self):
        def put(x, i, v):
            return x.index_put((i,), v, accumulate=True)

        x, zero = cuda_tensor(1, 5), cuda_tensor(1, dtype=torch.int64)
        with FAKE_MODE:
            scalar = torch.ones(())
        gm = make_fx(put)(x, zero, scalar)
        self.assertFalse(index_puts_to_adds(gm.graph))
        # A dynamic number of rows: to ask how many would add a guard.
        mode, rows = symbolic_size(2)
        x, zero = (
            cuda_tensor(1, 5, mode=mode),
            cuda_tensor(rows, dtype=torch.int64, mode=mode),
        )
        gm = make_fx(put)(x, zero, x)
        guards = len(mode.shape_env.guards)
        self.assertFalse(index_puts_to_adds(gm.graph))
        self.assertEqual(len(mode.shape_env.guards), guards)
        # A node as a pass of the user may leave it.
        x, zero = cuda_tensor(1, 5), cuda_tensor(1, dtype=torch.int64)
        v = cuda_tensor(1, 5)
        gm = make_fx(put)(x, zero, v)
        (node,) = gm.graph.find_nodes(op="call_function", target=aten.index_put.default)
        for one in (node, node.args[0]):
            val = one.meta.pop("val")
            self.assertFalse(index_puts_to_adds(gm.graph))
            one.meta["val"] = val
        # Values that index_put refuses: another type, too many dims, too large.
        for bad in (cuda_tensor(1, 5, dtype=torch.int32), v[None], cuda_tensor(2, 5)):
            node.args[2].meta["val"] = bad
            self.assertFalse(index_puts_to_adds(gm.graph))
        node.args[2].meta["val"] = v
        names = ("indices", "values", "accumulate")
        Keywords(aten.index_put.default, *names)(gm.graph)
        self.assertFalse(index_puts_to_adds(gm.graph))

    def test_values_of_what_it_adds(self):
        # A user's pass, and Inductor's patterns, read these before Inductor computes
        # them again. For a v of fewer dims the add broadcasts.
        def put(x, i, v):
            return x.copy_(x.index_put((i,), v, accumulate=True))

        x, v = (
            cuda_tensor(*sizes, dtype=torch.float16) for sizes in ((1, 5, 7), (5, 7))
        )
        gm = make_fx(put)(x, cuda_tensor(1, dtype=torch.int64), v)
        self.assertTrue(index_puts_to_adds(gm.graph, in_place=lambda put: True))
        gm.graph.lint()
        for node in gm.graph.nodes:
            if node.op == "call_function":
                args, kwargs = pytree.tree_map_only(
                    torch.fx.Node, lambda n: n.meta["val"], (node.args, node.kwargs)
                )
                with FAKE_MODE:
                    value = node.target(*args, **kwargs)
                found = node.meta["val"]
                self.assertEqual(found.shape, value.shape)
                self.assertEqual(found.dtype, value.dtype)

    def test_one_kernel_with_the_sum(self):
        def new(x, i, v):
            y = x.index_put((i,), v, accumulate=True)
            return y, y[0].float().sum(0)

        def in_place(x, i, v):
            y = x.index_put_((i,), v, accumulate=True)
            return y[0].float().amax(0)

        def in_place_and_again(x, i, v):
            x.index_put_((i,), v, accumulate=True)
            x.sub_(2048)
            return x

        args = (
            cuda_tensor(1, 33, 64, dtype=torch.float16),
            cuda_tensor(1, dtype=torch.int64),
            cuda_tensor(1, 33, 64, dtype=torch.float16),
        )
        searched = functools.partial(helion_sources, autotune_effort="quick")
        (source,) = searched(new, *args, assert_indirect_indexing=False)
        self.assertNotIn("hl.atomic_add(", source)
        self.assertIn("torch.sum(", source)
        # In place there is no copy of x to save, also where x changes once more.
        for fn in (in_place, in_place_and_again):
            scatter, reader = searched(fn, *args, assert_indirect_indexing=False)
            self.assertIn("hl.atomic_add(", scatter)
            self.assertIn("torch.amax(" if fn is in_place else " - ", reader)
        # A check of the index was asked for, which Helion's kernels do not have.
        with self.assertRaisesRegex(Exception, "Unsupported: check_bounds"):
            searched(new, *args, assert_indirect_indexing=True)
        # Nor with the option that leaves the op to aten.index_put_, which checks it.
        code = helion_output_code(
            new,
            *args,
            autotune_effort="quick",
            assert_indirect_indexing=False,
            fallback_by_default=True,
        )
        self.assertNotIn("aten.add", code)
        # Without a search: a copy of x, the atomic add, the sum.
        sources = helion_sources(new, *args, assert_indirect_indexing=False)
        self.assertEqual(len(sources), 3)


class TestCatReductions(TestCase):
    def split(self, fn, *args):
        """fn traced with Inductor's decompositions, after
        split_cat_reductions(): the targets of its ops, and its result on args
        against fn(*args)'s."""
        gm = make_fx(fn, select_decomp_table(), tracing_mode="fake")(*args)
        gm.graph.eliminate_dead_code()
        split_cat_reductions(gm.graph, devices=("cpu",))
        gm.graph.lint()
        gm.recompile()
        torch.testing.assert_close(gm(*args), fn(*args), rtol=1e-5, atol=1e-5)
        return [
            node.target.__name__
            for node in gm.graph.nodes
            if node.op == "call_function"
        ]

    def test_sink_softmax(self):
        # Softmax with attention sinks: each reduction over the rdims of 1001
        # is the reductions of the scores' 1000 and of the sink, combined, and
        # the slice that drops the sinks, made contiguous, is the
        # scores' part.
        def fn(scores, sinks):
            x = torch.cat([scores, sinks[:, None, None].expand(-1, 16, 1)], -1)
            x = x - aten.max.dim(x, -1, True)[0]
            return torch.softmax(x.float(), -1)[..., :-1].contiguous()

        ops = self.split(fn, torch.randn(4, 16, 32), torch.randn(4))
        self.assertNotIn("cat.default", ops)
        self.assertNotIn("slice.Tensor", ops)
        self.assertEqual(ops.count("maximum.default"), 2)

    def test_two_slices(self):
        # Several slices of the region, none of whose storage anything sees
        # (needs_cat_storage()): each is its parts' result, the scores' and the
        # sinks' of a softmax, or a cat of the parts an overlapping slice
        # spans.
        def sinks(scores, sinks):
            x = torch.cat([scores, sinks[:, None, None].expand(-1, 16, 1)], -1)
            p = torch.softmax(x, -1)
            return p[..., :-1].contiguous(), p[..., -1:].contiguous()

        ops = self.split(sinks, torch.randn(4, 16, 32), torch.randn(4))
        self.assertNotIn("cat.default", ops)

        def overlapping(a, b):
            x = torch.cat([a, b, a], -1) * 2
            return x.amax(-1), x[:, :40] + 1, x[:, 32:] + 1

        ops = self.split(overlapping, torch.randn(4, 32), torch.randn(4, 8))
        self.assertEqual(ops.count("cat.default"), 2)

    def test_operand_of_the_cats_size(self):
        # A tensor of the cat's size along the dim is read as one slice per
        # part.
        def fn(a, b, c):
            x = torch.cat([a, b], -1) + c
            return x.amax(-1), x[..., :32] * 2

        ops = self.split(fn, torch.randn(4, 32), torch.randn(4, 8), torch.randn(4, 40))
        self.assertNotIn("cat.default", ops)
        self.assertEqual(ops.count("slice.Tensor"), 2)

    def test_half_sum(self):
        # A float16 sum over the cat dim adds the parts' float32 sums, rounded
        # once: 512 values of 2048 and 64 of -16384 sum to 0.
        def fn(a, b):
            return torch.cat([a, b], -1).sum(-1)

        a = torch.full((4, 512), 2048.0, dtype=torch.float16)
        b = torch.full((4, 64), -16384.0, dtype=torch.float16)
        self.assertNotIn("cat.default", self.split(fn, a, b))

    def test_mixed_dtypes(self):
        # cat promotes a bfloat16 part to float32 and an int8 part to int64:
        # each part's ops run in that dtype (no exp in bfloat16, no product
        # wrapping in int8).
        a, s = torch.randn(4, 32), torch.randn(4, 1)
        fn = lambda a, s: torch.cat([a, s], -1).exp().sum(-1)  # noqa: E731
        self.assertNotIn("cat.default", self.split(fn, a.bfloat16(), s))
        a, b = torch.full((2, 32), 100, dtype=torch.int8), torch.zeros(2, 8).long()
        fn = lambda a, b: (torch.cat([a, b], -1) * 2).sum(-1)  # noqa: E731
        self.assertNotIn("cat.default", self.split(fn, a, b))

    def test_permuted_part(self):
        # The slice of cat([a.permute(1, 0, 2), b], -1) to a's part, and of
        # an op of it, viewed with their first two dims merged and doubled: the
        # slice's replacement is a contiguous copy, of which that is a view,
        # where a copy of the permuted part (or the op of it) would be none.
        a, b = torch.randn(3, 2, 32), torch.randn(2, 3, 8)
        for op in (lambda x: x, torch.exp):
            fn = functools.partial(self.permuted_part, op)
            self.assertNotIn("cat.default", self.split(fn, a, b))

    @staticmethod
    def permuted_part(op, a, b):
        x = op(torch.cat([a.permute(1, 0, 2), b], -1))
        return x[..., :32].reshape(6, 32) * 2

    def test_slice_of_another_layout(self):
        # A slice of a value that is not contiguous keeps the cat: the slice's
        # contiguous copy would not have its strides, of which the views below
        # are views. A cat of channels-last parts is channels-last, and
        # c + cat for a transposed c takes c's strides.
        a = torch.randn(4, 8, 4, 4).to(memory_format=torch.channels_last)
        b = torch.randn(1, 8, 4, 4).to(memory_format=torch.channels_last)

        def fn(a, b):
            return torch.cat([a, b], 0)[:4].permute(0, 2, 3, 1).view(4, -1).sin()

        self.assertIn("cat.default", self.split(fn, a, b))
        a, b, c = torch.randn(4, 32), torch.randn(4, 8), torch.randn(40, 4).t()

        def fn(a, b, c):
            return (c + torch.cat([a, b], -1))[:, :32].t().view(-1).sin()

        self.assertIn("cat.default", self.split(fn, a, b, c))

    def test_unmarked_views(self):
        # aten._unsafe_view and unsafe_split alias their input, though neither
        # is_view nor their schemas say so: a slice returned through
        # _unsafe_view keeps the cat, whose storage the caller may read past
        # the slice, as does one that as_strided reads past through
        # unsafe_split. (Inductor's decompositions would trace them as views:
        # the graphs are traced without them.)
        a, b = torch.randn(4, 8), torch.randn(1, 8)

        def fn(a, b):
            return torch.ops.aten._unsafe_view(torch.cat([a, b], 0)[:4], [32])

        gm = make_fx(fn, tracing_mode="fake")(a, b)
        gm.graph.eliminate_dead_code()
        self.assertFalse(split_cat_reductions(gm.graph, devices=("cpu",)))
        gm.recompile()
        torch.testing.assert_close(gm(a, b).as_strided((8,), (1,), 32), b[0])

        def split_slice(a, b):
            x = torch.unsafe_split(torch.cat([a, b], 0)[:4], 4, 1)[1]
            return x.as_strided((8,), (1,), 32)

        gm = make_fx(split_slice, tracing_mode="fake")(a, b)
        self.assertFalse(split_cat_reductions(gm.graph, devices=("cpu",)))
        gm.recompile()
        torch.testing.assert_close(gm(a, b), b[0])

    def test_dynamic_size(self):
        # A cat of dynamic sizes stays.
        gm = make_fx(
            lambda a, b: torch.cat([a, b], -1).sum(-1),
            select_decomp_table(),
            tracing_mode="symbolic",
        )(torch.randn(4, 32), torch.randn(4, 8))
        self.assertFalse(split_cat_reductions(gm.graph, devices=("cpu",)))

    def test_lower_rank_operand(self):
        # A [40] scale of the cat's last dim, beside [4, 40]: sliced along its
        # own dim.
        def fn(a, b, w):
            return (torch.cat([a, b], -1) * w).sum(-1)

        ops = self.split(fn, torch.randn(4, 32), torch.randn(4, 8), torch.randn(40))
        self.assertNotIn("cat.default", ops)

    def test_slice_of_several_parts(self):
        # A slice that keeps a and b of cat([a, b, c], -1).exp() is a cat of
        # their exps: the three-part cat goes.
        a, b, c = torch.randn(4, 32), torch.randn(4, 8), torch.randn(4, 8)

        def fn(a, b, c):
            return torch.cat([a, b, c], -1).exp()[:, :40] * 2

        gm = make_fx(fn, select_decomp_table(), tracing_mode="fake")(a, b, c)
        self.assertTrue(split_cat_reductions(gm.graph, devices=("cpu",)))
        gm.recompile()
        cats = [n for n in gm.graph.nodes if n.target is torch.ops.aten.cat.default]
        self.assertEqual([len(n.args[0]) for n in cats], [2])
        torch.testing.assert_close(gm(a, b, c), fn(a, b, c))

    def test_pointwise_writes_a_new_tensor(self):
        # aten.positive is tagged pointwise but returns its input: a slice of
        # positive(cat) is a view of the cat, not of a part's own tensor.
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        self.assertFalse(
            pointwise(graph.call_function(torch.ops.aten.positive.default, (x,)))
        )
        self.assertTrue(
            pointwise(graph.call_function(torch.ops.aten.exp.default, (x,)))
        )

    def test_sliced_output(self):
        # A slice that is a graph output, or a view of one, keeps the cat: the
        # caller may view it past its end, into the cat's storage, as eager's
        # out.as_strided((4, 8), (40, 1), 32) reads b, where a part's or a
        # copy's storage would end at the slice.
        a, b = torch.randn(4, 32), torch.randn(4, 8)
        for fn in (
            lambda a, b: (torch.cat([a, b], -1)[:, :32], torch.cat([a, b], -1).sum(-1)),
            lambda a, b: torch.cat([a, b], -1)[:, :32].t(),
            lambda a, b: torch.cat([a.t().t(), b], -1)[:, :32].unsqueeze(0),
        ):
            gm = make_fx(fn, select_decomp_table(), tracing_mode="fake")(a, b)
            gm.graph.eliminate_dead_code()
            split_cat_reductions(gm.graph, devices=("cpu",))
            gm.recompile()
            out = pytree.tree_leaves(gm(a, b))[0]
            torch.testing.assert_close(out.as_strided((4, 8), (40, 1), 32), b)

    def test_opaque_reader(self):
        # A custom op that gets the slice, directly or through a view, and a
        # higher-order op (torch.cond's subgraphs) can read the storage past
        # it, b's part of the cat, as strided_copy() and read_past() do: the
        # cat stays. An ATen op reads only the slice's elements: a copy of a
        # replaces the slice.
        def fn(reader, a, b):
            x = torch.cat([a, b], -1)
            return x.amax(-1), reader(x[:, :32])

        def read_past(s):
            return s.as_strided((4, 40), (40, 1)).clone()

        a, b = torch.randn(4, 32), torch.randn(4, 8)
        for reader in (
            lambda s: strided_copy(s, [4, 40], [40, 1]),
            lambda s: strided_copy(s.unsqueeze(0), [4, 40], [40, 1]),
            lambda s: torch.ops.higher_order.cond(
                s.sum() > 0, read_past, read_past, (s,)
            ),
        ):
            ops = self.split(functools.partial(fn, reader), a, b)
            self.assertIn("cat.default", ops)
        ops = self.split(functools.partial(fn, lambda s: s.unsqueeze(0) * 2), a, b)
        self.assertNotIn("cat.default", ops)

    def test_keyword_dims(self):
        # dim and keepdim given by keyword to a float16 sum and to max.dim.
        def fn(a, b):
            x = torch.cat([a, b], -1)
            return aten.sum.dim_IntList(x, [-1], True), aten.max.dim(x, -1)[0]

        a = torch.randn(4, 32, dtype=torch.float16)
        gm = make_fx(fn, tracing_mode="fake")(a, a[:, :8])
        gm.graph.eliminate_dead_code()
        for node in gm.graph.nodes:
            if node.target is aten.sum.dim_IntList:
                node.args, node.kwargs = node.args[:1], {"dim": [-1], "keepdim": True}
            elif node.target is aten.max.dim:
                node.args, node.kwargs = node.args[:1], {"dim": -1}
        self.assertTrue(split_cat_reductions(gm.graph, devices=("cpu",)))
        gm.recompile()
        torch.testing.assert_close(gm(a, a[:, :8]), fn(a, a[:, :8]))

    def test_keyword_cat(self):
        # A cat whose tensors and dim are keywords, as a pass before this one
        # may write it, splits like any other.
        def fn(a, b):
            return torch.cat([a, b], -1).sum(-1)

        a, b = torch.randn(4, 32), torch.randn(4, 8)
        gm = make_fx(fn, tracing_mode="fake")(a, b)
        for node in gm.graph.nodes:
            if node.target is aten.cat.default:
                node.kwargs = {"tensors": node.args[0], "dim": node.args[1]}
                node.args = ()
        self.assertTrue(split_cat_reductions(gm.graph, devices=("cpu",)))
        gm.recompile()
        torch.testing.assert_close(gm(a, b), fn(a, b))

    def test_keyword_only_user(self):
        # A use whose arguments are all keywords, as a user Triton kernel's
        # (triton_kernel_wrapper_functional), keeps the cat.
        def fn(a, b):
            x = torch.cat([a, b], -1)
            return x.sum(-1), torch.cumsum(x, -1)

        a, b = torch.randn(4, 32), torch.randn(4, 8)
        gm = make_fx(fn, tracing_mode="fake")(a, b)
        for node in gm.graph.nodes:
            if node.target is aten.cumsum.default:
                node.kwargs = {"self": node.args[0], "dim": node.args[1]}
                node.args = ()
        self.assertFalse(split_cat_reductions(gm.graph, devices=("cpu",)))

    def test_unsplit(self):
        # A use that is neither pointwise nor a reduction over the dim, a value
        # of the region that is an output, a slice inside a part, a slice that
        # as_strided reads, that is written in place or that is returned, and
        # parts none of which is thin keep the cat.
        def output(a, b):
            x = torch.cat([a, b], -1) * 2
            return x, x.sum(-1)

        def slices(a, b):
            x = torch.cat([a, b, a], -1)
            return x[:, :32], x[:, 40:]

        def overlapping(a, b):
            x = torch.cat([a, b, a], -1)
            return x[:, :40], x[:, 32:]

        def written(a, b):
            x = torch.cat([a, b], -1)
            x[:, :32].add_(1)
            return x.sum(-1)

        a, b = torch.randn(4, 32), torch.randn(4, 8)
        for fn in (
            lambda a, b: torch.cumsum(torch.cat([a, b], -1) * 2, -1).sum(-1),
            output,
            lambda a, b: torch.cat([a, b], -1).exp()[:, :16],
            # A slice that as_strided reads past it, to b, directly or through
            # a view.
            lambda a, b: torch.cat([a, b], 1)[:, :32].as_strided((4, 8), (40, 1), 32),
            lambda a, b: (
                torch.cat([a, b], 1)[:, :32]
                .unsqueeze(0)
                .as_strided((4, 8), (40, 1), 32)
            ),
            # ... or as as_strided_scatter and as_strided_copy do.
            lambda a, b: torch.cat([a, b], 1)[:, :32].as_strided_scatter(
                b, (4, 8), (40, 1), 32
            ),
            lambda a, b: aten.as_strided_copy(
                torch.cat([a, b], 1)[:, :32], (4, 8), (40, 1), 32
            ),
            # ... or through a getitem of a view op with several results.
            lambda a, b: (
                torch.cat([a, b], 1)[:, :32]
                .split(16, 1)[1]
                .as_strided((4, 8), (40, 1), 32)
            ),
            # ... or past a scatter's result, which copies the slice's storage
            # under its strides: as_strided reads a past b's slice.
            lambda a, b: (
                torch.cat([a, b], -1)[:, 32:]
                .select_scatter(b[0] * 2, 0, 0)
                .as_strided((4, 32), (40, 1), 0)
            ),
            lambda a, b: (
                torch.cat([a, b], -1)[:, 32:]
                .slice_scatter(b[:2] * 2, 0, 0, 2)
                .as_strided((4, 32), (40, 1), 0)
            ),
            lambda a, b: (
                torch.cat([a, b], -1)[:, 32:]
                .diagonal_scatter(b[0, :4] * 2)
                .as_strided((4, 32), (40, 1), 0)
            ),
            # Parts of 32 and 24: neither is a quarter of the dim or less.
            lambda a, b: torch.cat([a, torch.cat([b, b, b], -1)], -1).sum(-1),
            # More than four parts.
            lambda a, b: torch.cat([a, b, b, b, b], -1).sum(-1),
            # max.dim whose indices are read, a sum to another dtype, and a
            # slice with a step.
            lambda a, b: torch.cat([a, b], -1).max(-1),
            lambda a, b: torch.cat([a, b], -1).sum(-1, dtype=torch.float64),
            lambda a, b: torch.cat([a, b], -1)[:, ::2],
            # Slices returned, views of the cat's storage, disjoint or not.
            slices,
            overlapping,
            # A slice written in place, a write the cat's sum must see.
            written,
        ):
            self.assertIn("cat.default", self.split(fn, a, b))
        # A part of another rank (cat's legacy empty 1-D tensor) or empty
        # along the cat dim, which Inductor's decompositions drop from the cat: traced
        # without them, the cat stays.
        for fn in (
            lambda a, b: torch.cat([a, torch.empty(0), b], -1).sum(-1),
            lambda a, b: torch.cat([a, b[:, :0], b], -1).sum(-1),
        ):
            gm = make_fx(fn, tracing_mode="fake")(a, b)
            self.assertFalse(split_cat_reductions(gm.graph, devices=("cpu",)))


class TestSplitKReduction(TestCase):
    def test_follows_the_flags(self):
        # torch's three states of a dtype's flag pair, and the strictest over a kernel's
        # 16-bit dots.
        matmul = torch.backends.cuda.matmul
        saved = (
            matmul.allow_fp16_reduced_precision_reduction,
            matmul.allow_fp16_reduced_precision_reduction_split_k,
        )
        try:
            for flags, expected in (
                ((True, True), "output"),
                ((False, True), "accumulator"),
                ((False, False), "none"),
            ):
                matmul.allow_fp16_reduced_precision_reduction = flags
                self.assertEqual(split_k_reduction([torch.float16]), expected)
                both = [torch.bfloat16, torch.float16]
                self.assertEqual(split_k_reduction(both), expected)
                self.assertEqual(split_k_reduction([torch.bfloat16]), "output")
        finally:
            matmul.allow_fp16_reduced_precision_reduction = saved


@skipUnlessBackends(["cute", "triton"])
class TestForeachLists(TestCase):
    @staticmethod
    def sources(fn, *args, effort="quick", **options):
        return helion_sources(
            fn,
            *args,
            backend=helion_config.backend,
            autotune_effort=effort,
            **options,
        )

    def test_the_loops_of_a_list_share_a_launch_and_a_block_size(self):
        def fn(x, y, z):
            return torch._foreach_mul(torch._foreach_add([x, y, z], 1), 2)

        args = cuda_tensor(1), cuda_tensor(127), cuda_tensor(7, 19)
        (source,) = self.sources(fn, *args)
        self.assertIn("block_x = hl.register_block_size(133)", source)
        # The longest first.
        self.assertEqual(
            re.findall(r"for tile_x in hl.tile\((\d+), block_size=block_x\):", source),
            ["133", "127", "1"],
        )

    def test_without_a_search_each_has_a_launch(self):
        def fn(x, y):
            return torch._foreach_neg([x, y])

        args = cuda_tensor(11), cuda_tensor(7)
        for source in (alone := self.sources(fn, *args, effort="none")):
            self.assertNotIn("register_block_size", source)
        self.assertEqual(len(alone), 2)

    def test_updates_in_place(self):
        def fn(x, y):
            torch._foreach_add_([x, y], 1)
            return x

        (source,) = self.sources(fn, cuda_tensor(64), cuda_tensor(1))
        long, one = source.split("hl.tile(1, block_size=block_x)")
        self.assertIn("in0[tile_x] =", long)
        # The thread of the first element stores alone.
        self.assertIn("= in1[0]", one)
        self.assertIn("in1[tile_x] =", one)

    def test_one_thread_stores_at_the_index_of_one_element(self):
        def fn(x, y, i, j, w, z):
            added = torch._foreach_add([x, y], 1)
            w.index_put_((i,), added[0])
            z.index_put_((j,), added[1])
            return added

        values = cuda_tensor(1), cuda_tensor(64)
        places = [cuda_tensor(n, dtype=torch.int64) for n in (1, 64)]
        targets = cuda_tensor(9), cuda_tensor(9)
        (source,) = self.sources(
            fn, *values, *places, *targets, assert_indirect_indexing=False
        )
        _, one = source.split("hl.tile(1, block_size=block_x)")
        self.assertRegex(one, r"out\d\[tile_x\.index\S* \+ tmp\d+\] = tmp")

    def test_conditionals_keep_their_order(self):
        def cond(p, x):
            branches = (lambda a: (a.sin(),)), (lambda a: (a.cos(),))
            return torch.ops.higher_order.cond(p, *branches, (x,))[0]

        def fn(p, u, v, x, y):
            f, g = torch._foreach_add([x, y], 1)
            first = cond(p, u)
            second = cond(p, first + f)
            return second, cond(p, v) + g

        args = [cuda_tensor(n) for n in (64, 32, 64, 32)]
        code = helion_output_code(
            fn,
            torch.tensor(True),
            *args,
            backend=helion_config.backend,
            autotune_effort="quick",
        )
        self.assertEqual(
            re.findall(r"# subgraph: true_graph_(\d)", code), ["0", "1", "2"]
        )

    def test_a_list_moves_few_bytes_for_each_launch_that_it_saves(self):
        def add(*xs):
            return torch._foreach_add(xs, 1)

        def results(w, x):
            # Too long to be computed again for each of its readers, so the loop of x
            # stores it, too.
            long = [
                functools.reduce(lambda a, _: a.sin(), range(40), a) for a in (w, x)
            ]
            sums = [a + a.exp() + a.neg() + a.abs() + a.cos() for a in long]
            return *torch._foreach_add(sums, 1), long[1]

        def scaled(x, y, s, t):
            return torch._foreach_mul([x, y], [s, t])

        # A loop of add() loads and stores 8 bytes for each element.
        n = LIST_BYTES_A_LAUNCH // 8
        long = n * 3 // 4
        for fn, lengths, expected in (
            (add, (n - 10, 10), [[n - 10, 10]]),
            (add, (n - 9, 10), [[n - 9], [10]]),
            # Two launches less for three loops. Two of them would stay apart.
            (add, (long, long - 1, n // 2), [[long, long - 1, n // 2]]),
            # The longest loop leaves the others together.
            (add, (3 * n, 30, 20, 10), [[3 * n], [30, 20, 10]]),
            (add, (2 * n, 30, 20, 10), [[2 * n, 30, 20, 10]]),
            (add, (3 * n, 2 * n, 20, 10), [[3 * n], [2 * n], [20, 10]]),
            # 12 bytes for each element of x, whose loop stores two results.
            (results, (long, 10), [[long, 10]]),
            (results, (10, long), [[long], [10]]),
            # s and t are one number each, which a loop loads once.
            (scaled, (long, 10, 1, 1), [[long, 10]]),
        ):
            with self.subTest(fn=fn.__name__, lengths=lengths):
                loops = [
                    [int(n) for n in re.findall(r"hl.tile\((\d+)", source)]
                    for source in self.sources(fn, *map(cuda_tensor, lengths))
                ]
                self.assertCountEqual(loops, expected)

        # 4 bytes for each element.
        half = [cuda_tensor(k, dtype=torch.bfloat16) for k in (2 * n - 10, 10)]
        self.assertEqual(len(self.sources(add, *half)), 1)

    def test_a_kernel_has_what_each_of_its_loops_needs_around_it(self):
        def draw(x, y, z, w, edges):
            # The loop of x comes first and needs randn() alone.
            return torch._foreach_add(
                [x, y, z, w],
                [
                    torch.randn_like(x),
                    torch.randint_like(y, 0, 10),
                    torch.rand_like(z),
                    torch.bucketize(torch.rand_like(w), edges),
                ],
            )

        shapes = (300, 200, 100, 50, 7)
        (source,) = self.sources(draw, *map(cuda_tensor, shapes), fallback_random=False)
        for name in ("rng import randn", "rng import randint64", "bucketize import"):
            self.assertIn(f"from helion.inductor.codegen.{name}", source)
        # HelionKernel.codegen_kernel() asks for this stream for each hl.rand().
        self.assertEqual("cute_rng_stream" in source, helion_config.backend == "cute")

    def test_an_index_into_a_dynamic_table_is_refused_by_its_name(self):
        mode, size = symbolic_size(1000, (2, 2**24))
        tables = cuda_tensor(size, mode=mode), cuda_tensor(2000, mode=mode)
        places = [cuda_tensor(n, dtype=torch.int64, mode=mode) for n in (64, 32)]
        with self.assertRaisesRegex(Exception, "Unsupported: dynamic_index"):
            self.sources(
                lambda x, y, i, j: torch._foreach_add([x[i], y[j]], 1),
                *tables,
                *places,
                assert_indirect_indexing=False,
            )

    def test_what_the_loops_do_can_differ(self):
        def copy(a, b, x, y):
            torch._foreach_copy_([a, b], [x, y.sin()])
            return a, b

        dtypes = torch.bfloat16, torch.uint8, torch.float32, torch.uint8
        lengths = 300, 200, 300, 200
        (source,) = self.sources(
            copy,
            *(cuda_tensor(n, dtype=d) for n, d in zip(lengths, dtypes, strict=True)),
        )
        self.assertEqual(source.count("block_size=block_x"), 2)

    def test_an_update_in_place_loads_its_array_once(self):
        def fn(x, y):
            torch._foreach_add_([x, y], 1)
            return x, y

        # 8 bytes for each element, and not 12.
        length = LIST_BYTES_A_LAUNCH // 10
        (source,) = self.sources(fn, cuda_tensor(length), cuda_tensor(16))
        self.assertEqual(source.count("block_size=block_x"), 2)

    def test_other_lists_and_devices_have_launches_of_their_own(self):
        def lists(w, x, y, z):
            return *torch._foreach_add([w, x], 1), *torch._foreach_add([y, z], 1)

        def devices(w, x, y, z):
            return torch._foreach_add([w, x, y, z], 1)

        lengths = 64, 16, 32, 8
        with FAKE_MODE:
            two = [
                torch.empty(n, device=f"cuda:{i // 2}") for i, n in enumerate(lengths)
            ]
        for fn, args in ((lists, map(cuda_tensor, lengths)), (devices, two)):
            with self.subTest(fn=fn.__name__):
                sources = self.sources(fn, *args)
                self.assertEqual([s.count("hl.tile(") for s in sources], [2, 2])

    def test_a_later_loop_writes_over_what_it_reads(self):
        # The second result takes the memory of the second cumsum, which nothing
        # reads behind this launch.
        def fn(x, y):
            sums = x.cumsum(0)
            return *torch._foreach_add([sums, y.cumsum(0)], 1), sums

        (source,) = self.sources(fn, cuda_tensor(64), cuda_tensor(16))
        _, later = source.split("hl.tile(16, block_size=block_x)")
        self.assertRegex(later, r"in_out0\[tile_x\] = ")

    def test_the_copies_of_a_cat(self):
        (source,) = self.sources(
            lambda x, y: torch.cat([x, y]),
            cuda_tensor(117),
            cuda_tensor(197),
            max_pointwise_cat_inputs=0,
            max_complex_pointwise_cat_inputs=0,
        )
        self.assertEqual(source.count("block_size=block_x"), 2)

    def test_fusion_comes_first(self):
        def shared(x, y):
            return torch._foreach_mul([x, y], [x, x])

        def crossed(x, y):
            a, b = torch._foreach_add([x, y], 1)
            return torch._foreach_add([a, b], [b, a])

        def consumer(x, y):
            a, b = torch._foreach_add([x, y], 1)
            return a * b

        for fn in (shared, crossed, consumer):
            with self.subTest(fn=fn.__name__):
                (source,) = self.sources(fn, cuda_tensor(64), cuda_tensor(64))
                self.assertEqual(source.count("hl.tile("), 1)
                self.assertEqual(source.count("= in0[tile_x]"), 1)

    def test_a_member_that_reads_another_comes_after_it(self):
        def fn(x, y):
            a = torch._foreach_add([x, y], 1)
            return *a, *torch._foreach_mul([a[0].flip(0), a[1].flip(0)], 2)

        first, second = self.sources(fn, cuda_tensor(64), cuda_tensor(32))
        for source in (first, second):
            self.assertEqual(source.count("block_size=block_x"), 2)

        def one_list(x, y, v, w, z):
            a, b = torch._foreach_mul([x, y], [v, w])
            first = a + z
            return first, b + first.flip(0)

        apart = self.sources(one_list, *map(cuda_tensor, [64] * 5))
        self.assertEqual(len(apart), 2)

    def test_a_member_that_a_split_sum_did_not_take(self):
        # The split of y.sum((0, 2, 3)) asks for y with its own loops, over
        # [784, 64, 128], and then runs beside y.sum(1) without it.
        def fn(g, x, *short):
            y, *others = torch._foreach_mul([g, *short], [torch.sigmoid(x), *short])
            return y, *others, y.sum((0, 2, 3)), y.sum(1)

        images = [cuda_tensor(32, 56, 56, 64).permute(0, 3, 1, 2) for _ in range(2)]
        short = map(cuda_tensor, (64, 48, 32))
        options = {
            "triton.mix_order_reduction": True,
            # Not LeastTraffic, which has a plan that computes y in the loop of the sums.
            "_post_fusion_custom_pass": GroupForeach(),
        }
        first, *_ = self.sources(fn, *images, *short, **options)
        self.assertIn("for tile_x in hl.tile(6422528, block_size=block_x):", first)
        self.assertIn("for tile_x in hl.tile(64, block_size=block_x):", first)

    def test_other_kernels_keep_their_launch(self):
        def sums(x, y):
            return [t.sum(-1) for t in torch._foreach_add([x, y], 1)]

        def broadcast(x, y, b, c):
            return torch._foreach_add([x, y], [b, c])

        def masked(x, y):
            return torch._foreach_add([F.pad(x, (3, 5)), F.pad(y, (3, 5))], 1)

        x, y, c = cuda_tensor(37, 41), cuda_tensor(21, 13), cuda_tensor(21, 13)
        for fn, args in (
            (sums, (x, y)),
            (broadcast, (x, y, cuda_tensor(37, 1), c)),
            (masked, (cuda_tensor(100), cuda_tensor(64))),
        ):
            with self.subTest(fn=fn.__name__):
                apart = self.sources(fn, *args)
                self.assertEqual(len(apart), 2)
                self.assertNotIn("register_block_size", "".join(apart))

    def test_hooks_run_after_each_kernel(self):
        sources = self.sources(
            lambda x, y: torch._foreach_neg([x, y]),
            cuda_tensor(257),
            cuda_tensor(7),
            generate_intermediate_hooks=True,
        )
        self.assertEqual(len(sources), 2)

    def test_the_parameters_of_a_launch_are_bounded(self):
        def fn(*xs):
            return torch._foreach_neg(xs)

        # Two tensors for each loop, so the third has a kernel without siblings.
        xs = [cuda_tensor(n) for n in (11, 91, 3)]
        pair, last = self.sources(fn, *xs, combo_kernel_max_num_args=4)
        self.assertEqual(pair.count("hl.tile("), 2)
        self.assertNotIn("register_block_size", last)

    def test_a_pass_that_is_set_keeps_its_place(self):
        def fn(x, y):
            return torch._foreach_neg([x, y])

        args = cuda_tensor(11), cuda_tensor(7)
        with config.patch(_post_fusion_custom_pass=lambda nodes: nodes):
            before = config._post_fusion_custom_pass
            register_foreach()
            self.assertIs(config._post_fusion_custom_pass, before)
            self.assertEqual(len(self.sources(fn, *args)), 2)
        # With a pass of the user's before the fusion there is no LeastTraffic.
        with config.patch(
            _pre_fusion_custom_pass=lambda nodes: nodes, _post_fusion_custom_pass=None
        ):
            register_fusion_plan()
            register_foreach()
            self.assertIsInstance(config._post_fusion_custom_pass, GroupForeach)

    def test_the_pass_can_be_saved_and_cached(self):
        with config.patch(_post_fusion_custom_pass=None):
            register_foreach()
            # Inductor caches the graphs of a pass that has a key.
            self.assertIsNotNone(config._post_fusion_custom_pass.uuid())
            saved = pickle.loads(config.save_config())
            self.assertIsInstance(saved["_post_fusion_custom_pass"], GroupForeach)
            # PyTorch's script that reproduces a failed compile sets the pass again.
            lines = config.codegen_config().splitlines()
            (line,) = (line for line in lines if "_post_fusion_custom_pass" in line)
            config._post_fusion_custom_pass = None
            exec(line, {"torch": torch})
            self.assertIsInstance(config._post_fusion_custom_pass, GroupForeach)


@skipUnlessBackends(["cute"])
class TestIndependentMatmul(TestCase):
    def test_independent_products_share_left(self):
        def fn(a, b, c, w):
            return a @ w.t(), b @ w.t(), c @ w.t()

        xs = [cuda_tensor(2048, 4096, dtype=torch.bfloat16) for _ in range(3)]
        w = cuda_tensor(4096, 4096, dtype=torch.bfloat16)
        (source,) = helion_sources(fn, *xs, w)
        self.assertIn("hl.tile([4096, 2048])", source)
        lhs = re.findall(r"torch\.addmm\(\w+, (\w+),", source)
        self.assertEqual(len(lhs), 3)
        self.assertEqual(len(set(lhs)), 1)
        self.assertIn("out2[tile_y, tile_x]", source)

    def test_shared_input_keeps_decode_orientation(self):
        def fn(x, w, u):
            return x @ w.t(), x @ u.t()

        w = cuda_tensor(14336, 4096, dtype=torch.bfloat16)
        u = cuda_tensor(14336, 4096, dtype=torch.bfloat16)
        for m, grid in ((16, [14336, 16]), (64, [64, 14336])):
            x = cuda_tensor(m, 4096, dtype=torch.bfloat16)
            (source,) = helion_sources(fn, x, w, u)
            self.assertIn(f"hl.tile({grid})", source)

    def test_one_row_beside_a_reduction(self):
        # The mean and the product share a kernel, whose tiles have an axis for the one
        # row of x or channel of q. An operand computed from the mean or softmax has it.
        def centered(x, v):
            return x @ (v - v.mean(-1, keepdim=True)).mT

        def attention(q, v):
            return F.scaled_dot_product_attention(q, v + 1, v + 1)

        for fn, dim, *sizes in (
            (centered, -3, (2, 3, 1, 408), (2, 3, 64, 408)),
            (attention, -1, (2, 300, 1), (2, 300, 1)),
        ):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(fn=fn.__name__, dtype=dtype):
                    args = [cuda_tensor(*size, dtype=dtype) for size in sizes]
                    (source,) = helion_sources(fn, *args)
                    # The dot reads the operand without that axis.
                    dropped = re.findall(
                        rf"(tmp\d+) = torch\.amax\(tmp\d+, {dim}\)\n", source
                    )
                    dot = re.search(r"torch\.b(?:addb)?mm\((.*)\)", source)[1]
                    self.assertTrue(set(dropped) & set(dot.split(", ")), source)

        def largest(x, v):
            return x.amax(-1, keepdim=True).expand(-1, 408) @ v

        # The dot of one column reads the largest of a row as tmp1.expand(tile_y, rdim).
        # tmp1 is [tile_y, 1]: a dim of 1 has no axis to drop.
        x, v = cuda_tensor(300, 408), cuda_tensor(408, 1)
        (source,) = helion_sources(largest, x, v)
        self.assertRegex(source, r"= torch\.mm\(tmp\d+, tmp\d+\)")

        # An axis of more elements stays. y @ w.t() has rows of both matrices of y on
        # tile_y, and b a matrix for each: in2[tile_y // 129, tile_r, tile_x]. A
        # torch.amax over its rows would compile, to wrong products.
        def batch_beside_shared(x, w, b):
            y = x * 0.5
            return y @ w.t(), y @ b

        x = cuda_tensor(2 * 129 * 76).as_strided((2, 129, 76), (9804, 1, 129))
        w, b = cuda_tensor(128, 76), cuda_tensor(2, 76, 128)
        try:
            sources = helion_sources(batch_beside_shared, x, w, b)
        except InductorError as error:
            self.assertIn("Cannot broadcast Helion", str(error))
        else:
            self.assertNotIn("torch.amax(", "".join(sources))

    def test_a_view_that_the_tiles_of_a_product_do_not_fit(self):
        # The kernel of x @ b, for b of [2, 76, 128], has the tiles [2, 129, 128]. They
        # have no index of 129 rows of 256.
        def view(x, b, c, d):
            return (x @ b).view(129, 256) * c.t()

        # Beside a reader that fits, which the kernel of both products keeps.
        def shared(x, b, c, d):
            y = x * 0.5
            p, q = y @ b, y @ (b + 1)
            return p + q, p.view(129, 256) * c.t()

        # The loops of this product merge into one over all outputs, and only a reader
        # that splits into [2, 129, 128] keeps that off its kernel.
        def equal_rows(x, b, c, d):
            p = x[:1, :1].expand(2, 129, -1) @ b[:1, :, :1].expand(2, -1, 128)
            return p.view(129, 256) * c.t()

        # By rows, p.view(129, 256) and d have consecutive elements in one order. One
        # loop over all of them splits into any tiles.
        def in_order(x, b, c, d):
            return (x @ b).view(129, 256) * d

        # Both matrices of x multiply one w, so that the merged loops of the product are
        # [258, 128]. The view has a tile of 2 rows for each of the 129.
        def one_matrix(x, b, c, d):
            return torch.bmm(x, b[:1].expand(2, -1, -1)).view(129, 256) * c.t()

        args = list(
            starmap(cuda_tensor, ((2, 129, 76), (2, 76, 128), (256, 129), (129, 256)))
        )
        # Before the check neither backend compiled the first three. They write kernels
        # of their own from the same tiles, so each has all the programs.
        for backend in ("cute", "triton"):
            for fn, grid, tiles in (
                (view, "[2, 129, 128]", "[129, 256]"),
                (shared, "[2, 129, 128]", "[129, 256]"),
                (equal_rows, "[2, 129, 128]", "[129, 256]"),
                (in_order, "[2, 129, 128]", None),
                (one_matrix, "[258, 128]", None),
            ):
                with self.subTest(backend=backend, fn=fn.__name__):
                    dot, *rest = helion_sources(fn, *args, backend=backend)
                    self.assertIn(f"hl.tile({grid})", dot)
                    self.assertEqual(len(rest), tiles is not None)
                    for source in rest:
                        self.assertIn(f"hl.tile({tiles})", source)

    def test_a_shared_matrix_before_a_batch_of_them(self):
        # Inductor tiles the 258 x 128 outputs of y @ w.t(), the first product. In
        # that grid y @ b would read in2[tile_y // 129, tile_r, tile_x].
        def shared_first(x, w, b):
            y = x * 0.5
            return y @ w.t(), y @ b

        def shared_last(x, w, b):
            y = x * 0.5
            return y @ b, y @ w.t()

        def scaled(x, w, b):
            y = x * 0.5
            return y @ w.t(), y @ (b * 2)

        def one_row(x, w, b):
            # in2[tile_z, tile_x] is the same for each step of K.
            y = x * 0.5
            return y @ w.t(), y @ b[:, :1].expand(-1, 76, -1)

        for fn, dtype in itertools.product(
            (shared_first, shared_last, scaled, one_row),
            (torch.float32, torch.bfloat16),
        ):
            with self.subTest(fn=fn.__name__, dtype=dtype):
                # y keeps the order of x, whose columns are contiguous.
                x = cuda_tensor(2 * 129 * 76, dtype=dtype)
                x = x.as_strided((2, 129, 76), (9804, 1, 129))
                w = cuda_tensor(128, 76, dtype=dtype)
                (source,) = helion_sources(
                    fn, x, w, cuda_tensor(2, 76, 128, dtype=dtype)
                )
                self.assertIn("hl.tile([2, 129, 128])", source)

        # A node behind the first product has to fit the tiles of the batch.
        def view(x, w, b, c):
            y = x * 0.5
            p = y @ w.t()
            return p + y @ b, p.view(129, 256) * c.t()

        x = cuda_tensor(2 * 129 * 76).as_strided((2, 129, 76), (9804, 1, 129))
        w, b, c = cuda_tensor(128, 76), cuda_tensor(2, 76, 128), cuda_tensor(256, 129)
        dots, after = helion_sources(view, x, w, b, c)
        self.assertIn("hl.tile([2, 129, 128])", dots)
        self.assertIn("hl.tile([129, 256])", after)

        # With one matrix for all of x in both, an MMA tile spans rows of several.
        def both_shared(x, w, v):
            p, q = (torch.bmm(x, a.t().expand(3, -1, -1)) for a in (w, v))
            return p, p + q

        x = cuda_tensor(3, 257, 1920, dtype=torch.float16)
        w, v = (cuda_tensor(15, 1920, dtype=x.dtype) for _ in range(2))
        (source,) = helion_sources(both_shared, x, w, v)
        self.assertIn("hl.tile([771, 15])", source)

    def test_distinct_weight_views(self):
        def fn(x, w):
            return x @ w[:4096].t(), x @ w[4096:].t()

        x = cuda_tensor(2048, 4096, dtype=torch.bfloat16)
        w = cuda_tensor(8192, 4096, dtype=torch.bfloat16)
        (source,) = helion_sources(fn, x, w)
        self.assertIn("hl.tile([2048, 4096])", source)


class TestPaddedFactoryRdim(TestCase):
    @skipUnlessCuteAvailable("prefers_persistent_padded_reduction() is CuTe's")
    def test_a_flipped_rdim_stays_one_block(self):
        # The kernel loads along this padded rdim of 3000
        # (HelionScheduling.rolls_factory_rdim()).
        (source,) = helion_sources(
            lambda x: x.flip(-1).sum(-1), cuda_tensor(64, 3000), split_reductions=False
        )
        self.assertIn("rdim = hl.zeros([tile_x, 3000]).size(1)", source)
        self.assertNotIn("for tile_r", source)

    def test_a_searched_strided_rdim_has_its_operands_name(self):
        # The sum over the outer dim beside the stores of its terms, whose
        # rdim of 512 Helion rolls under that name only.  A factory's dim of
        # 768 rolls too, and without a search the default is better known.
        def fn(x, m):
            y = x - m[:, None]
            return y, y.sum(0)

        for backend in ("cute", "triton"):
            for rows, effort, name in (
                (512, "full", "in0[:, tile_x].size(0)"),
                (512, "none", "hl.zeros([tile_x, 512]).size(1)"),
                (768, "full", "hl.zeros([tile_x, 768]).size(1)"),
            ):
                args = cuda_tensor(rows, 4096), cuda_tensor(rows)
                (source,) = helion_sources(
                    fn,
                    *args,
                    backend=backend,
                    autotune_effort=effort,
                    split_reductions=False,
                )
                self.assertIn(f"rdim = {name}\n", source)

    def test_the_k_of_a_product_keeps_the_factorys_name(self):
        # The MMA takes K as one block. Rolled, the product runs on scalar threads.
        def fn(x, w):
            return x.mT @ w.mT

        x = cuda_tensor(3, 8, 80, dtype=torch.bfloat16)
        w = cuda_tensor(127, 8, dtype=torch.bfloat16)
        for backend in ("cute", "triton"):
            with self.subTest(backend=backend):
                (source,) = helion_sources(
                    fn, x, w, autotune_effort="full", backend=backend
                )
                self.assertIn("rdim = hl.zeros([tile_x, 8]).size(1)\n", source)

    def test_an_rdim_that_a_kernel_reads_again_keeps_the_factorys_name(self):
        def normalized(x, m):
            y = x - x.mean(0) + m[:, None]
            return y, (y * y).sum(0)

        args = cuda_tensor(512, 4096), cuda_tensor(512)
        (source,) = helion_sources(
            normalized, *args, autotune_effort="full", split_reductions=False
        )
        self.assertIn("rdim = hl.zeros([tile_x, 512]).size(1)\n", source)

    def test_a_part_of_a_cat_does_not_name_a_strided_rdim(self):
        # Behind the sum over 512 rows, the kernel stores the two halves of the
        # cat by themselves.  The first one reads in1[:, tile_x], of 256 rows.
        def fn(x, a, b):
            z = x.roll(3, 0)
            return z.sum(0), torch.cat((a, b), 0) + z

        args = cuda_tensor(512, 4096), cuda_tensor(256, 4096), cuda_tensor(256, 4096)
        (source,) = helion_sources(
            fn, *args, autotune_effort="full", split_reductions=False
        )
        self.assertIn("in1[:, tile_x]", source)
        self.assertIn("rdim = hl.zeros([tile_x, 512]).size(1)\n", source)

    def test_a_contiguous_rdim_keeps_the_factorys_name(self):
        def fn(x, m):
            y = x - m[None, :].flip(-1)
            return y, y.sum(-1)

        args = cuda_tensor(4096, 512), cuda_tensor(512)
        (source,) = helion_sources(
            fn, *args, autotune_effort="full", split_reductions=False
        )
        self.assertIn("rdim = hl.zeros([tile_x, 512]).size(1)\n", source)


class TestOneValueRdim(TestCase):
    """Reductions of an rdim that holds one value n times
    (HelionKernel.reduce_one_value())."""

    def test_no_reduction_is_left(self):
        def reductions(x):
            return (
                x.sum(-1),
                x.amax(-1),
                x.amin(-1),
                x.prod(-1),
                (x > 0).any(-1),
                x.argmax(-1),
                x.var(-1),
                x.softmax(-1),
            )

        def used_twice(x):
            y = x.expand(64, 128)
            y = y * y.sum(-1, keepdim=True)
            return y.sum(-1)

        def the_same_in_each_row(n, reduce):
            # r + n * x < 16 * n as x < 16
            def fn(x, y):
                index = torch.arange(64 * n, device=x.device).view(64, n)
                return reduce(torch.where(index < 16 * n, x, y))

            return fn

        one = cuda_tensor(64, 1)
        # One block holds the rdims of 128 and 8. The kernels for 4096 loop over
        # them, whose reductions have code of their own. Both backends, as their
        # kernels take other rdims in one block.
        cases = [
            (lambda x: reductions(x.expand(64, 128)), (one,)),
            (lambda x: reductions(x.expand(64, 4096)), (one,)),
            (used_twice, (one,)),
            (the_same_in_each_row(8, lambda x: x.sum(-1)), (one, one)),
            (the_same_in_each_row(4096, reductions), (one, one)),
        ]
        for backend in ("cute", "triton"):
            for i, (fn, args) in enumerate(cases):
                with self.subTest(backend=backend, case=i):
                    sources = helion_sources(fn, *args, backend=backend)
                    self.assertTrue(sources)
                    for source in sources:
                        self.assertNotRegex(
                            source,
                            r"torch\.(sum|prod|amax|amin|any)\("
                            r"|\.expand\(.*(rdim|tile_r)",
                        )

    def test_a_scattered_row_keeps_its_reduction(self):
        # out1[hl.arange(rdim) + 512*tmp5.reshape([tile_x, 1])]: only the reduction
        # gives the CuTe backend the lanes of the range.
        def scattered(x, i, out, _y):
            rows = x.expand(2048, 512)
            out.index_copy_(0, i, rows * rows.sum(-1, keepdim=True))
            return rows.amax(-1)

        def by_index(x, i, out, _y):
            index = torch.arange(2048 * 512, device=x.device).view(2048, 512)
            rows = torch.where(index < 512 * 16, x, x + 1)
            out.index_copy_(0, i, rows * rows.sum(-1, keepdim=True))

        # The reductions name y, but the condition holds for each element.
        def always(x, i, out, y):
            rows = torch.where(torch.arange(512, device=x.device) < 512, x, y)
            total = rows.sum(-1, keepdim=True)
            out.index_copy_(0, i, x.expand(2048, 512) * total)
            return rows.amax(-1)

        def flipped(x, _i, out, _y):
            rows = x.expand(2048, 512)
            index = torch.arange(512, device=x.device).flip(0)
            out.index_copy_(1, index, rows * rows.sum(-1, keepdim=True))

        # A segment for each part of the cat: hl.atomic_add(out0, [hl.arange(rdim) +
        # 512*tmp17.reshape([tile_x, 1])], ...). The CuTe backend refuses this without
        # a reduction.
        def segments(x, i, out, _y):
            rows = x.expand(2048, 512)
            index = torch.cat((i[1024:], i[:1024]))
            total = rows.sum(-1, keepdim=True)
            out.index_put_((index,), rows * total, accumulate=True)

        def in_place(x, _i, out, _y):
            rows = x.expand(2048, 512)
            out.copy_(out * rows.sum(-1, keepdim=True))

        # torch.amax(y) gives the range its lanes.
        def beside(x, i, out, y):
            rows = x.expand(2048, 512)
            total = rows.sum(-1, keepdim=True) + y.amax(-1, keepdim=True)
            out.index_copy_(0, i, rows * total)

        args = (
            cuda_tensor(2048, 1),
            cuda_tensor(2048, dtype=torch.int64),
            cuda_tensor(2048, 512),
            cuda_tensor(2048, 512),
        )
        # Each case comes to the rule in another way, or stays out of it. The rule is
        # CuTe's, so one case is enough for Triton.
        kept = (scattered, by_index, always, flipped, segments)
        cases = [(fn, "cute") for fn in (*kept, in_place, beside)]
        for fn, backend in (*cases, (scattered, "triton")):
            with self.subTest(backend=backend, fn=fn.__name__):
                (source,) = helion_sources(
                    fn, *args, backend=backend, assert_indirect_indexing=False
                )
                self.assertEqual(
                    "torch.sum(" in source, backend == "cute" and fn in kept
                )

        # Beside a sum over x, in one loop.
        def mixed(x, out, y):
            rows = x.expand(16384, 384)
            index = torch.arange(384, device=x.device).flip(0)
            out.index_copy_(1, index, rows * y)
            return rows.sum(-1), (rows * y).sum(0)

        source = helion_sources(
            mixed,
            cuda_tensor(16384, 1),
            cuda_tensor(16384, 384),
            cuda_tensor(16384, 384),
            backend="cute",
            assert_indirect_indexing=False,
        )[0]
        self.assertIn("part0 = part0 + torch.sum(", source)
        self.assertRegex(source, r"= torch\.sum\(\w+, -1\)")

    def test_a_loop_that_reduces_over_x_keeps_its_reductions(self):
        # CuTe would add v to m once for each of the 384 elements of a row.
        def fn(x, y, s, m, over_x):
            v = s.expand_as(x).sum(-1, keepdim=True)
            m.copy_(m + v)
            return v, x + (y * s).sum(-1, keepdim=True), over_x(x, 0)

        args = [cuda_tensor(16384, n) for n in (384, 384, 1, 1)]
        for over_x, part in (
            (torch.sum, "part0 = part0 + torch.sum("),
            (torch.prod, "part0 = part0 * torch.prod("),
        ):
            for backend, sums in (("cute", 2), ("triton", 1)):
                with self.subTest(over_x=over_x.__name__, backend=backend):
                    source = helion_sources(
                        functools.partial(fn, over_x=over_x), *args, backend=backend
                    )[0]
                    self.assertIn(part, source)
                    self.assertEqual(
                        source.count("torch.sum("), sums + (over_x is torch.sum)
                    )

    def test_over_runs(self):
        # Four runs of 128 elements, in a tile of their own. Each run holds one
        # value 128 times, or all of them hold one value 512 times.
        def by_run(x):
            return x.expand(48, 4, 128).sum((1, 2))

        def over_all(x, y):
            x = x.expand(4, 48, 128)
            return (x * y).sum((0, 2)), x.sum((0, 2)), x.amax((0, 2))

        for fn, args, count, sums in (
            (by_run, (cuda_tensor(48, 4, 1),), "128.0", 1),
            (over_all, (cuda_tensor(48, 1), cuda_tensor(4, 48, 128)), "512.0", 2),
        ):
            (source,) = helion_sources(fn, *args, backend="triton")
            self.assertIn("tile_q", source)
            self.assertIn(f" = {count}\n", source)
            self.assertEqual(source.count("torch.sum("), sums)

    def test_beside_a_reduction_of_the_row(self):
        # x * y has another value at each r, and its sum stays one.
        def fn(x, y):
            x = x.expand(64, 128)
            return (x * y).sum(-1), x.sum(-1) + y.sum(-1)

        for backend in ("cute", "triton"):
            with self.subTest(backend=backend):
                sources = helion_sources(
                    fn, cuda_tensor(64, 1), cuda_tensor(64, 128), backend=backend
                )
                self.assertEqual(sum(s.count("torch.sum(") for s in sources), 2)
                self.assertTrue(any("128.0" in source for source in sources))
                self.assertFalse(any(".expand(" in source for source in sources))


@skipUnlessBackends(["cute"])
class TestSingletonMatmul(TestCase):
    def test_private_operands_with_unit_axes(self):
        def fn(a, b):
            return a.relu() @ b.abs()

        for batch in ((), (3,)):
            for m, n in ((1, 128), (128, 1), (1, 1)):
                with self.subTest(batch=batch, m=m, n=n):
                    a = cuda_tensor(*batch, m, 256, dtype=torch.bfloat16)
                    b = cuda_tensor(*batch, 256, n, dtype=torch.bfloat16)
                    (source,) = helion_sources(fn, a, b)
                    self.assertIn("torch.relu(", source)
                    self.assertIn("torch.abs(", source)
                    self.assertRegex(source, r"torch\.(?:addmm|baddbmm|mm|bmm)\(")

    def test_private_operands_with_unit_k(self):
        for m, n in ((1, 128), (128, 1), (128, 256), (1, 1)):
            a = cuda_tensor(m, 1, dtype=torch.bfloat16)
            b = cuda_tensor(1, n, dtype=torch.bfloat16)
            for fn in (
                lambda a, b: a.relu() @ b.abs(),
                lambda a, b: torch.mm(a.relu(), b.abs(), out_dtype=torch.float32),
            ):
                with self.subTest(m=m, n=n, fn=fn):
                    (source,) = helion_sources(fn, a, b)
                    self.assertIn("torch.relu(", source)
                    self.assertIn("torch.abs(", source)
                    self.assertIn(" * ", source)

    def test_returned_operand_precedes_dot(self):
        def left(a, b):
            y = a.relu()
            return y @ b, y

        def right(a, b):
            y = b.relu()
            return a @ y, y

        for batch in ((), (1,), (3,)):
            for fn, m, n in ((left, 64, 1), (right, 1, 64)):
                with self.subTest(batch=batch, m=m, n=n):
                    a = cuda_tensor(*batch, m, 128, dtype=torch.bfloat16)
                    b = cuda_tensor(*batch, 128, n, dtype=torch.bfloat16)
                    producer, product = helion_sources(fn, a, b)
                    self.assertIn("torch.relu(", producer)
                    self.assertRegex(product, r"torch\.(?:addmm|baddbmm|mm|bmm)\(")

    def test_gemv_keeps_matrix_loads(self):
        # A [K] load expanded in the kernel hides the layout from simt_gemv.
        a = cuda_tensor(1, 1024, dtype=torch.bfloat16)
        b = cuda_tensor(128, 1024, dtype=torch.bfloat16).t()
        (source,) = helion_sources(torch.mm, a, b)
        self.assertIn("for tile_y, tile_x in hl.tile([1, 128]):", source)
        self.assertIn("in0[tile_y, tile_r]", source)
        self.assertIn("in1[tile_r, tile_x]", source)
        self.assertIn("torch.addmm(", source)
        self.assertIn("out0[tile_y, tile_x]", source)
        self.assertNotIn(".expand(", source)

    def test_bmm_matrix_and_batch_axes(self):
        for batch, m, n in ((3, 1, 128), (3, 128, 1), (3, 1, 1), (1, 1, 128)):
            with self.subTest(batch=batch, m=m, n=n):
                a = cuda_tensor(batch, m, 1024, dtype=torch.bfloat16)
                b = cuda_tensor(batch, 1024, n, dtype=torch.bfloat16)
                (source,) = helion_sources(torch.bmm, a, b)
                dims = [m, n] if batch == 1 else [batch, m, n]
                self.assertIn(f"hl.tile({dims})", source)
                self.assertRegex(
                    source,
                    r"torch\.(?:addmm|mm)\("
                    if batch == 1
                    else r"torch\.(?:baddbmm|bmm)\(",
                )
                self.assertNotIn(".expand(", source)

    def test_inner_dimension_one(self):
        # K=1 leaves a pointwise dot, even inside another dot's operands.
        a = cuda_tensor(1, 1, dtype=torch.bfloat16)
        b = cuda_tensor(1, 512, dtype=torch.bfloat16)
        c = cuda_tensor(512, 256, dtype=torch.bfloat16)
        (source,) = helion_sources(lambda a, b, c: (a @ b) @ c, a, b, c)
        self.assertIn(" * ", source)
        self.assertEqual(source.count("torch.addmm("), 1)

    def test_opposite_vectors(self):
        # One flat output axis for both products, with different matrix axes.
        a = cuda_tensor(1, 512, dtype=torch.bfloat16)
        b = cuda_tensor(512, 256, dtype=torch.bfloat16)
        sources = helion_sources(lambda a, b: (a @ b, b.t() @ a.t()), a, b)
        self.assertEqual(len(sources), 2)
        self.assertIn("hl.tile([1, 256])", "".join(sources))
        self.assertIn("hl.tile([256, 1])", "".join(sources))


class TestTransposeMatmul(TestCase):
    # HelionChoices.transpose_matmul() hands the skinny rule the operands' storage
    # offsets: on GB300, bf16 [128, 1024] @ [1024, 3072] over a row-major b transposes
    # with b's rows on 128-byte lines, not 8 elements into its storage.

    @staticmethod
    def layout(size, stride, offset=0):
        return ir.FixedLayout(
            torch.device("cuda", 0), torch.bfloat16, size, stride, offset
        )

    def b_layout(self, offset=0):
        """The layout of b, row-major [1024, 3072], at `offset`."""
        return self.layout([1024, 3072], [3072, 1], offset)

    def transposes(self, graph, b):
        """Whether bf16 [128, 1024] @ b, lowered in `graph`, transposes on a CPU
        stand-in of GB300."""
        a = ir.TensorBox.create(
            ir.InputBuffer(name="a", layout=self.layout([128, 1024], [1024, 1]))
        )
        gb300 = SimpleNamespace(major=10, multi_processor_count=152)
        with (
            V.set_graph_handler(graph),
            config.patch(cuda_backend="helion"),
            helion_config.patch(backend="cute"),
            # (it reads the graph being lowered: python_wrapper())
            patch.object(HelionChoices, "use_native_matmul", return_value=True),
            patch(
                "torch._inductor.runtime.hints.DeviceProperties.create",
                return_value=gb300,
            ),
        ):
            return HelionChoices().transpose_matmul(a, b)

    @skipUnlessBackends(["cute"])
    def test_transposed_dot_and_row_sum(self):
        def fn(x, w):
            y = x @ w.T
            return y, y.float().sum(-1)

        x = cuda_tensor(8192, 1024, dtype=torch.bfloat16)
        w = cuda_tensor(1024, 1024, dtype=torch.bfloat16)
        with patch.object(HelionChoices, "transpose_matmul", return_value=True):
            dot, row = helion_sources(fn, x, w, backend="triton")
            fused, fold = helion_sources(fn, x, w, backend="cute")
        self.assertIn("for tile_y, tile_x in hl.tile([1024, 8192]):", dot)
        self.assertIn("in0[tile_y, tile_r]", dot)
        self.assertIn("in1[tile_r, tile_x]", dot)
        self.assertIn("out0[tile_y, tile_x]", dot)
        self.assertIn("for tile_x in hl.tile(8192):", row)
        self.assertIn("in0[tile_x, :]", row)
        # CuTe restores the output orientation so adjacent columns
        # contribute to the same row sum without transposing the store.
        self.assertIn("hl.tile([8192, 1024], block_size=[block_y, block_x])", fused)
        self.assertIn("in0[tile_r, tile_x]", fused)
        self.assertIn("in1[tile_y, tile_r]", fused)
        self.assertIn("out0[tile_y, tile_x]", fused)
        self.assertIn("ws[tile_y, tile_x.id] = torch.sum(", fused)
        self.assertIn("in0[tile_x, :]", fold)

    def test_skinny_rule_reads_the_offsets(self):
        # b sliced from a graph input: a ReinterpretView at the slice's offset
        graph = GraphLowering(torch.fx.symbolic_trace(lambda x: x + 1))
        storage = ir.InputBuffer(name="b", layout=self.layout([64 + 1024 * 3072], [1]))
        for offset, transposes in ((0, True), (64, True), (8, False)):
            b = ir.ReinterpretView(data=storage, layout=self.b_layout(offset))
            self.assertEqual(self.transposes(graph, b), transposes, offset)

    def test_skinny_rule_reads_input_offsets(self):
        # A graph input or constant at an offset reads offset 0 in its layout; its own
        # offset counts, adds to a view's, and a symbolic one counts by its hint.
        graph = GraphLowering(torch.fx.symbolic_trace(lambda x: x + 1))
        b = ir.TensorBox.create(ir.InputBuffer(name="b", layout=self.b_layout()))
        offsets = graph.graph_input_storage_offsets
        for offset, transposes in ((0, True), (64, True), (8, False)):
            offsets["b"] = sympy.Integer(offset)
            self.assertEqual(self.transposes(graph, b), transposes, offset)
        # a view 56 elements into an input at offset 8: 64 in all
        offsets["b"] = sympy.Integer(8)
        for view_offset, transposes in ((56, True), (0, False)):
            view = ir.ReinterpretView(data=b.data, layout=self.b_layout(view_offset))
            self.assertEqual(self.transposes(graph, view), transposes, view_offset)
        for hint, transposes in ((64, True), (8, False)):
            offsets["b"] = graph.sizevars.shape_env.create_symbol(
                hint, ConstantSource(f"b_offset_{hint}"), DimDynamic.DYNAMIC
            )
            self.assertEqual(self.transposes(graph, b), transposes, hint)
        # (only the constant's storage offset is read)
        storage = torch.empty(64 + 1024 * 3072, dtype=torch.bfloat16)
        c = ir.TensorBox.create(ir.ConstantBuffer(name="c", layout=self.b_layout()))
        for offset, transposes in ((64, True), (8, False)):
            graph.constants["c"] = storage[offset:][: 1024 * 3072].view(1024, 3072)
            self.assertEqual(self.transposes(graph, c), transposes, offset)


def native_mm(mat1: ir.TensorBox, mat2: ir.TensorBox) -> ir.TensorBox:
    """aten.mm lowered on the CPU as Inductor's native matmul lowers it for
    the dot of a GPU kernel (kernel/mm.py's tuned_mm): each operand read
    where it is computed, not stored first as Inductor's CPU mm stores it, and
    rounded to its dtype, ops.to_dtype(x, dtype, use_compute_types=False); a
    sum over K of their products in place of the dot. (Back to the compute
    type after the rounding, which the CPU backend drops where a product
    rather than a cast reads it.)"""

    def rounded(x: ir.TensorBox) -> ir.TensorBox:
        dtype = x.get_dtype()
        return make_pointwise(
            lambda value: inductor_ops.to_dtype(
                inductor_ops.to_dtype(value, dtype, use_compute_types=False), dtype
            )
        )(x)

    products = lowerings[aten.mul](
        lowerings[aten.unsqueeze](rounded(mat1), -1),
        lowerings[aten.unsqueeze](rounded(mat2), 0),
    )
    return lowerings[aten.sum](products, [1])


# The TPU job's compiles make no pad decisions, with HelionChoices installed or not
skip_on_tpu = skipIfPallasTpu("Helion's mm lowering makes no pad decisions (#4746)")


class TestZeroPadLowering(TestCase):
    @skip_on_tpu
    def test_dynamic_pad(self):
        # A stock compile of an mm over a zero pad reads none of the pad's FX nodes
        # (HelionChoices.may_rewrite()); where the plan may use it, a pad of a dynamic N
        # or M is no pad (_zero_pad_source() None), not a failed compile.
        sources = []

        def read(mat, operand):
            sources.append(_zero_pad_source(mat, operand))
            return sources[-1]

        for tcgen05, fn, a_size, b_size in (
            (False, lambda a, b: a @ F.pad(b, (0, 7)), (8, 16), (16, 9)),
            (True, lambda a, b: a @ F.pad(b, (0, 7)), (8, 16), (16, 9)),
            (True, lambda a, b: F.pad(a, (0, 0, 0, 7)) @ b, (9, 16), (16, 8)),
        ):
            sources.clear()
            a, b = torch.randn(a_size), torch.randn(b_size)
            torch._dynamo.reset()
            with (
                fresh_cache(),
                # (HelionChoices itself: where another plugin registers its own
                # choices, V.choices composes them and hides HelionChoices')
                V.set_choices_handler(HelionChoices()),
                patch.object(HelionChoices, "may_rewrite", return_value=True)
                if tcgen05
                else contextlib.nullcontext(),
                patch("helion.inductor.lowering.mm._zero_pad_source", read),
            ):
                result = torch.compile(fn, dynamic=True)(a, b)
            torch.testing.assert_close(result, fn(a, b))
            self.assertEqual(sources, [None, None] if tcgen05 else [])

    def test_read_past_slice(self):
        # Which readers of a slice of the padded product can read past it, into the pad
        # (_read_past()): the caller of a returned slice or view of it, an as_strided
        # (also through split's or unsafe_split's views) and a custom op; not ops that
        # write a new tensor.
        def product(a, b):
            return aten.slice.Tensor(torch.mm(a, F.pad(b, (0, 7))), 1, 0, 1001)

        def unsafe_split(x):
            return aten.unsafe_split(x, 500, 1)[0]

        a, b = torch.randn(64, 128), torch.randn(128, 1001)
        strided = ((64, 1008), (1008, 1))
        for fn, read_past in (
            (lambda a, b: product(a, b).relu(), False),
            (lambda a, b: product(a, b).t().unsqueeze(0).relu(), False),
            (lambda a, b: product(a, b).add_(1).relu(), False),
            (product, True),
            (lambda a, b: product(a, b).t().unsqueeze(0), True),
            (lambda a, b: product(a, b).add_(1), True),
            (lambda a, b: product(a, b).as_strided(*strided).relu(), True),
            (
                lambda a, b: product(a, b).t().as_strided((1008, 64), (1, 1008)).relu(),
                True,
            ),
            (
                lambda a, b: product(a, b).split(500, 1)[0].as_strided(*strided).relu(),
                True,
            ),
            (lambda a, b: unsafe_split(product(a, b)).relu(), False),
            (
                lambda a, b: unsafe_split(product(a, b)).as_strided(*strided).relu(),
                True,
            ),
            (lambda a, b: strided_copy(product(a, b), [64, 1008], [1008, 1]), True),
        ):
            gm = make_fx(fn, tracing_mode="fake")(a, b)
            (node,) = gm.graph.find_nodes(op="call_function", target=aten.slice.Tensor)
            self.assertTrue(_slices_keep(node, 1, 1001, 1008))
            self.assertEqual(_read_past(node), read_past)

    @contextlib.contextmanager
    def tcgen05_path(
        self, *, native: bool = False
    ) -> Iterator[list[tuple[bool, bool]]]:
        # Compiles on the CPU as on the tcgen05 path, for operands whose rows TMA loads
        # and a product kept as written; with native, through a stand-in of the GPU's
        # native matmul (native_mm()). Yields (exact, answer) of each
        # pad_matmul_output() call.
        decisions = []
        decide = HelionChoices.pad_matmul_output

        def spy(choices, *args, exact):
            decisions.append((exact, decide(choices, *args, exact=exact)))
            return decisions[-1][1]

        torch._dynamo.reset()
        with (
            fresh_cache(),
            V.set_choices_handler(HelionChoices()),  # as in test_dynamic_pad
            helion_config.patch(backend="cute"),
            patch.object(HelionChoices, "may_rewrite", return_value=True),
            patch.object(HelionChoices, "_rewritable", return_value=True),
            patch.object(HelionChoices, "transpose_matmul", return_value=False),
            patch.object(HelionChoices, "copy_matmul_b", return_value=False),
            patch.object(HelionChoices, "pad_matmul_output", spy),
            patch.dict(lowerings, {aten.mm: native_mm})
            if native
            else contextlib.nullcontext(),
        ):
            yield decisions

    def assert_pad(self, pad, expected):
        # The pad as eager holds it: NaN where eager's is, +0 (not -0) elsewhere
        torch.testing.assert_close(pad, expected, equal_nan=True, rtol=0, atol=0)
        self.assertFalse(torch.signbit(pad.nan_to_num(1.0)).any())

    def assert_product_close(self, result, expected):
        # A compile that pads the product's output multiplies the unpadded operands,
        # eager the padded ones: a CPU BLAS may round the two products differently
        # (MKL does under the MKL_CBWR=AVX2 that test.yml exports), past fp32's
        # default tolerance where a sum cancels. The pads are compared exactly.
        torch.testing.assert_close(
            result, expected, equal_nan=True, rtol=1e-4, atol=1e-4
        )

    @skip_on_tpu
    def test_returned_slice(self):
        # The caller of a returned slice can view past it, into pad columns that hold
        # eager's sum(|a| * 0, 1) (_pad_of_product()), whether AOTAutograd returns the
        # slice or an _unsafe_view of it; an M pad's rows hold sum(|b| * 0, 0).
        def n_pad(a, b):
            return torch.mm(a, F.pad(b, (0, 7)))[:, :1001]

        def m_pad(a, b):
            return torch.mm(F.pad(a, (0, 0, 0, 7)), b)[:1001]

        past = ((64, 7), (1008, 1), 1001)
        for requires_grad in (False, True):
            a = torch.randn(64, 128)
            a[3, 5] = float("inf")
            a[5] = -a[5].abs() - 1
            a.requires_grad_(requires_grad)
            # K-major, as pad_matmul_output() takes the pad's source
            b = torch.randn(1001, 128, requires_grad=requires_grad).t()
            with self.tcgen05_path() as decisions:
                result = torch.compile(n_pad)(a, b).detach()
            expected = n_pad(a, b).detach()
            self.assertEqual(decisions, [(True, True)])
            self.assert_product_close(result, expected)
            self.assert_pad(result.as_strided(*past), expected.as_strided(*past))
            self.assertTrue(result.as_strided(*past)[3].isnan().all())

        a, b = torch.randn(1001, 128), torch.randn(128, 64)
        b[5, 3] = float("-inf")
        with self.tcgen05_path() as decisions:
            result = torch.compile(m_pad)(a, b)
        expected = m_pad(a, b)
        self.assertEqual(decisions, [(True, True)])
        self.assert_product_close(result, expected)
        past = ((7, 64), (64, 1), 1001 * 64)
        self.assert_pad(result.as_strided(*past), expected.as_strided(*past))

    @skip_on_tpu
    def test_computed_operand(self):
        # An operand computed in the kernel, a prologue x * 2, is rounded to its dtype
        # in the exact pad's reduction as in the dot: an fp16 x * 2 that overflows to
        # inf gives eager's NaN in its pad row.
        def fn(x, b):
            return torch.mm(x * 2, F.pad(b, (0, 7)))[:, :1001]

        x = torch.ones(64, 128, dtype=torch.float16)
        x[3, 5] = 40000
        b = torch.ones(1001, 128, dtype=torch.float16).t()
        with self.tcgen05_path(native=True) as decisions:
            result = torch.compile(fn)(x, b)
        expected = fn(x, b)
        self.assertEqual(decisions, [(True, True)])
        torch.testing.assert_close(result, expected, equal_nan=True)
        past = ((64, 7), (1008, 1), 1001)
        self.assert_pad(result.as_strided(*past), expected.as_strided(*past))
        self.assertTrue(result.as_strided(*past)[3].isnan().all())

    def test_computed_in_kernel(self):
        # The operands the exact pad's reduction rounds (computed_in_kernel()): x * 2
        # inlined or stored by a kernel the reduction may fuse with; not a graph input
        # or a view of one.
        graph = GraphLowering(torch.fx.symbolic_trace(lambda x: x + 1))
        layout = ir.FixedLayout(torch.device("cpu"), torch.float16, [64, 128], [128, 1])
        with V.set_graph_handler(graph):
            x = ir.TensorBox.create(ir.InputBuffer(name="x", layout=layout))
            stored = lowerings[aten.mul](x, 2)
            stored.realize()
            for node, computed in (
                (x, False),
                (lowerings[aten.permute](x, [1, 0]), False),
                (lowerings[aten.mul](x, 2), True),
                (lowerings[aten.permute](lowerings[aten.mul](x, 2), [1, 0]), True),
                (stored, True),
            ):
                self.assertEqual(computed_in_kernel(node), computed)

    @skip_on_tpu
    def test_op_reads_past_slice(self):
        # A custom op may read past the slice it is handed, into the pad (_read_past()).
        def fn(a, b):
            product = torch.mm(a, F.pad(b, (0, 7)))[:, :1001]
            return strided_copy(product, [64, 1008], [1008, 1])

        a, b = torch.randn(64, 128), torch.randn(1001, 128).t()
        a[3, 5] = float("inf")
        with self.tcgen05_path() as decisions:
            result = torch.compile(fn)(a, b)
        expected = fn(a, b)
        self.assertEqual(decisions, [(True, True)])
        self.assert_product_close(result[:, :1001], expected[:, :1001])
        self.assert_pad(result[:, 1001:], expected[:, 1001:])
        self.assertTrue(result[3, 1001:].isnan().all())

    @skip_on_tpu
    def test_as_strided_reads_eager_layout(self):
        # An as_strided reads the slice by eager's layout of the padded product, whose
        # rows comprehensive padding (forced here on the CPU) would widen.
        def fn(a, b):
            product = torch.mm(a, F.pad(b, (0, 9)))[:, :1031]
            return product.as_strided((64, 1040), (1040, 1)) * 2

        a, b = torch.randn(64, 128), torch.randn(1031, 128).t()
        a[3, 5] = float("inf")
        with (
            config.patch(comprehensive_padding=True, disable_padding_cpu=False),
            self.tcgen05_path() as decisions,
        ):
            result = torch.compile(fn)(a, b)
        expected = fn(a, b)
        self.assertEqual(decisions, [(True, True)])
        self.assert_product_close(result[:, :1031], expected[:, :1031])
        # The view reads the pad columns, which hold eager's (NaN in row 3)
        self.assert_pad(result[:, 1031:], expected[:, 1031:])
        self.assertTrue(result[3, 1031:].isnan().all())

    @skip_on_tpu
    def test_slice_read_inside(self):
        # Where every reader reads within the slice, the pad holds zeros: no reduction
        # over a.
        def fn(a, b):
            return torch.mm(a, F.pad(b, (0, 7)))[:, :1001].relu()

        a, b = torch.randn(64, 128), torch.randn(1001, 128).t()
        a[3, 5] = float("inf")
        with self.tcgen05_path() as decisions:
            result = torch.compile(fn)(a, b)
        self.assertEqual(decisions, [(False, True)])
        self.assert_product_close(result, fn(a, b))

    @skip_on_tpu
    def test_source_written_before_the_product(self):
        # A write into the pad's source between the pad and the product: left in
        # the input's copy_ epilogue, the dot reads the source as the pad did;
        # made in place before the product (reinplace_inplaceable_ops), into the
        # source or through an int32 view aliasing it, the rule declines.
        def fn(a, b, idx, v):
            padded = F.pad(a, (0, 0, 0, 7))
            a.index_put_((idx,), v)
            return torch.mm(padded, b)[:1001]

        def read_first(a, b, idx, v):
            padded = F.pad(a, (0, 0, 0, 7))
            edge = padded[:2] * 2
            a.index_put_((idx,), v)
            return torch.mm(padded, b)[:1001], edge

        def through_view(a, b, idx, v):
            padded = F.pad(a, (0, 0, 0, 7))
            a.view(torch.int32).index_put_((idx,), v)
            return torch.mm(padded, b)[:1001]

        idx = torch.tensor([0, 3])
        g = torch.Generator().manual_seed(0)
        floats = (
            torch.randn(1001, 128, generator=g),
            torch.randn(128, 64, generator=g),
            idx,
            torch.randn(2, 128, generator=g),
        )
        ones = (  # writes pairs of bf16 1.0 into rows of zeros
            torch.zeros(1001, 128, dtype=torch.bfloat16),
            torch.ones(128, 64, dtype=torch.bfloat16),
            idx,
            torch.full((2, 64), 0x3F803F80, dtype=torch.int32),
        )
        no_reorder = {"reorder_for_locality": False}
        for f, (a, *rest), patches, expected in (
            (fn, floats, {}, [(True, True)]),
            (fn, floats, no_reorder, []),
            (read_first, floats, {}, []),
            (through_view, ones, no_reorder, []),
        ):
            with config.patch(patches), self.tcgen05_path() as decisions:
                result = torch.compile(f)(a.clone(), *rest)
            self.assertEqual(decisions, expected)
            self.assert_product_close(result, f(a.clone(), *rest))

    @skip_on_tpu
    def test_exact_pad_cost(self):
        # The exact pad's reduction reads a once, the pad kernel it saves copies b: with
        # a larger than b the rule declines, and the pad kernel's padded b gives eager's
        # pad columns.
        def fn(a, b):
            return torch.mm(a, F.pad(b, (0, 7)))[:, :9]

        a, b = torch.randn(256, 64), torch.randn(9, 64).t()
        a[3, 5] = float("inf")
        with self.tcgen05_path() as decisions:
            result = torch.compile(fn)(a, b)
        expected = fn(a, b)
        self.assertEqual(decisions, [(True, False)])
        torch.testing.assert_close(result, expected, equal_nan=True)
        past = ((256, 7), (16, 1), 9)
        self.assert_pad(result.as_strided(*past), expected.as_strided(*past))


@skipUnlessBackends(["cute"])
class TestMatmulReduction(TestCase):
    @staticmethod
    def matrices(m=4096, n=1024, k=512, dtype=torch.bfloat16):
        return cuda_tensor(m, k, dtype=dtype), cuda_tensor(k, n, dtype=dtype)

    def test_whole_axis(self):
        # The reduction fits in the accumulator. Its free axis is the
        # kernel's only parallel axis, even for a sum over M.
        for m, n, fn in (
            (4096, 128, lambda a, b: (a @ b).sum(1)),
            (128, 4096, lambda a, b: (a @ b).sum(0)),
        ):
            with self.subTest(m=m, n=n):
                (source,) = helion_sources(fn, *self.matrices(m, n))
                self.assertIn("for tile_x in hl.tile(4096):", source)
                self.assertIn("hl.zeros([tile_x, 128]", source)
                self.assertIn("out0[tile_x] = torch.sum(", source)
                self.assertNotIn("ws", source)

    def test_leave_small_grids_free_to_split_k(self):
        for m, n, k, fn in (
            (128, 32, 1024, lambda a, b: (a @ b).sum(1)),
            (256, 128, 1024, lambda a, b: (a @ b).sum(1)),
            (128, 256, 1024, lambda a, b: (a @ b).sum(0)),
            (256, 256, 512, lambda a, b: (a @ b).sum(1)),
            (8192, 96, 512, lambda a, b: (a @ b).sum(1)),
        ):
            with self.subTest(m=m, n=n, k=k):
                sources = helion_sources(fn, *self.matrices(m, n, k))
                self.assertGreaterEqual(len(sources), 2)
                self.assertNotIn("torch.sum(", sources[0])

    def test_whole_axis_requires_a_dense_aligned_slice(self):
        def columns(a, b):
            return (a @ b).sum(0)

        a, b = self.matrices(128, 4096)
        for lhs in (a.T.contiguous().T, a[:1].expand_as(a)):
            with self.subTest(stride=lhs.stride()):
                sources = helion_sources(columns, lhs, b)
                self.assertNotIn("torch.sum(", sources[0])

    def test_indexed_epilogue_keeps_both_tiles(self):
        def rows(a, b):
            z = (a @ b) + torch.arange(a.size(0), device=a.device, dtype=a.dtype)[
                :, None
            ]
            return z, z.sum(1)

        def columns(a, b):
            z = (a @ b) * (torch.arange(b.size(1), device=b.device) < 64)
            return z, z.sum(1)

        def reversed_rows(a, b):
            z = (a @ b) + a[:, :128].flip(0)
            return z, z.sum(1)

        for fn in (rows, columns, reversed_rows):
            with self.subTest(fn=fn):
                sources = helion_sources(fn, *self.matrices(4096, 128))
                self.assertIn("for tile_y, tile_x in", sources[0])
                self.assertNotIn("torch.sum(", sources[0])

    def test_whole_axis_singleton_dimensions(self):
        def bmm(a, b):
            y = torch.bmm(a, b)
            return y, y.sum(2), y.sum(1), y.relu().sum(0)

        a = cuda_tensor(1, 128, 64, dtype=torch.bfloat16)
        b = cuda_tensor(1, 128, 64, dtype=torch.bfloat16).mT
        for fn, args in (
            (bmm, (a, b)),
            (lambda a, b: (a @ b).sum(1, keepdim=True), (a[0], b[0])),
        ):
            with self.subTest(fn=fn):
                code = helion_output_code(fn, *args)
                self.assertRegex(code, r"out\d+\[tile_x\] = torch.sum\(")
                self.assertRegex(
                    code, r"reinterpret_tensor\(buf\d+, \(128, \), \(1, \), 0\)"
                )

    def test_short_columns_keep_returned_product_layout(self):
        def fn(a, b):
            y = a @ b
            return y, y.float().sum(0)

        dot, fold = helion_sources(fn, *self.matrices(256, 16384, 1024))
        self.assertIn("parts = tile_y.block_size // 128", dot)
        self.assertIn("in0[:, tile_x]", fold)
        code = helion_output_code(fn, *self.matrices(128, 32768, 1024))
        self.assertNotIn("return ws", code)

    def test_partial_sum_and_nan_checks(self):
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                code = helion_output_code(
                    lambda a, b: (a @ b).sum(-1),
                    *self.matrices(dtype=dtype),
                    nan_asserts=True,
                )
                self.assertIn("block_x = hl.register_block_size(1024)", code)
                self.assertIn("helion.cdiv(1024, block_x)", code)
                self.assertIn("ws[tile_y, tile_x.id] = torch.sum(", code)
                self.assertIn("in0[tile_x, :]", code)
                self.assertIn("return ws", code)
                self.assertNotIn("empty_strided_cuda((4096, 1024)", code)
                self.assertIn("(buf0_partials, buf1)", code)
                self.assertIn("assert not buf0_partials.isnan()", code)
                self.assertNotIn("assert not buf0.isnan()", code)
                self.assertIn("del buf0_partials", code)

    def test_returned_product_and_maximum(self):
        def fn(a, b):
            y = a @ b
            return y, y.amax(-1)

        dot, fold = helion_sources(fn, *self.matrices())
        (stored,) = re.findall(r"(tmp\d+) = acc\.to\(torch\.bfloat16\)", dot)
        self.assertIn(f"out0[tile_y, tile_x] = {stored}", dot)
        self.assertIn(f"{stored}.to(torch.float32)", dot)
        self.assertIn("ws[tile_y, tile_x.id] = torch.amax(", dot)
        self.assertIn("torch.amax(", fold)

    def test_column_partials(self):
        def fn(a, b):
            y = a @ b
            return y, y.float().sum(0)

        dot, fold = helion_sources(fn, *self.matrices())
        self.assertIn("hl.register_block_size(128, 4096)", dot)
        self.assertIn("parts = tile_y.block_size // 128", dot)
        self.assertIn(".view(parts, 128, tile_x), 1)", dot)
        self.assertIn("in0[:, tile_x]", fold)
        self.assertIn("torch.sum(", fold)

    def test_column_partial_tiles(self):
        def check(m, n, reduce):
            with self.subTest(m=m, reduce=reduce):

                def fn(a, b):
                    y = a @ b
                    return y, reduce(y.float(), 0)

                dot, fold = helion_sources(fn, *self.matrices(m=m, n=n))
                self.assertIn(f"helion.cdiv({m}, block_y)", dot)
                self.assertIn(f"ws[tile_y.id, tile_x] = torch.{reduce.__name__}(", dot)
                self.assertIn("in0[:, tile_x]", fold)
                self.assertIn(f"torch.{reduce.__name__}(", fold)

        check(4160, 1024, torch.sum)
        check(256, 16384, torch.amax)

    def test_reduction_of_returned_epilogue(self):
        def fn(a, b):
            y = (a @ b).relu()
            return y, y.sum(-1)

        dot, fold = helion_sources(fn, *self.matrices())
        self.assertIn("torch.relu(acc)", dot)
        self.assertIn("ws[tile_y, tile_x.id] = torch.sum(", dot)
        self.assertIn("in0[tile_x, :]", fold)
        self.assertIn("torch.float64", fold)

    def test_masked_sibling_and_irregular_operands(self):
        def masked(a, b):
            y = a @ b
            return torch.nn.functional.pad(y[:, :-64], (0, 64)), y.sum(-1)

        a, b = self.matrices()
        self.assertNotIn("ws[", helion_output_code(masked, a, b))
        expanded = helion_output_code(
            lambda a, b: (a[:1].expand_as(a) @ b).sum(-1), a, b
        )
        self.assertNotIn("ws[", expanded)

        # Slicing can force a copy. Only a dot reading the contiguous
        # copy can supply partials, not one reading at offset 1.
        wider = cuda_tensor(4096, 520, dtype=a.dtype)
        sliced = helion_output_code(lambda a, b: (a[:, 1:513] @ b).sum(-1), wider, b)
        self.assertIn("return ws", sliced)
        self.assertIn("empty_strided_cuda((4096, 512), (512, 1)", sliced)
        self.assertNotIn(
            "reinterpret_tensor(",
            next(
                line
                for line in sliced.splitlines()
                if "_partials = helion_fused_" in line
            ),
        )

    def test_column_transposed_product(self):
        def fn(x, w):
            y = x @ w.T
            return y, y.float().sum(0)

        x, w = self.matrices(m=8192, k=1024)
        with patch.object(HelionChoices, "transpose_matmul", return_value=True):
            dot, fold = helion_sources(fn, x, w)
        self.assertIn("in1[tile_y, tile_r]", dot)
        self.assertIn("in0[tile_r, tile_x]", dot)
        self.assertIn("ws[tile_y.begin // 128", dot)
        self.assertIn("in0[:, tile_x]", fold)

    def test_last_column_group(self):
        def fn(a, b):
            y = a @ b
            return y, y.float().sum(0)

        dot, _ = helion_sources(fn, *self.matrices(m=8064, k=64))
        self.assertIn("hl.register_block_size(128, 128)", dot)
        self.assertIn("helion.cdiv(8064, 128)", dot)

    def test_column_sum_split_with_another_reader(self):
        # A returned view alone can still use the dot's partials.
        def check(read, *, partials=False):
            code = helion_output_code(lambda a, b: read(a @ b), *self.matrices())
            self.assertEqual("return ws" in code, partials)
            # Otherwise keep Inductor's split and fold. One sum over
            # in0[:, tile_x] leaves the full height to each output tile.
            self.assertEqual(code.count("torch.sum("), 2)

        def shared_cast(y):
            g = y.float()
            return g * 2, g.T.sum(1)

        check(shared_cast)
        check(lambda y: (y.T, y.float().sum(0)), partials=True)
        check(lambda y: (y.relu(), y.float().sum(0)))
        check(lambda y: (y.sum(0), y.T.relu()))
        check(lambda y: (y.T.float().sum(-1), y.relu()))

    def test_column_sum_of_returned_epilogue(self):
        def shared(a, b):
            y = a @ b
            z = y.relu()
            return z, z.sum(0), y * 2

        def biased(a, b, bias):
            z = (a @ b).float() + bias
            return z, z.sum(0)

        def chain(a, b):
            z = (a @ b).relu()
            w = z * 2
            return z, w, w.sum(0)

        def through_view(a, b):
            y = (a @ b).T
            z = y.relu()
            return z, z.sum(1), y * 2

        def reshape(a, b):
            z = (a @ b).reshape(1024, 4096).relu()
            return z, z.sum(0)

        def relu(a, b):
            z = (a @ b).relu()
            return z, z.sum(0)

        def scaled(a, b, scale):
            z = ((a @ b).float() * scale).to(a.dtype)
            return z, z.sum(0, dtype=torch.float32)

        args = self.matrices()
        bias = cuda_tensor(1024, dtype=torch.float32)
        with patch.object(HelionChoices, "transpose_matmul", return_value=True):
            for code in (
                helion_output_code(shared, *args),
                helion_output_code(biased, *args, bias),
                helion_output_code(chain, *args),
                helion_output_code(through_view, *args),
                helion_output_code(reshape, *args),
            ):
                self.assertNotIn("return ws", code)
                self.assertEqual(code.count("torch.sum("), 2)
            self.assertIn("return ws", helion_output_code(relu, *args))
            self.assertIn("return ws", helion_output_code(scaled, *args, bias))

    def test_column_sum_split_without_dense_fusion(self):
        # Each sum has one user, but the scheduler cannot fold it into a
        # dot with broadcast loads, a lossy cast or reinterpreted axes.
        for fn in (
            lambda a, b: (a[:1].expand_as(a) @ b).float().sum(0),
            lambda a, b: (a @ b).half().float().sum(0),
            lambda a, b: (a @ b).reshape(1024, 4096).float().sum(0),
        ):
            code = helion_output_code(fn, *self.matrices())
            self.assertNotIn("return ws", code)
            self.assertEqual(code.count("torch.sum("), 2)

    def test_both_orders_of_pointwise_sibling(self):
        def check(read):
            dot, fold = helion_sources(lambda a, b: read(a @ b), *self.matrices())
            self.assertIn("torch.relu(", dot)
            self.assertIn("ws[tile_y, tile_x.id] = torch.sum(", dot)
            self.assertIn("in0[tile_x, :]", fold)

        check(lambda y: (y.sum(-1), y.relu()))
        check(lambda y: (y.relu(), y.sum(-1)))

    def test_leave_unrelated_reductions_alone(self):
        # Don't drop a computation in the reduction loader or reapply
        # a partial sum before all tiles have contributed.
        def check(read):
            code = helion_output_code(lambda a, b: read(a @ b), *self.matrices())
            self.assertNotIn("return ws", code)

        check(lambda y: y.abs().sum(-1))
        check(lambda y: y[:, ::2].sum(-1))
        check(lambda y: y.sum(-1) + 1)
        check(lambda y: y - y.sum(-1, keepdim=True))
        for inputs in (
            self.matrices(128, 128, 4096),
            self.matrices(128, 1024),
            self.matrices(dtype=torch.float32),
        ):
            code = helion_output_code(lambda a, b: (a @ b).sum(-1), *inputs)
            self.assertNotIn("return ws", code)
            self.assertGreaterEqual(code.count("@helion.kernel"), 2)


@skipUnlessBackends(["cute"])
class TestMatmulFusion(TestCase):
    def test_returned_row_reduction_input(self):
        # Put h = a @ b + r beside the statistics when a full-matrix r
        # would constrain the dot's tile. A broadcast vector stays cheap.
        def fn(a, b, r):
            h = a @ b + r
            return h, h.float().square().mean(-1)

        for rows, width, bias, backend, with_row in (
            (1000, 1024, False, "cute", True),
            (1024, 992, False, "cute", True),
            (1152, 1024, False, "cute", False),
            (16, 1024, False, "cute", False),
            (1000, 1024, True, "cute", False),
            (1000, 1024, False, "triton", False),
        ):
            with self.subTest(rows=rows, width=width, bias=bias, backend=backend):
                a = cuda_tensor(rows, 2048, dtype=torch.bfloat16)
                b = cuda_tensor(width, 2048, dtype=torch.bfloat16)
                residual = (width,) if bias else (rows, width)
                r = cuda_tensor(*residual, dtype=torch.bfloat16)
                dot, row = helion_sources(fn, a, b.mT, r, backend=backend)
                self.assertIn("torch.addmm(", dot)
                self.assertIn("torch.sum(", row)
                self.assertEqual("in2[" in dot, not with_row)
                self.assertEqual(" + " in row, with_row)

    def test_keep_side_output_rounding(self):
        def fp16(a, b, r):
            h = a @ b + r
            return h, h.float().square().mean(-1)

        def explicit_cast(a, b, r):
            h = ((a @ b).float() + r.float()).bfloat16()
            return h, h.float().square().mean(-1)

        for fn, dtype in ((fp16, torch.float16), (explicit_cast, torch.bfloat16)):
            a = cuda_tensor(1008, 2048, dtype=dtype)
            b = cuda_tensor(1024, 2048, dtype=dtype)
            r = cuda_tensor(1008, 1024, dtype=dtype)
            dot, row = helion_sources(fn, a, b.mT, r)
            self.assertIn(" + ", dot)
            self.assertIn("in0[tile_x, :].to(torch.float32)", row)
            self.assertNotIn(" + ", row)

    def test_transposed_epilogue_output_and_reduction(self):
        def fn(a, b, c):
            h = (a @ b).mT + c.mT
            return h.mT, h.float().square().mean(-2)

        for batch in ((), (3,)):
            with self.subTest(batch=batch):
                a = cuda_tensor(*batch, 1000, 512, dtype=torch.bfloat16)
                b = cuda_tensor(*batch, 512, 1024, dtype=torch.bfloat16)
                c = cuda_tensor(*batch, 1000, 1024, dtype=torch.bfloat16)
                code = helion_output_code(fn, a, b, c)
                self.assertIn("torch.baddbmm(" if batch else "torch.addmm(", code)
                # One matrix for both uses. With contiguous h, the first
                # kernel writes h and a contiguous copy of h.mT.
                self.assertIn("torch.sum(", code)
                self.assertNotRegex(code, r"out1\[(?:tile_z, )?tile_y, tile_x\]")
                self.assertNotIn(f"empty_strided_cuda({(*batch, 1024, 1000)}, (", code)

    def test_squeezed_epilogue_output_and_reduction(self):
        def fn(a, b, bias, residual):
            y = torch.baddbmm(bias, a.unsqueeze(0), b.unsqueeze(0))
            h = y + residual
            var, mean = torch.var_mean(h.float(), -1, correction=0, keepdim=True)
            return h.squeeze(0), var.squeeze(0), mean.squeeze(0)

        a = cuda_tensor(4096, 1536, dtype=torch.bfloat16)
        b = cuda_tensor(1536, 1536, dtype=torch.bfloat16)
        bias = cuda_tensor(1536, dtype=torch.bfloat16)
        r = cuda_tensor(4096, 1536, dtype=torch.bfloat16)
        dot, row = helion_sources(fn, a, b.mT, bias, r)
        # Store h in the dot, so the statistics kernel only reads h.
        self.assertIn("torch.addmm(", dot)
        self.assertIn("in3[tile_y, tile_x]", dot)
        self.assertNotIn("in1[", row)

    def test_output_view_stride_hint(self):
        def fn(wide, a, b, c):
            y = torch.mm(a, b, out_dtype=torch.float32) if wide else a @ b
            h = y.mT + c.mT
            return h.mT, h.sum(-2)

        a = cuda_tensor(64, 128, dtype=torch.bfloat16)
        b = cuda_tensor(128, 256, dtype=torch.bfloat16)
        c = cuda_tensor(64, 256)
        for wide in (False, True):
            with self.subTest(wide=wide), a.fake_mode:
                gm = make_fx(functools.partial(fn, wide))(a, b, c)
                post_grad.preserve_matmul_output_strides(gm.graph)
                self.assertEqual(
                    [
                        n.target
                        for n in gm.graph.nodes
                        if n.meta.get("inductor_realize_to_strides")
                    ],
                    [torch.ops.aten.add.Tensor],
                )

    def test_sliced_epilogue_has_no_stride_hint(self):
        def fn(a, b, c):
            h = (a @ b).mT + c.mT
            return h[:1], h.sum(-2)

        a = cuda_tensor(64, 128)
        b = cuda_tensor(128, 256)
        c = cuda_tensor(64, 256)
        with a.fake_mode:
            gm = make_fx(fn)(a, b, c)
        post_grad.preserve_matmul_output_strides(gm.graph)
        self.assertFalse(
            any(n.meta.get("inductor_realize_to_strides") for n in gm.graph.nodes)
        )

    def test_transposed_pointwise_without_product(self):
        def fn(x, y):
            z = x.mT + y.mT
            return z.mT, z.sum(-2)

        x = cuda_tensor(512, 1024)
        with x.fake_mode:
            gm = make_fx(fn)(x, x)
        post_grad.preserve_matmul_output_strides(gm.graph)
        self.assertFalse(
            any(n.meta.get("inductor_realize_to_strides") for n in gm.graph.nodes)
        )

    def test_product_feeds_its_epilogue_as_computed(self):
        # As TestFusedReads, also before a second dot: a bf16 product of 257
        # less 256 is 1 here, 0 where eager and stock Inductor store it first.
        def fn(a, b, c):
            return ((a @ b).float() - 256).to(a.dtype) @ c

        a = cuda_tensor(64, 128, dtype=torch.bfloat16)
        b = cuda_tensor(128, 64, dtype=torch.bfloat16)
        c = cuda_tensor(64, 64, dtype=torch.bfloat16)
        first, second = helion_sources(fn, a, b, c)
        self.assertRegex(first, r"= acc - tmp\d+")
        self.assertIn("torch.addmm(", second)

    def test_pointwise_between_products(self):
        a = cuda_tensor(128, 256, dtype=torch.bfloat16)
        b = cuda_tensor(256, 512, dtype=torch.bfloat16)
        c = cuda_tensor(512, 384, dtype=torch.bfloat16)
        first, second = helion_sources(lambda a, b, c: F.gelu(a @ b) @ c, a, b, c)
        self.assertLess(first.index("torch.addmm("), first.index("torch.erf("))
        self.assertIn("torch.addmm(", second)
        self.assertNotIn("torch.erf(", second)

    def test_reduction_before_dot_operand(self):
        a = cuda_tensor(1, 256, dtype=torch.bfloat16)
        (src,) = helion_sources(
            lambda a: (a * a.square().sum(-1, keepdim=True)) @ a.mT, a
        )
        self.assertLess(src.index("torch.sum("), src.index("torch.mm("))
        self.assertNotIn("in1[()]", src)

    def test_dense_input_reuse(self):
        for m, n, fused in (
            (256, 512, False),
            (2048, 128, True),
            (2048, 512, False),
            (8192, 512, True),
            (1024, 1024, False),
            (8192, 1024, True),
            (8192, 768, False),
        ):
            with self.subTest(m=m, n=n):
                a = cuda_tensor(m, 4096, dtype=torch.bfloat16)
                w = cuda_tensor(n, 4096, dtype=torch.bfloat16)
                kernels = helion_sources(lambda a, w: F.linear(F.gelu(a), w), a, w)
                self.assertEqual(len(kernels), 1 if fused else 2)

    def test_broadcast_rsqrt_reuse(self):
        def fn(x, var, w):
            return (x.float() * torch.rsqrt(var + 1e-5)).to(x.dtype) @ w

        x = cuda_tensor(128, 512, dtype=torch.bfloat16)
        var = cuda_tensor(128, 1, dtype=torch.float32)
        for n in (1024, 4096):
            with self.subTest(n=n):
                w = cuda_tensor(n, 512, dtype=torch.bfloat16).t()
                sources = helion_sources(fn, x, var, w)
                self.assertEqual(len(sources), 1 if n == 1024 else 2)
                self.assertIn("torch.rsqrt(", sources[0])
                self.assertIn("torch.addmm(", sources[-1])
                self.assertEqual("torch.rsqrt(" in sources[-1], n == 1024)

    def test_gelu_reuse_on_either_operand(self):
        # GELU on A repeats across N, GELU on B across M, even when
        # linear transposes B. The other operand's abs stays in the dot.
        for m, n in ((4096, 512), (512, 4096)):
            a = cuda_tensor(m, 256, dtype=torch.bfloat16)
            b = cuda_tensor(256, n, dtype=torch.bfloat16)
            w = cuda_tensor(n, 256, dtype=torch.bfloat16)
            for fn, rhs, extent in (
                (lambda a, b: F.gelu(a) @ b.abs(), b, n),
                (lambda a, b: a.abs() @ F.gelu(b), b, m),
                (lambda a, w: F.linear(a.abs(), F.gelu(w)), w, m),
            ):
                with self.subTest(m=m, n=n, extent=extent, rhs=rhs.shape):
                    sources = helion_sources(fn, a, rhs)
                    self.assertEqual(len(sources), 1 if extent == 512 else 2)
                    self.assertIn("torch.erf(", sources[0])
                    self.assertIn("torch.abs(", sources[-1])
                    self.assertIn("torch.addmm(", sources[-1])
                    if extent == 4096:
                        self.assertNotIn("torch.erf(", sources[-1])

    def test_two_cheap_operands(self):
        a = cuda_tensor(4096, 256, dtype=torch.bfloat16)
        b = cuda_tensor(256, 4096, dtype=torch.bfloat16)
        (source,) = helion_sources(lambda a, b: a.relu() @ b.abs(), a, b)
        dot = source.index("torch.addmm(")
        self.assertLess(source.index("torch.relu("), dot)
        self.assertLess(source.index("torch.abs("), dot)
        self.assertNotIn(".expand(", source)

    def test_bmm_scales_over_flattened_heads(self):
        def fn(x, y, scale):
            q = (x * scale).transpose(1, 2).flatten(0, 1)
            k = (y * 0.25).transpose(1, 2).flatten(0, 1)
            return torch.bmm(q, k.mT)

        scale = cuda_tensor(3, 1, dtype=torch.bfloat16)
        for m, n in ((128, 256), (1, 256), (128, 1)):
            with self.subTest(m=m, n=n):
                x = cuda_tensor(2, m, 3, 64, dtype=torch.bfloat16)
                y = cuda_tensor(2, n, 3, 64, dtype=torch.bfloat16)
                (source,) = helion_sources(fn, x, y, scale)
                self.assertIn("tile_z.index % 3", source)
                self.assertIn("// 3", source)
                self.assertRegex(source, r"torch\.(?:baddbmm|bmm)\(")

    def test_bmm_over_flattened_heads(self):
        def scores(q, k):
            q = F.gelu(q.transpose(1, 2)).flatten(0, 1)
            k = (k.transpose(1, 2) * 0.3).flatten(0, 1)
            return torch.bmm(q, k.mT)

        q = cuda_tensor(2, 128, 3, 64, dtype=torch.float16)
        k = cuda_tensor(2, 4096, 3, 64, dtype=torch.float16)
        gelu, dot = helion_sources(scores, q, k)
        self.assertIn("torch.erf(", gelu)
        self.assertNotIn("torch.erf(", dot)
        self.assertIn("0.3", dot)
        self.assertIn("torch.baddbmm(", dot)

    def test_returned_operand_is_computed_once(self):
        def fn(a, b):
            x = a.relu()
            return x, x @ b

        a = cuda_tensor(128, 256, dtype=torch.bfloat16)
        b = cuda_tensor(256, 384, dtype=torch.bfloat16)
        operand, dot = helion_sources(fn, a, b)
        self.assertIn("hl.tile(32768)", operand)
        self.assertIn("torch.relu(", operand)
        self.assertIn("torch.addmm(", dot)
        self.assertNotIn("torch.relu(", dot)

    @unittest.skipUnless(
        hasattr(config, "avoid_modular_indexing"),
        "Inductor has no option avoid_modular_indexing",
    )
    def test_an_operand_whose_reindex_is_refused_is_stored(self):
        # The loops of the matmul read s at y % 16 and r % 32. Under the option Inductor
        # refuses them.
        def fn(x, s, w):
            return (x * s).reshape(128, 256) @ w

        args = [
            cuda_tensor(*shape, dtype=torch.bfloat16)
            for shape in ((8, 16, 8, 32), (1, 16, 1, 32), (256, 128))
        ]
        (dot,) = helion_sources(fn, *args, avoid_modular_indexing=False)
        self.assertIn("% 16", dot)
        self.assertIn("torch.addmm(", dot)
        operand, dot = helion_sources(fn, *args, avoid_modular_indexing=True)
        self.assertIn(" * ", operand)
        self.assertIn("torch.addmm(", dot)
        self.assertNotIn(" * ", dot)


class TestMatmulPlan(TestCase):
    @skipUnlessBackends(["cute"])
    def test_merged_matmul_axes(self):
        def check(fn, *batch):
            a = cuda_tensor(*batch, 128, 256, dtype=torch.bfloat16)
            b = cuda_tensor(*batch, 256, 384, dtype=torch.bfloat16)
            (source,) = helion_sources(fn, a, b)
            return source

        source = check(lambda a, b: torch.ones_like(a) @ torch.ones_like(b))
        self.assertIn("for tile_y, tile_x in hl.tile([128, 384]):", source)
        self.assertIn(".expand(tile_y, tile_r)", source)
        self.assertIn(".expand(tile_r, tile_x)", source)

        # Only the batch and K vary. Keep the batch separate from M and N.
        def batched(a, b):
            return torch.bmm(a[:, :1].expand_as(a), b[:, :, :1].expand_as(b))

        source = check(batched, 3)
        self.assertIn("for tile_z, tile_y, tile_x in hl.tile([3, 128, 384]):", source)
        self.assertIn("torch.baddbmm(", source)

        # Batch can merge with M when every batch reads the same B.
        # That product already has two matrix axes, even when transposed.
        a = cuda_tensor(4, 128, 256, dtype=torch.bfloat16)
        b = cuda_tensor(256, 384, dtype=torch.bfloat16)
        (source,) = helion_sources(
            lambda a, b: torch.bmm(a, b.expand(4, 256, 384)), a, b
        )
        self.assertIn("hl.tile([512, 384])", source)
        self.assertIn("torch.addmm(", source)

        a = cuda_tensor(1, 1, 64, dtype=torch.bfloat16).expand(64, 256, 64)
        w = cuda_tensor(1, 1000, 64, dtype=torch.bfloat16)
        with patch.object(HelionChoices, "transpose_bmm", return_value=True):
            (source,) = helion_sources(torch.bmm, a, w.mT.expand(64, 64, 1000))
        self.assertIn("hl.tile([1000, 16384])", source)
        self.assertIn("torch.addmm(", source)

    def test_broadcast_operand_is_not_staged(self):
        # A K-major operand expanded along N (a 0 stride) is read as it is, as
        # the CuTe host staging leaves it: an aligned copy would write every
        # repeat.
        facts = {
            "dtype": torch.bfloat16,
            "out_dtype": torch.bfloat16,
            "tf32": False,
            "major": 10,
            "sm_count": 152,
            "m": 4096,
            "n": 131072,
            "k": 4096,
            "a_strides": (4096, 1),
            "a_offset": 0,
            "b_offset": 1,
        }
        expanded = inductor_plan.matmul_plan(MatmulFacts(**facts, b_strides=(1, 0)))
        strided = inductor_plan.matmul_plan(MatmulFacts(**facts, b_strides=(1, 4097)))
        self.assertIsNone(expanded.stage[1])
        self.assertIsNotNone(strided.stage[1])

    def test_bmm_transposes_where_its_long_side_tiles_finer(self):
        # A batch of 32 4096x128x4096 products over a row-major a and an
        # N-major b: as written 512 pair tiles of 256x128 are 6.74 waves of
        # GB300's 76 SM pairs, transposed 832 of 128x160 are 10.95
        # (tcgen05_transposes_wave_quantized_batched_product); B200's 74
        # pairs fill 6.92 waves as written.
        def transposes(sm_count, a_strides=(4096 * 4096, 4096, 1)):
            return inductor_plan.matmul_plan(
                MatmulFacts(
                    dtype=torch.bfloat16,
                    out_dtype=torch.bfloat16,
                    tf32=False,
                    major=10,
                    sm_count=sm_count,
                    rank=3,
                    batch=32,
                    m=4096,
                    n=128,
                    k=4096,
                    a_strides=a_strides,
                    b_strides=(4096 * 128, 128, 1),
                )
            ).transpose

        self.assertTrue(transposes(152))
        self.assertFalse(transposes(148))
        self.assertFalse(transposes(152, a_strides=(4096 * 4096, 1, 4096)))


@skipUnlessBackends(["cute"])
class TestUnsplitSums(TestCase):
    """What a sum over a whole rdim reads is computed in its kernel (whole_sum_takes()),
    where the backend loads slices of rows about as fast as flat tiles
    (Backend.loads_slices_fast())."""

    def sources(self, fn, *args, **options):
        return helion_sources(fn, *args, backend="cute", **options)

    def test_what_they_take(self):
        def program(compute, *readers):
            def fn(a, b):
                c = compute(a, b)
                return c, *(reader(a, c) for reader in readers)

            return fn

        add = operator.add

        def total(a, c):
            return c.view(128, -1).float().sum(0)

        def index_values(a, b):
            return a + torch.arange(128, device=a.device)

        half, few, short, full = (
            [cuda_tensor(1, r, 64, x, dtype=dtype) for _ in range(2)]
            for r, x, dtype in (
                (128, 128, torch.bfloat16),
                (128, 8, torch.bfloat16),
                (16, 128, torch.bfloat16),
                (128, 128, torch.float32),
            )
        )
        for name, fn, args, kernels in (
            ("add", program(add, total), half, 1),
            ("scaled", program(lambda a, b: a * 2, total), half, 1),
            ("two operations", program(lambda a, b: a * b + a, total), half, 1),
            ("sigmoid", program(lambda a, b: a.sigmoid(), total), half, 1),
            ("floor", program(add, lambda a, c: total(a, c.floor())), half, 1),
            # Not another c: of a broadcast, or without a search a small one.
            ("broadcast", program(lambda a, b: a + b[:, :, :1], total), half, 2),
            ("few", program(add, total), few, 2),
            ("short", program(add, lambda a, c: c.view(16, -1).sum(0)), short, 2),
            # Nor one that reads more than at the index of c: that index or random numbers.
            ("index", program(index_values, total), half, 2),
            ("random", program(lambda a, b: a + torch.rand_like(a), total), half, 2),
            # Nor another reduction, or over another dim than the outermost.
            ("inner dim", program(add, lambda a, c: c.view(4, 32, -1).sum(1)), half, 2),
            ("amax", program(add, lambda a, c: c.view(128, -1).amax(0)), half, 2),
            # Nor a sum that loads c twice.
            ("squares", program(add, lambda a, c: total(a, c * c)), half, 2),
            # Nor where something else uses a, b or c: another kernel, one that loads
            # a single element, or a library call.
            ("flip", program(add, total, lambda a, c: a.flip(1)), half, 3),
            ("element", program(add, total, lambda a, c: c[0, 0, 0, 0] * 2), half, 3),
            ("library", program(add, total, lambda a, c: torch.histc(c)), full, 2),
        ):
            with self.subTest(name):
                self.assertEqual(len(self.sources(fn, *args)), kernels)
        searched = self.sources(program(add, total), *few, autotune_effort="full")
        self.assertEqual(len(searched), 1)

    def test_a_binary_search(self):
        # It reads its edges where the data say. (Without a search search_apart() keeps
        # it apart.)
        def fn(x, edges):
            c = torch.bucketize(x, edges, out_int32=True)
            return c, c.view(128, -1).sum(0, dtype=torch.int32)

        args = cuda_tensor(1, 128, 64, 128), cuda_tensor(256)
        self.assertEqual(len(self.sources(fn, *args, autotune_effort="full")), 2)

    def test_how_many_tensors_they_take(self):
        # The default tiles load slices slower than flat ones, and then the one kernel
        # loads all of these in slices.
        def fn(*inputs):
            c = sum(inputs[1:], inputs[0])
            return c, c.view(128, -1).sum(0)

        inputs = [cuda_tensor(1, 128, 64, 128) for _ in range(4)]
        for count, effort, kernels in ((3, "none", 1), (4, "none", 2), (4, "full", 1)):
            with self.subTest(count=count, effort=effort):
                sources = self.sources(fn, *inputs[:count], autotune_effort=effort)
                self.assertEqual(len(sources), kernels)

    def test_sums_over_dims_of_the_add_itself(self):
        # Inductor makes one kernel of these, whose sum gets c before it is rounded.
        def scaled(x):
            c = x * 300
            return c, c.float().sum(0)

        def permuted(x):
            c = x * 300
            return c, c.float().sum((0, 1))

        for fn, sizes in ((scaled, (64, 20480)), (permuted, (8, 16, 9728))):
            with self.subTest(fn=fn.__name__):
                (source,) = self.sources(fn, cuda_tensor(*sizes, dtype=torch.float16))
                self.assertNotIn("tmp3 = tmp2.to(torch.float16)", source)
        # Without the option Inductor leaves them two, whose sum reads c rounded, and so
        # does the one that whole_sum_takes() makes of them.
        with torch._inductor.config.patch(loop_ordering_after_fusion=False):
            (source,) = self.sources(
                scaled, cuda_tensor(64, 20480, dtype=torch.float16)
            )
            self.assertIn("tmp3 = tmp2.to(torch.float16)", source)

    def test_update_in_place_of_what_they_read(self):
        # x + v is computed for the sum and then stored in x:
        #     tmp3 = torch.sum(tmp2, -2)
        #     in0[:, tile_x] = tmp2.to(torch.bfloat16)
        def add(x, v):
            x.add_(v)
            return x.view(128, -1).float().sum(0)

        def scaled(x, v):
            x.mul_(2)
            return x.view(128, -1).float().sum(0) + 1

        def of_x_before(x, v):
            total = x.view(128, -1).float().sum(0)
            x.add_(v)
            return total

        def read_again(x, v):
            x.add_(v)
            return x.view(128, -1).float().sum(0), v.flip(1)

        def two_operations(x, v):
            x.add_(v).mul_(2)
            return x.view(128, -1).float().sum(0)

        def of_x_itself(x, v):
            total = x.view(128, -1).float().sum(0)
            x.mul_(2)
            return total

        def without_v(x, v):
            total = (x + 1).view(128, -1).float().sum(0)
            x.add_(v)
            return total

        def two_updates(x, v):
            x.add_(v)
            v.copy_(x)
            return x.view(128, -1).float().sum(0)

        def as_integers(x, v):
            x.add_(v)
            return x.view(128, -1).sum(0, dtype=torch.int32)

        # Another product of the same loads, tmp3 = tmp0 * 3.
        def another_factor(x, v):
            total = (x * 2).view(128, -1).float().sum(0)
            x.mul_(3)
            return total

        x, v = (cuda_tensor(1, 128, 96, 128, dtype=torch.bfloat16) for _ in range(2))
        for fn, effort, kernels in (
            (add, "quick", 1),
            (scaled, "quick", 1),
            (add, "none", 2),
            (of_x_before, "quick", 2),
            (read_again, "quick", 3),
            (two_operations, "quick", 1),
            (of_x_itself, "quick", 2),
            (without_v, "quick", 2),
            (two_updates, "quick", 2),
            # The sum adds up x + v before it is rounded, in a kernel of its own, too.
            (as_integers, "quick", 1),
            (another_factor, "quick", 1),
        ):
            with self.subTest(fn=fn.__name__, effort=effort):
                sources = self.sources(fn, x, v, autotune_effort=effort)
                self.assertEqual(len(sources), kernels)
                if kernels == 1:
                    self.assertIn("in0[:, tile_x] = ", sources[0])

    def test_update_of_rows_that_no_packets_of_four_make_up(self):
        def add(x, v):
            x.add_(v)
            return x.view(128, -1).float().sum(0)

        for columns, kernels in ((9732, 1), (9730, 2)):
            with self.subTest(columns=columns):
                x, v = (
                    cuda_tensor(1, 128, 2, columns // 2, dtype=torch.float16)
                    for _ in range(2)
                )
                sources = self.sources(add, x, v, autotune_effort="quick")
                self.assertEqual(len(sources), kernels)

    def test_update_of_dynamic_rows_declines(self):
        # As any dynamic size. An int() of it would fail.
        def add(x, v):
            x.add_(v)
            return x.view(128, -1).float().sum(0)

        mode, size = symbolic_size(96)
        sizes = (1, 128, size, 128)
        x, v = (cuda_tensor(*sizes, dtype=torch.float16, mode=mode) for _ in range(2))
        with self.assertRaisesRegex(Exception, "Unsupported: dynamic_shape"):
            self.sources(add, x, v, autotune_effort="quick")

    def test_update_apart_from_a_sum_that_inductor_splits(self):
        # Without splits it sums these 64 columns in one kernel, too, which has work for few
        # SMs.
        def put(x, i, v):
            y = x.index_put_((i,), v, accumulate=True)
            return y.view(16384, -1).float().sum(0)

        def add(x, i, v):
            x.add_(v)
            return x.view(16384, -1).float().sum(0)

        x, v = (cuda_tensor(1, 16384, 8, 8, dtype=torch.float16) for _ in range(2))
        for fn in (put, add):
            with self.subTest(fn=fn.__name__):
                sources = self.sources(
                    fn,
                    *(x, cuda_tensor(1, dtype=torch.int64), v),
                    autotune_effort="quick",
                    assert_indirect_indexing=False,
                    split_reductions=False,
                )
                self.assertEqual(len(sources), 2)
                self.assertEqual("hl.atomic_add(" in "".join(sources), fn is put)

    def test_index_put_into_what_they_read(self):
        # An index_put_ that adds to the only row of an input is an add there, too.
        def put(x, i, v):
            y = x.index_put_((i,), v, accumulate=True)
            return y[0].float().sum(0)

        def put_a_view(x, i, v):
            y = x.index_put_((i,), v.view_as(x), accumulate=True)
            return y.flatten(0, 1).sum(0, dtype=torch.float32)

        # The sum gets x + v rounded to fp16, as it reads x back behind a scatter.
        def as_integers(x, i, v):
            return x.index_put_((i,), v, accumulate=True)[0].sum(0, dtype=torch.int32)

        def in_two_casts(x, i, v):
            return x.index_put_((i,), v, accumulate=True)[0].int().float().sum(0)

        # A scatter stays where the sum is no whole one over the outermost dim, or
        # where something else reads x, v or the result.
        def of_one_element(x, i, v):
            return x.index_put_((i,), v, accumulate=True)[0].sum(0)

        def over_x(x, i, v):
            return x.index_put_((i,), v, accumulate=True)[0].float().sum(1)

        def of_a_part(x, i, v):
            return x.index_put_((i,), v, accumulate=True)[0, 1:].float().sum(0)

        def of_a_transpose(x, i, v):
            return x.index_put_((i,), v, accumulate=True)[0].t().float().sum(0)

        def largest(x, i, v):
            return x.index_put_((i,), v, accumulate=True)[0].float().amax(0)

        def read_again(x, i, v):
            return put(x, i, v), v.flip(1)

        def read_before(x, i, v):
            before = x.flip(1)
            return put(x, i, v), before

        def read_twice(x, i, v):
            y = x.index_put_((i,), v, accumulate=True)
            return y[0].float().sum(0), y.flip(1)

        def of_a_product(x, i, v):
            return put(x, i, v * 2)

        def half(*sizes):
            return cuda_tensor(*sizes, dtype=torch.float16)

        single, integer, double = (
            cuda_tensor(1, 33, 9728, dtype=dtype)
            for dtype in (torch.float32, torch.int32, torch.float64)
        )
        for fn, x, v, scatter in (
            (put, half(1, 33, 9728), half(1, 33, 9728), False),
            (put, half(1, 32, 4864), half(1, 32, 4864), False),
            (put_a_view, half(1, 33, 9728), half(33, 9728), False),
            (put, half(1, 128, 4864), half(1, 128, 4864), False),
            (as_integers, half(1, 33, 9728), half(1, 33, 9728), False),
            (in_two_casts, half(1, 33, 9728), half(1, 33, 9728), False),
            (put, single, torch.empty_like(single), False),
            (put, integer, torch.empty_like(integer), False),
            # Inductor pads the rows of x + v, which only the update reads.
            (put, half(1, 8, 9732), half(1, 8, 9732), False),
            (put, half(1, 32, 4800), half(1, 32, 4800), False),
            # It writes this sum as 6 adds, and splits the next.
            (put, half(1, 7, 9728), half(1, 7, 9728), True),
            (put, half(1, 129, 4864), half(1, 129, 4864), True),
            # CuTe loads no packets of these, and only pairs of the last.
            (put, double, torch.empty_like(double), True),
            (put, half(1, 33, 9729), half(1, 33, 9729), True),
            (put, half(1, 33, 9730), half(1, 33, 9730), True),
            (of_one_element, half(1), half(1), True),
            (put, half(1, 33, 9728), half(9728), True),
            (put, half(1, 9728, 9728), half(1, 9728, 9728).mT, True),
            (over_x, half(1, 9728, 9728), half(1, 9728, 9728), True),
            (of_a_part, half(1, 33, 9728), half(1, 33, 9728), True),
            (of_a_transpose, half(1, 9728, 9728), half(1, 9728, 9728), True),
            (largest, half(1, 33, 9728), half(1, 33, 9728), True),
            (read_again, half(1, 33, 9728), half(1, 33, 9728), True),
            (read_before, half(1, 33, 9728), half(1, 33, 9728), True),
            (read_twice, half(1, 33, 9728), half(1, 33, 9728), True),
            (of_a_product, half(1, 33, 9728), half(1, 33, 9728), True),
        ):
            with self.subTest(fn=fn.__name__, x=x.shape):
                sources = self.sources(
                    fn,
                    *(x, cuda_tensor(1, dtype=torch.int64), v),
                    autotune_effort="quick",
                    assert_indirect_indexing=False,
                )
                self.assertEqual("hl.atomic_add(" in "".join(sources), scatter)
                if not scatter:
                    (source,) = sources
                    self.assertIn("in0[:, tile_x] = ", source)
                    # (the sum gets x + v rounded)
                    rounded = "tmp3 = tmp2.to(torch.float16)" in source
                    self.assertEqual(rounded, x.dtype == torch.float16)

    def test_types_of_the_add_that_they_take(self):
        # The sum gets c as its buffer holds it (round_stores()):
        #     tmp4 = tmp2.to(torch.bfloat16).to(torch.float32)
        # Only where the kernel of the sum loads the rows of c in packets.
        def fn(a, b):
            c = a + b
            return c, c.view(128, -1).sum(0, dtype=summed)

        for dtype, summed, x, packets in (
            (torch.bfloat16, torch.float32, 128, True),
            (torch.float16, torch.int32, 128, True),
            (torch.float32, torch.int32, 128, True),
            (torch.int32, torch.float32, 128, True),
            (torch.int16, torch.int64, 128, True),
            (torch.float64, torch.float64, 128, False),
            (torch.int64, torch.int64, 128, False),
            (torch.uint8, torch.int64, 128, False),
            (torch.bfloat16, torch.float32, 2 * 77, True),
            (torch.bfloat16, torch.float32, 77, False),
        ):
            with self.subTest(dtype=dtype, summed=summed, x=x):
                a, b = (cuda_tensor(1, 128, 77, x, dtype=dtype) for _ in range(2))
                sources = self.sources(fn, a, b)
                if not packets:
                    self.assertEqual(len(sources), 2)
                    continue
                (source,) = sources
                self.assertRegex(source, r"out0\[:, tile_x\] = ")
                rounded = f"tmp3 = tmp2.to({dtype})\n" in source
                self.assertEqual(rounded, dtype in (torch.bfloat16, torch.float16))

    def test_an_input_that_a_library_call_updates(self):
        # The scatter copies x and writes into the copy, which c reads. (Its node has no
        # layout to ask for where the copy starts.)
        def fn(x, index, src):
            c = x.scatter_reduce(1, index, src, "prod") * 2
            return c, c.view(128, -1).sum(0)

        x, src = cuda_tensor(1, 128, 64, 128), cuda_tensor(1, 1, 64, 128)
        index = cuda_tensor(1, 1, 64, 128, dtype=torch.int64)
        self.assertEqual(len(self.sources(fn, x, index, src)), 3)

    def test_a_frozen_buffer_that_starts_off_a_packet(self):
        # A module's buffer is a constant of the graph then.
        class Shifted(torch.nn.Module):
            def __init__(self, start):
                super().__init__()
                b = cuda_tensor(start + 128 * 8192)[start:].view(1, 128, 64, 128)
                self.register_buffer("b", b)

            def forward(self, x):
                c = x + self.b
                return c, c.view(128, -1).sum(0)

        x = cuda_tensor(1, 128, 64, 128)
        for start in (0, 1):
            with torch.no_grad(), torch._inductor.config.patch(freezing=True):
                sources = self.sources(Shifted(start).eval(), x)
            self.assertEqual(len(sources), 1 if start == 0 else 2)

    def test_inputs_without_packets_of_16_bytes(self):
        # Those of uint32, and those that start at an element that is no multiple of
        # them in its storage.
        def fn(a):
            c = a.float() * 2
            return c, c.view(128, -1).sum(0)

        for dtype, start, packets in (
            (torch.int32, 0, True),
            (torch.uint32, 0, False),
            (torch.float32, 1, False),
            (torch.float32, 2, False),
            (torch.float32, 4, True),
            (torch.bfloat16, 4, False),
            (torch.bfloat16, 8, True),
        ):
            with self.subTest(dtype=dtype, start=start):
                a = cuda_tensor(start + 128 * 8192, dtype=dtype)[start:]
                sources = self.sources(fn, a.view(1, 128, 64, 128))
                self.assertEqual(len(sources), 1 if packets else 2)


@skipUnlessBackends(["triton"])
class TestUnsplitSumsOfTriton(TestCase):
    def test_keep_what_they_read_apart(self):
        # Backend.loads_slices_fast() is False.
        def fn(a, b):
            c = a + b
            return c, c.view(128, -1).sum(0)

        args = [cuda_tensor(1, 128, 64, 128) for _ in range(2)]
        for effort in ("none", "full"):
            with self.subTest(effort=effort):
                sources = helion_sources(
                    fn, *args, backend="triton", autotune_effort=effort
                )
                self.assertEqual(len(sources), 2)

    def test_update_what_they_read_apart(self):
        def fn(x, v):
            x.add_(v)
            return x.view(128, -1).float().sum(0)

        args = (cuda_tensor(1, 128, 96, 128, dtype=torch.bfloat16) for _ in range(2))
        sources = helion_sources(fn, *args, backend="triton", autotune_effort="quick")
        self.assertEqual(len(sources), 2)


class TestTwoStepVariance(TestCase):
    def test_square_of_deviations(self):
        # x.square() decomposes to x * x before lowering. A short rdim
        # instead exercises Inductor's own square op in var_mean_sum_:
        # tmp8 = torch.square(tmp7), formerly "Unsupported: square".
        def fn(x):
            return torch.var_mean(x, -1, correction=0)

        x = cuda_tensor(3, 17, dtype=torch.bfloat16).t()
        for backend in ("cute", "triton"):
            with self.subTest(backend=backend):
                (source,) = helion_sources(fn, x, backend=backend)
                self.assertIn("torch.square(", source)
                self.assertIn(".to(torch.float32)", source)


class TestWelfordMerges(TestCase):
    def test_looped_var_mean_carries_its_merges(self):
        # A var_mean over a contiguous rdim that loops (persistent reductions
        # off): each merge of a block carries the rounding it lost into the
        # next one (HelionKernel.welford()), the mean's in acc3 and m2's in
        # acc4, where the plain merges came out at several times eager's error.
        def var_mean(x):
            return torch.var_mean(x, -1, correction=0)

        for backend in ("triton", "cute"):
            with self.subTest(backend=backend):
                (source,) = helion_sources(
                    var_mean,
                    cuda_tensor(64, 12544),
                    backend=backend,
                    **{"triton.persistent_reductions": False},
                )
                self.assertIn("for tile_r in hl.tile(12544)", source)
                self.assertIn(" - acc3", source)
                self.assertIn(" - acc4", source)

    def test_split_combine_rounds_once(self):
        # The kernels that combine a split var_mean's partials (a BatchNorm's
        # statistics over a channels-last input: a loop over the chunks'
        # partials, then one block of them) add the partials' means as first +
        # (s + s), one rounding, where first + s + s rounded twice; first + s +
        # s stays only where s + s overflows.
        def statistics(x):
            return torch.var_mean(x, [0, 2, 3], correction=0)

        x = cuda_tensor(32, 256, 28, 28)
        x = x.as_strided(x.shape, (256 * 28 * 28, 1, 28 * 256, 256))
        for backend in ("triton", "cute"):
            with self.subTest(backend=backend):
                sources = helion_sources(statistics, x, backend=backend)
                combines = [s for s in sources if "torch.amax(" in s]
                self.assertEqual(len(combines), 2)
                for source in combines:
                    doubled = re.search(
                        r"^ *(tmp\d+) = (tmp\d+) \+ \2$", source, re.MULTILINE
                    )
                    assert doubled is not None
                    twice = doubled.group(1)
                    self.assertIn(f"torch.isinf({twice})", source)
                    self.assertRegex(source, rf"(?m)^ *tmp\d+ = tmp\d+ \+ {twice}$")


class TestLayoutSplit(TestCase):
    @skipUnlessBackends(["cute"])
    def test_matmul_welford_columns(self):
        def columns(a, b):
            y = a @ b
            return y, *torch.var_mean(y.float(), dim=0, correction=0)

        def permuted(a, b):
            y = a @ b
            v = y.view(8, -1, y.size(1)).transpose(1, 2)
            return y, *torch.var_mean(v.float(), dim=(0, 2), correction=1)

        a = cuda_tensor(65536, 64, dtype=torch.bfloat16)
        b = cuda_tensor(64, 256, dtype=torch.bfloat16)
        for fn in (columns, permuted):
            with self.subTest(fn=fn):
                _, parts, fold = helion_sources(fn, a, b, backend="cute")
                self.assertIn("hl.tile([256, 256])", parts)
                self.assertIn("torch.isinf(", parts)
                self.assertNotIn("for tile_r", parts + fold)

        # An unrelated var_mean on the same layout keeps its loop, as
        # does the matmul when persistent reductions are disabled.
        def stats(y):
            return torch.var_mean(y.float(), dim=0, correction=0)

        y = cuda_tensor(65536, 256, dtype=torch.bfloat16)
        plain = helion_sources(stats, y, backend="cute")
        self.assertIn("for tile_r", plain[0])
        sources = helion_sources(
            columns, a, b, backend="cute", **{"triton.persistent_reductions": False}
        )
        self.assertIn("for tile_r", sources[1])

    @skipUnlessBackends(["cute"])
    def test_widened_matmul_welford(self):
        def columns(a, b):
            h = (a @ b).float()
            return h, *torch.var_mean(h, dim=0, correction=0)

        # Storing acc directly can leave more than 8 significand bits.
        # A column of (1.9921875 * 2**50)**2 gives variance inf on
        # summing 1024 such values serially without correcting its mean.
        a = cuda_tensor(262144, 64, dtype=torch.bfloat16)
        b = cuda_tensor(64, 128, dtype=torch.bfloat16)
        product, parts, _ = helion_sources(columns, a, b, backend="cute")
        self.assertIn("out0[tile_y, tile_x] = acc\n", product)
        self.assertNotIn("for tile_r", parts)
        # Correct the mean by the average residual, sum(h - mean) / n.
        residual = re.search(r"(tmp\d+) = tmp\d+ - tmp\d+", parts)
        assert residual is not None
        self.assertIn(f"torch.sum({residual.group(1)}, -2)", parts)

    @skipUnlessBackends(["cute"])
    def test_matmul_welford_keeps_fp32_loops(self):
        def columns(a, b):
            y = a @ b
            return y, *torch.var_mean(y, dim=0, correction=0)

        # A constant fp32 column can acquire a nonzero variance if its
        # group mean rounds. Keep the loop for fp32 matmul outputs.
        a, b = cuda_tensor(65536, 64), cuda_tensor(64, 256)
        sources = helion_sources(columns, a, b, backend="cute")
        self.assertIn("for tile_r", sources[1])

        # A dtype view can also produce arbitrary fp32 significands.
        def bitcast(a, b):
            y = a @ b
            return y, *torch.var_mean(y.view(torch.float32), dim=0, correction=0)

        a = cuda_tensor(65536, 64, dtype=torch.bfloat16)
        b = cuda_tensor(64, 512, dtype=torch.bfloat16)
        sources = helion_sources(bitcast, a, b, backend="cute")
        self.assertIn("for tile_r", sources[1])

        def twice(a, b, z):
            y = a @ b
            var, mean = torch.var_mean(y.float(), dim=0, correction=0)
            return y, mean, *torch.var_mean(z * var[:, None], dim=0, correction=0)

        # The last reduction inlines the variance and has exactly the
        # shape of the first stage, but reduces an unrelated fp32 tensor.
        b = cuda_tensor(64, 256, dtype=torch.bfloat16)
        z = cuda_tensor(256, 65536)
        _, parts, fold, last = helion_sources(twice, a, b, z, backend="cute")
        self.assertNotIn("for tile_r", parts + fold)
        self.assertIn("for tile_r", last)

    def test_split_runs(self):
        # The chunks of a layout split of runs contiguous runs where
        # Inductor's split asks for split chunks (HelionChoices.split_runs()).
        split_runs = HelionChoices.split_runs
        # As many runs as Inductor's chunks: the runs.
        self.assertEqual(split_runs(32, 3136, 4), 32)
        # The count nearest to the split within a factor of 2: 8 runs of
        # 65536 at 16 in 2 pieces each; 4 runs of 23212 = 4 * 7 * 829 at 7 in
        # 2, and at 64 in 14 (56 chunks), not 28 (112).
        self.assertEqual(split_runs(8, 65536, 16), 16)
        self.assertEqual(split_runs(4, 23212, 7), 8)
        self.assertEqual(split_runs(4, 23212, 64), 56)
        # A run whose divisors skip the window: the fewest chunks that reach
        # the split, 4 runs of 371372 = 4 * 227 * 409 at 76 in 227 pieces each
        # (better-benchmark's sum_a200e61c94a5) and of 94828 = 4 * 151 * 157
        # at 47 in 151, where 4 pieces each would leave chunks that Inductor
        # splits again.
        self.assertEqual(split_runs(4, 371372, 76), 908)
        self.assertEqual(split_runs(4, 94828, 47), 604)
        # Not past MAX_SPLIT_RUNS_OVERSHOOT times the split: 3 runs of
        # 3165152 = 2**5 * 98911 at 203 would take 296733 chunks of 32
        # values, whose partials the second kernel reads 296733 per output;
        # they take the most chunks up to twice the split, 96.
        self.assertEqual(split_runs(3, 3165152, 203), 96)
        # None reaches the split (20014 = 2 * 10007, whose 10007 pieces would
        # be shorter than MIN_SPLIT_RUN): the most there are.
        self.assertEqual(split_runs(4, 20014, 64), 8)
        self.assertEqual(split_runs(2, 40, 64), 2)

    def test_layout_split_pays(self):
        # Whether a reduction Inductor would not split takes the layout split
        # all the same (HelionChoices.layout_split_pays()): from
        # WIDE_LAYOUT_SPLIT_VALUES values on, and from MIN_LAYOUT_SPLIT_VALUES
        # over rdims longer than MAX_UNSPLIT_RDIM. BatchNorms over NCHW
        # tensors: an rdim of N * H * W values per channel.
        pays = HelionChoices.layout_split_pays
        with helion_config.patch(backend="cute"):
            # [8, 64, 64, 64], 2**21 values (test_nchw_reductions), and [32,
            # 2048, 7, 7], 3.2M values over rdims of 1568: the split.
            self.assertTrue(pays(8 * 64 * 64, 64))
            self.assertTrue(pays(32 * 7 * 7, 2048))
            # 1M-1.6M values over rdims of 12544 and 32768: the split.
            self.assertTrue(pays(16 * 28 * 28, 96))
            self.assertTrue(pays(128 * 16 * 16, 32))
            # 1.6M values over rdims of 1568 and 6144: one kernel.
            self.assertFalse(pays(8 * 14 * 14, 1024))
            self.assertFalse(pays(96 * 8 * 8, 256))
            # Below MIN_LAYOUT_SPLIT_VALUES: one kernel, whatever the rdim.
            self.assertFalse(pays(64 * 64 * 64, 2))
        # The Triton backend splits from MIN_LAYOUT_SPLIT_VALUES on, whatever
        # the rdim.
        with helion_config.patch(backend="triton"):
            self.assertTrue(pays(8 * 14 * 14, 1024))
            self.assertFalse(pays(64 * 64 * 64, 2))

    def test_whole_batch_norm_fits(self):
        # The sizes at which a BatchNorm in training keeps its one kernel where
        # layout_split_pays() would split it (HelionChoices.
        # batch_norm_stays_whole()): fewer than WHOLE_BATCH_NORM_VALUES values
        # over at most WHOLE_BATCH_NORM_OUTPUTS channels, under CuTe only.
        fits = HelionChoices.whole_batch_norm_fits
        with helion_config.patch(backend="cute"):
            # [32, 512, 14, 14] (3.2M values over 512 channels), [128, 32, 16,
            # 16] (1M over 32) and [96, 384, 14, 14] (7.2M over 384): one kernel.
            self.assertTrue(fits(32 * 14 * 14, 512))
            self.assertTrue(fits(128 * 16 * 16, 32))
            self.assertTrue(fits(96 * 14 * 14, 384))
            # 12.8M values ([128, 512, 14, 14]) and 2048 channels ([32, 2048,
            # 7, 7], 3.2M values): the split.
            self.assertFalse(fits(128 * 14 * 14, 512))
            self.assertFalse(fits(32 * 7 * 7, 2048))
            # The edges: one channel short of 2**23 values, and 1024 channels.
            self.assertTrue(fits(2**13, 1023))
            self.assertFalse(fits(2**13, 1024))
            self.assertTrue(fits(1000, 1024))
            self.assertFalse(fits(1000, 1025))
        with helion_config.patch(backend="triton"):
            self.assertFalse(fits(32 * 14 * 14, 512))

    def test_layout_split_of_the_node(self):
        # layout_split() of the sum over N and W of a bf16 [4, 8, 94828] that
        # V.graph.current_node lowers: its 4 runs of W per channel, cut in
        # 151 pieces each at Inductor's split of 47. A transposed input,
        # whose W is not contiguous, keeps Inductor's split (None).
        def sums(x):
            return x.sum([0, 2]), x.permute(2, 1, 0).sum([0, 2])

        x = torch.empty(4, 8, 94828, dtype=torch.bfloat16)
        gm = make_fx(sums, tracing_mode="fake")(x)
        contiguous, transposed = [
            n for n in gm.graph.nodes if n.target is torch.ops.aten.sum.dim_IntList
        ]
        with V.set_graph_handler(SimpleNamespace(current_node=contiguous)):
            self.assertEqual(HelionChoices.layout_split(4 * 94828, 8, 47), 604)
            self.assertEqual(HelionChoices.layout_split(4 * 94828, 8, 1), 4)
            # Another reduction than the node's own: the partials' sum.
            self.assertIsNone(HelionChoices.layout_split(604, 8, 1))
        with V.set_graph_handler(SimpleNamespace(current_node=transposed)):
            self.assertIsNone(HelionChoices.layout_split(4 * 94828, 8, 47))

    @staticmethod
    def statistics(x):
        return torch.var_mean(x, [0, 2, 3], correction=0)

    # The first kernel of a layout split, persistent over runs of 196, takes
    # the mean of x * (1 / 256) where the sum of x overflows (SPLIT_LAYOUT,
    # HelionKernel.welford()): runs of 196 values of 2**1018 summed to inf,
    # and the mean was inf. Elsewhere it keeps sum(x) / 196. Both sums come
    # before either division, so a config that rolls r takes them in one
    # sweep, and the config spec keeps the parent's load slots.
    SCALED_SUM = re.compile(
        r"(tmp\d+) = hl\.full\(\[\], 0\.00390625, dtype=torch\.float64\)\n"
        r"\s+(tmp\d+) = tmp0 \* \1\n"
        r"\s+(tmp\d+) = torch\.sum\(\2, -1\)\n"
        r"\s+(tmp\d+) = torch\.sum\(tmp0, -1\)\n"
        r"\s+(tmp\d+) = (tmp\d+) \* \1\n"
        r"\s+(tmp\d+) = \3 / \5\n"
        r"\s+(tmp\d+) = \4 / \6\n"
        r"\s+(tmp\d+) = torch\.isinf\(\8\)\n"
        r"\s+(tmp\d+) = torch\.isnan\(\8\)\n"
        r"\s+(tmp\d+) = torch\.logical_or\(\9, \10\)\n"
        r"\s+tmp\d+ = torch\.where\(\11, \7, \8\)\n"
    )

    def test_a_persistent_first_kernel_scales_its_mean(self):
        # An fp64 [8, 1024, 14, 14] over N, H and W, which Inductor would not
        # split, and a [256, 8, 14, 14], which it would; a var_mean over the
        # last dim of the runs, Inductor's persistent kernel, keeps its sum
        # of x.
        for shape in ((8, 1024, 14, 14), (256, 8, 14, 14)):
            with self.subTest(shape=shape):
                x = cuda_tensor(*shape, dtype=torch.float64)
                first, *_ = helion_sources(self.statistics, x, backend="triton")
                self.assertRegex(first, self.SCALED_SUM)
        x = cuda_tensor(8192, 196, dtype=torch.float64)
        fn = functools.partial(torch.var_mean, dim=-1, correction=0)
        (source,) = helion_sources(fn, x, backend="triton")
        self.assertIn("torch.sum(tmp0, -1)", source)
        self.assertNotIn("0.00390625", source)

        # So does a persistent var_mean over runs of 196 that reads the split's
        # variance, its m2 / N inlined, whose origins hold the split's FX
        # node: of 1024 outputs, and of 8192, the split's first kernel's shape.
        def chained(x, z):
            var, mean = self.statistics(x)
            scale = var[:, None] if z.dim() == 2 else var[None, :, None]
            return (mean, *torch.var_mean(z * scale, -1, correction=0))

        x = cuda_tensor(8, 1024, 14, 14, dtype=torch.float64)
        for shape in ((1024, 196), (8, 1024, 196)):
            with self.subTest(consumer=shape):
                z = cuda_tensor(*shape, dtype=torch.float64)
                first, _, later = helion_sources(chained, x, z, backend="triton")
                self.assertRegex(first, self.SCALED_SUM)
                self.assertNotIn("0.00390625", later)

    @skipUnlessCuteAvailable("the CuTe backend's layout split")
    def test_a_persistent_first_kernel_scales_its_mean_under_cute(self):
        # The CuTe backend splits a [16, 1024, 14, 14] (layout_split_pays()).
        x = cuda_tensor(16, 1024, 14, 14, dtype=torch.float64)
        first, *_ = helion_sources(self.statistics, x, backend="cute")
        self.assertRegex(first, self.SCALED_SUM)

    def test_memory_order(self):
        # The dims of a C-order contiguous layout by stride, outermost first:
        # 100352*y + c + 64*r over y of 1024, c of 64 and r of 1568. None for
        # an offset, a gap between the y's or r's that overlap the c's: no
        # bijection that reindex_onto_reduction() may map loops by.
        y, c, r = sympy.symbols("y c r", integer=True, nonnegative=True)
        ranges = {y: 1024, c: 64, r: 1568}
        self.assertEqual(
            memory_order(100352 * y + c + 64 * r, [y, c, r], ranges), [y, r, c]
        )
        for index in (
            100352 * y + c + 64 * r + 5,
            200704 * y + c + 64 * r,
            100352 * y + c + 32 * r,
        ):
            with self.subTest(str(index)):
                self.assertIsNone(memory_order(index, [y, c, r], ranges))
        # A symbolic range, as a split sum over a dynamic batch reads r of
        # 4*s0, declines where int() would fail ("Cannot convert symbols to
        # int").
        s0 = sympy.Symbol("s0", integer=True, positive=True)
        self.assertIsNone(memory_order(c + 64 * r, [c, r], {c: 64, r: 4 * s0}))

    @skipUnlessCuteAvailable("reads_runs() asks reads_reduction() under CuTe")
    def test_reads_reduction_gives_up_past_its_cap(self):
        # A sum over N and W of [4, 1024, 512] reads its 4 runs as a tile in
        # one kernel; past READS_REDUCTION_NODES ops before it (80, a chain
        # of x * 1.0001 + 0.5), reads_reduction() counts it as reading a
        # reduction, and the sum takes the layout split.
        def chain(n):
            def fn(x):
                for _ in range(n):
                    x = x * 1.0001 + 0.5
                return x.sum((0, 2))

            return fn

        x = cuda_tensor(4, 1024, 512)
        (source,) = helion_sources(chain(4), x)
        self.assertIn("for tile_x, tile_q in hl.tile([1024, 4]", source)
        sources = helion_sources(chain(40), x)
        self.assertEqual(len(sources), 2)
        self.assertFalse(any("tile_q" in source for source in sources))

    def test_dynamic_cat_declines(self):
        # A cat over a dynamic dim and its sum: helion.inductor declines the
        # dynamic size with Unsupported, where segments_masked_parts() would
        # hash its symbolic part sizes.
        mode, s0 = symbolic_size(16)
        a, b = (cuda_tensor(4, s0, 300, mode=mode) for _ in range(2))

        def fn(a, b):
            y = torch.cat([a * 2, b * 3], 1)
            return y, y.sum((0, 2))

        with self.assertRaisesRegex(Exception, "Unsupported: dynamic_shape"):
            helion_sources(fn, a, b, backend="triton")

    def test_a_cat_dim_passed_as_a_keyword(self):
        # A GLU backward's cat of two [4, 16, 9216] halves along C and its sum
        # over N and W, the cat's dim a keyword as the post-grad
        # normalization_aten_pass writes it: the cat keeps its kernel, its
        # halves segments, as with a positional dim
        # (test_masked_producer_keeps_its_kernel). Read as dim 0, its halves
        # would be 4 long, no segments (segments_masked_parts()), and the cat
        # would fuse into the split's first kernel: two kernels, not three.
        def glu_backward_cat(a0, a1, a2):
            add = (a0 + a1).float()
            sig = torch.sigmoid(a2[:, 16:].float())
            m2 = (1.0 - sig) * sig * a2[:, :16].float() * add
            y = torch.cat([sig * add, m2], 1).to(torch.bfloat16)
            return y, y.sum([0, 2]).float()

        tensors = (cuda_tensor(4, c, 9216, dtype=torch.bfloat16) for c in (16, 16, 32))
        sources = helion_sources(
            glu_backward_cat,
            *tensors,
            backend="triton",
            post_grad_fusion_options={"normalization_aten_pass": {}},
            **{"triton.mix_order_reduction": True},
        )
        self.assertEqual(len(sources), 3)
        self.assertIn("hl.tile([4, 16, 9216])", sources[0])

    @skipUnlessBackends(["cute"])
    @skipUnlessCuteAvailable("fills_the_sms() decides for the CuTe backend")
    def test_persistent_batch_norm_fills_the_sms(self):
        # A BatchNorm in training whose statistics normalize a bf16
        # [8, C, 56, 56] and add a residual, as a ResNet block's: 8 runs of
        # 3136 per channel, which its persistent kernel unrolls into one
        # block. One trip cannot hold x and the residual (32768 * (2 + 2)
        # bytes, past ONE_TRIP_PACKET_BYTES), so the one kernel stays only
        # with PERSISTENT_CHANNELS_PER_SM channels per SM or more (2 * 152 on
        # the GB300 stand-in): 256 channels take the layout split's three
        # kernels, 512 keep one. Without the residual one trip holds x
        # (32768 * 2 bytes), and 256 channels keep one kernel; so do they
        # with config.triton.persistent_reductions off, whose kernel loops.
        def batch_norm(x, mean, var, weight, bias, *residual):
            y = F.batch_norm(x, mean, var, weight, bias, True, 0.1)
            return torch.relu(y + residual[0] if residual else y)

        for channels, residual, options, kernels in (
            (256, True, {}, 3),
            (512, True, {}, 1),
            (256, False, {}, 1),
            (256, True, {"triton.persistent_reductions": False}, 1),
        ):
            with self.subTest(channels=channels, residual=residual, **options):
                x = cuda_tensor(8, channels, 56, 56, dtype=torch.bfloat16)
                params = [cuda_tensor(channels) for _ in range(4)]
                extra = [cuda_tensor(8, channels, 56, 56, dtype=torch.bfloat16)]
                sources = helion_sources(
                    batch_norm, x, *params, *(extra if residual else []), **options
                )
                self.assertEqual(len(sources), kernels)

    def test_batch_norm_over_a_cat_holds_a_power_of_two_rdim_in_one_block(self):
        # A training BatchNorm over a cat of channels of 128 images of 8 x 8
        # (rdim 8192, a power of two, which no reduction loop rolls) is one
        # block where stock compiles it persistent and the backend holds its
        # masked rdim whole (HelionScheduling.rolls_factory_rdim()): the form
        # of stock's persistent kernel, each part loaded behind its channel
        # range over the flat rdim. It looped over tile_r before.
        def cat_bn(a, b, weight, bias, mean, var):
            x = torch.cat([a, b], 1)
            return torch.relu(F.batch_norm(x, mean, var, weight, bias, True, 0.1))

        a = cuda_tensor(128, 16, 8, 8, dtype=torch.bfloat16)
        b = cuda_tensor(128, 96, 8, 8, dtype=torch.bfloat16)
        params = [cuda_tensor(112) for _ in range(4)]
        (source,) = helion_sources(cat_bn, a, b, *params)
        self.assertIn("rdim = hl.zeros([tile_x, 8192]).size(1)", source)
        self.assertNotIn("for tile_r", source)
        self.assertEqual(source.count("extra_mask="), 2)
        # A float32 input keeps the loop: the block's sums would fold a
        # thread's lanes in one chain (HelionKernel.rdim_reads_sum_exactly()).
        a = cuda_tensor(128, 16, 8, 8)
        b = cuda_tensor(128, 96, 8, 8)
        (source,) = helion_sources(cat_bn, a, b, *params)
        self.assertIn("for tile_r in hl.tile(8192):", source)

        # So does a bf16 input scaled in float32 before its BatchNorm: its
        # sums add float32 products, not the loads' 16-bit values
        # (HelionKernel.rdim_sums_exact); the unscaled one is one block.
        def scaled_bn(x):
            return F.batch_norm(x.float() * 0.7, None, None, training=True)

        x = cuda_tensor(16, 64, 8, 16, dtype=torch.bfloat16)
        (source,) = helion_sources(scaled_bn, x)
        self.assertIn("for tile_r in hl.tile(2048):", source)
        (source,) = helion_sources(
            lambda x: F.batch_norm(x.float(), None, None, training=True), x
        )
        self.assertNotIn("for tile_r", source)

    def test_batch_norm_over_a_cat_stays_one_persistent_kernel(self):
        # A training BatchNorm over a cat of channels (DenseNet's) keeps one
        # kernel where stock compiles it persistent and the backend holds the
        # masked rdim in one block (HelionChoices.parts_stay_persistent()): the
        # form of stock's persistent kernel, each part loaded behind its
        # channel range over the flat rdim. 4 images of 56 x 56 (rdim 12544)
        # took the layout split's three kernels before; 128 images of 16 x 16
        # (32768), past stock's persistent bound, keep the split.
        def cat_bn(a, b, weight, bias, mean, var):
            x = torch.cat([a, b], 1)
            return torch.relu(F.batch_norm(x, mean, var, weight, bias, True, 0.1))

        # A float32 cat keeps the split as well: the one block's sums would
        # fold a thread's lanes in one chain (binade_sums_exact()).
        for images, hw, first, second, dtype, kernels in (
            (4, 56, 64, 32, torch.bfloat16, 1),
            (128, 16, 16, 96, torch.bfloat16, 3),
            (4, 56, 64, 32, torch.float32, 3),
        ):
            with self.subTest(images=images, hw=hw, dtype=dtype):
                a = cuda_tensor(images, first, hw, hw, dtype=dtype)
                b = cuda_tensor(images, second, hw, hw, dtype=dtype)
                params = [cuda_tensor(first + second) for _ in range(4)]
                sources = helion_sources(cat_bn, a, b, *params)
                self.assertEqual(len(sources), kernels)
                if kernels == 1:
                    (source,) = sources
                    rdim = images * hw * hw
                    self.assertIn(f"rdim = hl.zeros([tile_x, {rdim}]).size(1)", source)
                    self.assertNotIn("for tile_r", source)
                    self.assertEqual(source.count("extra_mask="), 2)

    def test_batch_norm_over_a_cat_with_a_residual_keeps_its_split(self):
        # A residual added after the normalize (relu(batch_norm(cat)) + r)
        # would be read along the rdim only after the reductions, where the
        # backend keeps a loop over every masked part (late_rdim_reads()):
        # the BatchNorm keeps its layout split, three kernels as before
        # parts_stay_persistent(); without the residual it is one block.
        def cat_bn(a, b, weight, bias, mean, var):
            x = torch.cat([a, b], 1)
            return torch.relu(F.batch_norm(x, mean, var, weight, bias, True, 0.1))

        a = cuda_tensor(4, 64, 56, 56, dtype=torch.bfloat16)
        b = cuda_tensor(4, 32, 56, 56, dtype=torch.bfloat16)
        r = cuda_tensor(4, 96, 56, 56, dtype=torch.bfloat16)
        params = [cuda_tensor(96) for _ in range(4)]
        sources = helion_sources(
            lambda a, b, r, *p: cat_bn(a, b, *p) + r, a, b, r, *params
        )
        self.assertEqual(len(sources), 3)
        (source,) = helion_sources(cat_bn, a, b, *params)
        self.assertNotIn("for tile_r", source)

    def test_a_reduction_beside_a_batch_norm_kept_whole_has_its_own_kernel(self):
        # The sum of squares of the same cat, fused into the BatchNorm's one
        # kernel, would add float32 squares there and make it loop over every
        # masked part (rolls_factory_rdim()); it stays out
        # (reduction_beside_parts_kept_whole()), and the BatchNorm's kernel
        # holds its rdim in one block.
        def cat_bn_and_squares(a, b, weight, bias, mean, var):
            x = torch.cat([a, b], 1)
            y = F.batch_norm(x, mean, var, weight, bias, True, 0.1)
            return y, x.float().square().sum((0, 2, 3))

        a = cuda_tensor(4, 64, 56, 56, dtype=torch.bfloat16)
        b = cuda_tensor(4, 32, 56, 56, dtype=torch.bfloat16)
        params = [cuda_tensor(96) for _ in range(4)]
        sources = helion_sources(cat_bn_and_squares, a, b, *params)
        (normalize,) = [source for source in sources if "torch.rsqrt" in source]
        self.assertIn("rdim = hl.zeros([tile_x, 12544]).size(1)", normalize)
        self.assertNotIn("for tile_r", normalize)
        self.assertGreater(len(sources), 1)

    def test_rdim_operand_bytes(self):
        # The bytes of an element of each tensor a bf16 BatchNorm's own
        # kernel reads along its rdim. A ResNet block's reads x and its
        # residual (2 + 2); the next block's, whose input a convolution
        # computes from this block's output, reads that convolution's output
        # and this block's output as its residual, and the walk from the
        # first stops at that residual add, also through two bottleneck
        # blocks' three convolutions and BatchNorms each (the first two
        # BatchNorms of a block read their input alone) and where a path
        # longer than RDIM_OPERAND_NODES leads there. A downsampling block
        # adds another BatchNorm's output, converted to bf16 in the kernel
        # (2). A squeeze-and-excitation product, whose scale a mean over the
        # output computes, is another kernel's, and so is the residual add
        # after it. A copy_ writes its destination and reads only the output.
        def batch_norm(t, weight, bias):
            return F.batch_norm(t, None, None, weight, bias, True)

        def two_blocks(x, r, weight, bias, kernel):
            y = torch.relu(batch_norm(x, weight, bias) + r)
            z = F.conv2d(y, kernel, padding=1)
            return torch.relu(batch_norm(z, weight, bias) + y)

        def bottlenecks(x, weight, bias, kernel):
            y = x
            for _ in range(2):
                out = torch.relu(
                    batch_norm(F.conv2d(y, kernel, padding=1), weight, bias)
                )
                out = torch.relu(
                    batch_norm(F.conv2d(out, kernel, padding=1), weight, bias)
                )
                out = batch_norm(F.conv2d(out, kernel, padding=1), weight, bias)
                y = torch.relu(out + y)
            return y

        def long_path(x, r, weight, bias, kernel):
            y = torch.relu(batch_norm(x, weight, bias) + r)
            z = F.conv2d(y, kernel, padding=1)
            for _ in range(80):
                z = torch.sin(z)
            return torch.relu(batch_norm(z, weight, bias) + y)

        def squeeze_excite(x, r, weight, bias, w1, w2):
            y = batch_norm(x, weight, bias)
            scale = torch.sigmoid(
                F.linear(torch.relu(F.linear(y.mean([2, 3]), w1)), w2)
            )
            return torch.relu(y * scale[:, :, None, None] + r)

        def downsample(x, r, weight, bias):
            return torch.relu(batch_norm(x, weight, bias) + batch_norm(r, weight, bias))

        def into(x, out, weight, bias):
            return out.copy_(batch_norm(x, weight, bias))

        x, r, out = (torch.empty(2, 16, 5, 3, dtype=torch.bfloat16) for _ in range(3))
        weight, bias = (torch.empty(16) for _ in range(2))
        kernel = torch.empty(16, 16, 3, 3, dtype=torch.bfloat16)
        w1, w2 = (
            torch.empty(4, 16, dtype=torch.bfloat16),
            torch.empty(16, 4, dtype=torch.bfloat16),
        )
        cases = (
            (two_blocks, (x, r, weight, bias, kernel), [4, 4]),
            (bottlenecks, (x, weight, bias, kernel), [2, 2, 4, 2, 2, 4]),
            (long_path, (x, r, weight, bias, kernel), [4, 4]),
            (squeeze_excite, (x, r, weight, bias, w1, w2), [2]),
            (downsample, (x, r, weight, bias), [4, 4]),
            (into, (x, out, weight, bias), [2]),
        )
        for fn, args, expected in cases:
            gm = make_fx(
                fn, decomposition_table=select_decomp_table(), tracing_mode="fake"
            )(*args)
            nodes = [
                n
                for n in gm.graph.nodes
                if n.target is torch.ops.aten.var_mean.correction
            ]
            with self.subTest(fn.__name__):
                self.assertEqual([rdim_operand_bytes(n) for n in nodes], expected)

    def test_normalized_by(self):
        # A BatchNorm's var_mean, whose statistics normalize its input, also
        # where it reads its bf16 input converted to float32 and the
        # normalization the input itself (sub(x, mean) promotes it); a
        # var_mean whose outputs only leave the graph is not, also where the
        # graph returns its input beside them.
        def batch_norm(x):
            var, mean = torch.var_mean(x.float(), [0, 2, 3], correction=0)
            return (x - mean[None, :, None, None]) * torch.rsqrt(var + 1e-5)[
                None, :, None, None
            ]

        def statistics(x):
            return torch.var_mean(x.float(), [0, 2, 3], correction=0)

        def input_and_statistics(x):
            y = x * 2
            return y, *torch.var_mean(y, [0, 2, 3], correction=0)

        x = torch.empty(16, 32, 28, 28, dtype=torch.bfloat16)
        cases = (
            (batch_norm, True),
            (statistics, False),
            (input_and_statistics, False),
        )
        for fn, expected in cases:
            gm = make_fx(fn, tracing_mode="fake")(x)
            (node,) = [
                n
                for n in gm.graph.nodes
                if n.target is torch.ops.aten.var_mean.correction
            ]
            with self.subTest(fn.__name__):
                self.assertEqual(normalized_by(node), expected)

    def test_reads_masked_parts(self):
        # A var_mean over a cat of channels reads its masked parts, also
        # through a dtype conversion; one over a plain tensor does not.
        def cat_statistics(a, b):
            return torch.var_mean(torch.cat([a, b], 1).float(), [0, 2, 3])

        def statistics(a, b):
            return torch.var_mean((a * 2).float(), [0, 2, 3])

        a = torch.empty(4, 16, 14, 14, dtype=torch.bfloat16)
        b = torch.empty(4, 8, 14, 14, dtype=torch.bfloat16)
        for fn, expected in ((cat_statistics, True), (statistics, False)):
            gm = make_fx(fn, tracing_mode="fake")(a, b)
            (node,) = [
                n
                for n in gm.graph.nodes
                if n.target is torch.ops.aten.var_mean.correction
            ]
            with self.subTest(fn.__name__):
                self.assertEqual(reads_masked_parts(node), expected)


class TestInductorRoundedProduct(TestCase):
    def test_product_rounds_only_where_requested(self):
        def fn(x, y):
            # Inductor can use a single FMA for scales 1 and -1.
            # A general scale asks for mul_rn before that FMA.
            return torch.addcmul(x, x, y, value=-2), x * y

        for backend in ("triton", "cute"):
            with self.subTest(backend=backend):
                x = cuda_tensor(3, 17, dtype=torch.float16).t()
                y = cuda_tensor(3, dtype=torch.float16)
                (source,) = helion_sources(fn, x, y, backend=backend)
                self.assertEqual(source.count("hl._mul_rn("), 1)
                self.assertRegex(source, r"= tmp\d+ \* tmp\d+")
        self.assertNotIn("mul_rn", backend_ops("metal"))


class TestInductorRoundedDivision(TestCase):
    @staticmethod
    def addcdiv(x, y):
        return torch.addcdiv(x, x, y)

    def test_quotient_dtype(self):
        for backend in ("cute", "triton"):
            for dtype in (torch.bfloat16, torch.float64):
                with self.subTest(backend=backend, dtype=dtype):
                    x = cuda_tensor(3, 17, dtype=dtype).t()
                    y = cuda_tensor(3, dtype=dtype)
                    (source,) = helion_sources(self.addcdiv, x, y, backend=backend)
                    if dtype == torch.bfloat16:
                        self.assertIn(".to(torch.float32)", source)
                        self.assertIn(" = hl._div_rn(", source)
                    else:
                        self.assertNotIn("div_rn", source)
                        self.assertIn(" / ", source)

    def test_rounding_is_local_to_the_op(self):
        def fn(x, y):
            return torch.addcdiv(x, x, y), x / y

        args = cuda_tensor(37), cuda_tensor(37)
        (source,) = helion_sources(fn, *args)
        self.assertIn(" = hl._div_rn(", source)
        self.assertIn(" / ", source)
        self.assertNotIn("div_rn", backend_ops("metal"))

    def test_rounding_survives_fast_math(self):
        for backend, instruction in (
            ("triton", "tl.div_rn("),
            ("cute", "rounding=cute.math.RoundingMode.NEAREST_EVEN"),
        ):
            with self.subTest(backend=backend), helion_config.patch(fast_math=True):
                (source,) = helion_sources(
                    self.addcdiv, cuda_tensor(37), cuda_tensor(37), backend=backend
                )
                with cpu_render_target():
                    kernel = PyCodeCache.load(source).kernel
                    # HELION_INTERPRET=1 skips code generation at bind time.
                    # Render this kernel even in the reference-mode test lane.
                    with patch.object(kernel.settings, "ref_mode", RefMode.OFF):
                        bound = cpu_bind(
                            kernel, tuple(torch.ones(37) for _ in range(3))
                        )
                        code = bound.to_code(bound.config_spec.default_config())
                self.assertIn(instruction, code)


class TestEmulatePrecisionCasts(TestCase):
    """Inductor's emulate_precision_casts in helion.inductor: the rounding
    round trips of the IR reach the Helion source, and every kernel compiles
    with Settings.fp_contraction=False, as stock Inductor compiles its Triton
    kernels with enable_fp_fusion=False."""

    def setUp(self):
        super().setUp()
        # The Triton kernels' modules link the toolkit's libdevice when the
        # output code loads them.
        self.enterContext(restored_triton_libdevice())

    @staticmethod
    def chain(x, y):
        return ((x * 2.0 + y) * y).sigmoid() * x

    def test_lowp_ops_round_and_contract_nothing(self):
        # Each bf16 or fp16 op rounds its result before the next op reads it:
        #     tmp7 = tmp2 * tmp6
        #     tmp8 = tmp7.to(torch.bfloat16)
        #     tmp9 = tmp8.to(torch.float32)
        #     tmp13 = tmp9 + tmp12
        # and the kernel compiles without contraction. With the mode off the
        # kernel keeps the float32 value between the ops, as before.
        for backend in ("cute", "triton"):
            for dtype in (torch.bfloat16, torch.float16):
                x, y = (cuda_tensor(256, 128, dtype=dtype) for _ in range(2))
                with self.subTest(backend=backend, dtype=dtype):
                    (source,) = helion_sources(
                        self.chain, x, y, backend=backend, emulate_precision_casts=True
                    )
                    self.assertIn(", fp_contraction=False)", source)
                    product = re.search(
                        rf"(tmp\d+) = tmp\d+ \* tmp\d+\n\s+(tmp\d+) = \1\.to\({dtype}\)\n"
                        r"\s+(tmp\d+) = \2\.to\(torch\.float32\)\n",
                        source,
                    )
                    self.assertIsNotNone(product, source)
                    self.assertRegex(source, rf"= {product[3]} \+ tmp\d+\n")
                    (plain,) = helion_sources(self.chain, x, y, backend=backend)
                    self.assertNotIn("fp_contraction", plain)
                    self.assertEqual(plain.count(f".to({dtype})"), 1)

    def test_half_erf_respects_fast_math_and_the_graph_cache(self):
        x = cuda_tensor(256, dtype=torch.float16)
        keys = []
        for cuda, fast_math, env, widen in (
            ("13.0", False, "0", True),
            ("13.0", True, "0", False),
            ("13.0", False, "1", False),
            ("13.2", False, "0", False),
        ):
            with (
                patch.object(torch.version, "cuda", cuda),
                patch.dict(os.environ, HELION_FAST_MATH=env),
                helion_config.patch(backend="cute", fast_math=fast_math),
                config.patch(cuda_backend="helion", emulate_precision_casts=True),
            ):
                keys.append(HelionPostGradPass(None).uuid())
                (source,) = helion_sources(
                    torch.erf, x, backend="cute", emulate_precision_casts=True
                )
                self.assertEqual("torch.float64" in source, widen)
        for key in keys[1:]:
            self.assertNotEqual(keys[0], key)

    def test_float32_ops_contract_nothing(self):
        # A float32 x * w + b has no rounding to emulate, only the FMA to
        # keep out: the same source, compiled without contraction.
        x, w, b = cuda_tensor(256, 128), cuda_tensor(128), cuda_tensor(128)
        fn = lambda x, w, b: x * w + b  # noqa: E731
        (source,) = helion_sources(fn, x, w, b, emulate_precision_casts=True)
        (plain,) = helion_sources(fn, x, w, b)
        self.assertEqual(source.replace(", fp_contraction=False", ""), plain)

    def test_triton_kernels_link_the_toolkit_libdevice(self):
        # As stock Inductor's do under the mode: the module of a Triton kernel
        # links the CUDA toolkit's libdevice when it loads; CuTe links the
        # DSL's own, and the mode off links nothing.
        x = cuda_tensor(256, 128, dtype=torch.bfloat16)
        fn = lambda x: torch.erf(x) * 2  # noqa: E731
        link = "\nlink_toolkit_libdevice()\n"
        (triton,) = helion_sources(
            fn, x, backend="triton", emulate_precision_casts=True
        )
        self.assertIn(link, triton)
        self.assertIn(
            "from helion.inductor.support import link_toolkit_libdevice", triton
        )
        (cute,) = helion_sources(fn, x, backend="cute", emulate_precision_casts=True)
        self.assertNotIn(link, cute)
        (plain,) = helion_sources(fn, x, backend="triton")
        self.assertNotIn(link, plain)

    def test_a_matmul_keeps_its_extern_kernel(self):
        # cuBLAS's product, eager's own, as stock Inductor's under the mode;
        # its epilogue is a Helion kernel.
        a = cuda_tensor(256, 128, dtype=torch.bfloat16)
        b = cuda_tensor(128, 64, dtype=torch.bfloat16)
        fn = lambda a, b: torch.relu(a @ b)  # noqa: E731
        code = helion_output_code(fn, a, b, emulate_precision_casts=True)
        self.assertRegex(code, r"extern_kernels\.mm\(")
        self.assertNotIn("hl.dot", code)
        self.assertNotRegex(helion_output_code(fn, a, b), r"extern_kernels\.mm\(")

    def test_the_parts_of_a_cat_keep_their_rounding(self):
        # split_cat_reductions rewrites the ops between a cat and its
        # reductions as one op per part, which keep the mark the mode rounds
        # an op's inputs and output by (low_precision_pointwise_barrier):
        # each part's product rounds before the subtraction reads it. A copy
        # without the mark subtracted the unrounded product.
        def fn(scores, sinks):
            x = torch.cat([scores, sinks.expand(64, 1000, 1)], -1)
            x = x * 2.0 - 1.0
            return torch.softmax(x.float(), -1)[..., :-1].contiguous()

        scores = cuda_tensor(64, 1000, 1000, dtype=torch.bfloat16)
        sinks = cuda_tensor(64, 1, 1, dtype=torch.bfloat16)
        (source,) = helion_sources(fn, scores, sinks, emulate_precision_casts=True)
        # The parts' reads only: the cat's select between them is gone.
        self.assertNotIn("torch.where", source)
        rounded = re.findall(
            r"(tmp\d+) = tmp\d+ \* tmp\d+\n\s+(tmp\d+) = \1\.to\(torch\.bfloat16\)\n"
            r"\s+(tmp\d+) = \2\.to\(torch\.float32\)\n",
            source,
        )
        # The scores' part and the sinks' part, each subtracting its rounded
        # product.
        self.assertEqual(len(rounded), 2, source)
        for *_, product in rounded:
            self.assertRegex(source, rf"= {product} - tmp\d+\n")


class TestMixOrderPartialsSum(TestCase):
    """Mix-order fusion and the partials it emits.

    HelionKernel.mix_order_partial_finishes(): a mix-order reduction's sum
    over x reduces its workspace partials in a Helion kernel of its own, not
    with the wrapper's torch.sum, when its kernels are searched."""

    @staticmethod
    def rms_norm_backward(g0, w, rstd, x):
        # RMSNorm's backward over an upstream gradient expanded from a scalar:
        # dx and the weight's gradient, a sum over the outer extent (x).
        m, d = x.shape
        g = g0.expand(m, d).float()
        xf = x.float()
        s = (g * w * xf).sum(1, keepdim=True)
        dx = g * w * rstd + (s * -0.5 * rstd.pow(3) / d) * (xf * 2.0)
        return dx.to(torch.bfloat16), (xf * rstd * g).sum(0)

    def args(self, m=16384, d=512):
        return [
            cuda_tensor(1).reshape(()).to(torch.bfloat16),
            cuda_tensor(d),
            cuda_tensor(m, 1),
            cuda_tensor(m, d, dtype=torch.bfloat16),
        ]

    @unittest.skipUnless(
        MIX_ORDER_FINISHES,
        "this PyTorch's mix-order codegen asks no kernel for its finishes",
    )
    def test_partials_are_summed_by_a_helion_kernel(self):
        # [16384, 512] (8.4M values, rnumel=512) takes the mix-order kernel:
        # 1024 splits of 16 on the GB300 stand-in. Searched, the weight's
        # gradient is helion_partials_sum_N of the workspace's [1024, 512]
        # slice, pre-summing 8 splits at a time in a float32 tree before
        # float64 accumulation over 128 groups. It writes into the result.
        searched = helion_output_code(
            self.rms_norm_backward, *self.args(), autotune_effort="quick"
        )
        self.assertRegex(
            searched,
            r"helion_partials_sum_\d+\(workspace_0\[[^\]]*\]\.view\(1024, 512\), "
            r"buf\d+\.view\(-1\)\)",
        )
        self.assertNotIn(".sum(dim=0)", searched)
        self.assertIn("head0 = in0[:1024].view(128, 8, 512)", searched)
        self.assertIn("for tile_r in hl.tile(128, block_size=block_r):", searched)
        self.assertIn("for tile_x in hl.tile(512, block_size=block_x):", searched)
        self.assertIn("dtype=torch.float64", searched)

    @unittest.skipUnless(
        MIX_ORDER_FINISHES,
        "this PyTorch's mix-order codegen asks no kernel for its finishes",
    )
    def test_many_partials_of_few_columns_are_split(self):
        # 32 columns keep at most 32 blocks busy, each of which would read all 16384
        # splits. Inductor splits the reduction of a graph of its own.
        code = helion_output_code(
            self.rms_norm_backward, *self.args(2**21, 32), autotune_effort="quick"
        )
        self.assertRegex(
            code,
            r"= partials_sum_16384_32_cuda0\(\[workspace_0\[[^\]]*\]\.view\(16384, 32\)\]\)\[0\]",
        )
        self.assertNotIn("helion_partials_sum", code)
        _, first, second = SOURCE_RE.findall(code)
        self.assertRegex(first, r"for tile_y, tile_x in hl\.tile\(\[\d+, 32\]\):")
        self.assertIn("dtype=torch.float64", first)
        self.assertIn("for tile_x in hl.tile(32):", second)
        # The workspace is float32 whatever the default dtype is.
        with set_default_dtype(torch.float64):
            code = helion_output_code(
                self.rms_norm_backward, *self.args(2**21, 32), autotune_effort="quick"
            )
        self.assertEqual(SOURCE_RE.findall(code)[1:], [first, second])

    @unittest.skipUnless(MIX_ORDER_FINISHES, "such a pair is not mixed")
    def test_partials_may_begin_at_any_byte(self):
        # The partials of the second sum are behind those of the first one in the
        # workspace: 16385 splits of 17 float32 end at byte 1114180.
        def fn(x, w):
            y = x * w
            return y.sum(1), y.sum(0), (y * x).sum(0)

        options = {"triton.mix_order_reduction": True, "alignment_asserts_inputs": True}
        code = helion_output_code(
            fn,
            cuda_tensor(2**21 + 128, 17),
            cuda_tensor(17),
            autotune_effort="quick",
            **options,
        )
        calls = re.findall(r" = partials_sum_16385_17_cuda0\(", code)
        self.assertEqual(len(calls), 2)
        asserted = re.findall(r"assert_alignment\((\w+), 16, 'input'\)", code)
        # (Those of x and w stay.)
        self.assertTrue(asserted)
        self.assertFalse([name for name in asserted if "partials" in name])

    @unittest.skipUnless(MIX_ORDER_FINISHES, "such a pair is not mixed")
    def test_partials_are_split_once(self):
        # 20800 splits are 2600 trees: 20 chunks of 130, each of which Inductor would
        # split into 2 once more, for a third launch.
        code = helion_output_code(
            self.rms_norm_backward, *self.args(20800 * 128, 32), autotune_effort="quick"
        )
        self.assertIn(" = partials_sum_20800_32_cuda0(", code)
        kernels = SOURCE_RE.findall(code)
        self.assertEqual(len(kernels), 3)
        self.assertIn("for tile_y, tile_x in hl.tile([40, 32]):", kernels[1])
        self.assertIn("for tile_x in hl.tile(32):", kernels[2])

    @unittest.skipUnless(MIX_ORDER_FINISHES, "such a pair is not mixed")
    def test_sums_of_partials_share_a_graph(self):
        # Two sums of one kernel, and one of another kernel.
        def fn(x, w, z):
            y = x.float() * w
            return y.sum(1), y.sum(0), (y * x).sum(0), z.sum(1), z.sum(0)

        with patch.object(
            scheduling, "sum_partials", wraps=scheduling.sum_partials
        ) as traced:
            code = helion_output_code(
                fn,
                cuda_tensor(2**21, 32, dtype=torch.bfloat16),
                cuda_tensor(32),
                cuda_tensor(2**21, 32),
                autotune_effort="quick",
                **{"triton.mix_order_reduction": True},
            )
        mixed = [k for k in SOURCE_RE.findall(code) if "ws: torch.Tensor" in k]
        self.assertEqual(len(mixed), 2)
        self.assertEqual(code.count("def partials_sum_16384_32_cuda0(args):"), 1)
        self.assertEqual(code.count(" = partials_sum_16384_32_cuda0("), 3)
        self.assertEqual(traced.call_count, 1)

    @unittest.skipUnless(
        MIX_ORDER_FINISHES,
        "this PyTorch's mix-order codegen asks no kernel for its finishes",
    )
    # A fake tensor on cuda:1 makes a real one there where the host has a GPU.
    @unittest.skipIf(torch.cuda.device_count() == 1, "the only GPU is cuda:0")
    def test_partials_are_summed_on_their_device(self):
        # A graph's function allocates on the device it was compiled for.
        def fn(x, y):
            return x.sum(1), x.sum(0), y.sum(1), y.sum(0)

        args = [cuda_tensor(2**21, 32, device=f"cuda:{i}") for i in (0, 1)]
        code = helion_output_code(fn, *args, autotune_effort="quick")
        for i in (0, 1):
            name = f"partials_sum_16384_32_cuda{i}"
            _, body = code.split(f"def {name}(args):", 1)
            # (PyTorch's name for it changed: a guard, then a pair of calls.)
            self.assertRegex(
                body.split("return", 1)[0],
                rf"(_DeviceGuard|_exchange_device)\({i}\)",
            )
            self.assertEqual(code.count(f" = {name}("), 1)

    def test_splits_partials_sum(self):
        # The 152 SMs of the fake device are busy with two columns each.
        device = torch.device("cuda")
        with fake_cuda():
            self.assertFalse(splits_partials_sum(2**14 - 1, 32, device))
            self.assertTrue(splits_partials_sum(2**14, 32, device))
            self.assertTrue(splits_partials_sum(2**14, 303, device))
            self.assertFalse(splits_partials_sum(2**14, 304, device))
            with config.patch(split_reductions=False):
                self.assertFalse(splits_partials_sum(2**14, 32, device))

    def test_sum_partials(self):
        # The splits left over from trees of 8, and values that a chain of float32
        # adds would lose: 2**-30 beside 1.0.
        table = torch.randn(4500, 64, generator=torch.Generator().manual_seed(0))
        exact = table.double().sum(0)
        total = sum_partials(table)
        self.assertEqual(total.dtype, torch.float32)
        # fp32's eps times the largest sum, one to two ulps of it. The trees' own fp32
        # adds are off by less than that.
        atol = torch.finfo(torch.float32).eps * exact.abs().max().item()
        torch.testing.assert_close(total.double(), exact, rtol=0, atol=atol)
        table = torch.full((4096, 2), 2.0**-30)
        table[0] = 1.0
        self.assertTrue(torch.equal(sum_partials(table), table.double().sum(0).float()))

    # A sum over x beside one over the rest of t. The kernel runs over the rest
    # as t is stored, and so do its partials.
    @staticmethod
    def two_sums(read, transposed=True):
        def fn(x, w, b):
            t = x * w + b
            s = (t.transpose(1, 2) if transposed else t).sum(0)
            return read(s, w), t.sum((1, 2))

        return fn

    @staticmethod
    def finished(code, total):
        """The sum over x that the wrapper makes of partials that add up to
        `total`, by running its statements on the CPU."""
        body = code[code.index("def call(") : code.index("del workspace_0")]
        partials = torch.stack([total.flatten() - 1, torch.ones(total.numel())])
        (splits,) = set(re.findall(r"\.view\((\d+), \d+\)", body))
        partials = torch.nn.functional.pad(partials, (0, 0, 0, int(splits) - 2))
        scope = {
            "torch": torch,
            "workspace_0": partials.flatten(),
            "empty_strided_cuda": lambda size, stride, dtype: torch.empty_strided(
                size, stride, dtype=dtype
            ),
            "reinterpret_tensor": torch.as_strided,
            "helion_partials_sum_1": lambda partials: partials.sum(0),
        }
        for line in map(str.strip, body.splitlines()):
            if re.match(r"buf\d+(\.copy_| = )|reinterpret_tensor\(buf", line):
                exec(line, scope)
                last = re.search(r"buf\d+", line)
        return scope[last.group()]

    @unittest.skipUnless(MIX_ORDER_FINISHES, "such a pair is not mixed")
    def test_a_sum_over_x_has_the_order_of_its_buffer(self):
        # Inductor stores a sum that the caller or cat takes in the order of
        # its dims, and one that a scan, a kernel or a matmul reads as t is
        # stored, for the last two with rows of 1056 values.
        def matmul(s, w):
            return s.double() @ (w if s.shape == (1030, 12) else w.T).double()

        for read, transposed, strides in (
            (lambda s, w: s, True, (12, 1)),
            (lambda s, w: torch.cat((s, s + 1)), True, (12, 1)),
            (lambda s, w: s.cumsum(0), True, (1, 1030)),
            (lambda s, w: s.relu(), True, (1, 1056)),
            (matmul, True, (1, 1056)),
            (matmul, False, (1056, 1)),
            (lambda s, w: s, False, (1030, 1)),
        ):
            # Searched, a Helion kernel reduces the partials.
            for effort in ("none", "quick") if strides == (12, 1) else ("none",):
                code = helion_output_code(
                    self.two_sums(read, transposed),
                    cuda_tensor(4096, 12, 1030),
                    *[cuda_tensor(12, 1030)] * 2,
                    autotune_effort=effort,
                    **{"triton.mix_order_reduction": True},
                )
                total = torch.arange(12.0 * 1030).view(12, 1030)
                result = self.finished(code, total)
                self.assertTrue(torch.equal(result, total.T if transposed else total))
                self.assertEqual(result.stride(), strides)

    @unittest.skipIf(MIX_ORDER_LAYOUTS, "Inductor orders the partials itself")
    def test_a_sum_over_x_without_the_finish_hook(self):
        # PyTorch 2.16 only gives the reduced partials the shape of the result.
        def three_sums(x, w, b):
            t = x * w + b
            return x.sum(0), x.sum((1, 2)), t.transpose(1, 2).sum(0)

        args = [cuda_tensor(4096, 12, 1030), *[cuda_tensor(12, 1030)] * 2]
        options = {"triton.mix_order_reduction": True}
        with patch("helion.inductor.choices.MIX_ORDER_FINISHES", False):
            for transposed in (False, True):
                fn = self.two_sums(lambda s, w: s, transposed)
                sources = helion_sources(fn, *args, **options)
                mixes = any("ws[" in source for source in sources)
                self.assertEqual(mixes, not transposed)
            # Nor does it join a pair, which this limit forms first.
            options["max_fusion_buffer_group_pairwise_attempts"] = 1
            pair, _ = helion_sources(three_sums, *args, **options)
            self.assertIn("ws[0, tile_y, :]", pair)
            self.assertNotIn("ws[1,", pair)

            # A symbolic extent has no order to compare, in a pair or in a sum
            # that would join one.
            mode, r = symbolic_size(1536, (1280, 2048))
            x, y = (cuda_tensor(8192, size, mode=mode) for size in (1536, r))
            for fn in (
                lambda x, y: (y.sum(0), y.sum(1)),
                lambda x, y: (x.sum(0), x.sum(1), (x[:, :1] + y).sum(0)),
            ):
                with self.assertRaisesRegex(Exception, "Unsupported: dynamic_shape"):
                    helion_sources(fn, x, y, split_reductions=False, **options)

    def test_mix_order_extension_with_prologue(self):
        # The first two sums form a pair. Adding the sum of y to the
        # workspace would emit y = g * w as an epilogue after its use.
        # A strided w exercises a broadcast over both reduced dims.
        def fn(x, g, w):
            y = g * w
            return x.sum(-1), (x * g).sum((0, 1)), y, y.sum((0, 1))

        x, g = (cuda_tensor(8, 1024, 641, dtype=torch.bfloat16) for _ in range(2))
        w = cuda_tensor(1282, dtype=torch.bfloat16)[::2]
        sources = helion_sources(fn, x, g, w, **{"triton.mix_order_reduction": True})
        (pair,) = [source for source in sources if "ws[" in source]
        self.assertIn("ws[0, tile_y, :]", pair)
        self.assertNotIn("ws[1,", pair)
        self.assertTrue(
            any(" * " in s and "torch.sum" in s for s in sources if s != pair)
        )

    def test_mix_order_pointwise_reuse(self):
        # A strided input, a contiguous temporary and a full-sized output.
        # CuTe can replay the load in a second pass. Triton reads it once.
        def fn(x, a):
            y = x + a.cumsum(-1)
            return x.sum((0, 1)), y + y.sum(-1, keepdim=True)

        x = cuda_tensor(8, 1024, 641, dtype=torch.bfloat16)
        a = cuda_tensor(8, 1024, 1282, dtype=torch.bfloat16)[:, :, ::2]
        for backend in ("cute", "triton"):
            with self.subTest(backend=backend):
                (source,) = helion_sources(
                    fn,
                    x,
                    a,
                    backend=backend,
                    **{"triton.mix_order_reduction": True, "inplace_buffers": True},
                )
                self.assertIn("ws[0, tile_y, :]", source)
                self.assertEqual("in_out0" in source, backend == "triton")

    def test_unsearched_kernels_keep_torch_sum(self):
        # Unsearched (autotune effort none), or on a PyTorch whose mix-order
        # codegen asks no kernel for its finishes, the wrapper keeps torch.sum.
        unsearched = helion_output_code(self.rms_norm_backward, *self.args())
        self.assertIn(".view(1024, 512).sum(dim=0)", unsearched)
        self.assertNotIn("helion_partials_sum", unsearched)

    def test_partials_sum_source_tail_and_small_splits(self):
        with helion_config.patch(backend="cute", autotune_effort="quick"):
            rem4 = partials_sum_source(4500, 512)
            small = partials_sum_source(12, 256)
            two = partials_sum_source(12, 256, [torch.bfloat16, torch.float32], [])
        self.assertIn("head = in0[:4496].view(562, 8, 512)", rem4)
        self.assertIn("for tile_r in hl.tile(562):", rem4)
        for j in range(4496, 4500):
            self.assertIn(f"in0[{j}, tile_x].to(torch.float64)", rem4)
        self.assertNotIn(".view(", small)
        self.assertIn("for tile_r in hl.tile(12):", small)
        self.assertIn("in0[tile_r, tile_x].to(torch.float64)", small)
        self.assertEqual(
            two.split("def ")[1],
            """\
kernel(in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor) -> None:
    block_x = hl.register_block_size(256)
    block_r = hl.register_block_size(12)
    for tile_x in hl.tile(256, block_size=block_x):
        acc0 = hl.zeros([tile_x], dtype=torch.float64)
        for tile_r in hl.tile(12, block_size=block_r):
            acc0 = acc0 + torch.sum(in0[tile_r, tile_x].to(torch.float64), 0)
        out0[tile_x] = acc0.to(torch.float32).to(torch.bfloat16).to(torch.float32)
    for tile_x in hl.tile(256, block_size=block_x):
        acc1 = hl.zeros([tile_x], dtype=torch.float64)
        for tile_r in hl.tile(12, block_size=block_r):
            acc1 = acc1 + torch.sum(in1[tile_r, tile_x].to(torch.float64), 0)
        out1[tile_x] = acc1.to(torch.float32)
""",
        )

    def test_partials_sum_source_honors_emulate_precision_casts(self):
        with (
            config.patch({"emulate_precision_casts": True}),
            helion_config.patch(backend="triton", autotune_effort="quick"),
        ):
            triton_src = partials_sum_source(64, 128)
        with (
            config.patch({"emulate_precision_casts": True}),
            helion_config.patch(backend="cute", autotune_effort="quick"),
        ):
            cute_src = partials_sum_source(64, 128)
        self.assertIn("fp_contraction=False", triton_src)
        self.assertIn("link_toolkit_libdevice()", triton_src)
        self.assertIn("fp_contraction=False", cute_src)
        self.assertNotIn("link_toolkit_libdevice()", cute_src)


class TestFusedReads(TestCase):
    """A node that reads a bf16 or fp16 value stored earlier in its kernel
    takes it as computed, in fp32, whatever it does with it, as in Inductor's
    own kernels (CSEProxy's store cache). Only a cast of the program
    (TestExplicitCasts), emulate_precision_casts, a question about infinity or an
    argmax (HelionKernel.arg_rank()) rounds it."""

    def test_readers_take_the_computed_value(self):
        def readers(x, y):
            z = x + y
            m = z.abs().amax(-1)
            jumps = z >= 6, torch.floor(z), torch.isnan(z), torch.amax(z, -1)
            return z, *jumps, m, torch.floor(m)

        for dtype in (torch.bfloat16, torch.float16):
            args = [cuda_tensor(64, 128, dtype=dtype) for _ in range(2)]
            rounded = rf"tmp\d+ = tmp\d+\.to\({dtype}\)"
            with self.subTest(dtype=dtype):
                (code,) = helion_sources(readers, *args)
                self.assertRegex(code, rf"out0\[.+\] = tmp\d+\.to\({dtype}\)")
                self.assertNotRegex(code, rounded)
                code = "\n".join(
                    helion_sources(readers, *args, emulate_precision_casts=True)
                )
                self.assertRegex(code, rounded)

    def test_a_question_about_infinity_reads_the_rounded_value(self):
        # FP16 holds 65504 at most, so a sum of 100000 is infinite where eager stores it.
        # The kernel holds it in FP32, where it is finite.
        half, bfloat = torch.float16, torch.bfloat16
        asks = {
            "isinf": torch.isinf,
            "isfinite": torch.isfinite,
            "nan_to_num": torch.nan_to_num,
            "equal": lambda y: y == torch.inf,
            "minus infinity": torch.isneginf,
            "after a cast and a view": lambda y: y.float().flatten().abs() < torch.inf,
            "of the negative": lambda y: torch.isinf(-y.float()),
            "in FP64": lambda y: torch.isinf(y.double()),
            "after a reduction": lambda y: torch.isinf(y.sum(-1)),
        }
        others = {
            "isnan": torch.isnan,
            "another number": lambda y: y > 65504,
            "of another value": lambda y: torch.isinf(y.float() * 2),
            "an integer": lambda y: y.int().float() < torch.inf,
            "of the bits": lambda y: torch.isfinite(y.view(torch.float32)),
            "of the integer bits": lambda y: y.view(torch.int32) == torch.inf,
        }

        def rounds(ask, value=torch.add, dtype=half):
            args = (cuda_tensor(64, 64, dtype=dtype) for _ in range(2))
            code = "\n".join(helion_sources(lambda x, w: ask(value(x, w)), *args))
            return len(re.findall(rf"tmp\d+ = \w+\.to\({dtype}\)", code)), code

        for name, ask in {**asks, **others}.items():
            with self.subTest(name):
                casts, code = rounds(ask)
                self.assertEqual(casts > 0, name in asks, code)
        # Products have their own lowering, which drops the loop over a K of 1. BF16
        # values above 3.396e38 are infinite, and FP32 holds them up to 3.403e38.
        products = torch.mm, lambda x, w: x[:, :1] @ w[:1]
        for dtype in (half, bfloat):
            for k, product in zip((64, 1), products, strict=True):
                with self.subTest(dtype=dtype, k=k):
                    casts, code = rounds(torch.isinf, product, dtype)
                    self.assertEqual(casts, 1, code)
        # An input is in memory, where it was rounded, and a cast of the program rounds.
        self.assertEqual(rounds(torch.isinf, lambda x, w: x.view(-1))[0], 0)
        for ask in (torch.isinf, torch.nan_to_num):
            casts, code = rounds(ask, lambda x, w: (x.float() * 3).half())
            self.assertEqual(casts, 1, code)
        # The other readers of y.float() read the FP32 sum.
        casts, code = rounds(
            lambda y: torch.where((z := y.float()).isinf(), 0, z.exp())
        )
        self.assertEqual(casts, 1, code)
        self.assertRegex(
            code, r"(tmp\d+) = tmp0 \+ tmp1\n(.*\n)* +tmp\d+ = torch\.exp\(\1\)"
        )

    def test_emulation_rounds_what_a_reduction_reads(self):
        # Inductor lowers addcmul without rounding its result.
        def with_max(a, b, c):
            z = torch.addcmul(a, b, c)
            return z, torch.amax(z, -1)

        args = [cuda_tensor(64, 128, dtype=torch.bfloat16) for _ in range(3)]
        (code,) = helion_sources(with_max, *args, emulate_precision_casts=True)
        cast = r"(tmp\d+) = tmp\d+\.to\(torch\.bfloat16\)\n +(tmp\d+) = \1\.to\(torch\.float32\)"
        rounded = re.search(cast, code)
        self.assertIsNotNone(rounded, code)
        self.assertIn(f"torch.amax({rounded[2]}, -1)", code)


class TestBatchNormBackwardStaysWhole(TestCase):
    """HelionChoices.batch_norm_stays_whole() for the two sums of a BatchNorm
    backward (gradient_sum_of_normalize()), compiled on the CPU."""

    @staticmethod
    def batch_norm_backward(g, x, mean, invstd, w):
        # The input gradient of a BatchNorm in training and its two channel
        # sums, sum(g) and sum(g * (x - mean)).
        c = (1, -1, 1, 1)
        gf = g.float()
        xc = x.float() - mean.view(c)
        s1 = gf.sum([0, 2, 3])
        s2 = (gf * xc).sum([0, 2, 3])
        n = x.numel() // x.shape[1]
        dx = (gf - s1.view(c) / n - xc * (s2 * invstd * invstd / n).view(c)) * (
            invstd * w
        ).view(c)
        return s1, s2 * invstd, dx.to(x.dtype)

    @staticmethod
    def bias_gradient(g, x, mean, invstd, w):
        # A channel sum that nothing computes again with g.
        return g.float().sum([0, 2, 3]), (g.float() * 2).to(g.dtype)

    def test_gradient_sum_of_normalize(self):
        # Both sums of the BatchNorm backward feed its dx with g and x; the
        # bias gradient's sum and a var_mean (normalized_by()'s) do not, nor
        # does a sum whose result only scales a per-channel weight it shares
        # with its input.
        shape = (4, 8, 6, 6)
        args = [torch.empty(shape), torch.empty(shape)]
        args += [torch.empty(8), torch.empty(8), torch.empty(8)]

        def shared_weight(g, x, mean, invstd, w):
            s = (g.float() * w.view(1, -1, 1, 1)).sum([0, 2, 3])
            return x.float() * w.view(1, -1, 1, 1) * s.view(1, -1, 1, 1)

        targets = (torch.ops.aten.sum.dim_IntList, torch.ops.aten.var_mean.correction)
        for fn, expected in (
            (self.batch_norm_backward, [True, True]),
            (self.bias_gradient, [False]),
            (shared_weight, [False]),
            (lambda g, *rest: torch.var_mean(g, [0, 2, 3]), [False]),
        ):
            gm = make_fx(fn, tracing_mode="fake")(*args)
            reductions = [n for n in gm.graph.nodes if n.target in targets]
            self.assertEqual(
                [gradient_sum_of_normalize(n) for n in reductions], expected
            )

    @staticmethod
    def f32(t):
        # The graphs convert with prims.convert_element_type, as post-grad
        # graphs do.
        return torch.ops.prims.convert_element_type.default(t, torch.float32)

    @classmethod
    def sums(cls, g, x, mean, chain=0, scales=0):
        # A BatchNorm backward's two sums and its dx, which combines them;
        # `chain` multiplies x that many times before the mean's subtraction,
        # `scales` the second sum before dx reads it.
        c = (1, -1, 1, 1)
        q = cls.f32(x)
        for _ in range(chain):
            q = q * 1.0001
        xc = q - mean.view(c)
        s1, s2 = cls.f32(g).sum([0, 2, 3]), (cls.f32(g) * xc).sum([0, 2, 3])
        scaled = s2
        for _ in range(scales):
            scaled = scaled * 1.0001
        return s1, s2, cls.f32(g) - s1.view(c) / 144 - xc * scaled.view(c) / 144

    @classmethod
    def scaled_sums(cls, scales):
        def sums(g, x, mean):
            return cls.sums(g, x, mean, scales=scales)

        return sums

    def test_sums_16bit_reads(self):
        # The region of a bf16 BatchNorm backward reads 16-bit values, however
        # long x's chain; float32 inputs, a float32 x beside a bf16 g, a
        # float64 operand behind a long chain, a cat among the reads and a
        # region past REGION_NODES nodes do not pass, for both sums alike.
        f32 = self.f32

        def sums(g, x, mean):
            return self.sums(g, x, mean)

        def sums_over_cat(g, a, b, mean):
            return sums(g, torch.cat([a, b], 1), mean)

        def long_chain(g, h):
            for _ in range(80):
                h = h * 1.0001
            return (f32(g) + h).sum([0, 2, 3])

        def long_x_chain(g, x, mean):
            return self.sums(g, x, mean, chain=56)

        def over_cat(g, a, b):
            return (f32(g) * f32(torch.cat([a, b], 1))).sum([0, 2, 3])

        shape = (4, 8, 6, 6)
        bf16 = functools.partial(torch.empty, dtype=torch.bfloat16)
        float64 = functools.partial(torch.empty, dtype=torch.float64)
        for fn, args, expected in (
            (sums, (bf16(shape), bf16(shape), torch.empty(8)), [True, True]),
            (
                sums,
                (torch.empty(shape), torch.empty(shape), torch.empty(8)),
                [False] * 2,
            ),
            # dx's read of x decides for sum(g) too: a float32 x, or x a cat.
            (sums, (bf16(shape), torch.empty(shape), torch.empty(8)), [False] * 2),
            (
                sums_over_cat,
                (bf16(shape), bf16(4, 4, 6, 6), bf16(4, 4, 6, 6), torch.empty(8)),
                [False] * 2,
            ),
            (long_chain, (bf16(shape), float64(shape)), [False]),
            (long_x_chain, (bf16(shape), bf16(shape), torch.empty(8)), [True] * 2),
            (over_cat, (bf16(shape), bf16(4, 4, 6, 6), bf16(4, 4, 6, 6)), [False]),
        ):
            gm = make_fx(fn, tracing_mode="fake")(*args)
            reductions = [
                n for n in gm.graph.nodes if n.target is torch.ops.aten.sum.dim_IntList
            ]
            self.assertEqual(
                [sums_16bit_reads(n) for n in reductions], expected, fn.__name__
            )
        # Past a cap of 64 nodes, the 56 multiplications of x take the region
        # of both sums, the same region, past it.
        with patch("helion.inductor.choices.REGION_NODES", 64):
            gm = make_fx(long_x_chain, tracing_mode="fake")(
                bf16(shape), bf16(shape), torch.empty(8)
            )
            reductions = [
                n for n in gm.graph.nodes if n.target is torch.ops.aten.sum.dim_IntList
            ]
            self.assertEqual([sums_16bit_reads(n) for n in reductions], [False] * 2)

    def test_a_symbolic_read(self):
        # A static backward whose mean is computed in the graph from a
        # tensor of symbolic size: that read is no full-size read, and the
        # sums stay whole.
        def from_stats(g, x, stats):
            return self.sums(g, x, stats.sum(0))

        mode, s0 = symbolic_size(5)
        with mode:
            args = (
                torch.empty(4, 8, 6, 6, dtype=torch.bfloat16),
                torch.empty(4, 8, 6, 6, dtype=torch.bfloat16),
                torch.empty(s0, 8),
            )
            gm = make_fx(from_stats, tracing_mode="real")(*args)
        reductions = [
            n for n in gm.graph.nodes if n.target is torch.ops.aten.sum.dim_IntList
        ]
        self.assertIsInstance(
            reductions[0].all_input_nodes[0].meta["val"].numel(), torch.SymInt
        )
        self.assertEqual(
            [gradient_sums_stay_whole(n) for n in reductions], [False, True, True]
        )

    def test_residual_backwards_keep_their_regions(self):
        # Two BatchNorm backwards on a residual path, as a whole ResNet's
        # backward chains them: the second one's gradient adds the first
        # one's (a shortcut), which reads it but computes nothing from its
        # sums. Each backward keeps a region of its own, and all four sums
        # stay whole.
        def residual(h1, h2, o1, o2, x1, x2, mean):
            zero = torch.zeros((), dtype=h1.dtype)
            r2 = torch.where(o2 <= 0, zero, h2)
            first = self.sums(r2, x2, mean)
            r1 = torch.where(o1 <= 0, zero, r2 + h1)
            return *first, *self.sums(r1, x1, mean)

        shape = (4, 8, 6, 6)
        bf16 = functools.partial(torch.empty, dtype=torch.bfloat16)
        gm = make_fx(residual, tracing_mode="fake")(
            *[bf16(shape) for _ in range(6)], torch.empty(8)
        )
        reductions = [
            n for n in gm.graph.nodes if n.target is torch.ops.aten.sum.dim_IntList
        ]
        self.assertEqual([gradient_sums_stay_whole(n) for n in reductions], [True] * 4)
        regions = [normalize_region(n) for n in reductions]
        self.assertIs(regions[0], regions[1])
        self.assertIs(regions[2], regions[3])
        first, second = regions[0], regions[2]
        assert first is not None and second is not None
        self.assertFalse(any(n in first.nodes for n in reductions[2:]))
        self.assertFalse(any(n in second.nodes for n in reductions[:2]))

    def test_gradient_sums_stay_whole(self):
        # Both sums of a backward answer alike: the second sum's scales put
        # its normalize past NORMALIZED_BY_NODES nodes, where the first sum's
        # normalize answers for it; float32 reads keep both split.
        shape = (4, 8, 6, 6)
        bf16 = functools.partial(torch.empty, dtype=torch.bfloat16)
        for args, scales, normalize, expected in (
            ((bf16(shape), bf16(shape), torch.empty(8)), 0, [True, True], [True] * 2),
            ((bf16(shape), bf16(shape), torch.empty(8)), 20, [True, False], [True] * 2),
            (
                (torch.empty(shape), torch.empty(shape), torch.empty(8)),
                0,
                [True, True],
                [False] * 2,
            ),
        ):
            gm = make_fx(self.scaled_sums(scales), tracing_mode="fake")(*args)
            reductions = [
                n for n in gm.graph.nodes if n.target is torch.ops.aten.sum.dim_IntList
            ]
            self.assertEqual(
                [gradient_sum_of_normalize(n) for n in reductions], normalize
            )
            self.assertEqual(
                [gradient_sums_stay_whole(n) for n in reductions], expected
            )

    @skipUnlessBackends(["cute"])
    @skipUnlessCuteAvailable("whole_batch_norm_fits() is CuTe's")
    def test_a_batch_norm_backward_keeps_its_one_kernel(self):
        # An NCHW bf16 [128, 96, 16, 16] (3.1M values over 96 channels, rdims
        # of 32768 that Inductor does not split) keeps one kernel, the sums in
        # a loop over the rdim and dx in a second one; the layout split took
        # four kernels. 16.8M values ([128, 512, 16, 16], past
        # WHOLE_BATCH_NORM_VALUES), a channels-last input (Inductor splits it),
        # float32 and float64 inputs (sums_16bit_reads()), x a cat of two
        # parts and the bias gradient keep their split.
        def args(*shape, memory_format=torch.contiguous_format, dtype=torch.bfloat16):
            c = shape[1]
            g, x = (
                cuda_tensor(*shape, dtype=dtype).to(memory_format=memory_format)
                for _ in range(2)
            )
            return [g, x, cuda_tensor(c), cuda_tensor(c), cuda_tensor(c)]

        def over_cat(g, a, b, mean, invstd, w):
            return self.batch_norm_backward(g, torch.cat([a, b], 1), mean, invstd, w)

        (source,) = helion_sources(self.batch_norm_backward, *args(128, 96, 16, 16))
        self.assertEqual(source.count("for tile_r in hl.tile(32768):"), 2)
        self.assertGreater(
            len(helion_sources(self.batch_norm_backward, *args(128, 512, 16, 16))), 1
        )
        cl = args(128, 96, 16, 16, memory_format=torch.channels_last)
        self.assertGreater(len(helion_sources(self.batch_norm_backward, *cl)), 1)
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                wide = args(128, 96, 16, 16, dtype=dtype)
                self.assertGreater(
                    len(helion_sources(self.batch_norm_backward, *wide)), 1
                )
        g, _, mean, invstd, w = args(128, 96, 16, 16)
        parts = [cuda_tensor(128, 48, 16, 16, dtype=torch.bfloat16) for _ in range(2)]
        # Both sums keep the split: no kernel loops over the whole rdim.
        split = helion_sources(over_cat, g, *parts, mean, invstd, w)
        self.assertFalse(
            any("for tile_r in hl.tile(32768):" in source for source in split), split
        )
        self.assertGreater(
            len(helion_sources(self.bias_gradient, *args(128, 96, 16, 16))), 1
        )

    def test_sibling_sums_share_region(self):
        # A bfloat16 sum of a ReLU backward output alongside a BatchNorm
        # backward's float32 sum of that same output shares the same
        # pre-conversion tensor and reduced dims (sibling_sums()): all three
        # sums join one NormalizeRegion regardless of which sum is visited
        # first, and stay whole together instead of splitting the first sum
        # and forcing a bfloat16 round-trip between kernels.
        def make_args(shape, dtype):
            t = functools.partial(torch.empty, dtype=dtype)
            return (
                t(shape),
                t(shape),
                t(shape),
                t(()),
                t(shape),
                torch.empty(shape[1]),
            )

        def with_sibling(a, b, cond, zero, x, mean):
            where = torch.where(cond <= 0, zero, a + b)
            s_bf16 = where.sum([0, 2, 3])
            return where, self.f32(s_bf16), *self.sums(where, x, mean)

        shape = (4, 8, 6, 6)
        args = make_args(shape, torch.bfloat16)
        for order in ((0, 1, 2), (1, 0, 2), (2, 1, 0)):
            with self.subTest(order=order):
                gm = make_fx(with_sibling, tracing_mode="fake")(*args)
                reductions = [
                    n
                    for n in gm.graph.nodes
                    if n.target is torch.ops.aten.sum.dim_IntList
                ]
                self.assertEqual(len(reductions), 3)
                regions = [normalize_region(reductions[i]) for i in order]
                self.assertIsNotNone(regions[0])
                self.assertIs(regions[0], regions[1])
                self.assertIs(regions[1], regions[2])
                self.assertEqual(
                    [gradient_sums_stay_whole(n) for n in reductions], [True] * 3
                )

        # Symmetry holds even when a long conversion chain hangs off the
        # shared tensor under a small REGION_NODES cap: sibling_sums() must not
        # truncate its conversion walk early and depend on traversal order.
        def with_conversion_chain(a, b, cond, zero, x, mean):
            where = torch.where(cond <= 0, zero, a + b)
            s_bf16 = where.sum([0, 2, 3])
            out = self.sums(where, x, mean)
            chain = where
            for _ in range(32):
                chain = self.f32(chain).to(torch.bfloat16)
            return chain, self.f32(s_bf16), *out

        with patch("helion.inductor.choices.REGION_NODES", 64):
            for order in ((0, 1, 2), (1, 0, 2)):
                with self.subTest(chain_order=order):
                    gm_chain = make_fx(with_conversion_chain, tracing_mode="fake")(
                        *args
                    )
                    reds = [
                        n
                        for n in gm_chain.graph.nodes
                        if n.target is torch.ops.aten.sum.dim_IntList
                    ]
                    regions = [normalize_region(reds[i]) for i in order]
                    self.assertIsNotNone(regions[0])
                    self.assertIs(regions[0], regions[1])
                    self.assertIs(regions[1], regions[2])
                    self.assertEqual(
                        [gradient_sums_stay_whole(n) for n in reds], [True] * 3
                    )

        # A sum reducing different dims of the same tensor stays in its own
        # region and does not stay whole with the BatchNorm backward. Using
        # (8, 8, 6, 6) gives where.sum([1, 2, 3]) the same sum_numels() key
        # (2304, 8) as the BatchNorm sums so this tests the dims check rather
        # than a sum_numels() mismatch.
        def different_dims(a, b, cond, zero, x, mean):
            where = torch.where(cond <= 0, zero, a + b)
            other = where.sum([1, 2, 3])
            return other, *self.sums(where, x, mean)

        gm_diff = make_fx(different_dims, tracing_mode="fake")(
            *make_args((8, 8, 6, 6), torch.bfloat16)
        )
        diff_reds = [
            n for n in gm_diff.graph.nodes if n.target is torch.ops.aten.sum.dim_IntList
        ]
        self.assertEqual(
            [gradient_sums_stay_whole(n) for n in diff_reds], [False, True, True]
        )
        self.assertIsNot(normalize_region(diff_reds[0]), normalize_region(diff_reds[1]))

        # A sibling sum over a float32 source keeps all sums split.
        gm_f32 = make_fx(with_sibling, tracing_mode="fake")(
            *make_args(shape, torch.float32)
        )
        f32_reds = [
            n for n in gm_f32.graph.nodes if n.target is torch.ops.aten.sum.dim_IntList
        ]
        self.assertEqual([gradient_sums_stay_whole(n) for n in f32_reds], [False] * 3)

        # sum_reduced_dims() treats empty tuple (), empty list [], and omitted
        # dim alike as reducing every axis.
        g = torch.fx.Graph()
        x_node = g.placeholder("x")
        x_node.meta["val"] = torch.empty((2, 3, 4), dtype=torch.bfloat16)
        s_tuple = g.call_function(torch.ops.aten.sum.dim_IntList, (x_node, ()))
        s_list = g.call_function(torch.ops.aten.sum.dim_IntList, (x_node, []))
        s_default = g.call_function(torch.ops.aten.sum.default, (x_node,))
        self.assertEqual(sum_reduced_dims(s_tuple), frozenset({0, 1, 2}))
        self.assertEqual(sum_reduced_dims(s_list), frozenset({0, 1, 2}))
        self.assertEqual(sum_reduced_dims(s_default), frozenset({0, 1, 2}))

    @skipUnlessBackends(["cute"])
    @skipUnlessCuteAvailable("whole_batch_norm_fits() is CuTe's")
    def test_sibling_bf16_sum_fuses_with_batch_norm_backward(self):
        # A bfloat16 sum of a ReLU backward output alongside a BatchNorm
        # backward stays whole in one kernel under CuTe so all three sums read
        # the unrounded float32 intermediate in the same loop.
        def with_sibling(a, b, cond, zero, x, mean, invstd, w):
            where = torch.where(cond <= 0, zero, a + b)
            s_bf16 = where.sum([0, 2, 3]).to(torch.float32)
            return where, s_bf16, *self.batch_norm_backward(where, x, mean, invstd, w)

        shape = (128, 32, 16, 16)
        bf16 = functools.partial(cuda_tensor, dtype=torch.bfloat16)
        args = [
            bf16(*shape),
            bf16(*shape),
            bf16(*shape),
            bf16(()),
            bf16(*shape),
            cuda_tensor(32),
            cuda_tensor(32),
            cuda_tensor(32),
        ]
        (source,) = helion_sources(with_sibling, *args)
        self.assertEqual(source.count("for tile_r in hl.tile(32768):"), 2)
        self.assertEqual(source.count("torch.sum("), 3)


class TestFakeCuda(TestCase):
    def test_no_product_is_timed_on_the_gpu_of_the_host(self):
        # pad_mm asks for Triton first, which a host without a GPU has for no device.
        # Here it goes on as on a host with one.
        w, x = cuda_tensor(3581, 512), cuda_tensor(1024, 512)
        with (
            patch.object(pad_mm, "has_triton_for_device", lambda device: True),
            patch.object(
                benchmarker, "benchmark_gpu", side_effect=AssertionError("timed")
            ),
        ):
            sources = helion_sources(F.linear, x, w)
        self.assertIn("hl.tile([1024, 3581])", "".join(sources))


if __name__ == "__main__":
    unittest.main()
