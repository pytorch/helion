from __future__ import annotations

import contextlib
import dataclasses
import functools
import importlib.metadata
import os
import pathlib
import re
import subprocess
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING
import unittest
from unittest.mock import patch

import pytest
import sympy
import torch
from torch._dispatch.python import enable_python_dispatcher
from torch._dynamo.backends.registry import lookup_backend
from torch._dynamo.source import ConstantSource
from torch._higher_order_ops.foreach_map import foreach_map
from torch._inductor import config
from torch._inductor import ir
from torch._inductor import lowering as inductor_lowering
from torch._inductor import utils
from torch._inductor.analysis.device_info import datasheet_tops
from torch._inductor.codecache import PyCodeCache
from torch._inductor.codegen import common
from torch._inductor.codegen.mps import MetalScheduling
from torch._inductor.compile_fx import compile_fx
from torch._inductor.custom_graph_pass import CustomGraphModulePass
from torch._inductor.custom_graph_pass import CustomGraphPass
from torch._inductor.custom_graph_pass import get_custom_graph_passes
from torch._inductor.decomposition import select_decomp_table
from torch._inductor.fx_passes import post_grad as inductor_post_grad
from torch._inductor.graph import GraphLowering
from torch._inductor.lowering import lowerings
from torch._inductor.lowering import make_pointwise
from torch._inductor.utils import fresh_cache
from torch._inductor.virtualized import V
from torch._inductor.virtualized import ops as inductor_ops
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import DimDynamic
import torch.nn.functional as F
from torch.utils import _pytree as pytree

from helion._compat import requires_torch_version
from helion._compiler import backend_registry
from helion._compiler import inductor_lowering_extra
from helion._compiler.cute import inductor_plan
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.inductor_matmul import MatmulFacts
from helion._compiler.inductor_matmul import matmul_rates
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion._testing import in_ref_eager_mode
from helion._testing import patch_cute_mma_support
from helion._testing import skipIfPallasTpu
from helion._testing import skipUnlessBackends
from helion._testing import skipUnlessCuteAvailable
from helion._testing import skipUnlessPackageMetadata
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.inductor_cpu import FAKE_MODE
from helion._testing.inductor_cpu import SOURCE_RE
from helion._testing.inductor_cpu import cuda_tensor
from helion._testing.inductor_cpu import helion_output_code
from helion._testing.inductor_cpu import helion_sources
from helion._testing.inductor_cpu import restored_triton_libdevice
from helion._testing.inductor_cpu import stock_inductor_fusion
from helion._testing.inductor_cpu import symbolic_size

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
from helion.inductor.codegen.kernel import partials_sum_source
from helion.inductor.codegen.scheduling import HelionScheduling
from helion.inductor.codegen.scheduling import Unsupported
from helion.inductor.codegen.scheduling import backend_ops
from helion.inductor.fx_passes import post_grad
from helion.inductor.fx_passes.cat_reductions import pointwise
from helion.inductor.fx_passes.cat_reductions import split_cat_reductions
from helion.inductor.fx_passes.online_softmax import normalize_online_inputs
from helion.inductor.fx_passes.post_grad import HelionPostGradPass
from helion.inductor.fx_passes.post_grad import HelionPostGradPrePass
from helion.inductor.fx_passes.row_gather import _select
from helion.inductor.lowering import register_lowerings
from helion.inductor.lowering.division_modes import DIV_MODES
from helion.inductor.lowering.division_modes import lowering_of_division_modes
from helion.inductor.lowering.max_pool_gradient import SCATTER_ADD
from helion.inductor.lowering.max_pool_gradient import max_pool_gradient
from helion.inductor.lowering.max_pool_gradient import pool_of
from helion.inductor.lowering.max_pool_gradient import positive_zero
from helion.inductor.lowering.max_pool_gradient import window_count
from helion.inductor.lowering.mm import _computed_in_kernel
from helion.inductor.lowering.mm import _read_past
from helion.inductor.lowering.mm import _slices_keep
from helion.inductor.lowering.mm import _zero_pad_source
from helion.inductor.lowering.padded_softmax import ONLINE
from helion.inductor.lowering.reduction_order import REDUCTIONS
from helion.inductor.lowering.reduction_order import memory_order_permutation
from helion.inductor.lowering.softmax_division import DIV
from helion.inductor.lowering.transposed_pads import PAD
from helion.inductor.lowering.transposed_pads import lowering_of_pads
from helion.inductor.support import MIX_ORDER_FINISHES
from helion.inductor.support import MIX_ORDER_LAYOUTS
from helion.inductor.support import split_k_reduction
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
            "helion._compiler.cute.inductor_plan",
            "helion._compiler.cute.stage_aligned_operands",
            "helion._compiler.cute.tcgen05.fixed_n",
            "helion._compiler.cute.tcgen05.search_plan",
            "helion._compiler.cute.tcgen05.tile_factor",
            "helion.runtime.cute.arg_signature",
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


@skipUnlessBackends(["cute"])
class TestGeluDecomposition(TestCase):
    def test_gelu_tanh(self):
        def fn(x):
            return F.gelu(x, approximate="tanh")

        for dtype in (torch.float16, torch.bfloat16):
            x = cuda_tensor(256, dtype=dtype)
            code = helion_output_code(fn, x)
            self.assertIn("torch.sigmoid(", code)
            self.assertNotIn("torch.tanh(", code)
            self.assertIn(".to(torch.float32)", code)
            self.assertIn(f".to({dtype})", code)

        for dtype in (torch.float32, torch.float64):
            code = helion_output_code(fn, cuda_tensor(256, dtype=dtype))
            self.assertIn("torch.tanh(", code)

        x = cuda_tensor(256, dtype=torch.bfloat16)
        self.assertIn("torch.erf(", helion_output_code(F.gelu, x))
        for options in (
            {"emulate_precision_casts": True},
            {"backend": "triton"},
        ):
            self.assertIn("torch.tanh(", helion_output_code(fn, x, **options))

        # Helion declines strict reductions at scheduling. Check the
        # decomposition itself before the scheduler sees the graph.
        with (
            FAKE_MODE,
            config.patch(cuda_backend="helion", strict_reduction=True),
            helion_config.patch(backend="cute"),
        ):
            gm = make_fx(fn, decomposition_table=select_decomp_table())(x)
        self.assertTrue(
            gm.graph.find_nodes(op="call_function", target=torch.ops.aten.tanh.default)
        )

    def test_gelu_tanh_after_dot(self):
        def fn(a, b):
            return F.gelu(a @ b, approximate="tanh")

        x = cuda_tensor(512, 512, dtype=torch.bfloat16)
        w = cuda_tensor(512, 512, dtype=torch.bfloat16)
        (source,) = helion_sources(fn, x, w)
        self.assertIn("torch.addmm(", source)
        self.assertIn("torch.sigmoid(", source)
        self.assertNotIn("torch.tanh(", source)

    def test_explicit_tanh_before_dot(self):
        def fn(x, t, w):
            return ((x * 0.5) * (1 + t.tanh())) @ w

        x = cuda_tensor(128, 80, dtype=torch.bfloat16)
        w = cuda_tensor(80, 128, dtype=torch.bfloat16)
        t = cuda_tensor(128, 80, dtype=torch.bfloat16)
        code = helion_output_code(fn, x, t, w)
        self.assertIn("torch.tanh(", code)
        self.assertNotIn("torch.sigmoid(", code)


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

    def test_asserts_run_eagerly(self):
        def bce(p, y):
            return F.binary_cross_entropy(p, y)

        # Under torch.compile one_hot() takes its Python decomposition,
        # which checks the class index.
        def one_hot(i):
            with enable_python_dispatcher():
                return F.one_hot(i, 64)

        p = cuda_tensor(4096)
        i = cuda_tensor(256, 8, dtype=torch.int64)
        for fn, args, kernels in (
            (bce, (p, p), 1),
            (one_hot, (i,), 2),
        ):
            with self.subTest(fn=fn.__name__):
                code = helion_output_code(fn, *args)
                self.assertEqual(code.count("torch.ops.aten._assert_async.msg("), 2)
                # One kernel computes both conditions.
                self.assertEqual(len(SOURCE_RE.findall(code)), kernels)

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
        ops = [*REDUCTIONS, SCATTER_ADD, PAD, ONLINE, DIV, *DIV_MODES]
        before = {op: inductor_lowering.user_lowerings.get(op) for op in ops}
        register_lowerings()
        after = {op: inductor_lowering.user_lowerings.get(op) for op in ops}
        self.assertEqual(after, before)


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
                lambda x, fn=fn: torch.isinf(foreach_map(fn, [x])[0]), cuda_tensor(32)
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
            return torch.isinf(x.half() * 2)

        def prim(x):
            y = torch.ops.prims.convert_element_type.default(x, torch.float16)
            return torch.isinf(y * 2)

        def silu(x):
            return torch.isinf(F.silu(x.half()) * 2)

        def mapped(x):
            return torch.isinf(foreach_map(lambda t: F.silu(t.half()) * 2, [x])[0])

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


class TestGuardedSoftmax(TestCase):
    def test_guarded_sum_through_permutation(self):
        def shifted(x, total):
            peak = x.amax(1, True)
            shift = torch.where(~peak.isinf(), peak, 0.0)
            return shift, total((x - shift).exp())

        x = cuda_tensor(128, 256, dtype=torch.float32)

        def check(total):
            code = helion_output_code(lambda x: shifted(x, total), x)
            self.assertIn('float("inf")', code)
            self.assertGreaterEqual(code.count("torch.where("), 3)

        check(lambda z: z.sum(1))
        check(lambda z: torch.einsum("ij->i", z))
        check(lambda z: z.T.sum(0, True).squeeze(0))
        code = helion_output_code(lambda x: shifted(x, lambda z: z.T.sum(1)), x)
        self.assertNotIn('float("inf")', code)

    def test_normalize_online_inputs_preserves_special_values(self):
        def shifted(x):
            peak = x.amax(1, True)
            shift = torch.where(peak.abs().ne(torch.inf), peak, torch.zeros_like(peak))
            z = (x - shift).exp()
            return shift, z.permute(1, 0).sum(0, True).squeeze(0)

        x = torch.tensor(
            [
                [0.0, 1.0],
                [torch.inf, 1.0],
                [-torch.inf, -torch.inf],
                [torch.nan, torch.inf],
            ]
        )
        gm = make_fx(shifted)(x)
        self.assertTrue(normalize_online_inputs(gm.graph))
        gm.graph.lint()
        gm.recompile()
        torch.testing.assert_close(gm(x), shifted(x), equal_nan=True)

    def test_reduction_keeps_surviving_axis_order(self):
        def transposed(x):
            return x.exp().permute(2, 1, 0).sum(0)

        gm = make_fx(transposed)(torch.randn(2, 2, 3))
        self.assertFalse(normalize_online_inputs(gm.graph))

    def test_online_guarded_sum_axis(self):
        def shifted(x, dim, fill):
            peak = x.amax(-1, True)
            shift = torch.where(peak.isinf(), fill, peak)
            return shift, (x - shift).exp().sum(dim)

        def check(dim, fill, online):
            x = cuda_tensor(1024, 1024, dtype=torch.float32)
            code = helion_output_code(lambda x: shifted(x, dim, fill), x)
            self.assertEqual('float("inf")' in code and "torch.where(" in code, online)

        check(1, 0.0, True)
        check(0, 0.0, False)
        check(1, 1.0, False)

    @skipUnlessBackends(["cute"])
    def test_logsumexp_reads_each_row_as_one_block(self):
        def logsumexp(x, i):
            return torch.logsumexp(x.float(), -1)

        def minus_target(x, i):
            y = x.float()
            i = torch.remainder(i, x.size(1))[:, None]
            return torch.logsumexp(y, -1, True) - y.gather(-1, i)

        def cross_entropy(x, i):
            i = torch.remainder(i, x.size(1))
            return F.cross_entropy(x.float(), i, reduction="none")

        x = cuda_tensor(64, 32768, dtype=torch.bfloat16)
        i = cuda_tensor(64, dtype=torch.int64)
        for fn in (logsumexp, minus_target, cross_entropy):
            (source,) = helion_sources(fn, x, i, assert_indirect_indexing=False)
            self.assertIn("in0[tile_x, :]", source)
            self.assertNotIn("for tile_r in", source)
        # No packet loads two values of a row at an odd address. A block of
        # threads would hold 33 of them each, a loop reads them once.
        i = cuda_tensor(1024, dtype=torch.int64)
        for n, loop in ((32769, True), (8193, False)):
            x = cuda_tensor(1024, n, dtype=torch.bfloat16)
            for fn in (logsumexp, minus_target, cross_entropy):
                (source,) = helion_sources(fn, x, i, assert_indirect_indexing=False)
                self.assertEqual(f"for tile_r in hl.tile({n})" in source, loop)

    def test_chunks_of_split_softmax_rows_loop(self):
        def loss(x, i):
            return F.cross_entropy(x, i)

        # Columns of 257 rows: Inductor splits each into 501 chunks of 256,
        # whose kernel has 128757 chunks for its threads.
        x = cuda_tensor(128256, 257).T
        i = cuda_tensor(257, dtype=torch.int64)
        chunks, *_ = helion_sources(loss, x, i, assert_indirect_indexing=False)
        self.assertIn("for tile_y, tile_x in hl.tile([501, 257]):", chunks)
        self.assertIn("for tile_r in hl.tile(256):", chunks)
        # Few chunks loop as well: 24 of 128 for each of 77 rows. One block would
        # hold 1024 chunks in the registers of one SM, 7 times slower.
        x = cuda_tensor(3072, 77, dtype=torch.float16).T
        i = cuda_tensor(77, dtype=torch.int64)
        chunks, *_ = helion_sources(loss, x, i, assert_indirect_indexing=False)
        self.assertIn("for tile_y, tile_x in hl.tile([24, 77]):", chunks)
        self.assertIn("for tile_r in hl.tile(128):", chunks)
        # Chunks of 65536 still spread over the threads of a CTA.
        x = cuda_tensor(256, 131072, dtype=torch.bfloat16)
        chunks, *_ = helion_sources(lambda x: torch.logsumexp(x.float(), -1), x)
        self.assertIn("in0[tile_x, :]", chunks)
        self.assertNotIn("for tile_r in", chunks)


@skipUnlessBackends(["cute"])
class TestTopK(TestCase):
    def test_topk_router(self):
        def router(x, w):
            p = torch.mm(x, w, out_dtype=torch.float32).softmax(-1)
            v, i = p.topk(4)
            return v / v.sum(-1, True), i.int()

        x, w = TestMatmulReduction.aligned_matrices(512, 64, 256)
        (source,) = helion_sources(router, x, w)
        self.assertIn("torch.addmm(", source)
        self.assertEqual(source.count("torch.topk("), 1)
        self.assertEqual(source.count("torch.sum("), 2)
        self.assertIn(".to(torch.int32)", source)

    def test_topk_every_column(self):
        def router(x, w):
            p = torch.mm(x, w, out_dtype=torch.float32).softmax(-1)
            v, i = p.topk(8)
            return v / v.sum(-1, True), i

        x, w = TestMatmulReduction.aligned_matrices(4096, 8, 2048)
        (source,) = helion_sources(router, x, w)
        self.assertIn("torch.addmm(", source)
        self.assertIn(", 8, -1, largest=True)", source)
        self.assertEqual(source.count("torch.sum("), 2)

    def test_topk_rounded_logits(self):
        # Models write the router with a BF16 layer. Its softmax ranks the
        # rounded logits, which the auxiliary loss also reads.
        def mixtral(x, w):
            y = F.linear(x, w)
            v, i = F.softmax(y, dim=-1, dtype=torch.float32).topk(2)
            return y, (v / v.sum(-1, True)).to(y.dtype), i

        def megatron(x, w):
            p = F.softmax(F.linear(x, w), dim=-1, dtype=torch.float32)
            v, i = p.type_as(x).topk(2)
            return v, i

        def granite(x, w):
            v, i = F.linear(x, w).float().topk(2)
            return v.softmax(-1).type_as(x), i

        def minimax(x, w):
            p = F.linear(x, w).float().sigmoid()
            v, i = p.topk(2, sorted=False)
            return v / (v.sum(-1, True) + 1e-9) * 2.5, i

        for dtype in (torch.bfloat16, torch.float16):
            x = cuda_tensor(4096, 1024, dtype=dtype)
            w = cuda_tensor(8, 1024, dtype=dtype)
            for router in (mixtral, megatron, granite, minimax):
                with self.subTest(router=router.__name__, dtype=dtype):
                    (source,) = helion_sources(router, x, w)
                    self.assertIn(f"tmp2 = acc.to({dtype})", source)
                    self.assertIn("tmp3 = tmp2.to(torch.float32)", source)
                    self.assertNotIn("acc -", source)
                    self.assertEqual(source.count("torch.topk("), 1)

    def test_topk_rounds_before_ranking(self):
        # The user rounds the FP32 product after the K loop.
        def select(x, w):
            return torch.mm(x, w, out_dtype=torch.float32).half().topk(4)

        (source,) = helion_sources(
            select, *TestMatmulReduction.aligned_matrices(512, 64, 256)
        )
        self.assertLess(
            source.index("acc.to(torch.float16)"), source.index("torch.topk(")
        )

    def test_topk_beside_row_statistics(self):
        def select(statistic, x, w):
            y = torch.mm(x, w, out_dtype=torch.float32)
            return *y.topk(4), statistic(y)

        def shifted(x, w):
            y = torch.mm(x, w, out_dtype=torch.float32)
            return (y - y.mean(-1, True)).topk(4)

        def entropy(x, w):
            p = torch.mm(x, w, out_dtype=torch.float32).softmax(-1)
            return *p.topk(4), -(p * p.log()).sum(-1)

        x, w = TestMatmulReduction.aligned_matrices(512, 64, 256)
        for statistic in (
            lambda y: y.amax(-1),
            lambda y: y.sum(-1, True) * 2,
            lambda y: y.logsumexp(-1),
        ):
            (source,) = helion_sources(functools.partial(select, statistic), x, w)
            self.assertIn("torch.topk(", source)
        # The selection cannot wait for a statistic of the row, nor can the
        # tile hold the softmax for a second scan.
        for router in (shifted, entropy):
            dot, selection = helion_sources(router, x, w)
            self.assertNotIn("torch.topk(", dot)
            self.assertIn("torch.topk(", selection)

    def test_topk_separate_kernels(self):
        # Each needs a second matrix store, a fragment operation on one
        # value or a matrix column for a rank.
        def softmax(x, w):
            y = F.linear(x, w)
            return y, F.softmax(y, dim=-1, dtype=torch.float32)

        def two_matrices(x, w):
            y, p = softmax(x, w)
            return y, p, p.topk(8).values

        def powers(x, w):
            v, i = softmax(x, w)[1].topk(8)
            return v**1.5, i

        def leading_columns(x, w):
            y, p = softmax(x, w)
            v, i = p.topk(8)
            return v * y, i

        x = cuda_tensor(4096, 2048, dtype=torch.bfloat16)
        w = cuda_tensor(8, 2048, dtype=torch.bfloat16)
        for select in (two_matrices, powers, leading_columns):
            with self.subTest(select=select.__name__):
                dot, selection = helion_sources(select, x, w)
                self.assertNotIn("torch.topk(", dot)
                self.assertIn("torch.topk(", selection)

    def test_topk_kernel_cost(self):
        # Ranking inside the product keeps all columns of a row on one SM.
        def router(k, x, w):
            p = F.softmax(F.linear(x, w), dim=-1, dtype=torch.float32)
            v, i = p.topk(k)
            return v / v.sum(-1, True), i

        for rows, columns, inner, k, kernels in (
            (64, 8, 1024, 2, 1),
            (512, 128, 1024, 8, 1),
            (4096, 256, 2048, 8, 1),
            (16384, 256, 2048, 8, 1),
            # Few SMs compute wide rows and long dot products.
            (64, 128, 1024, 8, 2),
            (1024, 256, 4096, 2, 2),
        ):
            with self.subTest(rows=rows, columns=columns, inner=inner):
                x = cuda_tensor(rows, inner, dtype=torch.bfloat16)
                w = cuda_tensor(columns, inner, dtype=torch.bfloat16)
                sources = helion_sources(functools.partial(router, k), x, w)
                self.assertEqual(len(sources), kernels)

    def test_topk_of_batched_rows(self):
        # The renormalization loops over [B, T, k] until the rows merge.
        def router(x, w):
            p = F.softmax(F.linear(x, w), dim=-1, dtype=torch.float32)
            v, i = p.topk(2)
            return v / v.sum(-1, True), i

        x = cuda_tensor(8, 512, 1024, dtype=torch.bfloat16)
        w = cuda_tensor(8, 1024, dtype=torch.bfloat16)
        sources = helion_sources(router, x, w)
        self.assertEqual(len(sources), 2)
        self.assertEqual(sources[-1].count("torch.sum("), 2)

    def test_topk_equivalent_views(self):
        def router(x, w, reduce):
            p = torch.mm(x, w, out_dtype=torch.float32).softmax(-1)
            v, i = p.topk(4)
            return v / reduce(v), i.int()

        x, w = TestMatmulReduction.aligned_matrices(576, 64, 320)
        (direct,) = helion_sources(
            lambda x, w: router(x, w, lambda v: v.sum(-1, True)), x, w
        )
        for reduce in (
            lambda v: torch.einsum("ij->i", v)[:, None],
            lambda v: v.T.sum(0, True).T,
        ):
            (view,) = helion_sources(functools.partial(router, reduce=reduce), x, w)
            self.assertEqual(direct, view)

    def test_topk_batch_view(self):
        def router(x, w):
            p = torch.bmm(x[None], w[None], out_dtype=torch.float32).softmax(-1)
            v, i = p.topk(4)
            return (v / v.sum(-1).unsqueeze(-1))[0], i[0].int()

        x, w = TestMatmulReduction.aligned_matrices(512, 64, 256)
        (source,) = helion_sources(router, x, w)
        self.assertEqual(source.count("torch.sum("), 2)

    def test_topk_matmul_boundary(self):
        def product(x, w):
            return torch.mm(x, w, out_dtype=torch.float32)

        for n, select in (
            (64, lambda x, w: product(x, w).topk(4, largest=False)),
            (64, lambda x, w: product(x, w).topk(9)),
            (7, lambda x, w: product(x, w).topk(2)),
        ):
            x, w = TestMatmulReduction.aligned_matrices(512, n, 256)
            dot, selection = helion_sources(select, x, w)
            self.assertIn("torch.addmm(", dot)
            self.assertIn("torch.topk(", selection)

    def test_row_sum_beside_an_operand_that_cp_async_loads(self):
        # TMA cannot load rows of 2056 bytes. cp.async loads in0[tile_r,
        # tile_x], so the dot holds whole rows and sums them.
        def columns(x, w):
            return (x.mT @ w).float().sum(-1)

        # The epilogue reads x, which the host then does not copy.
        def reread(x, w):
            return (F.linear(x, w) + x).float().sum(-1)

        x = cuda_tensor(512, 1028, dtype=torch.bfloat16)
        w = cuda_tensor(512, 64, dtype=torch.bfloat16)
        narrow = cuda_tensor(8192, 60, dtype=torch.bfloat16)
        square = cuda_tensor(60, 64, dtype=torch.bfloat16)[:, :60]
        for fn, a, b, whole in ((columns, x, w, True), (reread, narrow, square, False)):
            with self.subTest(fn.__name__):
                dot, *others = helion_sources(fn, a, b)
                self.assertEqual("[tile_r, :]" in dot, whole)
                self.assertEqual("torch.sum(" in dot, whole)
                self.assertEqual(not others, whole)

    def test_topk_needs_rows_that_tma_can_read(self):
        # torch.topk(acc, 4, -1) has no plan on scalar accumulators, so the
        # dot may hold whole rows only when TMA reads both operands. A BF16
        # row in1[tile_r, :] of 60 values has 120 bytes. A row of K = 500
        # has 1000.
        def linear(x, w):
            return F.linear(x, w).topk(4)

        def product(x, w):
            return (x @ w).topk(4)

        def columns(x, w):
            return (x.mT @ w).topk(4)

        def reread(x, w):
            return (F.linear(x, w) + x).topk(4)

        bf16 = torch.bfloat16
        for router, m, n, k, joint in (
            (linear, 2048, 60, 512, True),
            (product, 2048, 60, 512, False),
            (linear, 2048, 64, 500, False),
            (product, 256, 64, 500, False),
            # Large operands stored along K are first copied into aligned rows.
            (product, 2048, 64, 500, True),
            (linear, 8192, 256, 1500, True),
            # cp.async reads in0[tile_r, tile_x] of an even pitch.
            (columns, 260, 64, 512, True),
            (columns, 257, 64, 512, False),
            # The host does not copy x if the epilogue reads in0[tile_x, :] too.
            (reread, 8192, 64, 64, True),
            (reread, 8192, 60, 60, False),
        ):
            with self.subTest(router=router.__name__, m=m, n=n, k=k):
                x = cuda_tensor(*((k, m) if router is columns else (m, k)), dtype=bf16)
                rows_of_k = router in (linear, reread)
                w = cuda_tensor(*((n, k) if rows_of_k else (k, n)), dtype=bf16)
                if router is reread:
                    # TMA reads the rows of w, 128 bytes apart.
                    w = cuda_tensor(n, 64, dtype=bf16)[:, :k]
                (dot,) = (
                    source
                    for source in helion_sources(router, x, w)
                    if "torch.addmm(" in source
                )
                self.assertEqual("torch.topk(" in dot, joint)
                if not joint:
                    continue
                left = torch.empty(m, -(-k // 8) * 8, dtype=bf16)[:, :k]
                if router is columns:
                    left = torch.empty(k, m, dtype=bf16).mT
                right = torch.empty(k, n, dtype=bf16)
                if rows_of_k:
                    right = torch.empty(n, -(-k // 8) * 8, dtype=bf16)[:, :k].mT
                operands = (left, right)
                if "in0[tile_x, tile_r]" not in dot:
                    operands = (right, left)
                outputs = torch.empty(m, 4, dtype=bf16), torch.empty(m, 4).long()
                with gb300_target():
                    kernel = PyCodeCache.load(dot).kernel
                    bound = cpu_bind(kernel, (*operands, *outputs))
                    code = bound.to_code(bound.config_spec.default_config())
                self.assertIn("tcgen05_acc_pipeline", code)

    def test_topk_beside_a_matrix_of_ranks(self):
        # torch.topk(tmp0, 6, -1) has six columns. Helion traces the colon of
        # in1[tile_x, :] as eight, the next power of two:
        #     RuntimeError: The size of tensor a (6) must match the size of
        #     tensor b (u2) at non-singleton dimension 1
        def scale(x, m):
            v, i = x.topk(m.shape[1])
            return v * m, i

        def total(x, m):
            v, i = x.topk(m.shape[1])
            return (v * m).sum(-1), i

        def renormalize(x, m):
            v, i = x.topk(m.shape[1])
            return v / v.sum(-1, True), i

        x = cuda_tensor(4096, 64)
        for select in (scale, total, renormalize):
            for k in (4, 6, 8):
                with self.subTest(select=select.__name__, k=k):
                    (ranks, *rest) = helion_sources(select, x, cuda_tensor(4096, k))
                    self.assertIn("torch.topk(", ranks)
                    joint = k != 6 or select is renormalize
                    self.assertEqual(len(rest), not joint)
                    dims = [(4096, 64), (4096, k)] if "in1" in ranks else [(4096, 64)]
                    values = (4096,) if joint and select is total else (4096, k)
                    kernel = PyCodeCache.load(ranks).kernel
                    outputs = torch.empty(4096, k).long(), torch.empty(values)
                    cpu_bind(kernel, (*map(torch.empty, dims), *outputs))
        # Before the top-k every colon is symbolic, also where k covers the row.
        (source,) = helion_sources(
            lambda x: x.softmax(-1).topk(x.shape[1]), cuda_tensor(4096, 60)
        )
        self.assertIn("torch.topk(", source)

    def test_topk_after_rounding(self):
        def select(x):
            return *x.topk(3), *x.bfloat16().float().topk(3)

        sources = TestExplicitCasts.sources(select, cuda_tensor(64, 32))
        self.assertEqual(sum(s.count("torch.topk(") for s in sources), 2)
        self.assertIn(".to(torch.bfloat16)", "".join(sources))

    def test_topk_expanded_sum(self):
        def select(x):
            v, i = x.topk(3)
            return v, i, v.sum(-1, True).expand_as(x).sum(-1)

        sources = helion_sources(select, cuda_tensor(64, 32))
        self.assertEqual(sum(s.count("torch.sum(") for s in sources), 2)

    def test_topk_store_forms(self):
        def select(x, w):
            v, i = torch.mm(x, w, out_dtype=torch.float32).topk(4)
            return v.sum(-1, True) / v, i

        x, w = TestMatmulReduction.aligned_matrices(512, 64, 256)
        (source,) = helion_sources(select, x, w)
        self.assertIn("torch.addmm(", source)
        self.assertIn(" / ", source)

    def test_topk_load_precision(self):
        x = cuda_tensor(64, 32, dtype=torch.float16)
        (direct,) = helion_sources(lambda x: x.topk(3), x)
        self.assertNotIn(".to(torch.float32)", direct)
        (wide,) = helion_sources(lambda x: (x.float() + 1).topk(3), x)
        self.assertIn(".to(torch.float32)", wide)

    def test_topk_keys_exceed_warp_registers(self):
        def select(x):
            return x.topk(4)

        for dtype in (torch.float16, torch.float32):
            for n in (4096, 4097, 32 * 255):
                (source,) = helion_sources(select, cuda_tensor(16, n, dtype=dtype))
                self.assertIn("torch.topk(", source)
            code = helion_output_code(
                select, cuda_tensor(16, 32 * 255 + 1, dtype=dtype)
            )
            self.assertIn("aten.topk", code)

    def test_topk_unrolled_comparisons(self):
        # All rows fit the input register bound. At 4096 columns the
        # replicated 64-key merge fits with Int32 keys, but Int64 keys
        # expand it to 10752 comparison words. At k=128 even the Int32
        # network emits 8704. A wider input with a small prefix still fits.
        for n, k, dtype, direct in (
            (4096, 32, torch.float32, True),
            (4096, 50, torch.float32, False),
            (4096, 50, torch.bfloat16, True),
            (4096, 64, torch.float16, True),
            (4096, 128, torch.bfloat16, False),
            (4096, 512, torch.float32, False),
            (6384, 8, torch.float32, True),
        ):
            with self.subTest(n=n, k=k, dtype=dtype):
                code = helion_output_code(
                    functools.partial(torch.topk, k=k), cuda_tensor(256, n, dtype=dtype)
                )
                self.assertIn("torch.topk(" if direct else "aten.topk", code)

    def test_topk_direction(self):
        def both(x):
            return *x.topk(3), *x.topk(3, largest=False, sorted=False)

        sources = helion_sources(both, cuda_tensor(64, 32))
        self.assertEqual(sum(s.count("torch.topk(") for s in sources), 2)
        self.assertIn("largest=False", "".join(sources))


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

    def test_distinct_weight_views(self):
        def fn(x, w):
            return x @ w[:4096].t(), x @ w[4096:].t()

        x = cuda_tensor(2048, 4096, dtype=torch.bfloat16)
        w = cuda_tensor(8192, 4096, dtype=torch.bfloat16)
        (source,) = helion_sources(fn, x, w)
        self.assertIn("hl.tile([2048, 4096])", source)


class TestPaddedFactoryRdim(TestCase):
    @skipUnlessCuteAvailable("prefers_persistent_padded_reduction() is CuTe's")
    def test_a_broadcast_rdim_keeps_its_loop(self):
        # A sum or amax of a value broadcast over a padded rdim of 3000 that
        # no load indexes (x.expand(64, 3000)) loops over it
        # (HelionScheduling.rolls_factory_rdim()): one block of it is the form
        # of KNOWN_GAPS.md's reduction-over-a-broadcast-rdim.  A flipped rdim
        # of 3000, which the kernel loads along, stays one block.
        def broadcast(reduce):
            return lambda x: reduce(x.expand(64, 3000), -1)

        for reduce in (torch.sum, torch.amax):
            (source,) = helion_sources(
                broadcast(reduce), cuda_tensor(64, 1), split_reductions=False
            )
            self.assertIn("for tile_r in hl.tile(3000):", source)
            self.assertNotIn("rdim = ", source)
        (source,) = helion_sources(
            lambda x: x.flip(-1).sum(-1), cuda_tensor(64, 3000), split_reductions=False
        )
        self.assertIn("rdim = hl.zeros([tile_x, 3000]).size(1)", source)
        self.assertNotIn("for tile_r", source)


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
        # The operands the exact pad's reduction rounds (_computed_in_kernel()): x * 2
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
                self.assertEqual(_computed_in_kernel(node), computed)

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


# The code of a fused target selection, wherever it pays. On a GB300 it
# pays for these 4608 x 3584 x 768 products only past about 30000 columns
# (test_target_selection_pays_for_its_epilogue).
FUSED_SELECTION = staticmethod(lambda *args, **kwargs: True)


@skipUnlessBackends(["cute"])
class TestMatmulReduction(TestCase):
    @staticmethod
    def matrices(m=4096, n=1024, k=512, dtype=torch.bfloat16):
        return cuda_tensor(m, k, dtype=dtype), cuda_tensor(k, n, dtype=dtype)

    @config.patch(shape_padding=True, force_shape_pad=True)
    def test_row_sum_with_padded_matrix_rows(self):
        def fn(a, b):
            y = a @ b
            return y.relu(), y.sum(-1)

        def sliced(a, b):
            y = a @ b
            return y.relu(), y[:, ::2].sum(-1)

        a, b = self.matrices(2418, 4112, 512)
        for f, expected in ((fn, True), (sliced, False)):
            with self.subTest(fn=f.__name__):
                code = helion_output_code(f, a, b, autotune_effort="full")
                self.assertEqual("[tile_y, tile_x.id] = torch.sum(" in code, expected)

    @staticmethod
    def aligned_matrices(m, n, k):
        a = cuda_tensor(m, k, dtype=torch.bfloat16)
        b = cuda_tensor(n, k, dtype=torch.bfloat16)
        return a, b.mT

    def test_matmul_group_sum(self):
        def center(a, b, weight):
            v = (a @ b).float().unflatten(1, (-1, 128))
            return ((v - v.mean(-1, keepdim=True)) * weight).bfloat16()

        def mix(a, b, weight, c, s):
            v = (a @ b).float().unflatten(1, (-1, 128))
            u = (v - v.mean(-1, keepdim=True)) * weight
            even, odd = u[..., ::2], u[..., 1::2]
            p = even * c - odd * s
            q = odd * c + even * s
            return torch.stack((p, q), -1).bfloat16()

        args = (*self.aligned_matrices(4096, 2048, 512), cuda_tensor(128))
        (body,) = helion_sources(center, *args)
        self.assertEqual(body.count("torch.addmm("), 1)
        self.assertEqual(body.count("torch.sum("), 1)
        # Only the result is cast. The mean reads the FP32 accumulator.
        self.assertEqual(body.count(".to(torch.bfloat16)"), 1, body)
        # The epilogue copies the rows of c and s that a tile reads to
        # shared memory while the K loop runs, even for this short K.
        c = cuda_tensor(4096, 1, 64)
        s = cuda_tensor(4096, 1, 64)
        (body,) = helion_sources(mix, *args, c, s)
        self.assertEqual(body.count("torch.addmm("), 2)
        self.assertEqual(body.count("torch.sum("), 2)
        self.assertNotIn("extra_mask=", body)

    def test_matmul_group_cast(self):
        def fn(a):
            x = (a @ a.mT).float().unflatten(1, (-1, 128))
            y = (x - x.mean(-1, keepdim=True) + 1.00390625).bfloat16()
            return y.as_strided((2048, 2048), (2048, 1)).float() - 1

        # as_strided gives the cast its own buffer, read back by the
        # subtraction. This cast of the program rounds, the product's own
        # dtype does not.
        a = cuda_tensor(2048, 512, dtype=torch.bfloat16)
        (body,) = TestExplicitCasts.sources(fn, a)
        self.assertIn("torch.sum(", body)
        self.assertEqual(body.count(".to(torch.bfloat16)"), 1, body)
        self.assertRegex(
            body, r"(tmp\d+) = tmp\d+\.to\(torch\.bfloat16\)\n\s+tmp\d+ = \1\.to"
        )

    def test_matmul_group_variance(self):
        def normalize(a, b):
            x = (a @ b).float().unflatten(1, (-1, 128))
            var, mean = torch.var_mean(x, -1, correction=0, keepdim=True)
            return ((x - mean) * torch.rsqrt(var + 1e-5)).bfloat16()

        (body,) = helion_sources(normalize, *self.aligned_matrices(4096, 2048, 512))
        self.assertIn("torch.addmm(", body)
        # The mean, the mean where that sum overflows, and the deviations.
        self.assertEqual(body.count("torch.sum("), 3)
        self.assertIn("torch.where(", body)
        self.assertIn("torch.rsqrt(", body)

    def test_matmul_group_statistics(self):
        def normalize(a, b):
            x = (a @ b).float().unflatten(1, (-1, 128))
            bias = x.mean(-1, keepdim=True)
            return ((x - bias) / x.abs().amax(-1, keepdim=True)).bfloat16()

        args = self.aligned_matrices(4096, 2048, 512)
        (body,) = helion_sources(normalize, *args)
        self.assertEqual(body.count("torch.sum("), 1)
        self.assertEqual(body.count("torch.amax("), 1)

    def test_narrow_groups_reload_left_operand(self):
        def center(a, b):
            x = (a @ b).float().unflatten(1, (-1, 32))
            return (x - x.mean(-1, keepdim=True)).bfloat16()

        self.assertGreater(
            len(helion_sources(center, *self.aligned_matrices(6144, 3072, 1536))), 1
        )

    def test_matmul_group_grid(self):
        def scale(a, b, weight):
            x = (a @ b).float().unflatten(1, (-1, 128))
            x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)
            return (x * weight.float()).bfloat16()

        weight = cuda_tensor(128, dtype=torch.bfloat16)
        # A GB300 runs 76 CTA pairs at a time. Tiles of two groups are
        # 256x256: 19 * 4 = 76 of them hold 4864 rows.
        (body,) = helion_sources(
            scale, *self.aligned_matrices(4864, 1024, 4096), weight
        )
        self.assertIn("torch.addmm(", body)
        self.assertIn("torch.sum(", body)
        # 5248 rows need 84, whose second wave is almost empty. The dot
        # alone transposes and runs 148 tiles of 256x144, two waves of 0.7
        # times the work. In one process its two kernels took 29.4 us and
        # the joined one 34.3.
        sources = helion_sources(
            scale, *self.aligned_matrices(5248, 1024, 4096), weight
        )
        self.assertEqual(len(sources), 2)
        self.assertNotIn("torch.sum(", sources[0])
        # Thirteen groups cannot pair up. A tile of 256x128 loads A for half
        # as many columns: 43.3 us in two kernels, 47.9 in one.
        sources = helion_sources(
            scale, *self.aligned_matrices(4608, 1664, 4096), weight
        )
        self.assertEqual(len(sources), 2)

    def test_matmul_group_long_epilogue(self):
        def scale(a, b):
            x = (a @ b).float().unflatten(1, (-1, 128))
            return (x * torch.rsqrt(x.square().mean(-1, keepdim=True))).bfloat16()

        def softmax(a, b):
            x = (a @ b).float().unflatten(1, (-1, 128))
            return x.softmax(-1).bfloat16()

        # Softmax computes exp twice per element, for longer than the K loop
        # of a tile runs. A separate loop does that with thousands of threads
        # per SM instead of 128: 13.4 us in two kernels, 15.1 in one.
        for fn, kernels in ((scale, 1), (softmax, 2)):
            with self.subTest(fn=fn.__name__):
                sources = helion_sources(fn, *self.aligned_matrices(3712, 2304, 512))
                self.assertEqual(len(sources), kernels)

    def test_matmul_group_rows(self):
        def rotate(a, b, c, s):
            x = (a @ b).float().unflatten(1, (-1, 2 * c.shape[1]))
            x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)
            even, odd = x[..., ::2], x[..., 1::2]
            c, s = c[:, None].float(), s[:, None].float()
            return torch.stack((even * c - odd * s, even * s + odd * c), -1).bfloat16()

        def rows(m, n, dtype):
            return (cuda_tensor(m, n, dtype=dtype) for _ in range(2))

        # 128 rows of 128 BF16 columns of c and s take 64 KB beside the A/B
        # ring. FP32 columns take 128 and are loaded in parts, the last ones
        # after each K loop: 137 us in two kernels, 151 in one.
        args = self.aligned_matrices(10752, 2816, 3712)
        for dtype, kernels in ((torch.bfloat16, 1), (torch.float32, 2)):
            with self.subTest(dtype=dtype):
                sources = helion_sources(rotate, *args, *rows(10752, 128, dtype))
                self.assertEqual(len(sources), kernels)
        # A 256x256 tile reads the rows once for two groups of 128 columns. A
        # loop over the stored product reads them for each of the twelve
        # groups: 20.1 us in two kernels, 16.9 in one.
        args = self.aligned_matrices(3840, 1536, 1280)
        sources = helion_sources(rotate, *args, *rows(3840, 64, torch.float32))
        self.assertEqual(len(sources), 1)

    def test_matmul_group_reduction_support(self):
        def softmax(a, b):
            x = (a @ b).float().unflatten(1, (-1, 128))
            return x.softmax(-1).bfloat16()

        def index(a, b):
            x = (a @ b).float().unflatten(1, (-1, 32))
            j = x.argmax(-1)
            return (x + j[..., None]).bfloat16(), j

        args = self.aligned_matrices(4864, 2048, 2048)
        (body,) = helion_sources(softmax, *args)
        self.assertEqual(body.count("torch.amax("), 1)
        self.assertEqual(body.count("torch.sum("), 1)
        # A reduction that needs both a value and a tie-breaking
        # index cannot use the register reduction for a single value.
        self.assertGreater(len(helion_sources(index, *args)), 1)

    def test_matmul_group_crossing(self):
        def f(a, b):
            x = (a @ b).float().unflatten(1, (-1, 128))
            return (x - x.mean(-1).roll(1, -1)[..., None]).bfloat16()

        # The previous group's mean cannot be computed from the current
        # accumulator. In particular group zero reads the last group.
        self.assertGreater(
            len(helion_sources(f, *self.aligned_matrices(4096, 2048, 512))), 1
        )

    def test_matmul_mixed_sums(self):
        def fn(a, b, x):
            y = (a @ b).float()
            z = y * x
            return y * 2, y.sum(1, True), z.sum(1), y.sum(0), z.sum(0)

        a, b = self.matrices(16384, 768, 768)
        x = cuda_tensor(16384, 768, dtype=torch.float32)
        for w in (b, b.T.contiguous().T):
            with self.subTest(stride=w.stride()):
                code = helion_output_code(fn, a, w, x, autotune_effort="full")
                self.assertEqual(code.count("@helion.kernel("), 3)
                self.assertNotIn("acc.to(", code)
                self.assertEqual(code.count("[tile_y, tile_x.id] = torch.sum("), 2)
                self.assertEqual(
                    code.count("tile_y.begin // 128 + hl.arange(0, parts)"), 2
                )
                self.assertIn("return ws0, ws1, ws2, ws3", code)
                self.assertEqual(code.count("torch.sum("), 8)
                self.assertNotIn("torch.float64", code)
                self.assertRegex(code, r"buf\d+ = empty_strided_cuda\(\(16384, 1\)")
                self.assertRegex(
                    code,
                    r"buf\d+_partials, buf\d+_partials, buf\d+_partials, buf\d+_partials = helion_",
                )

    def test_mixed_sums_before_matrix_store(self):
        def sums_first(a, b, x):
            y = (a @ b).float()
            z = y * x
            return z.sum(0), y.sum(0), z.sum(1), y.sum(1, True), y * 2

        def interleaved(a, b, x):
            y = (a @ b).float()
            z = x * y
            return y.sum(1), z.sum(0), y * 2, z.sum(1), y.sum(0)

        a, b = self.matrices(16384, 768, 768)
        x = cuda_tensor(16384, 768, dtype=torch.float32)
        for fn in (sums_first, interleaved):
            code = helion_output_code(fn, a, b, x, autotune_effort="full")
            self.assertIn("return ws0, ws1, ws2, ws3", code)
            self.assertNotIn("acc.to(", code)

    def test_square_mixed_sums(self):
        def fn(a, b):
            y = (a @ b).float()
            return y.sum(1), y.sum(0)

        # Only the indexing distinguishes the two axes for a square product.
        code = helion_output_code(
            fn, *self.matrices(4096, 4096, 512, dtype=torch.float16)
        )
        self.assertEqual(code.count("@helion.kernel("), 3)
        self.assertEqual(code.count("[tile_y, tile_x.id] = torch.sum("), 1)
        self.assertEqual(code.count("tile_y.begin // 128 + hl.arange(0, parts)"), 1)
        self.assertNotIn("acc.to(", code)
        self.assertIn("return ws0, ws1", code)
        self.assertNotIn("out0[tile_y, tile_x]", code)

    def test_matmul_mixed_sums_aux_without_store(self):
        def fn(a, b, x):
            y = (a @ b).float()
            return ((y + x) * 3).sum(1), y.sum(0)

        a, b = self.matrices(16384, 768, 768)
        x = cuda_tensor(16384, 768, dtype=torch.float32)
        code = helion_output_code(fn, a, b, x)
        self.assertNotIn("return ws0, ws1", code)
        self.assertIn("torch.addmm(", code)

    def test_matmul_mixed_sums_preserve_fallbacks(self):
        def other(a, b, x):
            return (a @ b), x.sum(1), x.sum(0)

        def visible(a, b, x):
            y = (a @ b).float()
            return y, y.sum(1), y.sum(0)

        def after_sum(a, b, x):
            y = (a @ b).float()
            return (y - y.sum(1, True)).sum(0), y.sum(1)

        def transposed_aux(a, b, x):
            y = (a @ b).float()
            return y.sum(1), (y * x).sum(0)

        def product(a, b, x):
            y = (a @ b).float()
            return y.sum(1), y.sum(0), y.prod(0)

        a, b = self.matrices(16384, 768, 768)
        x = cuda_tensor(768, 16384, dtype=torch.float32).T
        for fn in (other, visible, after_sum, transposed_aux, product):
            with self.subTest(fn=fn):
                src = helion_output_code(fn, a, b, x)
                base = helion_output_code(fn, a, b, x, _post_fusion_custom_pass=None)
                # Only the AOT invocation number may differ.
                self.assertEqual(src.partition("\n")[2], base.partition("\n")[2])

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
            (128, 32, 4096, lambda a, b: (a @ b).sum(1)),
            (256, 128, 1024, lambda a, b: (a @ b).sum(1)),
            (128, 256, 1024, lambda a, b: (a @ b).sum(0)),
            (256, 192, 512, lambda a, b: (a @ b).sum(1)),
        ):
            with self.subTest(m=m, n=n, k=k):
                sources = helion_sources(fn, *self.matrices(m, n, k))
                self.assertGreaterEqual(len(sources), 2)
                self.assertNotIn("torch.sum(", sources[0])

    def test_sum_keeps_the_grid_of_its_product(self):
        def rows(a, b):
            return (a @ b).sum(1)

        def columns(a, b):
            return (a @ b).sum(0)

        # Both kernels of the first three shapes would run the same tiles,
        # even though those leave some SMs idle. The product alone could
        # use 256 x 192 tiles for the fourth and fifth shape, which saves
        # more than a read of the product only for the longer K, and two
        # slices of K for the sixth. A sum over rows that needs two kernels
        # of its own can also give up the wider choice of tiles.
        for m, n, k, fn, fused in (
            (2048, 1024, 1024, rows, True),
            (2048, 512, 4096, rows, True),
            (2048, 2048, 2048, columns, True),
            (1280, 2048, 1024, rows, True),
            (1536, 2048, 2048, rows, False),
            (512, 1024, 4096, rows, False),
            (1536, 2048, 1024, columns, True),
        ):
            with self.subTest(m=m, n=n, k=k):
                dot = helion_sources(fn, *self.matrices(m, n, k))[0]
                self.assertEqual("return ws" in dot, fused)

    def test_whole_row_sum_on_pairs(self):
        def rows(a, b):
            return (a @ b).sum(1)

        # A CTA pair can hold 256 columns and share both inputs. With 192
        # columns each CTA would load all of b[tile_r, :] on its own.
        for m, n, k, kernels in ((256, 256, 512, 1), (4096, 192, 2048, 2)):
            with self.subTest(m=m, n=n, k=k):
                sources = helion_sources(rows, *self.matrices(m, n, k))
                self.assertEqual(len(sources), kernels)

    def test_whole_row_sum_on_single_ctas(self):
        # Without a CTA pair for its width, a tile of whole rows
        #     for tile_x in hl.tile(8192):
        #         acc = torch.addmm(acc, in0[tile_x, tile_r], in1[tile_r, :])
        #         out0[tile_x, :] = acc.to(torch.bfloat16)
        #         out1[tile_x] = torch.sum(acc.to(torch.bfloat16).float(), -1)
        # stores 96 columns in three strips and 200 or 208 in thirteen. The
        # rows of a [K, 208] weight also lie on 32-byte atoms in shared
        # memory, which a long K loop reads slowly. The reads of x hide that
        # behind 80 columns.
        def returned(x, w):
            y = x @ w
            return y, y.float().sum(1)

        def total(x, w):
            return (x @ w).float().sum(1)

        for fn, m, n, k, whole in (
            (returned, 8192, 96, 512, True),
            (returned, 3712, 96, 1024, True),
            (returned, 4096, 80, 256, True),
            (returned, 4096, 224, 256, False),
            (returned, 8192, 208, 512, False),
            (returned, 4096, 200, 64, False),
            (total, 4096, 200, 64, True),
            (total, 16384, 208, 2048, False),
            (total, 16384, 80, 2048, True),
        ):
            with self.subTest(fn=fn.__name__, m=m, n=n, k=k):
                dot, *_ = helion_sources(fn, *self.matrices(m, n, k))
                self.assertEqual("[tile_r, :]" in dot, whole)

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
            return y, y.sum(2), y.sum(1)

        def batch(a, b):
            y = torch.bmm(a, b)
            return y.sum(2), y.relu().sum(0)

        a = cuda_tensor(1, 128, 64, dtype=torch.bfloat16)
        b = cuda_tensor(1, 128, 64, dtype=torch.bfloat16).mT
        for fn, args in (
            (bmm, (a, b)),
            (batch, (a, b)),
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

    def test_matmul_online_reduction(self):
        def pair(a, b):
            y = (a @ b).float()
            peak = y.amax(-1, True)
            return peak, (y - peak).exp().sum(-1, True)

        def log(a, b):
            peak, total = pair(a, b)
            return peak + total.log()

        a, b = self.matrices(4608, 3584, 768)
        for transposed in (False, True):
            right = b.T.contiguous().T if transposed else b
            for fn in (pair, log):
                with self.subTest(fn=fn, transposed=transposed):
                    dot, fold = helion_sources(fn, a, right)
                    self.assertIn("acc.to(torch.bfloat16)", dot)
                    self.assertNotIn("out0[", dot)
                    self.assertIn("ws0[tile_y, tile_x.id]", dot)
                    self.assertIn("ws1[tile_y, tile_x.id]", dot)
                    self.assertIn("in0[tile_x, :]", fold)
                    self.assertIn("in1[tile_x, :]", fold)
                    for source in (dot, fold):
                        self.assertEqual(source.count("torch.amax("), 1)
                        self.assertEqual(source.count("torch.exp("), 1)
                        self.assertEqual(source.count("torch.sum("), 1)
                    self.assertIn('float("-inf")', fold)
                    self.assertIn('float("nan")', fold)
                    self.assertEqual("torch.log(" in fold, fn is log)
                    self.assertEqual("out1[" in fold, fn is pair)

    def test_fold_reads_a_temporary_beside_its_output(self):
        # Only the fold reads the cumsum, whose buffer has the output's
        # size. Reusing it left the fold multiplying by a new buffer.
        def fn(a, b, u):
            y = a @ b
            return y, u.cumsum(0) * y.float().logsumexp(-1)

        a, b = self.matrices(8192, 2048, 1024)
        u = cuda_tensor(8192, dtype=torch.float32)
        code = helion_output_code(fn, a, b, u)
        fold = SOURCE_RE.findall(code)[-1]
        self.assertNotIn("in_out0", fold)
        self.assertRegex(code, r"_1\(buf\d_partials_0, buf\d_partials_1, buf0, buf4\)")

    def test_partials_beside_an_output_of_their_own(self):
        # Nothing reads the cumsum after the product. Written over it, the
        # product lost tcgen05, and beside column partials no default config
        # was left.
        def columns(a, b, x):
            y = a @ b + x.cumsum(0)
            return y, y.sum(0)

        def rows(a, b, x):
            y = a @ b + x.cumsum(0)
            return y, y.sum(1)

        a, b = self.matrices()
        h = cuda_tensor(4096, 1024, dtype=a.dtype)
        # Fake tensors share one storage. The output needs its own.
        args = tuple(torch.empty(t.shape, dtype=t.dtype) for t in (a, b, h, h))
        for fn in (columns, rows):
            with self.subTest(fn=fn.__name__):
                dot, _ = helion_sources(fn, a, b, h)
                self.assertIn("return ws", dot)
                self.assertNotIn("in_out0", dot)
                with (
                    gb300_target(),
                    patch_cute_mma_support(default_cute_mma_support()),
                ):
                    bound = cpu_bind(PyCodeCache.load(dot).kernel, args)
                    code = bound.to_code(bound.config_spec.default_config())
                self.assertIn("tcgen05", code)
        # A product without partials still reuses it.
        (dot,) = helion_sources(lambda a, b, x: a @ b + x.cumsum(0), a, b, h)
        self.assertIn("in_out0[tile_y, tile_x] =", dot)

    def test_matmul_online_partial_row_store_cost(self):
        def fn(a, b, target):
            y = a @ b
            x = y.float()
            return y, torch.logsumexp(x, -1) - x.gather(1, target[:, None])[:, 0]

        # Two 16-column tiles store ws[row, tile_x.id] with stride two.
        # One 32-column tile stores contiguous partials instead.
        for n, pitch in ((24, 18), (24, 64), (32, 18)):
            with self.subTest(n=n, pitch=pitch):
                code = helion_output_code(
                    fn,
                    cuda_tensor(14208, pitch, dtype=torch.bfloat16)[:, :18],
                    cuda_tensor(n, pitch, dtype=torch.bfloat16)[:, :18].T,
                    cuda_tensor(14208, dtype=torch.int64),
                    assert_indirect_indexing=False,
                    shape_padding=False,
                    force_shape_pad=False,
                )
                self.assertIn("torch.addmm(", code)
                self.assertEqual("return ws0, ws1" in code, n == 32)

    def test_matmul_online_keeps_logsumexp_guard(self):
        def guarded(a, b):
            return torch.logsumexp((a @ b).float(), -1, keepdim=True)

        def explicit(a, b):
            y = a @ b
            x = y.float()
            m = x.amax(1, True)
            g = torch.where(m.isinf(), 0.0, m)
            return y, (x - g).exp().sum(-1).log() + g[:, 0]

        for fn in (guarded, explicit):
            dot, fold = helion_sources(fn, *self.matrices(4608, 3584, 768))
            self.assertEqual("out0[tile_y, tile_x]" in dot, fn is explicit)
            self.assertIn("torch.amax(", dot)
            self.assertIn("return ws0, ws1", dot)
            self.assertIn('float("inf")', fold)
            self.assertIn('float("-inf")', fold)
            self.assertIn("torch.where(", fold)
            self.assertIn("torch.log(", fold)

    def test_online_normalize_needs_matrix(self):
        def fn(a, b):
            return torch.softmax((a @ b).float(), -1)

        dot, normalize = helion_sources(fn, *self.matrices(4608, 3584, 768))
        self.assertNotIn("return ws0, ws1", dot)
        self.assertIn("torch.exp(", normalize)

    @patch.object(HelionChoices, "softmax_epilogue_pays", FUSED_SELECTION)
    def test_online_row_gather(self):
        def loss(a, b, i):
            y = (a @ b).float()
            peak = y.amax(1, True)
            lse = peak + (y - peak).exp().sum(1, True).log()
            return lse - y.gather(1, i)

        a, b = self.matrices(4608, 3584, 768)
        i = cuda_tensor(4608, 1, dtype=torch.int64)
        code = helion_output_code(loss, a, b, i, assert_indirect_indexing=False)
        self.assertIn("torch.ops.aten._assert_async.msg(", code)
        self.assertIn("torch.any(", code)
        self.assertIn("gather index out of bounds", code)
        self.assertIn("return ws0, ws1, ws2", code)
        self.assertNotIn("empty_strided_cuda((4608, 3584)", code)
        self.assertGreaterEqual(code.count("torch.amax("), 2)
        self.assertNotIn("_gather_", code)
        self.assertNotIn("torch.remainder(", code)

        def along(a, b, i):
            y = (a @ b).float()
            peak = y.amax(1, True)
            lse = peak + (y - peak).exp().sum(1, True).log()
            return lse - torch.take_along_dim(y, i, dim=1)

        code = helion_output_code(along, a, b, i, assert_indirect_indexing=False)
        self.assertRegex(code, r"torch\.remainder\(tmp\d+, 3584\)")
        self.assertIn("gather index out of bounds", code)

        def returned(a, b, i):
            y = a @ b
            return y, torch.logsumexp(y.float(), 1), y.float().gather(1, i)

        for fn, targets in (
            (returned, i),
            (loss, cuda_tensor(4608, 2, dtype=torch.int64)),
        ):
            code = helion_output_code(fn, a, b, targets, assert_indirect_indexing=False)
            self.assertNotIn("gather index out of bounds", code)
            self.assertIn("_gather_", code)

    @patch.object(HelionChoices, "softmax_epilogue_pays", FUSED_SELECTION)
    def test_online_row_gather_stores_computed_index(self):
        def loss(a, b, i):
            y = (a @ b).float()
            safe = torch.where(i != -100, i, 0)
            return y.logsumexp(1) - y.gather(1, safe[:, None]).squeeze(1)

        # The bounds check already evaluates the index. Reading it back
        # keeps INT64 math out of the epilogue, which would otherwise
        # accumulate scalar products instead of using the tensor cores.
        a, b = self.matrices(4608, 3584, 768)
        i = cuda_tensor(4608, dtype=torch.int64)
        check, dot, _ = helion_sources(loss, a, b, i, assert_indirect_indexing=False)
        self.assertIn("torch.any(", check)
        self.assertRegex(check, r"out0\[.*\] = tmp\d+")
        self.assertIn(" != ", check)
        self.assertIn("return ws0, ws1, ws2", dot)
        self.assertRegex(dot, r"tmp\d+ = in2\[tile_y\]")
        self.assertNotIn(" != ", dot)

    @patch.object(HelionChoices, "softmax_epilogue_pays", FUSED_SELECTION)
    def test_online_row_gather_keeps_single_read(self):
        def loss(a, b, i):
            y = (a @ b).float()
            return torch.logsumexp(y, 1, True) - y.gather(1, i)

        # Removing either the per-element work or the partials traffic
        # would replace the indexed load with a maximum over all columns.
        a, b = self.matrices(3072, 4096, 512)
        i = cuda_tensor(3072, 1, dtype=torch.int64)
        code = helion_output_code(loss, a, b, i, assert_indirect_indexing=False)
        self.assertIn("_gather_", code)
        self.assertNotIn("gather index out of bounds", code)
        self.assertNotIn("return ws0, ws1, ws2", code)

        code = helion_output_code(loss, a, b, i, assert_indirect_indexing=True)
        self.assertIn("gather index out of bounds", code)
        self.assertIn("return ws0, ws1, ws2", code)

    @patch.object(HelionChoices, "softmax_epilogue_pays", FUSED_SELECTION)
    def test_online_row_gather_through_transpose(self):
        def loss(a, b, i):
            y = (a @ b).float()
            return torch.logsumexp(y, 1, True) - y.T.gather(0, i.T).T

        a, b = self.matrices(4608, 3584, 768)
        i = cuda_tensor(4608, 1, dtype=torch.int64)
        code = helion_output_code(loss, a, b, i, assert_indirect_indexing=False)
        self.assertIn("gather index out of bounds", code)
        self.assertIn("return ws0, ws1, ws2", code)
        self.assertNotIn("_gather_", code)

        def columns(a, b, i):
            y = (a @ b).float()
            return torch.logsumexp(y, 1, True), y.T.gather(1, i)

        code = helion_output_code(
            columns,
            a,
            b,
            cuda_tensor(3584, 1, dtype=torch.int64),
            assert_indirect_indexing=False,
        )
        self.assertIn("_gather_", code)

    def test_matmul_online_fold_nan_checks(self):
        def fn(a, b, bias):
            y = a @ b
            return y, torch.logsumexp(y.float(), -1) + bias.reshape(-1)

        # The fold reads 64 values per row from a flat span that also
        # covers the padding after each row except the last.
        bias = cuda_tensor(72, 65)[:, :64]
        code = helion_output_code(
            fn, *self.matrices(4608, 3584, 768), bias, nan_asserts=True
        )
        span = "reinterpret_tensor(arg2_1, (4679, ), (1, ), 0)"
        self.assertIn(f"_partials_1, {span}", code)
        checks = code.split(span, 1)[1]
        for check in ("isnan", "isinf"):
            self.assertIn(f"assert not arg2_1.{check}()", checks)
            self.assertNotIn(f"assert not {span}.{check}()", checks)
            self.assertIn(f"_partials_0.{check}()", checks)
            self.assertIn(f"_partials_1.{check}()", checks)

    def test_matmul_online_fold_input_lifetime(self):
        def fn(a, b, target):
            y = a @ b
            x = y.float()
            return y, torch.logsumexp(x, -1, True) - x.gather(1, target[:, None])

        code = helion_output_code(
            fn,
            *self.matrices(4608, 3584, 768),
            cuda_tensor(4608, dtype=torch.int64),
            assert_indirect_indexing=False,
        )
        self.assertIn("return ws0, ws1", code)
        self.assertLess(code.index("_partials_1, arg2_1,"), code.index("del arg2_1"))

    @patch.object(HelionChoices, "softmax_epilogue_pays", FUSED_SELECTION)
    def test_online_row_gather_needs_dense_loads(self):
        def loss(a, b, i):
            y = (a @ b).float()
            return torch.logsumexp(y, 1, True) - y.gather(1, i)

        a, b = self.matrices(4608, 3584, 768)
        i = cuda_tensor(4608, 1, dtype=torch.int64)
        for fn, x, w, t in (
            (lambda x, w, t: loss(x.expand(4608, -1), w, t), a[:1], b, i),
            (loss, cuda_tensor(a.numel() + 1, dtype=a.dtype)[1:].view_as(a), b, i),
            (loss, a, b[:, :1].expand_as(b), i),
            (loss, a, cuda_tensor(768, 3592, dtype=b.dtype)[:, :3584], i),
            (
                lambda x, w, t: loss(x[1:], w, t),
                cuda_tensor(4609, 768, dtype=a.dtype),
                b,
                i,
            ),
            (loss, a, b, cuda_tensor(9216, 1, dtype=i.dtype)[::2]),
            (lambda x, w, t: loss(x + 1, w, t), a, b, i),
        ):
            code = helion_output_code(fn, x, w, t, assert_indirect_indexing=False)
            self.assertIn("_gather_", code)
            self.assertNotIn("gather index out of bounds", code)

        code = helion_output_code(
            loss, a, b.T.contiguous().T, i, assert_indirect_indexing=False
        )
        self.assertIn("return ws0, ws1, ws2", code)

    def test_softmax_statistics_of_a_sequence(self):
        def fn(x, w):
            return torch.logsumexp(F.linear(x, w).float(), -1)

        # A layer over [B, S, K] writes the same rows as one over [B*S, K].
        w = cuda_tensor(3584, 768, dtype=torch.bfloat16)
        x = cuda_tensor(8, 576, 768, dtype=torch.bfloat16)
        rows = cuda_tensor(4608, 768, dtype=torch.bfloat16)
        dot, fold = helion_sources(fn, rows, w)
        self.assertIn("return ws0, ws1", dot)
        self.assertEqual(helion_sources(fn, x, w), [dot, fold])
        # Private rows of 3581 columns have a pitch of 3584.
        dot, _ = helion_sources(fn, rows, w[:3581])
        self.assertIn("return ws0, ws1", dot)

    def test_softmax_statistics_beside_stored_logits(self):
        def returned(x, w, i):
            y = F.linear(x, w)
            return y, F.cross_entropy(y.float(), i)

        def weighted(x, w, i, c):
            return F.cross_entropy(F.linear(x, w).float(), i, weight=c)

        x = cuda_tensor(4608, 768, dtype=torch.bfloat16)
        w = cuda_tensor(3584, 768, dtype=torch.bfloat16)
        i = cuda_tensor(4608, dtype=torch.int64)
        c = cuda_tensor(3584, dtype=torch.float32)
        for fn, args in ((returned, (x, w, i)), (weighted, (x, w, i, c))):
            with self.subTest(fn=fn.__name__):
                dot, fold, loss = helion_sources(
                    fn, *args, assert_indirect_indexing=False
                )
                self.assertIn("out0[tile_y, tile_x] = tmp", dot)
                self.assertIn("return ws0, ws1", dot)
                self.assertIn("torch.exp(", fold)
                # The loss reads one logit per row.
                self.assertNotIn("torch.exp(", loss)
                self.assertRegex(loss, r"in\d+\[tmp\d+ \+ 3584\*hl\.arange\(rdim\)\]")
        # Returned rows of 3581 logits have 7162 bytes. No bulk copy stores
        # them, and with partials every thread writes single logits.
        dot, softmax, _ = helion_sources(
            returned, x, w[:3581], i, assert_indirect_indexing=False
        )
        self.assertNotIn("ws0", dot)
        self.assertIn("torch.exp(", softmax)

    def test_softmax_statistics_of_few_long_rows(self):
        def logsumexp(y):
            return torch.logsumexp(y.float(), -1)

        def probabilities(y):
            return torch.softmax(y.float(), -1)

        def product(fn, m, n):
            x = cuda_tensor(m, 1024, dtype=torch.bfloat16)
            w = cuda_tensor(n, 1024, dtype=torch.bfloat16)
            return helion_sources(lambda x, w: fn(F.linear(x, w)), x, w)

        # Inductor splits 256 rows of 128256 scores into 768 of 42752. The
        # tiles of the dot are chunks, too.
        dot, fold = product(logsumexp, 256, 128256)
        self.assertIn("return ws0, ws1", dot)
        self.assertIn("hl.tile(256)", fold)
        # The division needs the scores again. A single row leaves most of
        # each tile empty. Both keep the split.
        for fn, m, chunks in ((probabilities, 256, 768), (logsumexp, 1, 16)):
            code = "".join(product(fn, m, 128256))
            self.assertNotIn("ws0", code)
            self.assertIn(f"hl.tile({chunks})", code)

    def test_target_selection_pays_for_its_epilogue(self):
        def loss(a, w, ids):
            s = torch.mm(a, w).float()
            peak = s.amax(-1, True)
            lse = peak + (s - peak).exp().sum(-1, True).log()
            return lse - s.gather(-1, ids[:, None])

        # The epilogue computes the softmax terms after each K loop of 320,
        # where three waves of tiles hide little of it: 16.1 + 2.1 us fused
        # against 10.0 + 6.0 us apart on a GB300. Over 50257 columns the
        # next tiles hide it and the fusion wins.
        # A gather of its own that checks its indices does not compile at all
        # ("Unsupported: check_bounds").
        for m, n, k, checked, fused in (
            (3072, 4352, 320, False, False),
            (3072, 4352, 320, True, True),
            (2048, 50257, 768, False, True),
        ):
            with self.subTest(shape=(m, n, k), checked=checked):
                a = cuda_tensor(m, k, dtype=torch.bfloat16)
                w = cuda_tensor(k, n, dtype=torch.bfloat16)
                ids = cuda_tensor(m, dtype=torch.int64)
                sources = helion_sources(
                    loss, a, w, ids, assert_indirect_indexing=checked
                )
                self.assertEqual(any("ws0[" in s for s in sources), fused)

    @patch.object(HelionChoices, "softmax_epilogue_pays", FUSED_SELECTION)
    def test_cross_entropy_selects_targets_in_the_matmul(self):
        def shifted(x, w, i):
            y = F.linear(x, w).float()
            i = F.pad(i, (0, 1), value=-100)[..., 1:].contiguous()
            return F.cross_entropy(y.view(-1, y.size(-1)), i.view(-1))

        def each(x, w, i):
            y = torch.log_softmax(F.linear(x, w).float(), -1)
            return y.gather(-1, i[..., None])

        def loss(x, w, i, **options):
            return F.cross_entropy(F.linear(x, w).float(), i, **options)

        w = cuda_tensor(3584, 768, dtype=torch.bfloat16)
        x = cuda_tensor(4608, 768, dtype=torch.bfloat16)
        i = cuda_tensor(4608, dtype=torch.int64)
        batch = cuda_tensor(8, 576, 768, dtype=torch.bfloat16)
        targets = cuda_tensor(8, 576, dtype=torch.int64)
        for name, fn, *args in (
            ("mean", functools.partial(loss, reduction="mean"), x, i),
            ("none", functools.partial(loss, reduction="none"), x, i),
            ("ignored", functools.partial(loss, ignore_index=0), x, i),
            ("shifted", shifted, batch, targets),
            ("each", each, batch, targets),
        ):
            with self.subTest(name):
                code = helion_output_code(
                    fn, args[0], w, args[1], assert_indirect_indexing=False
                )
                self.assertIn("gather index out of bounds", code)
                self.assertNotRegex(code, r"empty_strided_cuda\(\(\d+, 3584\)")
                (dot,) = (
                    source
                    for source in re.findall(r'(?s)_source = """(.*?)\n"""', code)
                    if "torch.addmm(" in source
                )
                self.assertIn("return ws0, ws1, ws2", dot)
                # The target of a row is a plain load for the epilogue.
                self.assertRegex(dot, r"tmp\d+ = in2\[tile_y\]\n")
                self.assertNotIn(" != ", dot)
        # Label smoothing reads the log probability of every class.
        code = helion_output_code(
            functools.partial(loss, label_smoothing=0.1),
            x,
            w,
            i,
            assert_indirect_indexing=False,
        )
        self.assertNotIn("gather index out of bounds", code)

    def test_selected_logits_keep_values_and_check_indices(self):
        x = torch.tensor(
            [
                [0.0, -0.0],
                [float("nan"), -torch.inf],
                [float("nan"), 1.0],
                [torch.inf, 0.0],
            ]
        )
        for dtype in (torch.int32, torch.int64):
            i = torch.tensor([[1], [1], [0], [0]], dtype=dtype)
            self.assertTrue(
                torch.equal(
                    _select(x, i).view(torch.int32), x.gather(1, i).view(torch.int32)
                )
            )
            for invalid in (-1, x.size(1)):
                i[0, 0] = invalid
                with self.assertRaisesRegex(RuntimeError, "out of bounds"):
                    _select(x, i)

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
        self.assertIn("torch.sum(tmp0, -1)", fold)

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

    def test_single_column_group(self):
        # A layer's backward on 128 tokens, with the gradient of its bias.
        # The second kernel sums the only group of 128 rows.
        def backward(g, w, x):
            y = (g @ w) * (x > 0).to(g.dtype)
            return y, y.sum(0)

        for m, partials in ((128, False), (256, True)):
            with self.subTest(m=m):
                x = cuda_tensor(m, 3072, dtype=torch.bfloat16)
                code = helion_output_code(backward, *self.matrices(m, 3072, 768), x)
                self.assertEqual("return ws" in code, partials)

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

    def test_whole_rows_are_not_stored_as_fp64(self):
        def fn(x, w, dtype):
            y = x @ w
            return y.to(dtype), y.mean(-1)

        x = cuda_tensor(4000, 200, dtype=torch.bfloat16)
        w = cuda_tensor(200, 128, dtype=torch.bfloat16)
        for dtype, kernels in ((torch.float32, 1), (torch.float64, 2)):
            with self.subTest(dtype=dtype):
                dot, *mean = helion_sources(functools.partial(fn, dtype=dtype), x, w)
                self.assertEqual(1 + len(mean), kernels)
                self.assertEqual("[tile_r, :]" in dot, kernels == 1)

    def test_sums_of_narrow_batches(self):
        # An MMA cannot fill the last 104 rows or 8 columns of a batched tile
        # and sum it. [8, 1024, 24] has whole tiles of 64 x 8.
        def rows(x, w):
            y = x @ w
            return y, y.mean(-1)

        def columns(x, w):
            y = x @ w
            return y, y.float().sum(1)

        for m, n, joint in ((1000, 24, False), (1024, 20, False), (1024, 24, True)):
            x = cuda_tensor(8, m, 64, dtype=torch.bfloat16)
            w = cuda_tensor(8, 64, n, dtype=torch.bfloat16)
            for fn in (rows, columns):
                with self.subTest(m=m, n=n, fn=fn.__name__):
                    dot, *sums = helion_sources(fn, x, w)
                    self.assertEqual("return ws" in dot, joint)
                    self.assertEqual("torch.sum(" in dot, joint)
                    self.assertIn("torch.sum(", sums[-1])

        x = cuda_tensor(1000, 64, dtype=torch.bfloat16)
        w = cuda_tensor(64, 24, dtype=torch.bfloat16)
        dot, _ = helion_sources(rows, x, w)
        self.assertNotIn("torch.sum(", dot)

    def test_readers_of_the_reduced_values(self):
        # The fold has each finished value, so it can also compute
        # what the program does with it. No kernel stores the product.
        a, b = self.matrices(8192, 2048)

        def check(op, read, dim, size):
            code = helion_output_code(lambda a, b: read(a @ b, dim), a, b)
            dot, fold = SOURCE_RE.findall(code)
            self.assertIn("return ws", dot)
            self.assertNotIn("out0[", dot)
            # Each tile holds a part of the sum, not the sum.
            last = dot.rstrip().splitlines()[-2]
            self.assertIn(f"torch.{op}(", last)
            self.assertIn(f"in hl.tile({size})", fold)
            self.assertEqual(fold.count(f"torch.{op}("), 1)
            # The sum itself needs no buffer.
            self.assertEqual(code.count("empty_strided_cuda(("), 1)

        for dim, size in ((0, 2048), (1, 8192)):
            for name, op, read in (
                ("mean", "sum", lambda y, d: y.mean(d)),
                ("keepdim", "sum", lambda y, d: y.float().mean(d, keepdim=True)),
                ("bias", "sum", lambda y, d: y.sum(d) + 1),
                ("chain", "sum", lambda y, d: y.sum(d).abs().sqrt() * 2),
                ("integer", "sum", lambda y, d: y.sum(d).int()),
                ("largest", "amax", lambda y, d: y.max(d).values * 2),
                ("smallest", "amin", lambda y, d: y.amin(d).neg()),
            ):
                with self.subTest(dim=dim, name=name):
                    check(op, read, dim, size)

    def test_several_readers_of_the_reduced_values(self):
        def separate(a, b, scale, bias):
            s = (a @ b).mean(0)
            t = s * scale
            return s.sigmoid(), t, (t + bias).tanh()

        def returned(a, b, scale, bias):
            y = a @ b
            s = y.sum(0)
            return y, s, s * scale, torch.where(bias > 0, s, 0)

        def updated(a, b, scale, bias):
            bias.mul_(0.9).add_((a @ b).float().mean(0), alpha=0.1)
            return bias * scale

        inputs = (
            *self.matrices(8192, 2048),
            cuda_tensor(2048, dtype=torch.bfloat16),
            cuda_tensor(2048, dtype=torch.float32),
        )
        for fn, outputs in ((separate, 3), (returned, 3), (updated, 1)):
            with self.subTest(fn=fn.__name__):
                dot, fold = helion_sources(fn, *inputs)
                self.assertIn("return ws", dot)
                self.assertEqual("out0[" in dot, fn is returned)
                self.assertEqual(fold.count("torch.sum("), 1)
                self.assertGreaterEqual(fold.count("[tile_x] = "), outputs)

    def test_readers_of_the_matrix_keep_their_loop(self):
        def normalized(a, b):
            y = a @ b
            return y / y.sum(-1, keepdim=True)

        def through_a_reader(a, b):
            y = a @ b
            norm = y.sum(-1, keepdim=True).abs().sqrt()
            return y, norm, y / norm

        def centered_batch(a, b):
            y = torch.bmm(a, b)
            return y - y.mean(-1, keepdim=True)

        batch = [
            cuda_tensor(16, *size, dtype=torch.bfloat16)
            for size in ((1024, 256), (256, 512))
        ]
        for fn, inputs in (
            (normalized, self.matrices()),
            (through_a_reader, self.matrices()),
            (centered_batch, batch),
        ):
            with self.subTest(fn=fn.__name__):
                dot, row = helion_sources(fn, *inputs)
                self.assertNotIn("return ws", dot)
                self.assertIn("torch.sum(", row)

    def test_reader_with_another_matrix(self):
        # A separate mean can share its loop over the columns with this
        # subtraction. Without the loop it costs one more launch.
        def centered(a, b, z):
            return z - (a @ b).mean(-1, keepdim=True)

        for size, kernels in ((8192, 3), (1024, 2)):
            a, b = self.matrices(size, 1024)
            z = cuda_tensor(size, 1024, dtype=torch.bfloat16)
            sources = helion_sources(centered, a, b, z)
            self.assertEqual(len(sources), kernels)
            self.assertEqual("return ws" in sources[0], kernels == 3)

    def test_readers_of_a_full_row(self):
        def scaled(a, b, index, scale):
            s = (a @ b).mean(1)
            return s, s * scale + torch.arange(65536, device=a.device)

        def scattered(a, b, index, scale):
            total = torch.zeros(512, device=a.device)
            return total.index_add(0, index, (a @ b).float().mean(1))

        inputs = (
            *self.matrices(65536, 128),
            cuda_tensor(65536, dtype=torch.int64),
            cuda_tensor(65536, dtype=torch.bfloat16),
        )
        (source,) = helion_sources(scaled, *inputs)
        self.assertIn("acc = hl.zeros([tile_x, 128]", source)
        self.assertIn("tile_x.index", source)
        self.assertNotIn("tile_y", source)
        self.assertEqual(source.count("torch.sum("), 1)
        source = helion_sources(scattered, *inputs, assert_indirect_indexing=False)[-1]
        self.assertIn("acc = hl.zeros([tile_x, 128]", source)
        # One add per row, not one per column of the accumulator.
        self.assertRegex(source, r"hl\.atomic_add\(out0, \[tmp\d+\], tmp\d+\)")

        def per_batch(x, w, scale):
            return (x @ w).mean(-1) / (scale.abs() + 1)

        # A [4, 2048, 64] input runs as 8192 rows, 2048 for each scale.
        x = cuda_tensor(4, 2048, 64, dtype=torch.float16)
        w = cuda_tensor(64, 128, dtype=torch.float16)
        scale = cuda_tensor(4, 1, dtype=torch.float16)
        (source,) = helion_sources(per_batch, x, w, scale)
        self.assertIn("in2[tile_x.index // 2048]", source)

    def test_reduced_products_reach_tcgen05(self):
        # A reduction may only join a dot that keeps the tcgen05 pipeline.
        # A BF16 row of 100 columns has 200 bytes, so TMA cannot read the
        # rows of in1[tile_r, :], and each column would run a scalar loop.
        def arguments(source, n, dtype):
            extents = {":": n}
            for tiles, sizes in re.findall(
                r"for ([\w, ]+) in hl\.tile\(\[?([\d, ]+)", source
            ):
                extents.update(
                    zip(tiles.split(", "), map(int, sizes.split(", ")), strict=False)
                )
            shapes = {
                name: [extents[index] for index in subscript.split(", ")]
                for name, subscript in re.findall(r"((?:in|out)\d)\[(.*?)\]", source)
            }
            names = re.findall(r"(\w+): torch\.Tensor", source)
            return tuple(torch.empty(shapes[name], dtype=dtype) for name in names)

        def reduced(reduce, dim):
            return lambda x, w: reduce(x @ w, dim)

        reductions = {
            "sum": lambda y, dim: y.sum(dim),
            "amax": lambda y, dim: y.amax(dim),
            "amin": lambda y, dim: y.amin(dim),
            "min": lambda y, dim: y.min(dim).values,
        }
        cases = (
            # Whole rows of the product.
            ((4096, 128, 224), torch.bfloat16, 1, "row"),
            # Rows of in1 that TMA cannot read. A narrower tile of the dot
            # copies them, whether it stores the product or sums it.
            ((4096, 100, 224), torch.bfloat16, 1, "partials"),
            # Partial tiles at the end of every axis.
            ((14765, 370, 221), torch.float16, 1, "partials"),
            ((8192, 2048, 512), torch.bfloat16, 0, "partials"),
        )
        for (m, n, k), dtype, dim, output in cases:
            x = cuda_tensor(m, k, dtype=dtype)
            w = cuda_tensor(k, n, dtype=dtype)
            for name, reduce in reductions.items():
                with self.subTest(shape=(m, n, k), reduction=name):
                    # With K = 221 a kernel of its own first aligns the operands.
                    (source,) = (
                        source
                        for source in helion_sources(reduced(reduce, dim), x, w)
                        if "torch.addmm(" in source
                    )
                    self.assertEqual("return ws" in source, output == "partials")
                    self.assertEqual("[tile_r, :]" in source, output == "row")
                    with gb300_target():
                        bound = cpu_bind(
                            PyCodeCache.load(source).kernel, arguments(source, n, dtype)
                        )
                        code = bound.to_code(bound.config_spec.default_config())
                    self.assertIn("tcgen05_", code)

    def test_whole_rows_of_a_transposed_product(self):
        # The dot runs as w.T @ x.T, so its left operand reads columns of w.
        # Rows of 172 values would keep each column of the tile scalar.
        def fn(x, w):
            y = x @ w
            return y, y.amin(-1)

        for n, kernels in ((172, 2), (160, 1)):
            with self.subTest(n=n):
                x = cuda_tensor(130, 48, dtype=torch.float16)
                sources = helion_sources(fn, x, cuda_tensor(48, n, dtype=x.dtype))
                self.assertEqual(len(sources), kernels)
                self.assertEqual("[tile_r, :]" in sources[0], kernels == 1)

    def test_sums_of_products_that_share_an_operand(self):
        # A joint loop saves a read of x, a tile that reduces its product
        # a write and a read of the product. A sum left whole for a dot that
        # joined another one would read in0[:, tile_x] over all the rows.
        def fn(x, a, b):
            return (x @ a).mean(0), (x @ b).mean(0)

        for k, n, joint in ((512, 2048, False), (4096, 512, True)):
            x, a = self.matrices(8192, n, k)
            with self.subTest(k=k, n=n):
                sources = helion_sources(fn, x, a, cuda_tensor(k, n, dtype=x.dtype))
                self.assertEqual(sources[0].count("torch.addmm("), 1 + joint)
                self.assertEqual("return ws" in sources[0], not joint)
                self.assertEqual(any("hl.tile(128)" in s for s in sources), joint)

    def test_sums_beside_batch_axes(self):
        # A linear layer over [B, T, K] multiplies [B * T, K]. A product of
        # [2, 8, M, K] and [2, 8, K, N] runs as 16 matrices.
        def rows(x, w):
            return (x @ w).mean(-1)

        def columns(x, w):
            return (x @ w).mean(-2)

        x = cuda_tensor(16, 512, 1024, dtype=torch.bfloat16)
        w = cuda_tensor(1024, 2048, dtype=torch.bfloat16)
        dot, fold = helion_sources(rows, x, w)
        self.assertIn("return ws", dot)
        self.assertIn("in hl.tile(8192)", fold)
        a = cuda_tensor(2, 8, 1024, 256, dtype=torch.bfloat16)
        b = cuda_tensor(2, 8, 256, 512, dtype=torch.bfloat16)
        for fn, workspace in ((rows, "ws_x"), (columns, "ws_y")):
            dot, fold = helion_sources(fn, a, b)
            self.assertIn(f"return {workspace}", dot)
            self.assertIn("torch.sum(", fold)

    def test_both_orders_of_pointwise_sibling(self):
        def check(read):
            dot, fold = helion_sources(lambda a, b: read(a @ b), *self.matrices())
            self.assertIn("torch.relu(", dot)
            self.assertIn("ws[tile_y, tile_x.id] = torch.sum(", dot)
            self.assertIn("in0[tile_x, :]", fold)

        check(lambda y: (y.sum(-1), y.relu()))
        check(lambda y: (y.relu(), y.sum(-1)))

    def test_split_view_reads_a_store_of_the_dot(self):
        # The backward pass of gelu(y) needs y = x @ w.T + b, so the dot
        # already stores y when gelu, whose batch view gives it the loops
        # [2, 64, 1024], asks to join. relu's mask reads relu(x @ w.T).
        def saved(act):
            def fn(x, w, b):
                y = torch.addmm(b, x, w.T).view(2, 64, 1024)
                return y, act(y)

            return fn

        def masked(x, w, b):
            y = (x @ w.T).view(2, 64, 1024).relu()
            return y, y <= 0

        def chained(x, w, b):
            y = torch.addmm(b, x, w.T)
            z = y.tanh()
            return y, z, z.view(2, 64, 1024) * 2 + 1

        for dtype in (torch.float32, torch.bfloat16):
            args = (
                cuda_tensor(128, 256, dtype=dtype),
                cuda_tensor(1024, 256, dtype=dtype),
                cuda_tensor(1024, dtype=dtype),
            )
            for name, fn, stores in (
                ("gelu", saved(F.gelu), 2),
                ("mask", masked, 2),
                ("chain", chained, 3),
            ):
                with self.subTest(dtype=dtype, reader=name):
                    (kernel,) = helion_sources(fn, *args)
                    self.assertIn("torch.addmm(", kernel)
                    self.assertEqual(kernel.count("[tile_y, tile_x] = "), stores)

    def test_split_view_stays_outside_dot(self):
        # In the loops [1008, 1024] of a stored y = x @ w + b, relu(y) + v
        # would read v[tile_x.index // 128], a stride of two or columns that
        # jump by eight. s * 2 does not use the product at all.
        def check(shape, read, dtype):
            def fn(x, w, b, v):
                y = torch.addmm(b, x, w)
                return y, read(y.view(1008, 8, 128).relu(), v)

            v = cuda_tensor(*shape, dtype=dtype)
            with self.subTest(dtype=dtype, shape=shape):
                dot, reader = helion_sources(fn, *args, v)
                self.assertNotIn("torch.relu(", dot)
                self.assertIn("torch.relu(", reader)

        def unrelated(x, w, b, c):
            s = c.relu()
            return x @ w + s, s, s.view(1008, 8, 128) * 2

        for dtype in (torch.float32, torch.bfloat16):
            args = (
                cuda_tensor(1008, 2048, dtype=dtype),
                cuda_tensor(1024, 2048, dtype=dtype).T,
                cuda_tensor(1024, dtype=dtype),
            )
            check((8,), lambda y, v: y + v.view(1, 8, 1), dtype)
            check((2048,), lambda y, v: y + v[::2].view(1, 8, 128), dtype)
            check((1008, 128, 8), lambda y, v: y + v.transpose(1, 2), dtype)
            with self.subTest(dtype=dtype, store="unrelated"):
                c = cuda_tensor(1008, 1024, dtype=dtype)
                dot, reader = helion_sources(unrelated, *args, c)
                self.assertEqual(dot.count("[tile_y, tile_x] = "), 2)
                self.assertNotIn("torch.addmm(", reader)

    def test_leave_unrelated_reductions_alone(self):
        # Don't drop a computation in the reduction loader or reapply
        # a partial sum before all tiles have contributed.
        def check(read):
            code = helion_output_code(lambda a, b: read(a @ b), *self.matrices())
            self.assertNotIn("return ws", code)

        check(lambda y: y.abs().sum(-1))
        check(lambda y: y[:, ::2].sum(-1))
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
    def test_reuse_extrema_in_either_order(self):
        def before(x):
            valid = (~(x == -torch.inf)).any(-1)
            return valid, ~valid, x.amax(1)

        def after(x):
            return x.amax(0, True), (~(x == -torch.inf)).any(0, True)

        def widened(x):
            return x.ne(-torch.inf).any(
                1
            ), torch.ops.prims.convert_element_type.default(x, torch.float32).amax(-1)

        x = torch.tensor(
            [[-torch.inf, -torch.inf], [torch.nan, -torch.inf], [0, torch.inf]],
            dtype=torch.bfloat16,
        )
        for fn in (before, after, widened):
            gm = make_fx(fn)(x)
            self.assertTrue(post_grad.reuse_extrema(gm.graph))
            gm.graph.lint()
            gm.recompile()
            self.assertFalse(
                gm.graph.find_nodes(op="call_function", target=torch.ops.aten.any.dim)
            )
            torch.testing.assert_close(gm(x), fn(x), equal_nan=True)

    def test_reuse_extrema_rejects_different_reductions(self):
        def reductions(x):
            return x.amax(1), x.ne(-torch.inf).any(0), (~(x == torch.inf)).any(1)

        x = torch.ones(2, 2, dtype=torch.bfloat16)
        self.assertFalse(post_grad.reuse_extrema(make_fx(reductions)(x).graph))

    def test_reuse_extrema_preserves_fp16_overflow(self):
        def overflow(a, b):
            s = a + b
            x = s.float()
            return s, x.amax(1), x.ne(-torch.inf).any(1)

        x = torch.full((16, 64), -40000, dtype=torch.float16)
        self.assertFalse(post_grad.reuse_extrema(make_fx(overflow)(x, x).graph))

    def test_reuse_extrema_respects_mutations(self):
        def cast_before_write(x):
            old = torch.ops.prims.convert_element_type.default(x, torch.float32)
            x.flatten().fill_(-torch.inf)
            return old.amax(1), x.ne(-torch.inf).any(1)

        def compare_before_write(x):
            old = x.ne(-torch.inf)
            x.flatten().fill_(-torch.inf)
            return x.amax(1), old.any(1)

        def reduce_before_write(x):
            old = x.amax(1)
            x.flatten().fill_(-torch.inf)
            return old, x.ne(-torch.inf).any(1)

        def predicate_before_write(x):
            old = (~(x == -torch.inf)).any(1)
            x.flatten().fill_(-torch.inf)
            return old, x.amax(1)

        for fn in (
            cast_before_write,
            compare_before_write,
            reduce_before_write,
            predicate_before_write,
        ):
            x = torch.ones(2, 4, dtype=torch.bfloat16)
            gm = make_fx(fn)(x.clone())
            self.assertFalse(post_grad.reuse_extrema(gm.graph))
            gm.recompile()
            torch.testing.assert_close(gm(x.clone()), fn(x))

    def test_matmul_side_store_reuse(self):
        # pow(0) leaves a load and add in the graph, but neither feeds the
        # store. A live dependency on the dot still permits reuse.
        def fn(x, w, power):
            y = x @ w
            z = x[:, : w.shape[1]].cumsum(0)
            return (z * 2) * (y + 1).pow(power), y * 2

        x = cuda_tensor(65, 64, dtype=torch.bfloat16)
        w = cuda_tensor(32, 64, dtype=x.dtype).t()
        for power in (0, 1):
            (dot,) = helion_sources(
                functools.partial(fn, power=power),
                x,
                w,
                shape_padding=False,
                inplace_buffers=True,
            )
            self.assertIn("torch.addmm(", dot)
            self.assertEqual("in_out" in dot, power == 1)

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

    @skipUnlessBackends(["cute"])
    def test_two_matrices_beside_a_whole_row(self):
        # CuTe stores one matrix from a tile that holds whole rows.
        def product(reader):
            return lambda x, w: reader(x @ w)

        x = cuda_tensor(16384, 512, dtype=torch.bfloat16)
        for columns in (48, 64, 192):
            w = cuda_tensor(512, columns, dtype=torch.bfloat16)
            for reader in (
                lambda y: (y, torch.relu(y), y.sum(-1)),
                lambda y: (y, y.float(), y.amin(-1)),
            ):
                dot, row = helion_sources(product(reader), x, w)
                self.assertIn("torch.addmm(", dot)
                self.assertEqual(len(re.findall(r"out\d\[.*\] = ", dot)), 2)
                self.assertRegex(row, r"torch\.(sum|amin)\(")
            (dot,) = helion_sources(product(lambda y: (torch.relu(y), y.sum(-1))), x, w)
            self.assertIn("torch.sum(", dot)

        # A wider product writes partial sums beside both.
        w = cuda_tensor(512, 1024, dtype=torch.bfloat16)
        dot, fold = helion_sources(
            product(lambda y: (y, torch.relu(y), y.sum(-1))), x, w
        )
        self.assertIn("return ws", dot)
        self.assertNotIn("torch.addmm(", fold)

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

    @skipUnlessBackends(["cute"])
    def test_fp32_copy_of_a_stored_product(self):
        # A backward given y recomputes y.float(), so the copy stored beside
        # y must hold the same values for z.amax(-1) to be found in it.
        def both(a, b):
            y = a @ b
            return y, y.float(), y.amin(-1)

        a = cuda_tensor(2048, 256, dtype=torch.bfloat16)
        b = cuda_tensor(256, 64, dtype=torch.bfloat16)
        # tmp2 = acc.to(torch.bfloat16)
        # tmp3 = tmp2.to(torch.float32)
        # out1[tile_y, tile_x] = tmp3
        copy = (
            r"(?s)(tmp\d+) = \w+\.to\(torch\.bfloat16\)\n"
            r".*(tmp\d+) = \1\.to\(torch\.float32\)\n.*out\d\[[^\n]*\] = \2\n"
        )
        self.assertRegex(helion_sources(both, a, b)[0], copy)

        # Without y, its FP32 copy keeps the precision of the dot.
        (source,) = helion_sources(lambda a, b: (a @ b).float(), a, b)
        self.assertRegex(source, r"out0\[.*\] = acc\n")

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

    def test_bmm_partial_max_and_sentinel(self):
        def direct(a, w):
            y = a @ w
            return y.float(), y.float().amax(-1), y.ne(-torch.inf).any(-1)

        def viewed(a, w):
            y = torch.bmm(a, w).float()
            rows = y.flatten(0, 1)
            return y, rows.amax(1), ~rows.eq(-torch.inf).all(1)

        a = cuda_tensor(128, 128, 64, dtype=torch.bfloat16)
        w = cuda_tensor(128, 64, 256, dtype=torch.bfloat16)
        for fn in (direct, viewed):
            with self.subTest(fn=fn.__name__):
                dot, fold = helion_sources(fn, a, w)
                self.assertIn("ws_x[", dot)
                self.assertIn("torch.amax(", dot)
                self.assertIn("torch.amax(", fold)
                self.assertIn(" != ", fold)
                if fn is direct:
                    self.assertLess(
                        fold.index(".to(torch.bfloat16)"), fold.index(" != ")
                    )
                else:
                    self.assertNotIn(".to(torch.bfloat16)", fold)

    def test_bmm_scaled_mask_and_row_sum(self):
        def fn(a, w, mask):
            x = (torch.bmm(a, w) * torch.where(mask, 1 / 0.9, 0.0).bfloat16()).float()
            return x, x.sum(-1, keepdim=True)

        a = cuda_tensor(8, 1024, 64, dtype=torch.bfloat16)
        w = cuda_tensor(8, 64, 1024, dtype=torch.bfloat16)
        mask = cuda_tensor(8, 1024, 1024, dtype=torch.bool)
        dot, fold = helion_sources(fn, a, w, mask)
        self.assertIn("torch.where(", dot)
        self.assertIn("ws_x[", dot)
        self.assertIn("torch.sum(", fold)

    def test_bmm_pointwise_and_row_sum(self):
        def fn(a, w, scale):
            y = (a @ w).float() * scale
            return y, y.unflatten(-1, (-1, 8)).sum((-1, -2))

        a = cuda_tensor(8, 512, 128, dtype=torch.bfloat16)
        w = cuda_tensor(8, 128, 512, dtype=torch.bfloat16)
        scale = cuda_tensor(8, 512, 512, dtype=torch.float32)
        dot, fold = helion_sources(fn, a, w, scale)
        self.assertIn("torch.addmm(", dot)
        self.assertIn("out0[tile_z.begin, tile_y, tile_x]", dot)
        self.assertIn("ws_x[", dot)
        self.assertIn("in0[tile_x, :]", fold)

    def test_ragged_bmm_epilogue_column_fold(self):
        def fn(a, w, p):
            y = torch.bmm(a, w).float() * p
            return y, y.sum(1), y.sum(2)

        a = cuda_tensor(128, 128, 32, dtype=torch.bfloat16)
        w = cuda_tensor(128, 32, 112, dtype=torch.bfloat16)
        p = cuda_tensor(128, 128, 112)
        dot, *folds = helion_sources(fn, a, w, p)
        self.assertIn("ws_y[", dot)
        self.assertIn("ws_x[", dot)
        self.assertEqual(len(folds), 2)
        self.assertTrue(any("hl.tile([128, 112])" in f for f in folds))

    def test_returned_bmm_pointwise_reduces_both_axes(self):
        def fn(a, w, p, mask):
            x = (a @ w).float() * p.float() * mask.float()
            return x, x.sum(1), x.sum(2), x.sum(0)

        a = cuda_tensor(128, 128, 32, dtype=torch.bfloat16)
        w = cuda_tensor(128, 32, 128, dtype=torch.bfloat16)
        p = cuda_tensor(128, 128, 128, dtype=torch.bfloat16)
        mask = cuda_tensor(128, 128, 128, dtype=torch.bool)
        dot, *folds = helion_sources(fn, a, w, p, mask)
        self.assertIn("out0[tile_z.begin, tile_y, tile_x]", dot)
        self.assertIn("ws_x[", dot)
        self.assertIn("ws_y[", dot)
        self.assertEqual(len(folds), 3)

    def test_bmm_two_ragged_axes(self):
        def pair(a, w):
            y = a @ w
            return y, y.sum(1), y.sum(2)

        def row(a, w):
            y = a @ w
            return y, y.sum(2)

        a = cuda_tensor(64, 272, 128, dtype=torch.float16)
        w = cuda_tensor(64, 128, 240, dtype=torch.float16)
        dot, *_ = helion_sources(row, a, w)
        self.assertIn("ws_x[", dot)
        self.assertNotIn("ws_y[", dot)
        dot, *_ = helion_sources(pair, a, w)
        self.assertIn("ws_x[", dot)
        self.assertIn("ws_y[", dot)

    def test_bmm_reduces_both_matrix_directions(self):
        def direct(a, w):
            y = torch.bmm(a, w)
            return y.sum(2), y.sum(1), y.sum(0)

        def viewed(a, w):
            y = a @ w
            return (
                y.unflatten(-1, (-1, 8)).sum((-1, -2)),
                y.movedim(1, -1).sum(-1),
                y.sum(0),
            )

        def promoted(a, w):
            y = torch.bmm(a, w)
            return tuple(y.movedim(i, -1).float().sum(-1) for i in (2, 1, 0))

        a = cuda_tensor(8, 1024, 128, dtype=torch.bfloat16)
        for fn in (direct, viewed, promoted):
            for w in (
                cuda_tensor(8, 512, 128, dtype=torch.bfloat16).mT,
                cuda_tensor(8, 128, 512, dtype=torch.bfloat16),
            ):
                with self.subTest(fn=fn.__name__, stride=w.stride()):
                    code = helion_output_code(fn, a, w)
                    dot, *sums = SOURCE_RE.findall(code)
                    self.assertIn("_partials_x.flatten(0, 1)", code)
                    self.assertNotIn("].permute(", dot)
                    self.assertIn("torch.addmm(", dot)
                    self.assertIn("in0[tile_z.begin, tile_y, tile_r]", dot)
                    self.assertIn("out0[tile_z.begin, tile_y, tile_x]", dot)
                    self.assertIn("ws_x[tile_z.begin, tile_y, tile_x.id]", dot)
                    self.assertIn("ws_y[tile_z.begin, tile_y.id, tile_x]", dot)
                    self.assertEqual(len(sums), 3)
                    self.assertTrue(any("in0[tile_x, :]" in s for s in sums))
                    self.assertTrue(any("in0[tile_y, :, tile_x]" in s for s in sums))

    def test_bmm_reductions_without_matrix_store(self):
        def fn(a, w):
            y = a @ w
            return y.sum(1), y.sum(2, dtype=torch.float32)

        a = cuda_tensor(16, 512, 128, dtype=torch.float16)
        w = cuda_tensor(16, 512, 128, dtype=torch.float16).mT
        dot, first, second = helion_sources(fn, a, w)
        self.assertNotIn("out0[", dot)
        self.assertIn("ws_y[", dot)
        self.assertIn("ws_x[", dot)
        self.assertEqual(sum(".to(torch.float16)" in s for s in (first, second)), 1)

    def test_bmm_readers_of_both_sums(self):
        def scaled(a, w, scale):
            y = torch.bmm(a, w)
            return y.mean(1) * scale, y.mean(2) * scale

        def several(a, w, scale):
            y = torch.bmm(a, w)
            rows = y.sum(2)
            return y.mean(1) * scale, rows, rows.abs().sqrt(), rows * 2

        a = cuda_tensor(16, 1024, 256, dtype=torch.bfloat16)
        w = cuda_tensor(16, 256, 512, dtype=torch.bfloat16)
        scale = cuda_tensor(16, 1, dtype=torch.bfloat16)
        for fn, outputs in ((scaled, 1), (several, 3)):
            with self.subTest(fn=fn.__name__):
                dot, *folds = helion_sources(fn, a, w, scale)
                self.assertNotIn("out0[", dot)
                self.assertRegex(dot, r"return ws_[xy], ws_[xy]")
                folds.sort(key=lambda source: "in hl.tile(16384)" in source)
                self.assertEqual(len(folds), 2)
                self.assertIn("in hl.tile([16, 512])", folds[0])
                self.assertEqual(folds[1].count("[tile_x] = "), outputs)

    def test_bmm_sum_with_scalar_view(self):
        def fn(a, w):
            y = torch.bmm(a, w)
            return y.sum(1), y.sum(2), y.as_strided((), ())

        a = cuda_tensor(8, 1024, 128, dtype=torch.bfloat16)
        w = cuda_tensor(8, 512, 128, dtype=torch.bfloat16).mT
        dot = helion_sources(fn, a, w)[0]
        self.assertIn("ws_y[", dot)
        self.assertIn("ws_x[", dot)

    def test_bmm_sum_reads_product_before_its_layout_is_fixed(self):
        # The silu of the first product is materialized for the second.
        # Its stride order is still open when the sum traces that dot.
        def rows(a, w, v):
            y = torch.einsum("bmk,bkn->bmn", F.silu(torch.bmm(a, w)), v)
            return y.float().sum(1)

        def maximum(a, w, v):
            y = torch.einsum("bmk,bkn->bmn", F.silu(torch.bmm(a, w)), v)
            return y.float().amax()

        a = cuda_tensor(3, 256, 64, dtype=torch.bfloat16)
        w = cuda_tensor(3, 64, 256, dtype=torch.bfloat16)
        v = cuda_tensor(3, 256, 128, dtype=torch.bfloat16)
        for fn in (rows, maximum):
            with self.subTest(fn=fn.__name__):
                sources = helion_sources(fn, a, w, v)
                products = re.findall(r"acc = torch\.b?addb?mm\(", "".join(sources))
                self.assertEqual(len(products), 2)

    def test_bmm_ineligible_sums_keep_the_split(self):
        def relu(a, w):
            y = torch.bmm(a, w).relu()
            return y.sum(1), y.sum(2)

        def mixed_axes(a, w):
            y = torch.bmm(a, w)
            return y.sum(1), y.unflatten(-1, (-1, 2)).sum((1, 3))

        def wider(a, w):
            y = torch.bmm(a, w).double()
            return y.sum(1), y.sum(2)

        def chain(a, w):
            y = torch.bmm(a, w).double()
            return y.float().sum(2), y.movedim(1, -1).float().sum(-1)

        for fn, b, m, n in (
            (relu, 8, 1024, 512),
            (mixed_axes, 8, 512, 1024),
            (wider, 8, 1024, 512),
            (chain, 8, 1024, 512),
        ):
            a = cuda_tensor(b, m, 128, dtype=torch.bfloat16)
            w = cuda_tensor(b, n, 128, dtype=torch.bfloat16).mT
            with self.subTest(fn=fn.__name__):
                sources = helion_sources(fn, a, w)
                self.assertNotIn("ws_x[", sources[0])
                if fn is mixed_axes:
                    # Direct sum(1) is eligible. The second sum reads
                    # nonadjacent axes. Read its materialized input.
                    self.assertIn("ws_y[", sources[0])
                    self.assertIn("out0[tile_z.begin, tile_y, tile_x]", sources[0])
                    self.assertIn("hl.arange(rdim) // 2", sources[-1])
                    self.assertIn("hl.arange(rdim) % 2", sources[-1])
                else:
                    self.assertNotIn("ws_y[", sources[0])
                    self.assertTrue(
                        any("for tile_r in hl.tile(" in src for src in sources[1:])
                    )

    def test_bmm_pointwise_sibling_keeps_split(self):
        def wide(y):
            return y, y.sum(2, dtype=torch.float64)

        def relu(y):
            return y.relu(), y.sum(2)

        def cast(y):
            return y.double(), y.sum(2)

        def cast_view(y):
            return y.float().flatten(0, 1), y.sum(2)

        def extrema(y):
            return y.sum(2), y.mT.amax(1)

        def promoted(y):
            return y.sum(2), y.float().sum(2)

        a = cuda_tensor(2, 128, 128, dtype=torch.bfloat16)
        w = cuda_tensor(2, 65536, 128, dtype=torch.bfloat16).mT

        def program(pair):
            return lambda a, w: pair(a @ w)

        # Without a split, the separate reduction reads all 65,536
        # columns of y in one go as in0[tile_x, :].
        for pair in (relu, cast, cast_view, extrema, promoted, wide):
            with self.subTest(pair=pair.__name__):
                _, first, *rest = helion_sources(program(pair), a, w)
                self.assertIn("for tile_r in hl.tile(", first)
                self.assertIn("torch.sum(", first)
                self.assertTrue(rest)

    def test_bmm_partial_sum_with_pitched_rows(self):
        def fn(a, w):
            y = a @ w
            return y, y.sum(2)

        w = cuda_tensor(3, 512, 528, dtype=torch.bfloat16)
        for pitch in (512, 520, 528, 516):
            a = cuda_tensor(3, 1008, pitch, dtype=w.dtype)[:, :, :512]
            with self.subTest(pitch=pitch):
                dot = helion_sources(fn, a, w, autotune_effort="full")[0]
                self.assertEqual("ws_x[" in dot, pitch % 8 == 0)

        source = cuda_tensor(3, 1008, 520, dtype=w.dtype)
        for a in (
            source[:, :, 1:513],
            source.as_strided((3, 1008, 512), (1008 * 520 - 16, 520, 1)),
        ):
            dot = helion_sources(fn, a, w, autotune_effort="full")[0]
            self.assertNotIn("ws_x[", dot)

        # A legal layout still needs the ordinary cost check.
        with patch("helion.inductor.choices.matmul_sum_plan", return_value=None):
            dot = helion_sources(fn, source[:, :, :512], w, autotune_effort="full")[0]
        self.assertNotIn("ws_x[", dot)

    def test_private_rows_allow_batched_sums(self):
        # The padded product can still disappear into the row or
        # column reduction. Neither case should store the product.
        a = cuda_tensor(32, 512, 128, dtype=torch.bfloat16)
        w = cuda_tensor(32, 483, 128, dtype=torch.bfloat16)
        for fn in (
            lambda x, y: torch.bmm(x, y.mT).sum(-1),
            lambda x, y: torch.bmm(x, y.mT).sum(-2),
        ):
            with self.subTest(fn=fn):
                dot, _ = helion_sources(fn, a, w)
                self.assertIn("ws_", dot)
                self.assertNotIn("out0[", dot)

    def test_bmm_overlapping_view_keeps_split(self):
        def fn(a, w):
            y = torch.bmm(a, w)
            b, m, n = y.shape
            # Each group of eight addresses spans 0 to 7 but reads 1
            # and 6 twice and misses 3 and 4.
            z = y.as_strided((b, m, n // 8, 2, 2, 2), (m * n, n, 8, 5, 1, 1))
            return y.sum(1), z.sum((2, 3, 4, 5))

        a = cuda_tensor(2, 128, 128, dtype=torch.bfloat16)
        w = cuda_tensor(2, 65536, 128, dtype=torch.bfloat16).mT
        dot, *folds = helion_sources(fn, a, w)
        self.assertIn("ws_y[", dot)
        self.assertNotIn("ws_x[", dot)
        # The separate reduction can split the long axis. Deferring its
        # split would leave 256 programs looping over 65,536 elements.
        self.assertEqual(len(folds), 3)
        self.assertFalse(any("in hl.tile(65536):" in src for src in folds))

    def test_whole_k_with_scalar_batch(self):
        def fn(a, b):
            y = (a @ b.mT).float()
            return y.sum(-1), y.sum(-2)

        a, b = (cuda_tensor(7, 16, 32, dtype=torch.bfloat16) for _ in range(2))
        # Exercise the code generator even when a small grid favors a split.
        with patch("helion.inductor.choices.matmul_sum_plan", return_value="partials"):
            dot, *_ = helion_sources(fn, a, b)
        self.assertIn("torch.mm(", dot)
        self.assertIn("ws_x[tile_z.begin, tile_y, tile_x.id]", dot)
        self.assertIn("ws_y[tile_z.begin, tile_y.id, tile_x]", dot)

    def test_bmm_reduction_boundaries(self):
        def batch(a, w):
            y = a @ w
            return y.sum(2), y.sum(0)

        def shifted(a, w):
            y = a @ w
            return y.sum(2), y[:, 1:].sum(1)

        def pointwise(a, w):
            y = a @ w
            return y.sum(2), y.relu().sum(1)

        def pair(a, w):
            y = a @ w
            return y.sum(2), y.sum(1)

        for fn, m, k in (
            (batch, 1024, 128),
            (shifted, 1024, 128),
            (pointwise, 1024, 128),
            (pair, 64, 128),
            (pair, 960, 80),
            (pair, 960, 192),
        ):
            a = cuda_tensor(8, m, k, dtype=torch.bfloat16)
            w = cuda_tensor(8, 512, k, dtype=torch.bfloat16).mT
            with self.subTest(fn=fn.__name__, m=m, k=k):
                src = "\n".join(helion_sources(fn, a, w))
                self.assertEqual("ws_y[" in src, fn is pair and m == 960)
                if fn is pair:
                    self.assertEqual("ws_x[" in src, m == 960)
                else:
                    self.assertIn("ws_x[", src)
                    self.assertIn("out0[tile_z.begin, tile_y, tile_x]", src)
                    if fn is pointwise:
                        self.assertIn("torch.relu(", src)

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

    def test_matmul_rates_separate_tf32(self):
        # Even when a float32 dot uses TF32 tensor cores, add and tanh
        # in its epilogue still issue on the scalar pipelines.
        name = "NVIDIA GB300"
        simd = datasheet_tops(torch.float32, is_tf32=False, device_name=name)
        tf32 = datasheet_tops(torch.float32, is_tf32=True, device_name=name)
        assert simd and tf32 and simd < tf32
        with (
            patch.object(utils, "_get_device_info_key", return_value=name),
            patch.object(utils, "get_device_dram_gbps", return_value=8000),
            patch.object(utils, "get_device_tflops", return_value=tf32),
        ):
            rates = matmul_rates(torch.float32, torch.device("cuda:0"))
        assert rates is not None
        self.assertEqual(rates.scalar, simd * 1e12 / 2)
        self.assertEqual(rates.mma, tf32 * 1e12 / 2)

    def test_matmul_rates_without_datasheet(self):
        device = torch.device("cuda:0")
        props = SimpleNamespace(clock_rate=1_500_000)
        for precision, dot in (("ieee", 80), ("tf32", 1250)):
            with (
                self.subTest(precision=precision),
                patch.object(utils, "_get_device_info_key", return_value="Unlisted"),
                patch.object(utils, "get_device_dram_gbps", return_value=8000),
                patch.object(utils, "get_device_tflops", return_value=dot),
                patch.object(torch.backends.cuda, "matmul", fp32_precision=precision),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "device") as select,
                patch.object(torch.cuda, "get_device_properties", return_value=props),
                patch("triton.testing.get_max_simd_tflops", return_value=80) as simd,
            ):
                rates = matmul_rates(torch.float32, device)
                assert rates is not None
                self.assertEqual(rates.scalar, 40e12)
                self.assertEqual(rates.mma, dot * 1e12 / 2)
                if precision == "tf32":
                    select.assert_called_once_with(device)
                    simd.assert_called_once_with(torch.float32, props.clock_rate)
                else:
                    simd.assert_not_called()

    def test_matmul_tile_geometry(self):
        def plan(m, n, k, batch=1, major=10):
            return inductor_plan.matmul_plan(
                MatmulFacts(
                    torch.float16,
                    torch.float16,
                    False,
                    major,
                    152,
                    rank=3 if batch > 1 else 2,
                    batch=batch,
                    m=m,
                    n=n,
                    k=k,
                )
            ).tile

        tile = plan(1008, 1024, 528, 7)
        self.assertIsNotNone(tile)
        self.assertEqual((tile.programs, tile.waves), (112, 2))
        self.assertTrue(tile.partials)
        self.assertEqual(plan(128, 63, 64).full_width, 64)
        self.assertEqual(plan(128, 63, 65).full_width, 0)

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

        # Over 2**22 values, groups of 256 rows leave the fold fewer
        # partials than a square split. A matrix with few columns needs
        # the 64 groups to fill the SMs.
        wide = cuda_tensor(64, 2048, dtype=torch.bfloat16)
        for rows, groups in ((4096, 16), (8192, 32)):
            _, parts, fold = helion_sources(columns, a[:rows], wide, backend="cute")
            self.assertIn(f"hl.tile([{groups}, 2048])", parts)
            self.assertNotIn("for tile_r", parts + fold)
        _, parts, _ = helion_sources(columns, a[:8192], b, backend="cute")
        self.assertIn("hl.tile([64, 256])", parts)

        # Inductor may request fewer partials than either. Grow the first
        # group so the fold still reads at most that many.
        wider = cuda_tensor(64, 8192, dtype=torch.bfloat16)
        _, parts, fold = helion_sources(columns, a[:8192], wider, backend="cute")
        self.assertIn("hl.tile([16, 8192])", parts)
        self.assertNotIn("for tile_r", parts + fold)

        # Even with few columns neither stage should split again.
        narrow = cuda_tensor(64, 17, dtype=torch.bfloat16)
        _, parts, fold = helion_sources(
            columns, a[:32768], narrow, backend="cute", shape_padding=False
        )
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


class TestInductorBitcast(TestCase):
    @skipUnlessBackends(["cute"])
    def test_sign_bit_of_computed_value(self):
        def negative(x):
            return (x * 2).view(torch.int32) < 0

        (source,) = helion_sources(negative, cuda_tensor(32, 64), backend="cute")
        self.assertIn(".view(torch.int32)", source)
        with cpu_render_target():
            kernel = PyCodeCache.load(source).kernel
            with patch.object(kernel.settings, "ref_mode", RefMode.OFF):
                x = torch.ones(32, 64)
                bound = cpu_bind(kernel, (x, x.bool()))
                code = bound.to_code(bound.config_spec.default_config())
        self.assertIn(".bitcast(cutlass.Int32)", code)
        self.assertNotIn("view_dtype_smem", code)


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
        # float64 accumulation over 128 groups.
        searched = helion_output_code(
            self.rms_norm_backward, *self.args(), autotune_effort="quick"
        )
        self.assertRegex(
            searched,
            r"= helion_partials_sum_\d+\(workspace_0\[[^\]]*\]\.view\(1024, 512\)\)",
        )
        self.assertNotIn(".sum(dim=0)", searched)
        self.assertIn("head = in0[:1024].view(128, 8, 512)", searched)
        self.assertIn("for tile_r in hl.tile(128):", searched)
        self.assertIn("for tile_x in hl.tile(512):", searched)
        self.assertIn("dtype=torch.float64", searched)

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
        self.assertIn("head = in0[:4496].view(562, 8, 512)", rem4)
        self.assertIn("for tile_r in hl.tile(562):", rem4)
        for j in range(4496, 4500):
            self.assertIn(f"in0[{j}, tile_x].to(torch.float64)", rem4)
        self.assertNotIn(".view(", small)
        self.assertIn("for tile_r in hl.tile(12):", small)
        self.assertIn("in0[tile_r, tile_x].to(torch.float64)", small)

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
    (TestExplicitCasts) or emulate_precision_casts rounds it."""

    def test_readers_take_the_computed_value(self):
        def readers(x, y):
            z = x + y
            m = z.abs().amax(-1)
            jumps = z >= 6, torch.floor(z), torch.isinf(z), torch.argmax(z, -1)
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

    def test_emulation_rounds_what_a_reduction_reads(self):
        # Inductor lowers addcmul without rounding its result.
        def first_max(a, b, c):
            z = torch.addcmul(a, b, c)
            return z, torch.argmax(z, -1)

        args = [cuda_tensor(64, 128, dtype=torch.bfloat16) for _ in range(3)]
        (code,) = helion_sources(first_max, *args, emulate_precision_casts=True)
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


if __name__ == "__main__":
    unittest.main()
