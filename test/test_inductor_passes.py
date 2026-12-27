from __future__ import annotations

import dataclasses
import functools
import importlib.metadata
import itertools
import operator
import os
import pathlib
import re
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING
import unittest
from unittest.mock import patch

import pytest
import sympy
import torch
from torch._dynamo import device_interface
from torch._dynamo.backends.registry import lookup_backend
from torch._dynamo.source import ConstantSource
from torch._higher_order_ops.foreach_map import foreach_map
from torch._inductor import config
from torch._inductor import ir
from torch._inductor import lowering as inductor_lowering
from torch._inductor import utils
from torch._inductor.analysis.device_info import datasheet_tops
from torch._inductor.choices import InductorChoices
from torch._inductor.codecache import PyCodeCache
from torch._inductor.codegen import common
from torch._inductor.codegen.mps import MetalScheduling
from torch._inductor.compile_fx import compile_fx
from torch._inductor.custom_graph_pass import CustomGraphModulePass
from torch._inductor.custom_graph_pass import CustomGraphPass
from torch._inductor.custom_graph_pass import get_custom_graph_passes
from torch._inductor.decomposition import select_decomp_table
from torch._inductor.fx_passes import pad_mm
from torch._inductor.fx_passes import post_grad as inductor_post_grad
from torch._inductor.graph import GraphLowering
from torch._inductor.pattern_matcher import compute_mutation_region_ids
from torch._inductor.scheduler import Scheduler
from torch._inductor.utils import fresh_cache
from torch._inductor.virtualized import V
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
from helion._compiler.inductor_matmul import MatmulRates
from helion._compiler.inductor_matmul import matmul_rates
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing import in_ref_eager_mode
from helion._testing import skipUnlessBackends
from helion._testing import skipUnlessCuteAvailable
from helion._testing import skipUnlessPackageMetadata
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.inductor_cpu import FAKE_MODE
from helion._testing.inductor_cpu import SOURCE_RE
from helion._testing.inductor_cpu import cuda_tensor
from helion._testing.inductor_cpu import fake_cuda
from helion._testing.inductor_cpu import helion_output_code
from helion._testing.inductor_cpu import helion_sources
from helion._testing.inductor_cpu import restored_triton_libdevice
from helion._testing.inductor_cpu import stock_inductor_fusion
from helion._testing.inductor_cpu import symbolic_size

if not requires_torch_version("2.16"):
    pytest.skip("helion.inductor needs torch 2.16", allow_module_level=True)

from itertools import starmap

from helion.autotuner.benchmark_prelude import PreludeRefused
from helion.autotuner.config_generation import ConfigGeneration
import helion.inductor
from helion.inductor import choices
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
from helion.inductor.fx_passes.post_grad import HelionPostGradPass
from helion.inductor.fx_passes.post_grad import HelionPostGradPrePass
from helion.inductor.fx_passes.post_grad import remove_matmul_padding
from helion.inductor.fx_passes.post_grad import reuse_matmul_padding
from helion.inductor.fx_passes.widened_products import multiply_before_widening
from helion.inductor.lowering import register_lowerings
from helion.inductor.lowering.cat import CAT
from helion.inductor.lowering.division_modes import DIV_MODES
from helion.inductor.lowering.division_modes import lowering_of_division_modes
from helion.inductor.lowering.max_pool_gradient import SCATTER_ADD
from helion.inductor.lowering.max_pool_gradient import max_pool_gradient
from helion.inductor.lowering.max_pool_gradient import pool_of
from helion.inductor.lowering.max_pool_gradient import positive_zero
from helion.inductor.lowering.max_pool_gradient import window_count
from helion.inductor.lowering.padded_softmax import ONLINE
from helion.inductor.lowering.reduction_order import REDUCTIONS
from helion.inductor.lowering.reduction_order import memory_order_permutation
from helion.inductor.lowering.softmax_division import DIV
from helion.inductor.lowering.transposed_pads import PAD
from helion.inductor.lowering.transposed_pads import lowering_of_pads
from helion.inductor.support import MIX_ORDER_FINISHES
from helion.inductor.support import MIX_ORDER_LAYOUTS
from helion.inductor.support import split_k_reduction
from helion.runtime.config import Config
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

    def test_choices_of_the_compiling_thread(self):
        # The autograd thread compiles the backward. A backward compiled there
        # with cuda_backend="triton" left Inductor's choices in V.choices, and
        # Helion then left every matmul to extern_kernels.mm().
        class Declines(InductorChoices):
            def use_native_matmul(self, mat1, mat2):
                return False

            def uuid(self):
                return "declines"

        a, b = (cuda_tensor(256, 256, dtype=torch.bfloat16) for _ in range(2))
        codes = []

        def compile_with(handler):
            V.set_choices_handler(handler)
            codes.append(helion_output_code(torch.mm, a, b))

        for handler in (InductorChoices(), Declines()):
            thread = threading.Thread(target=compile_with, args=(handler,))
            thread.start()
            thread.join()
        stock, own = codes
        self.assertIn("acc = torch.addmm(acc, tmp0, tmp1)", stock)
        # The user's own choices for the thread stay.
        self.assertIn("extern_kernels.mm(", own)
        self.assertNotIn("def kernel(", own)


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
        ops = [*REDUCTIONS, SCATTER_ADD, CAT, PAD, ONLINE, DIV, *DIV_MODES]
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

    def test_regrouped_rows_keep_their_pitch(self):
        def loss(x, w, b, i):
            y = F.linear(x, w, b).float()
            return F.cross_entropy(y.view(-1, w.size(0)), i.view(-1))

        # The [8, 512, 30522] logits are rows of [4096, 30522] whatever
        # their pitch, so they keep rows of 30528 as for a 2-D input.
        w = cuda_tensor(30522, 768, dtype=torch.bfloat16)
        b = cuda_tensor(30522, dtype=torch.bfloat16)
        for shape in ((4096, 768), (8, 512, 768)):
            with self.subTest(shape=shape):
                x = cuda_tensor(*shape, dtype=torch.bfloat16)
                i = cuda_tensor(*shape[:-1], dtype=torch.int64)
                code = helion_output_code(
                    loss, x, w, b, i, assert_indirect_indexing=False
                )
                self.assertIn("(4096, 30522), (30528, 1)", code)

    def test_returned_rows_keep_their_strides(self):
        # Eager returns contiguous rows, whose .view(-1) works.
        w = cuda_tensor(30522, 768, dtype=torch.bfloat16)
        b = cuda_tensor(30522, dtype=torch.bfloat16)
        x = cuda_tensor(8, 512, 768, dtype=torch.bfloat16)
        for fn in (F.linear, lambda x, w, b: F.linear(x, w, b).view(16, 256, -1)):
            with config.patch(comprehensive_padding=False):
                code = helion_output_code(fn, x, w, b)
            self.assertIn("(4096, 30522), (30522, 1)", code)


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

    def test_copied_slice(self):
        # copy_ reads the slice, which then is the part itself.
        def fn(a, b, out):
            x = torch.cat([a, b], -1)
            out.copy_(x[:, :32])
            return x.sum(-1)

        a, b = torch.randn(4, 32), torch.randn(4, 8)
        gm = make_fx(fn, tracing_mode="fake")(a, b, a.clone())
        self.assertTrue(split_cat_reductions(gm.graph, devices=("cpu",)))
        gm.recompile()
        out = torch.zeros_like(a)
        torch.testing.assert_close(gm(a, b, out), torch.cat([a, b], -1).sum(-1))
        torch.testing.assert_close(out, a)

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
    def test_attention_reads_views_of_one_product(self):
        attention = torch.ops.aten._scaled_dot_product_cudnn_attention.default

        def heads(x, w, b):
            # The projection of F.multi_head_attention_forward().
            y = F.linear(x, w, b).unflatten(-1, (3, 512)).unsqueeze(0)
            return y.transpose(0, -2).squeeze(-2).contiguous()

        def attend(qkv, causal=False):
            qkv = [t.view(77, 16, 64).transpose(0, 1).view(2, 8, 77, 64) for t in qkv]
            return attention(*qkv, None, False, 0.0, causal)[0]

        def infer(x, w, b):
            y = heads(x, w, b)
            return attend((y[0], y[1], y[2]))

        def train(x, w, b):
            # The gradient reads the same operands in a second op.
            q, k, v = heads(x, w, b)
            return attend((q, k, v)), attend((q, k, v), causal=True)

        x = cuda_tensor(77, 2, 512, dtype=torch.bfloat16)
        w = cuda_tensor(1536, 512, dtype=torch.bfloat16)
        b = cuda_tensor(1536, dtype=torch.bfloat16)
        for fn in (infer, train):
            with self.subTest(fn=fn.__name__):
                # Not three more kernels that copy [154, 512] each.
                (source,) = helion_sources(fn, x, w, b)
                self.assertIn("hl.tile([154, 1536])", source)

    def test_transform_read_by_several_products(self):
        def attention(x, pos, w, b):
            # The decoder of DETR adds positions to its queries and keys.
            y = x + pos
            q, k, v = map(F.linear, (y, y, x), w.chunk(3), b.chunk(3))
            return (q.view(-1, 8, 32).transpose(0, 1) * 0.5).contiguous(), k, v

        # Storing x + pos leaves Q and K to one tcgen05 kernel and V to
        # another: 7.9 us for 100 rows, against 3.9 for one loop with
        #     tmp2 = (tmp0 + tmp1).to(torch.bfloat16)
        # and the copy of Q to its heads. For 2100 rows, 9.5 us against 7.7
        # if Q and K, with the sum in their loop, are apart from V. For 3000
        # rows storing the sum would pay for Q and K alone.
        w, b = (cuda_tensor(768, *k, dtype=torch.bfloat16) for k in ((256,), ()))
        for m in (100, 300, 900, 2100, 3000):
            with self.subTest(m=m):
                x, pos = (cuda_tensor(m, 256, dtype=w.dtype) for _ in range(2))
                loop, _ = helion_sources(attention, x, pos, w, b)
                self.assertEqual(loop.count("torch.addmm("), 3)

        def activated(x, w, v):
            y = torch.relu(x)
            return y @ w.T, y @ v.T

        # The register tiles of a wide output repeat relu(x) and reread x:
        # 15.6 us in the loop, 11.0 with relu(x) stored.
        for m, n, k, kernels in ((512, 512, 512, 1), (2048, 1024, 1024, 2)):
            with self.subTest(m=m, n=n, k=k):
                x = cuda_tensor(m, k, dtype=torch.bfloat16)
                w, v = (cuda_tensor(n, k, dtype=x.dtype) for _ in range(2))
                self.assertEqual(len(helion_sources(activated, x, w, v)), kernels)

    def test_transform_that_register_mma_cannot_compute(self):
        def matrix(m, n, dtype=torch.bfloat16):
            return cuda_tensor(m, n, dtype=dtype)

        def products(transform):
            def fn(x, other, w, v):
                y = transform(x, other)
                return y @ w.T, y @ v.T

            return fn

        # Register MMA computes x + p in its loads, 16 columns of K at a time.
        # It has no form for a partial last tile, nor for rows that an index
        # selects, a mask or a bool tensor. Two products would then run on
        # scalar threads: 33.6 us for K = 1000, against 5.6 with x + p stored.
        # For K = 24 that loop takes 1.4 us and storing x + p 2.9.
        index = cuda_tensor(300, dtype=torch.int64)
        cases = (
            ("sum", 1008, matrix(300, 1008), operator.add, 1),
            ("sum", 1000, matrix(300, 1000), operator.add, 2),
            ("sum", 200, matrix(300, 200), operator.add, 2),
            ("sum", 24, matrix(300, 24), operator.add, 1),
            ("rows", 256, index, operator.getitem, 2),
            ("rows", 64, index, operator.getitem, 1),
            ("mask", 256, matrix(300, 256, torch.bool), operator.mul, 2),
            ("cat", 256, matrix(300, 256), lambda x, p: torch.cat([x, p], -1), 2),
        )
        for name, k, other, transform, kernels in cases:
            with self.subTest(name=name, k=k):
                columns = 2 * k if name == "cat" else k
                w, v = matrix(256, columns), matrix(256, columns)
                sources = helion_sources(
                    products(transform),
                    matrix(300, k),
                    other,
                    w,
                    v,
                    assert_indirect_indexing=False,
                )
                self.assertEqual(len(sources), kernels)
                self.assertEqual(
                    max(source.count("torch.addmm(") for source in sources), 2
                )

    def test_tf32_loop_that_computes_a_shared_operand(self):
        def products(transform):
            def fn(x, p, w, v):
                y = transform(x, p)
                return y @ w.T, y @ v.T

            return fn

        # The plan of a TF32 loop listed no tiles to price, and Inductor failed
        # with "min() iterable argument is empty". Register MMA can add two FP32
        # tiles in its loads, but has no pass that rewrites a single one.
        cases = (
            ("sum", 304, 256, operator.add, 1),
            ("sum", 4096, 256, operator.add, 1),
            ("relu", 304, 256, lambda x, p: x.relu(), 2),
            ("relu", 32, 1024, lambda x, p: x.relu(), 2),
            ("relu", 64, 64, lambda x, p: x.relu(), 1),
        )
        with patch.object(torch.backends.cuda, "matmul", fp32_precision="tf32"):
            for name, m, k, transform, kernels in cases:
                with self.subTest(name=name, m=m, k=k):
                    x, w = cuda_tensor(m, k), cuda_tensor(min(m, 256), k)
                    sources = helion_sources(products(transform), x, x, w, w)
                    self.assertEqual(len(sources), kernels)

    def test_products_that_share_an_input_cast_their_weights(self):
        def qkv(x, *weights):
            # Autocast converts x again for every product.
            half = torch.bfloat16
            return tuple(F.linear(x.to(half), w.to(half)) for w in weights)

        def widened(x, w, v):
            q, k = qkv(x, w, v)
            return q, k.double()

        # Three casts cost more than small products gain from tcgen05, which
        # needs them stored: 11.9 us instead of 4.9 for 197 rows of 384. For
        # 1024 rows of 768 it is 16.3 instead of 21.2. Rows of 4096 take the
        # loop of all three twice as long as the stored ones.
        full, half = torch.float32, torch.bfloat16
        for dtype, count, m, n, k, joined in (
            (full, 3, 392, 128, 256, True),
            (full, 3, 197, 384, 384, True),
            (full, 3, 1024, 768, 768, False),
            (full, 3, 132, 4096, 4096, False),
            (half, 3, 197, 384, 384, True),
            (half, 3, 1024, 768, 768, False),
            # A single product has two casts if x is FP32 too.
            (full, 1, 197, 384, 384, True),
            (full, 1, 1024, 768, 768, False),
        ):
            with self.subTest(dtype=dtype, count=count, m=m, n=n):
                x = cuda_tensor(m, k, dtype=dtype)
                weights = [cuda_tensor(n, k) for _ in range(count)]
                sources = helion_sources(qkv, x, *weights)
                products = [s for s in sources if "torch.addmm(" in s]
                if joined:
                    self.assertEqual(products, sources)
                    self.assertEqual(len(sources), 1)
                    self.assertEqual(sources[0].count("torch.addmm("), count)
                for source in products:
                    loads = source[source.index("tile_r") : source.index("addmm(")]
                    self.assertEqual(".to(torch.bfloat16)" in loads, joined)

        # y @ y reads the rows and the columns of x, so its cast is stored.
        def squared(x, w):
            y = x.to(half)
            return y @ y, y @ w

        x, w = cuda_tensor(384, 384), cuda_tensor(384, 384, dtype=half)
        cast, dots = helion_sources(squared, x, w)
        self.assertNotIn("torch.addmm(", cast)
        self.assertEqual(dots.count("torch.addmm("), 2)

        # The products of a sum share no input, and one loop casts all weights.
        def added(x0, w0, x1, w1, x2, w2):
            pairs = ((x0, w0), (x1, w1), (x2, w2))
            y0, y1, y2 = (x @ w.to(half) for x, w in pairs)
            return y0 + y1 + y2

        pair = (100, 384, half), (384, 256, full)
        (source,) = helion_sources(
            added, *(cuda_tensor(m, n, dtype=d) for m, n, d in 3 * pair)
        )
        self.assertEqual(source.count("torch.addmm("), 3)
        # That loop stores no FP64.
        x, w = cuda_tensor(392, 256), cuda_tensor(128, 256)
        sources = helion_sources(widened, x, w, w)
        self.assertEqual([s.count("torch.addmm(") for s in sources], [2, 0])

    def test_shared_scalar_load_cost(self):
        def products(x, g, u):
            return (x @ g).relu() * (x @ u)

        def counts(m, effort="quick"):
            x = cuda_tensor(m, 256)
            g, u = [cuda_tensor(256, 1024) for _ in range(2)]
            sources = helion_sources(
                products, x, g, u, autotune_effort=effort, shape_padding=False
            )
            return [s.count("torch.addmm(") for s in sources]

        rates = MatmulRates(scalar=40e12, bandwidth=7e12, mma=40e12)
        with (
            patch("helion.inductor.choices.matmul_rates", return_value=rates),
            patch.object(torch.backends.cuda, "matmul", fp32_precision="ieee"),
        ):
            # Each K step reads x, g and u. At 32 rows even all three
            # loads cost less than a launch. At 64 ignoring the shared
            # input would still leave both dots in one loop.
            self.assertEqual(counts(32), [2])
            self.assertEqual(counts(64), [1, 1])
            self.assertEqual(counts(128), [1, 1])
            # Without a search, a lone product also updates scalars.
            self.assertEqual(counts(128, "none"), [2])
        with patch.object(torch.backends.cuda, "matmul", fp32_precision="tf32"):
            self.assertEqual(counts(32), [1, 1])

    def test_shared_tf32_loop_cost(self):
        def triple(x, a, b, c):
            return x @ a.T, x @ b.T, x @ c.T

        def gate(x, a, b):
            return torch.nn.functional.silu(x @ a.T) * (x @ b.T)

        def counts(fn, m, n, k, num):
            args = [cuda_tensor(m, k)] + [cuda_tensor(n, k) for _ in range(num)]
            sources = helion_sources(fn, *args, shape_padding=False)
            # Identical calls to a single-product kernel can reuse its source.
            return max(s.count("torch.addmm(") for s in sources)

        rates = MatmulRates(scalar=40e12, bandwidth=7.1e12, mma=625e12)
        with (
            patch("helion.inductor.choices.matmul_rates", return_value=rates),
            patch.object(torch.backends.cuda, "matmul", fp32_precision="tf32"),
        ):
            # Three arrays can share a warp loop while a standalone
            # tcgen05 grid has less than a wave. More K work admits
            # wider split-K seeds, amortizing separate launches.
            self.assertEqual(counts(triple, 32, 256, 256, 3), 3)
            self.assertEqual(counts(triple, 512, 1024, 256, 3), 3)
            self.assertEqual(counts(triple, 512, 1024, 1024, 3), 1)
            # A longer K can spread a short output grid across SMs.
            self.assertEqual(counts(triple, 256, 256, 4096, 3), 1)
            # A combined pointwise store can take the region emitter.
            self.assertEqual(counts(gate, 512, 1024, 1024, 2), 2)

    def test_tf32_region_tile(self):
        def plan(m, n, k):
            return inductor_plan.matmul_plan(
                MatmulFacts(
                    torch.float32,
                    torch.float32,
                    True,
                    10,
                    152,
                    m=m,
                    n=n,
                    k=k,
                    a_strides=(k, 1),
                    b_strides=(1, k),
                    member_strides=((1, k), (1, k)),
                    shared_rhs=False,
                    combined_rows=(n * 4,),
                    products_per_loop=(2,),
                )
            )

        # The standalone dot can zero-fill a tile. A region cannot.
        self.assertEqual(plan(192, 96, 1024).tile.loop_tile, (64, 32))

        def mixed(x, a, b, c):
            return torch.nn.functional.silu(x @ a.T) * (x @ b.T), x @ c.T

        rates = MatmulRates(scalar=40e12, bandwidth=7.1e12, mma=625e12)
        with (
            patch("helion.inductor.choices.matmul_rates", return_value=rates),
            patch.object(torch.backends.cuda, "matmul", fp32_precision="tf32"),
        ):
            args = [cuda_tensor(1024, 448) for _ in range(4)]
            sources = helion_sources(mixed, *args, shape_padding=False)
            # The derived output still selects a region when a
            # third dot stores its result separately.
            self.assertEqual(max(s.count("torch.addmm(") for s in sources), 3)

    def test_tf32_shared_loads(self):
        def gate(x, a, b, offset):
            u = x[:, offset : offset + 256]
            return (u @ a.T).relu() * (u @ b.T)

        def expanded(x, a, b):
            return x @ a.expand(1024, -1).T, x @ b.T

        with patch.object(torch.backends.cuda, "matmul", fp32_precision="tf32"):
            x = cuda_tensor(512, 260)
            a, b = [cuda_tensor(1024, 256) for _ in range(2)]
            for offset, expected in ((0, 2), (1, 1), (4, 2)):
                src = helion_sources(gate, x, a, b, offset, shape_padding=False)
                self.assertEqual(max(s.count("torch.addmm(") for s in src), expected)
            src = helion_sources(
                expanded,
                cuda_tensor(512, 256),
                cuda_tensor(1, 256),
                b,
                shape_padding=False,
            )
            self.assertEqual(max(s.count("torch.addmm(") for s in src), 1)

    def test_independent_scalar_loops(self):
        def backward(a, w, b, u, x, scale):
            return (x + a @ w + b @ u) * scale

        def counts(k, effort="quick"):
            a, b = [cuda_tensor(128, k) for _ in range(2)]
            w, u = [cuda_tensor(k, 256) for _ in range(2)]
            src = helion_sources(
                backward,
                a,
                w,
                b,
                u,
                cuda_tensor(128, 256),
                cuda_tensor(256),
                autotune_effort=effort,
                shape_padding=False,
            )
            return [s.count("torch.addmm(") for s in src]

        rates = MatmulRates(scalar=40e12, bandwidth=7.1e12, mma=40e12)
        with (
            patch("helion.inductor.choices.matmul_rates", return_value=rates),
            patch.object(torch.backends.cuda, "matmul", fp32_precision="ieee"),
        ):
            # Two serial loops have two loads and one dependent
            # update each. For short loops keep the sum on chip.
            self.assertEqual(counts(128), [2])
            self.assertEqual(counts(256), [1, 1])
            self.assertEqual(counts(256, "none"), [2])

            # So do loops of one and of two products.
            a, b = [cuda_tensor(128, 512) for _ in range(2)]
            w, u, v = [cuda_tensor(512, 384) for _ in range(3)]
            (code,) = helion_sources(
                lambda a, b, w, u, v: (a @ w).relu() * (b @ u) * (b @ v), a, b, w, u, v
            )
            self.assertEqual(code.count("torch.addmm("), 3)

    def test_shared_padded_operand_simt(self):
        def products(x, g, u, b, c):
            return torch.addmm(b, x, g).relu() * torch.addmm(c, x, u)

        # Keep the gap between rows that an aligned allocation can leave.
        x = aten.slice.Tensor(cuda_tensor(192, 512), 1, 0, 508)
        g, u = [cuda_tensor(508, 256) for _ in range(2)]
        b, c = [cuda_tensor(256) for _ in range(2)]
        with patch.object(torch.backends.cuda, "matmul", fp32_precision="ieee"):
            sources = helion_sources(
                products, x, g, u, b, c, autotune_effort="quick", shape_padding=False
            )
            a, w, v = [cuda_tensor(32, 32) for _ in range(3)]
            biases = [cuda_tensor(32) for _ in range(2)]
            (whole,) = helion_sources(products, a, w, v, *biases, shape_padding=False)
        self.assertEqual(whole.count("torch.mm("), 2)
        self.assertEqual([s.count("torch.addmm(") for s in sources], [1, 1])

    def test_batched_products_sharing_an_input(self):
        def products(a, w, v):
            y = torch.nn.functional.gelu(a)
            return y @ w, y @ v

        for dtype in (torch.bfloat16, torch.float32):
            a = cuda_tensor(4, 480, 1024, dtype=dtype)
            w, v = [cuda_tensor(4, 1024, 1024, dtype=dtype).mT for _ in range(2)]
            with (
                self.subTest(dtype=dtype),
                patch.object(torch.backends.cuda, "matmul", fp32_precision="tf32"),
            ):
                sources = helion_sources(products, a, w, v, shape_padding=False)
                # The two bmm calls can reuse the same kernel definition. Its
                # loop has just one accumulator and can use a tensor-core dot.
                self.assertTrue(any("torch.baddbmm(" in src for src in sources))
                for src in sources:
                    self.assertLessEqual(src.count("torch.baddbmm("), 1)

    def test_disjoint_products_with_common_epilogue(self):
        def fn(a, g, b, u):
            return torch.nn.functional.silu(a @ g) * (b @ u)

        def products(m, n, k):
            a, b = [cuda_tensor(m, k, dtype=torch.bfloat16) for _ in range(2)]
            g, u = [cuda_tensor(k, n, dtype=a.dtype) for _ in range(2)]
            return helion_sources(fn, a, g, b, u, shape_padding=False)

        first, second = products(256, 768, 1024)
        for source in (first, second):
            self.assertEqual(source.count("torch.addmm("), 1)
        # Even the same pair stays together at a high launch cost.
        rates = MatmulRates(scalar=40e12, bandwidth=7e12, mma=1e15, launch=1e-3)
        with patch("helion.inductor.choices.matmul_rates", return_value=rates):
            (joint,) = products(256, 768, 1024)
            self.assertEqual(joint.count("torch.addmm("), 2)
        # The extra launch alone costs more than rereading these inputs.
        (short,) = products(128, 256, 64)
        self.assertEqual(short.count("torch.addmm("), 2)
        (medium,) = products(128, 256, 128)
        self.assertEqual(medium.count("torch.addmm("), 2)
        # Going from K=64 to K=256 quadruples the inputs per SM on
        # this grid. Separate products can choose independent grids.
        self.assertEqual(len(products(128, 256, 256)), 2)
        # There is no tiled plan to preserve for a tiny product.
        (small,) = products(32, 32, 32)
        self.assertEqual(small.count("torch.mm("), 2)

    def test_products_in_two_loops(self):
        def fn(a, b, c, g, u, w):
            return (a @ g).relu() * (b @ u) * (c @ w)

        def products(m, n, k):
            inputs = [cuda_tensor(m, k, dtype=torch.float16) for _ in range(3)]
            weights = [cuda_tensor(k, n, dtype=torch.float16) for _ in range(3)]
            return helion_sources(fn, *inputs, *weights, shape_padding=False)

        # The second loop would contain both acc1 and acc2. Keep the
        # inexpensive pair, but give each product its own K loop.
        for shape in ((256, 512, 64), (128, 256, 64)):
            sources = products(*shape)
            self.assertEqual(sorted(s.count("torch.addmm(") for s in sources), [1, 2])
            for source in sources:
                self.assertEqual(
                    source.count("for tile_r in"), source.count("torch.addmm(")
                )

        # A launch can still cost more than all three scalar dots.
        (joint,) = products(128, 256, 16)
        self.assertEqual(joint.count("torch.addmm("), 3)
        self.assertEqual(joint.count("for tile_r in"), 2)

    def test_pair_keeps_a_tensor_core_tile_apart(self):
        """No tcgen05 pipeline takes a second K loop. One kernel for a @ w + b @ u
        runs warp MMAs on 32 x 32 tiles, whatever the edges of the output."""

        def dots(fn, *args):
            code = helion_output_code(fn, *args, shape_padding=False)
            sources = dict(re.findall(r'(?s)(\w+)_source = """(.*?)\n"""', code))
            calls = re.findall(r"^ +(helion_fused_\w+)\(", code, re.MULTILINE)
            counts = [sources[name].count("torch.addmm(") for name in calls]
            return sorted(n for n in counts if n)

        def bf16(*size):
            return cuda_tensor(*size, dtype=torch.bfloat16)

        def pair(a, w, b, u, x):
            return a @ w + b @ u + x

        def three(a, w, u, v, x):
            return (a @ w.T) * torch.addmm(x, a, u.T) * (a @ v.T)

        for (m, n, k), gap, expected in (
            # Attention with 127 tokens: 21.1 us together, 12.3 us apart.
            ((2048, 127, 512), 0, [1, 1]),
            ((768, 154, 320), 0, [1, 1]),
            ((1024, 1024, 64), 0, [1, 1]),
            # One launch costs more than the rereads of a short K.
            ((2048, 127, 64), 0, [2]),
            ((512, 512, 64), 0, [2]),
            # TMA cannot read rows of k + 3 values: 14.4 us together, 7.6 us
            # apart, and 4.2 us against 4.6 us.
            ((1024, 1024, 256), 3, [1, 1]),
            ((512, 512, 64), 3, [2]),
        ):
            with self.subTest(shape=(m, n, k), gap=gap):
                a, b = [bf16(m, k + gap)[:, :k] for _ in range(2)]
                args = a, bf16(k, n), b, bf16(k, n), bf16(m, n)
                self.assertEqual(dots(pair, *args), expected)
        # The products read a and its aligned copy. Two updates of one loop
        # then share no operand and accumulate scalars: 638.5 us, 42.6 us apart.
        weights = [bf16(242, 628) for _ in range(3)]
        args = bf16(2048, 630)[:, :628], *weights, bf16(2048, 242)
        self.assertEqual(dots(three, *args), [1, 1, 1])

        def biased(c, a, w, d, b, u):
            return torch.addmm(c, a, w) + torch.nn.functional.linear(b, u, d)

        def third(a, w, u, v):
            return torch.tanh((a @ w.T) * (a @ v) * (a @ u.T))

        # Tiles of 16 rows or columns have no warp MMA for two loops: 63.4 us
        # together, 21.1 us apart.
        for m, n in ((15, 5516), (5516, 15)):
            with self.subTest(shape=(m, n)):
                args = bf16(m, n), bf16(m, 440), bf16(440, n), bf16(n)
                args = *args, bf16(m, 440), bf16(n, 440)
                self.assertEqual(dots(biased, *args), [1, 1])
        # Nor does a loop that reads every other column of v: 5552 us, and
        # 98.8 us in three kernels.
        weights = bf16(366, 4244), bf16(366, 4244), bf16(4244, 732)[:, ::2]
        self.assertEqual(dots(third, bf16(3364, 4244), *weights), [1, 1, 1])

    def test_few_outputs_share_a_loop(self):
        """TMA cannot read the 203 values in each row of x. For few outputs the
        loads of the threads cost less than another kernel."""

        def total(x, w, v):
            return x @ w + x @ v

        for m, n, dots in ((4, 1000, 2), (2, 1000, 2), (16, 256, 2), (128, 1000, 1)):
            with self.subTest(m=m, n=n):
                x = cuda_tensor(m, 203, dtype=torch.bfloat16)
                w, v = [cuda_tensor(203, n, dtype=x.dtype) for _ in range(2)]
                sources = helion_sources(total, x, w, v, shape_padding=False)
                self.assertEqual(max(s.count("torch.addmm(") for s in sources), dots)

    def test_products_of_few_columns(self):
        """A tcgen05 tile of 8 columns takes 4 only through TMA, which cannot read
        rows of w that are 8 bytes apart. A kernel per product then gains nothing."""

        def dots(fn, *args):
            sources = helion_sources(fn, *args, shape_padding=False)
            return sorted(n for s in sources if (n := s.count("torch.addmm(")))

        def bf16(*size, gap=0):
            wide = cuda_tensor(*size[:-1], size[-1] + gap, dtype=torch.bfloat16)
            return wide[:, : size[-1]]

        def pair(a, b, w, u):
            return a @ w + b @ u

        def shared(a, b, w, u):
            return a @ w + a @ u

        for n, gap, fn, expected in (
            # Threads read in1[tile_r, tile_x] in any kernel.
            (4, 0, pair, [2]),
            (4, 0, shared, [2]),
            (3, 0, pair, [2]),
            # TMA reads rows that are 16 bytes apart.
            (4, 4, pair, [1, 1]),
            # 6 columns take the tile of 8 with rows that a warp copies.
            (6, 0, pair, [1, 1]),
        ):
            with self.subTest(n=n, gap=gap, fn=fn.__name__):
                a, b = [bf16(4096, 1000) for _ in range(2)]
                w, u = [bf16(1000, n, gap=gap) for _ in range(2)]
                self.assertEqual(dots(fn, a, b, w, u), expected)

    def test_gate_over_few_columns(self):
        def gate(x, w, v):
            return torch.nn.functional.silu(x @ w) * (x @ v)

        def together(m, n, k, *, k_major=False):
            shape = (n, k) if k_major else (k, n)
            w, v = [cuda_tensor(*shape, dtype=torch.float16) for _ in range(2)]
            if k_major:
                w, v = w.T, v.T
            x = cuda_tensor(m, k, dtype=w.dtype)
            sources = helion_sources(gate, x, w, v, shape_padding=False)
            return max(s.count("torch.addmm(") for s in sources) == 2

        # Rows of w and v split the columns of a tcgen05 stage, and each half
        # needs 64 of them. For 32 columns the pair took 147.6 us in one kernel
        # and 7.0 us in two.
        self.assertFalse(together(4096, 32, 1024))
        self.assertTrue(together(4096, 64, 1024))
        # Columns of w.T are contiguous in K, so either half can be narrower.
        self.assertTrue(together(4096, 32, 1024, k_major=True))

    def test_disjoint_products_with_side_stores(self):
        def fn(a, w, b, u, c, v, residual, scale):
            x, y, z = a @ w, b @ u, c @ v
            return x, y, z, (residual + x + y + z) * scale

        args = [
            cuda_tensor(m, 256, dtype=torch.bfloat16)
            for _ in range(3)
            for m in (128, 256)
        ]
        for effort in ("none", "full"):
            sources = helion_sources(
                fn,
                *args,
                cuda_tensor(128, 256),
                cuda_tensor(256),
                autotune_effort=effort,
            )
            # Two identical calls can reuse a single kernel definition.
            self.assertTrue(sources)
            for source in sources:
                self.assertEqual(source.count("torch.addmm("), 1)

        # Precision emulation keeps all three BF16 rounding points,
        # including the final product before the common FP32 addition.
        code = helion_output_code(
            fn,
            *args,
            cuda_tensor(128, 256),
            cuda_tensor(256),
            emulate_precision_casts=True,
        )
        self.assertEqual(code.count("extern_kernels.mm("), 3)
        (epilogue,) = SOURCE_RE.findall(code)
        self.assertEqual(epilogue.count("].to(torch.float32)"), 3)

    def test_products_read_different_views(self):
        def fn(x, g, u):
            return (x @ g).relu() * (x.T @ u)

        # The same buffer name does not imply a common tile of x. No tcgen05
        # producer loads rows of x and of x.T in one K loop. Register MMA
        # does, and one kernel suits a small output.
        for n, dots in ((512, [2]), (1024, [1, 1])):
            with self.subTest(n=n):
                x, g, u = [cuda_tensor(n, n, dtype=torch.bfloat16) for _ in range(3)]
                sources = helion_sources(fn, x, g, u, shape_padding=False)
                self.assertEqual([s.count("torch.addmm(") for s in sources], dots)

    def test_only_two_products_share_an_operand(self):
        def fn(x, y, g, u, w):
            return (x @ g).relu() * (x @ u) * (y @ w)

        x, y = [cuda_tensor(256, 512, dtype=torch.bfloat16) for _ in range(2)]
        g, u, w = [cuda_tensor(512, 256, dtype=x.dtype) for _ in range(3)]
        sources = helion_sources(fn, x, y, g, u, w, shape_padding=False)
        self.assertEqual(sorted(s.count("torch.addmm(") for s in sources), [1, 2])
        self.assertTrue(all(s.count("for tile_r in") == 1 for s in sources))

    def test_disjoint_simt_products(self):
        def fn(a, b, c, g, u, w):
            return (a @ g).relu() * (b @ u) * (c @ w)

        inputs = [cuda_tensor(128, 512) for _ in range(3)]
        weights = [cuda_tensor(512, 384) for _ in range(3)]
        with patch.object(torch.backends.cuda, "matmul", fp32_precision="ieee"):
            sources = helion_sources(
                fn, *inputs, *weights, autotune_effort="quick", shape_padding=False
            )
        # The first two products reuse one standalone kernel. Each
        # dot can now use register blocking, including the last one.
        self.assertEqual([s.count("torch.addmm(") for s in sources], [1, 1])
        for source in sources:
            self.assertEqual(
                source.count("for tile_r in"), source.count("torch.addmm(")
            )

    def test_joint_loop_with_common_epilogue(self):
        def left(a, g, u):
            return (a @ g).relu() * (a @ u)

        def right(a, b, g):
            return (a @ g).relu() * (b @ g)

        a, b = [cuda_tensor(256, 1024, dtype=torch.bfloat16) for _ in range(2)]
        g, u = [cuda_tensor(1024, 768, dtype=a.dtype) for _ in range(2)]
        for fn, args in ((left, (a, g, u)), (right, (a, b, g))):
            with self.subTest(fn=fn):
                (source,) = helion_sources(fn, *args)
                self.assertEqual(source.count("for tile_r in"), 1)
                self.assertEqual(source.count("torch.addmm("), 2)

    def test_thread_loaded_shared_products(self):
        def products(x, *weights):
            return tuple(x @ w for w in weights)

        # The members producer needs aligned rows. A single loop with
        # four warp MMA updates can instead read x[:, 1:] with threads.
        # On a wider grid the weight reloads make separate dots cheaper.
        for m, k, n, count, updates in (
            (128, 16, 131, 4, 4),
            (512, 64, 331, 4, 4),
            (183, 232, 2048, 3, 1),
        ):
            with self.subTest(m=m, k=k, n=n):
                x = cuda_tensor(m, k + 1, dtype=torch.float16).as_strided(
                    (m, k), (k + 1, 1), 1
                )
                weights = [cuda_tensor(n, k, dtype=x.dtype).t() for _ in range(count)]
                sources = helion_sources(products, x, *weights, shape_padding=False)
                self.assertEqual(max(s.count("torch.addmm(") for s in sources), updates)

        # The members producer has no tile of eight columns either. The
        # warp DAG takes 1.8 us for both products, two kernels 3.7.
        a = cuda_tensor(128, 768, dtype=torch.bfloat16)
        w, v = [cuda_tensor(768, 8, dtype=a.dtype) for _ in range(2)]
        (source,) = helion_sources(products, a, w, v, shape_padding=False)
        self.assertEqual(source.count("torch.addmm("), 2)

        def biased(x, w, v, b, c):
            return F.linear(x, w.mT, b), F.linear(x, v.mT, c)

        def reread(*args):
            y, z = biased(*args)
            return y.float().amin(-1), z.float().amin(-1), F.silu(y), F.silu(z)

        # Each product may add a bias of its own, and another kernel may read
        # both back from rows with padding. One loop takes 3.5 us for
        # 300 x 250 outputs. Two kernels take 9.9.
        for fn, m, n, k in ((biased, 300, 250, 256), (reread, 1000, 36, 64)):
            with self.subTest(fn=fn.__name__):
                x = cuda_tensor(m, k, dtype=torch.bfloat16)
                w, v = [cuda_tensor(k, n, dtype=x.dtype) for _ in range(2)]
                b, c = [cuda_tensor(n, dtype=x.dtype) for _ in range(2)]
                loop, *_ = helion_sources(fn, x, w, v, b, c)
                self.assertEqual(loop.count("torch.addmm("), 2)

        def transposed(x, w, v, b, c):
            y = x[:, :13701].mT
            return F.linear(y, w, b), F.linear(y, v, c)

        # Threads of the loop store 27 M elements by pairs, in 28.5 us. The
        # rows of 1000 elements suit the TMA stores of two kernels, 12.6 us.
        x = cuda_tensor(32, 13704, dtype=torch.bfloat16)
        w, v = [cuda_tensor(1000, 32, dtype=x.dtype) for _ in range(2)]
        b, c = [cuda_tensor(1000, dtype=x.dtype) for _ in range(2)]
        for source in helion_sources(transposed, x, w, v, b, c):
            self.assertEqual(source.count("torch.addmm("), 1)

    def test_integer_stores_beside_a_product(self):
        # Tensor cores cannot divide integers or shift them by a tensor. One
        # kernel of both results would have no config that compiles.
        def fn(op, a, w, x, s):
            return op(x, s), a @ w.T + x.float()

        def where(x, s):
            return torch.where(x > s, x, s)

        a = cuda_tensor(127, 512, dtype=torch.bfloat16)
        w = cuda_tensor(384, 512, dtype=a.dtype)
        for dtype, op, kernels in (
            (torch.int32, operator.lshift, 2),
            (torch.int32, lambda x, s: x << 3, 1),
            (torch.int32, lambda x, s: x // 7, 2),
            (torch.int32, lambda x, s: torch.fmod(x, 7), 1),
            (torch.int32, torch.fmod, 2),
            (torch.int32, torch.maximum, 2),
            (torch.int8, torch.maximum, 1),
            (torch.int32, lambda x, s: torch.maximum(x > 0, s > 0), 1),
            (torch.int32, where, 2),
            (torch.bfloat16, where, 1),
        ):
            with self.subTest(dtype=dtype, op=op, kernels=kernels):
                x, s = [cuda_tensor(127, 384, dtype=dtype) for _ in range(2)]
                sources = helion_sources(functools.partial(fn, op), a, w, x, s)
                self.assertEqual(len(sources), kernels)

    def test_independent_stores_without_a_persistent_grid(self):
        def separate(a, g, u):
            return a @ g.t(), a @ u.t()

        def together(a, g, u):
            return (a @ g.t()).relu() * (a @ u.t())

        def shared_right(a, b, g):
            return a @ g.t(), b @ g.t()

        def biased(a, g, u, b):
            return F.linear(a, g, b), F.linear(a, u, b)

        def matrix(m, k=2048):
            return cuda_tensor(m, k, dtype=torch.float16)

        # 278 x 512 outputs fit one wave of 32 x 32 tiles. One loop on
        # register MMA then runs both products,
        #     acc = torch.addmm(acc, tmp0, tmp1)
        #     acc1 = torch.addmm(acc1, tmp0, tmp2)
        # in 6.9 us instead of 12.3 (GB300). The larger grids share the
        # loop on CTA pairs.
        g, u = matrix(512), matrix(512)
        a, b = matrix(278), matrix(278)
        deep = [matrix(m, 4096) for m in (2000, 256, 256)]
        deep.append(cuda_tensor(256, dtype=torch.float16))
        for fn, args, dots in (
            (separate, (a, g, u), 2),
            (biased, deep, 2),
            (together, (a, g, u), 2),
            (shared_right, (a, b, g), 2),
            (separate, (matrix(1001), g, u), 2),
        ):
            with self.subTest(fn=fn, m=args[0].shape[0]):
                (source,) = helion_sources(fn, *args, shape_padding=False)
                self.assertEqual(source.count("torch.addmm("), dots)

    def test_products_that_register_mma_runs_together(self):
        def two(x, w, v):
            return x.tanh() @ w.T, x.abs() @ v.T

        def check(updates, fn, *shapes, dtype=torch.float32, effort="quick"):
            args = [cuda_tensor(*shape, dtype=dtype) for shape in shapes]
            sources = helion_sources(fn, *args, autotune_effort=effort)
            self.assertEqual(max(s.count("torch.addmm(") for s in sources), updates)

        with patch.object(torch.backends.cuda, "matmul", fp32_precision="tf32"):
            # tcgen05 takes no TF32 product of 8 or 16 columns. In two kernels,
            # scalar threads ran each: 50 us for 8192 rows instead of 4.
            check(
                2,
                lambda x, w, v: (x @ w.T).softmax(-1) * (x @ v.T),
                (8192, 128),
                (16, 128),
                (16, 128),
            )
            check(
                2,
                lambda x, y, w: torch.stack([x @ w.T, y @ w.T], -1).sum(),
                (32000, 1024),
                (32000, 1024),
                (8, 1024),
            )
            # Register MMA rewrites no TF32 tile. Each of these products runs
            # on tensor cores alone. A loop of 60 x 64 outputs is short enough.
            check(1, two, (128, 96), (768, 96), (768, 96))
            check(2, two, (60, 1000), (64, 1000), (64, 1000))
            # Without a search each would default to scalar threads: 65 us in
            # two kernels, 46 in one loop.
            check(2, two, (128, 96), (768, 96), (768, 96), effort="none")

        # In 16 bits each of them defaults to tcgen05 if 64 divides M, N and K.
        def widened(x, w, v):
            return x.relu() @ w.T, (x.abs() @ v.T).double()

        for m, updates in ((1024, 1), (100, 2)):
            shapes = (m, 256), (768, 256), (768, 256)
            check(updates, widened, *shapes, dtype=torch.bfloat16, effort="none")
        with patch.object(torch.backends.cuda, "matmul", fp32_precision="tf32"):
            # The products share w, so tanh(x) and tanh(y) are stored.
            check(
                3,
                lambda x, y, z, w: (x.tanh() @ w.T, y.tanh() @ w.T, z @ w.T),
                (128, 128),
                (128, 128),
                (128, 128),
                (1024, 128),
            )
        # It stores no FP64 either, which would leave the loop to scalar threads:
        #     out1[tile_y, tile_x] = acc1.to(torch.float64)
        check(
            2,
            lambda x, w, v: (x @ w.T, (x @ v.T).view(8, 49, 128).double()),
            (392, 256),
            (128, 256),
            (128, 256),
            dtype=torch.bfloat16,
        )

    def test_converted_member_loads(self):
        def f(x, a, b, c):
            return tuple(x @ w.to(x.dtype).T for w in (a, b, c))

        # tcgen05 has no persistent grid on this edge and cannot load
        # FP32 rows. The warp MMA DAG predicates the edge and stages a
        # cast in the K loop.
        for dtype in (torch.bfloat16, torch.float16):
            x = cuda_tensor(260, 256, dtype=dtype)
            for source in (dtype, torch.float32):
                with self.subTest(dtype=dtype, source=source):
                    weights = [cuda_tensor(256, 256, dtype=source) for _ in range(3)]
                    (kernel,) = helion_sources(f, x, *weights, shape_padding=False)
                    self.assertEqual(kernel.count("torch.addmm("), 3)

    def test_stacked_product_stores(self):
        def shared_left(x, w, v):
            return torch.stack([x @ w, x @ v], dim=-1)

        def shared_right(x, y, w):
            return torch.stack([x @ w, y @ w], dim=-1)

        def matrix(m, n):
            return cuda_tensor(m, n, dtype=torch.bfloat16)

        # Each destination is a matrix even though its columns are
        # two elements apart. Its partner owns the intervening elements.
        for k, dots in ((256, 2), (257, 1)):
            x, y = matrix(512, k), matrix(512, k)
            w, v = matrix(k, 384), matrix(k, 384)
            for fn, args in ((shared_left, (x, w, v)), (shared_right, (x, y, w))):
                with self.subTest(k=k, fn=fn.__name__):
                    sources = helion_sources(fn, *args, shape_padding=False)
                    self.assertEqual(
                        max(s.count("torch.addmm(") for s in sources), dots
                    )

    def test_shared_product_stores(self):
        def separate(a, g, u):
            return a @ g.t(), a @ u.t()

        def several(a, g, u):
            x, y = a @ g.t(), a @ u.t()
            return x * y, x + y

        def single(a, g, u):
            return (a @ g.t()).relu() * (a @ u.t())

        def matrix(m, n):
            return cuda_tensor(m, n, dtype=torch.bfloat16)

        # The transpose puts the common input on the right. On a
        # partial tile the warp DAG wins by reading a once and issuing
        # one kernel: 12.6 us against 15.7 for 8192 columns (GB300).
        for m, n, dots in ((31, 512, 2), (31, 8192, 2), (16, 512, 2)):
            with self.subTest(m=m, n=n):
                sources = helion_sources(
                    separate,
                    matrix(m, 2048),
                    matrix(n, 2048),
                    matrix(n, 2048),
                    shape_padding=False,
                )
                self.assertEqual(max(s.count("torch.addmm(") for s in sources), dots)

        # A single aligned output is eligible for dual-B. Two combined
        # stores or a short row leave only warp MMA on this M edge. Its
        # one loop also spares both products a trip through memory.
        a = matrix(278, 2048)
        for f, n, dots in ((single, 512, 2), (single, 511, 2), (several, 512, 2)):
            g, u = matrix(n, 2048), matrix(n, 2048)
            for reorder in (True, False):
                with self.subTest(f=f, n=n, reorder=reorder):
                    sources = helion_sources(
                        f,
                        a,
                        g,
                        u,
                        shape_padding=False,
                        loop_ordering_after_fusion=reorder,
                    )
                    self.assertEqual(
                        max(s.count("torch.addmm(") for s in sources), dots
                    )

    def test_shared_product_stores_before_a_row_reduction(self):
        def softmax(a, g, u):
            return (a @ g).softmax(-1) * (a @ u)

        def normalize(a, g, u):
            p = a @ g
            return p / p.float().norm(dim=-1, keepdim=True) * (a @ u)

        # The multiply waits for a sum over complete rows, so both
        # products reach memory whether or not they share a K loop.
        # Counting its output as one store of a combined epilogue made
        # the pair look like two scalar accumulations.
        a = cuda_tensor(2048, 1024, dtype=torch.bfloat16)
        g, u = (cuda_tensor(1024, 1024, dtype=a.dtype) for _ in range(2))
        for fn in (softmax, normalize):
            with self.subTest(fn=fn.__name__):
                dot, row = helion_sources(fn, a, g, u)
                self.assertEqual(dot.count("torch.addmm("), 2)
                self.assertRegex(dot, r"out1\[tile_y, tile_x\] = ")
                self.assertIn("torch.sum(", row)

    def test_shared_products_that_gain_no_matrix_tile_apart(self):
        def batched(x, *weights):
            return tuple(torch.bmm(x, w) for w in weights)

        # Eight columns have whole tensor-core tiles only over aligned rows
        # and K steps. With 7514 rows or K = 104 a separate kernel would
        # also accumulate scalars, after loading x once more.
        for m, k, updates in ((1024, 128, 1), (7514, 128, 3), (1024, 104, 3)):
            with self.subTest(m=m, k=k):
                x = cuda_tensor(8, m, k, dtype=torch.bfloat16)
                weights = [cuda_tensor(8, k, 8, dtype=x.dtype) for _ in range(3)]
                sources = helion_sources(batched, x, *weights)
                self.assertEqual(
                    max(s.count("torch.baddbmm(") for s in sources), updates
                )

        def biased(x, w, v, bias):
            return x @ w.t(), torch.nn.functional.linear(x, v, bias)

        # Any kernel loads x.T[:, 1:], and two unaligned rows of x, by
        # threads. For two rows the matrix instructions save less than one
        # launch.
        w, v = (cuda_tensor(3712, 1220, dtype=torch.float16) for _ in range(2))
        bias = cuda_tensor(3712, dtype=w.dtype)
        for m, transposed, updates in ((2, True, 2), (2, False, 2), (64, True, 1)):
            with self.subTest(m=m, transposed=transposed):
                x = cuda_tensor(1300, 1300, dtype=w.dtype)
                strides = (1, m + 13) if transposed else (1223, 1)
                x = x.as_strided((m, 1220), strides, 1)
                sources = helion_sources(biased, x, w, v, bias)
                self.assertEqual(max(s.count("torch.addmm(") for s in sources), updates)

    def test_dual_b_needs_direct_loads_and_a_supported_store_grid(self):
        def f(a, g, u):
            return (a @ g.t()).relu() * (a @ u.t())

        # With a 312-byte row the two dots need separate staging.
        # The same K in a 320-byte row still permits the joint MMA.
        for m, k, pitch, dots in (
            (31, 2048, 2048, 1),
            (1024, 156, 156, 1),
            (1024, 156, 160, 2),
        ):
            with self.subTest(m=m, k=k, pitch=pitch):
                args = [
                    cuda_tensor(rows, pitch, dtype=torch.float16).as_strided(
                        (rows, k), (pitch, 1)
                    )
                    for rows in (m, 512, 512)
                ]
                sources = helion_sources(f, *args, shape_padding=False)
                self.assertEqual(max(s.count("torch.addmm(") for s in sources), dots)

    def test_swapped_dual_b_whole_tile_keeps_the_common_epilogue(self):
        def f(a, g, u):
            return torch.nn.functional.silu(a @ g.t()) * (a @ u.t())

        a = cuda_tensor(16, 4096, dtype=torch.bfloat16)
        g, u = (cuda_tensor(14336, 4096, dtype=torch.bfloat16) for _ in range(2))
        (src,) = helion_sources(f, a, g, u, shape_padding=False)
        self.assertIn("hl.tile([14336, 16])", src)
        self.assertEqual(src.count("torch.addmm("), 2)

    def test_shared_weight_with_constant_operand(self):
        def pair(a, w):
            return torch.bmm(torch.ones_like(a), w), torch.bmm(a, w)

        # A unit batch leaves two 2-D dots. The first operand is an
        # expanded constant in the loop, so only one input is loaded.
        a = cuda_tensor(1, 512, 256, dtype=torch.bfloat16)
        w = cuda_tensor(1, 513, 256, dtype=a.dtype)
        sources = helion_sources(pair, a, w.transpose(1, 2), shape_padding=False)
        self.assertEqual([s.count("torch.addmm(") for s in sources], [1, 1])
        self.assertIn(".expand(", sources[0])

    def test_scalar_ops_beside_a_product(self):
        # The register epilogue takes the sign of a fragment and selects by the
        # elements of one. One kernel of both results would not compile.
        def fn(op, a, w, x, s):
            return op(x, s), a @ w.T + x

        a, w, x, s = (
            cuda_tensor(shape, dtype=torch.bfloat16)
            for shape in ((127, 512), (384, 512), (127, 384), ())
        )
        for op, kernels in (
            (lambda x, s: x + torch.sign(s), 2),
            (lambda x, s: x + torch.pow(s, 1.7), 2),
            (lambda x, s: x + torch.pow(3.0, s), 2),
            (lambda x, s: x + torch.atan2(s, s + 1), 2),
            (lambda x, s: x + torch.copysign(s, s - 1), 2),
            (lambda x, s: torch.pow(s, x), 1),
            (lambda x, s: torch.where(s > 0, x, -x), 2),
            (lambda x, s: x + torch.sign(x * s), 1),
            (lambda x, s: torch.where(x > s, x, s), 1),
            (operator.mul, 1),
        ):
            with self.subTest(op=op, kernels=kernels):
                sources = helion_sources(functools.partial(fn, op), a, w, x, s)
                self.assertEqual(len(sources), kernels)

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

    @skipUnlessBackends(["cute"])
    def test_shared_loops_reach_tensor_cores(self):
        # Products share a K loop only if tensor cores can run it. Pairs of
        # 128 rows store acc alone, not
        #     out0[tile_y, tile_x] = (acc + b0[tile_x]).to(torch.bfloat16)
        # and 616 x 768 has too few pairs of 256 rows. In one loop, each
        # output then ran scalar updates: 1115 us instead of 17.
        def plain(x, ws, bs):
            return [x @ w.T for w in ws]

        def relu(x, ws, bs):
            return [torch.relu(x @ w.T) for w in ws]

        def biased(x, ws, bs):
            return [F.linear(x, w, b) for w, b in zip(ws, bs, strict=True)]

        def tensor_cores(source, k):
            sizes = re.search(r"hl\.tile\(\[(\d+), (\d+)\]\)", source).groups()
            extents = dict(
                zip(("tile_y", "tile_x", "tile_r"), (*map(int, sizes), k), strict=True)
            )
            args = []
            for name in re.findall(r"(\w+): torch\.Tensor", source):
                index = re.search(rf"\b{name}\[(.*?)\]", source)[1].split(", ")
                size = [extents[i] for i in index]
                # The rows of x and of the weights hold K.
                rows = size[::-1] if index[0] == "tile_r" else size
                arg = torch.empty(rows, dtype=x.dtype)
                args.append(arg.T if index[0] == "tile_r" else arg)
            with gb300_target():
                bound = cpu_bind(PyCodeCache.load(source).kernel, args)
                spec = bound.config_spec
                seeds = ConfigGeneration(spec).seed_flat_config_pairs()
                configs = [Config(**seed.config) for _, seed in list(seeds)[:4]]
                return any(
                    name in bound.to_code(config)
                    for config in (*configs, spec.default_config())
                    for name in ("tcgen05_", "_helion_mma_dag.mma")
                )

        for fn, m, n, k, count in (
            # 77 or 197 rows are too few for CTA pairs, and run on register MMA.
            (plain, 77, 384, 384, 2),
            (biased, 77, 768, 1000, 3),
            (relu, 197, 256, 256, 2),
            # No tile divides these rows. Pairs clip them, and a K of 1000.
            (biased, 300, 1024, 1024, 3),
            (biased, 616, 768, 768, 3),
            (relu, 788, 384, 384, 2),
            (plain, 1500, 384, 1000, 2),
        ):
            with self.subTest(fn=fn.__name__, m=m, n=n, k=k):
                x = cuda_tensor(m, k, dtype=torch.bfloat16)
                ws = [cuda_tensor(n, k, dtype=x.dtype) for _ in range(count)]
                bs = [cuda_tensor(n, dtype=x.dtype) for _ in range(count)]
                (source,) = helion_sources(fn, x, ws, bs)
                self.assertEqual(source.count("torch.addmm("), count)
                self.assertTrue(tensor_cores(source, k))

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
                    self.assertIn("torch.sum(", source)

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

    def test_vector_product_is_a_sum(self):
        # One CTA per output or two reads w through all SMs. A tensor core
        # tile would fill 63 of its 64 rows with zeros.
        x = cuda_tensor(1, 1024, dtype=torch.bfloat16)
        w = cuda_tensor(700, 1024, dtype=x.dtype)
        for fn, args in (
            (lambda x, w: x @ w.T, (x, w)),
            (lambda x, w: w @ x.T, (x, w)),
            (lambda x, w: x @ w.view(1024, 700), (x, w)),
            (lambda x, w: torch.mm(x, w.T, out_dtype=torch.float32), (x, w)),
            (lambda x, w: x @ w.mT, (x.expand(3, 1, 1024), w.expand(3, 700, 1024))),
            (torch.bmm, (x.expand(3, 1, 1024), w[:3].view(3, 1024, 1))),
            (lambda x, w: x @ w.T, (x.float(), w.float())),
            (lambda x, w, b: torch.addmm(b, x, w.T), (x, w, w[:, 0])),
            (lambda x, w, b: torch.addmm(b, x, w.T, beta=2), (x, w, w[:, 0])),
        ):
            with self.subTest(fn=fn):
                (source,) = helion_sources(fn, *args)
                self.assertIn("torch.sum(", source)
                self.assertNotIn("mm(", source)
        fp32 = helion_sources(lambda x, w: x @ w.T, x.float(), w.float())
        with patch.object(torch.backends.cuda, "matmul", fp32_precision="tf32"):
            tf32 = helion_sources(lambda x, w: x @ w.T, x.float(), w.float())
        self.assertEqual(tf32, fp32)
        self.assertIn("torch.sum(", tf32[0])

    def test_vector_product_loads_packets(self):
        # CuTe loads tile_x in packets only in a loop over K. It has no packets
        # of int8 or fp8: the dot decodes those in warps of its own.
        x = cuda_tensor(1, 512, dtype=torch.bfloat16)
        w = cuda_tensor(512, 512, dtype=x.dtype)
        (source,) = helion_sources(torch.mm, x, w)
        self.assertIn("rdim = in0[:].size(0)", source)

        def quantized(x, w, s):
            return x @ (w.to(x.dtype) * s)

        for dtype in (torch.int8, torch.float8_e4m3fn):
            with self.subTest(dtype=dtype):
                w = cuda_tensor(4096, 4096, dtype=dtype)
                x, s = [cuda_tensor(d, 4096, dtype=x.dtype) for d in (1, 1)]
                (source,) = helion_sources(quantized, x, w, s[0])
                self.assertIn("torch.addmm(", source)

    def test_returned_operand_precedes_dot(self):
        def left(a, b):
            y = a.relu()
            return y.to(b.dtype) @ b, y

        def right(a, b):
            y = b.relu()
            return a @ y.to(a.dtype), y

        for batch in ((), (1,), (3,)):
            with self.subTest(batch=batch):
                a = cuda_tensor(*batch, 64, 128, dtype=torch.int8)
                b = cuda_tensor(*batch, 128, 1, dtype=torch.bfloat16)
                producer, product = helion_sources(left, a, b)
                self.assertIn("torch.relu(", producer)
                self.assertRegex(product, r"torch\.(?:addmm|baddbmm|mm|bmm)\(")
                # A product of one row reads each element of y once and stores it.
                a = cuda_tensor(*batch, 1, 128, dtype=torch.bfloat16)
                b = cuda_tensor(*batch, 128, 64, dtype=torch.int8)
                (source,) = helion_sources(right, a, b)
                self.assertIn("torch.relu(", source)
                self.assertRegex(source, r"torch\.(?:addmm|baddbmm|mm|bmm)\(")

    def test_vector_product_takes_transforms_and_bias(self):
        # FP32 parameters under BF16 autocast, and the gradient of the weight.
        def linear(x, w, b):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return F.linear(x, w, b)

        x, w = cuda_tensor(1, 512), cuda_tensor(512, 512)
        b = cuda_tensor(512)
        (source,) = helion_sources(linear, x, w, b)
        self.assertIn("torch.sum(", source)

        def gradient(x, w, h):
            y = F.linear(x, w) + h
            return y, y.T @ x

        def activation(x, w, h):
            return F.linear(x, w) + h, h.relu()

        def decay(x, w, h):
            return F.linear(x, w), w * 0.9

        def gate(x, w, h):
            return (x @ w) * torch.sigmoid(x @ w.T)

        half = [cuda_tensor(*t.shape, dtype=torch.bfloat16) for t in (x, w, b[None])]
        for fn in (gradient, activation, decay, gate):
            with self.subTest(fn=fn.__name__):
                (source,) = helion_sources(fn, *half)
                self.assertIn("torch.sum(", source)

    def test_stores_beside_a_product(self):
        # The second output has as many elements as the loops of the product.
        # Its store in a second loop over K left that product no config.
        def fn(x, w, g):
            y = F.linear(x, w)
            return y, y[..., None] * g

        for m, kernels in ((100, 2), (1, 1)):
            with self.subTest(m=m):
                x = cuda_tensor(m, 512, dtype=torch.bfloat16)
                w = cuda_tensor(256, 512, dtype=x.dtype)
                g = cuda_tensor(512, dtype=x.dtype)
                self.assertEqual(len(helion_sources(fn, x, w, g)), kernels)

    def test_vector_operand_computed_once(self):
        # gelu(x) for each of 6144 outputs takes longer than another launch.
        for n, kernels in ((200, 1), (6144, 2)):
            x = cuda_tensor(1, 4096, dtype=torch.bfloat16)
            w = cuda_tensor(n, 4096, dtype=x.dtype)
            for fn in (
                lambda x, w: F.gelu(x) @ w.T,
                lambda x, w: w @ F.gelu(x).T,
            ):
                with self.subTest(n=n, fn=fn):
                    sources = helion_sources(fn, x, w)
                    self.assertEqual(len(sources), kernels)
                    self.assertIn("torch.erf(", sources[0])
                    self.assertIn("torch.sum(", sources[-1])

    def test_vector_product_rounds_once(self):
        # relu reads the bf16 product, as in eager.
        x = cuda_tensor(1, 256, dtype=torch.bfloat16)
        w = cuda_tensor(300, 256, dtype=x.dtype)
        (source,) = helion_sources(lambda x, w: torch.relu(x @ w.T), x, w)
        product = source[source.index("torch.sum(") : source.index("torch.relu(")]
        self.assertIn(".to(torch.bfloat16)", product)
        # A load in bf16 needs no rounding, an operand that is computed does.
        self.assertNotIn(".to(torch.bfloat16)", source.split("torch.sum(")[0])
        (source,) = helion_sources(lambda x, w: x @ (w * 3).T, x, w)
        self.assertEqual(source.split("torch.sum(")[0].count(".to(torch.bfloat16)"), 1)

        # Without a bias, eager scales the fp32 sum and rounds once.
        def scaled(x, w):
            return torch.addmm(w[:, 0], x, w.T, beta=0, alpha=0.25)

        (source,) = helion_sources(scaled, x, w)
        product = source[source.index("torch.sum(") : source.index("0.25")]
        self.assertNotIn(".to(torch.bfloat16)", product)

    def test_gemv_keeps_matrix_loads(self):
        # A [K] load expanded in the kernel hides the layout from simt_gemv. An
        # int8 or fp8 matrix still takes this path.
        a = cuda_tensor(1, 1024, dtype=torch.bfloat16)
        for dtype in (torch.int8, torch.float8_e4m3fn):
            with self.subTest(dtype=dtype):
                b = cuda_tensor(128, 1024, dtype=dtype).t()
                (source,) = helion_sources(lambda a, b: a @ b.to(a.dtype), a, b)
                self.assertIn("for tile_y, tile_x in hl.tile([1, 128]):", source)
                self.assertIn("in0[tile_r, tile_x]", source)
                self.assertIn("in1[tile_y, tile_r]", source)
                self.assertIn("torch.addmm(", source)
                self.assertIn("out0[tile_y, tile_x]", source)
                self.assertNotIn(".expand(", source)

    def test_bmm_matrix_and_batch_axes(self):
        for batch, m, n in ((3, 1, 128), (3, 128, 1), (1, 1, 128)):
            with self.subTest(batch=batch, m=m, n=n):
                left, right = torch.bfloat16, torch.int8
                if n == 1:
                    left, right = right, left
                a = cuda_tensor(batch, m, 1024, dtype=left)
                b = cuda_tensor(batch, 1024, n, dtype=right)
                (source,) = helion_sources(
                    lambda a, b: torch.bmm(a.bfloat16(), b.bfloat16()), a, b
                )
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
        # The next product reads the first one rounded to bf16.
        before_sum = source.split("torch.sum(")[0]
        self.assertEqual(before_sum.count(" * "), 2)
        self.assertEqual(before_sum.count(".to(torch.bfloat16)"), 1, source)

    def test_opposite_vectors(self):
        # One flat output axis for both products, with different matrix axes.
        a = cuda_tensor(1, 512, dtype=torch.bfloat16)
        b = cuda_tensor(512, 256, dtype=torch.int8)
        c = cuda_tensor(256, 512, dtype=torch.int8)
        sources = helion_sources(
            lambda a, b, c: (a @ b.to(a.dtype), c.to(a.dtype) @ a.t()), a, b, c
        )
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
        gb300 = SimpleNamespace(major=10, multi_processor_count=152, cc=103)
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
    def test_transpose_after_flattening_a_contiguous_epilogue(self):
        def fn(x, w, v):
            return F.linear(F.gelu(F.linear(x, w)), v)

        x = cuda_tensor(3, 103, 2560, dtype=torch.float16)
        w = cuda_tensor(7168, 2560, dtype=x.dtype)
        v = cuda_tensor(2304, 7168, dtype=x.dtype)
        _, last = helion_sources(fn, x, w, v)
        self.assertIn("hl.tile([2304, 309])", last)

        def permuted(x, w, v):
            y = F.gelu(F.linear(x, w))
            return y.permute(1, 0, 2).flatten(0, 1) @ v.T

        _, _, last = helion_sources(permuted, x, w, v)
        self.assertIn("hl.tile([2304, 309])", last)
        self.assertIn("in1[tile_r, tile_x]", last)

    @skipUnlessBackends(["cute"])
    def test_transposed_dot_prices_projected_operand(self):
        def fn(x, v):
            return x.transpose(0, 1).contiguous().flatten(0, 1) @ v.T

        # Interchanging the dot axes must not turn a matrix load
        # back into in0[... + 7168*(tile_x.index // 3) + ...].
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = cuda_tensor(3, 103, 7168, dtype=dtype)
                v = cuda_tensor(2304, 7168, dtype=dtype)
                _, last = helion_sources(fn, x, v)
                self.assertIn("hl.tile([2304, 309])", last)
                self.assertIn("in1[tile_r, tile_x]", last)

    @skipUnlessBackends(["cute"])
    def test_staging_needs_explicit_view_strides(self):
        def fn(x, g, u, v):
            return F.linear(F.silu(F.linear(x, g)) * F.linear(x, u), v)

        x = cuda_tensor(2, 139, 256, dtype=torch.float16)
        g = cuda_tensor(1001, 256, dtype=x.dtype)
        u = cuda_tensor(1001, 256, dtype=x.dtype)
        v = cuda_tensor(256, 1001, dtype=x.dtype)
        with config.patch(
            shape_padding=False, force_shape_pad=False, comprehensive_padding=False
        ):
            code = helion_output_code(fn, x, g, u, v)
        self.assertIn("hl.tile(1001)", code)
        self.assertNotRegex(code, r"empty_strided_cuda\(\(278, 1001\), \((?!1001,)")

    @skipUnlessBackends(["cute"])
    def test_transposed_dot_reads_dense_epilogue_input(self):
        def fn(a, b, v, c):
            return a @ b + v + c

        m, n, k = 8192, 1024, 1024
        a = cuda_tensor(m, k, dtype=torch.bfloat16)
        b = cuda_tensor(n, k, dtype=torch.bfloat16).mT
        v = cuda_tensor(n, dtype=torch.bfloat16)
        c = cuda_tensor(m, n, dtype=torch.bfloat16)
        t = cuda_tensor(n, m, dtype=torch.bfloat16).mT
        with patch.object(HelionChoices, "transpose_matmul", return_value=True):
            padded = cuda_tensor(m, n + 64, dtype=torch.bfloat16)[:, :n]
            for dense in (c, padded):
                for program in (fn, lambda a, b, v, c: torch.addmm(v, a, b) + c):
                    (dot,) = helion_sources(program, a, b, v, dense)
                    self.assertIn("hl.tile([8192, 1024])", dot)
                    self.assertIn("in2[tile_x]", dot)
                    self.assertIn("in3[tile_y, tile_x]", dot)
            # A transposed matrix reads along the other axis. A
            # broadcast vector supplies only one value per column.
            for other in (t, cuda_tensor(n, dtype=torch.bfloat16)):
                (dot,) = helion_sources(fn, a, b, v, other)
                self.assertIn("hl.tile([1024, 8192])", dot)
            # A long reduction still admits the epilogue load but
            # spends more keeping it than a load of c.T costs.
            left = cuda_tensor(m, 3072, dtype=torch.bfloat16)
            right = cuda_tensor(n, 3072, dtype=torch.bfloat16).mT
            (dot,) = helion_sources(fn, left, right, v, c)
            self.assertIn("hl.tile([1024, 8192])", dot)
            unaligned = cuda_tensor(m, n + 1, dtype=torch.bfloat16)[:, :n]
            shifted = cuda_tensor(m * n + 1, dtype=torch.bfloat16)[1:].view(m, n)
            # A warp of the transposed dot loads 32 neighbors of these rows.
            for other in (unaligned, shifted):
                (dot,) = helion_sources(fn, a, b, v, other)
                self.assertIn("hl.tile([1024, 8192])", dot)
            (dot,) = helion_sources(fn, a[:6272], b, v, c[:6272])
            self.assertIn("hl.tile([1024, 6272])", dot)
            (dot,) = helion_sources(lambda a, b, c: (a @ b).relu() + c, a, b, c)
            self.assertIn("hl.tile([1024, 8192])", dot)
            (dot,) = helion_sources(fn, a, b, v, c, backend="triton")
            self.assertIn("hl.tile([1024, 8192])", dot)

    @skipUnlessBackends(["cute"])
    def test_epilogue_bound_dot_keeps_its_orientation(self):
        a = cuda_tensor(4096, 512, dtype=torch.bfloat16)
        b = cuda_tensor(8448, 512, dtype=torch.bfloat16)
        v = cuda_tensor(8448, dtype=torch.bfloat16)
        r = cuda_tensor(4096, 8448, dtype=torch.bfloat16)
        with patch.object(HelionChoices, "transpose_matmul", return_value=True):
            (dot,) = helion_sources(lambda a, b, v, r: a @ b + v + r, a, b.mT, v, r)
        self.assertIn("hl.tile([8448, 4096])", dot)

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


@skipUnlessBackends(["cute"])
class TestRemoveMatmulPadding(TestCase):
    @staticmethod
    def tensor(*shape, mode=FAKE_MODE):
        return cuda_tensor(*shape, dtype=torch.bfloat16, mode=mode)

    @config.patch(shape_padding=True, force_shape_pad=True)
    def test_inductor_padding(self):
        # Run pad_mm as on a device where it measured a win. Only the
        # unaligned N-major right operand below needs the padded rows.
        t = self.tensor
        a, b = t(125, 128), t(121, 128).t()
        with (
            patch.object(pad_mm, "has_triton_for_device", return_value=True),
            patch.object(pad_mm, "_pad_pass_measured", return_value=True, create=True),
        ):
            for fn, args in (
                (torch.mm, (a, b)),
                (torch.addmm, (t(125, 121), a, b)),
                (torch.addmm, (t(121), a, b)),
            ):
                with self.subTest(fn=fn, shape=args[0].shape):
                    (dot,) = helion_sources(fn, *args)
                    self.assertRegex(dot, r"hl\.tile\(\[(125, 121|121, 125)\]\)")
                    self.assertNotIn("hl.load(", dot)

            # out= copies the product into a matrix of the caller.
            (dot,) = helion_sources(
                lambda out, a, b: torch.mm(a, b, out=out), t(125, 121), a, b
            )
            self.assertNotIn("hl.load(", dot)

            # All three dimensions were padded. Each batch still has
            # 128-element row strides after trimming K to 125.
            x = aten.slice.Tensor(t(3, 127, 128), 2, 0, 125)
            y = aten.slice.Tensor(t(3, 91, 128), 2, 0, 125)
            (dot,) = helion_sources(torch.bmm, x, y.mT)
            self.assertRegex(dot, r"hl\.tile\(\[3, (127, 91|91, 127)\]\)")
            self.assertIn("for tile_r in hl.tile(125):", dot)

            # The product keeps the 125 rows of a.
            copy, dot = helion_sources(torch.mm, a, t(128, 121))
            self.assertIn("hl.tile([128, 128])", copy)
            self.assertIn("hl.tile([128, 125])", dot)

            # Removing the padded multiply can keep its 128-element row
            # pitch, unless Inductor requires the original eager strides.
            for strict, pitch in ((False, 128), (True, 121)):
                code = helion_output_code(torch.mm, a, b, strict_output_strides=strict)
                self.assertIn(f"empty_strided_cuda((125, 121), ({pitch}, 1)", code)

            # A returned transpose is a view. The underlying dot must
            # keep the aligned rows before GraphLowering sees that view.
            with patch.object(HelionChoices, "transpose_matmul", return_value=True):
                code = helion_output_code(torch.mm, a, b, strict_output_strides=False)
                self.assertIn("empty_strided_cuda((121, 125), (1, 128)", code)
                self.assertEqual(code.count("@helion.kernel"), 1)

            # AOTAutograd replays this view on the returned matrix. It
            # must still be possible to flatten without copying.
            def aliases(a, b):
                y = a @ b
                return y, y.view(-1)

            code = helion_output_code(aliases, a, b, strict_output_strides=False)
            self.assertIn("empty_strided_cuda((125, 121), (121, 1)", code)

            def flat_reader(a, b):
                y = a @ b
                return y, y.view(-1).relu()

            code = helion_output_code(flat_reader, a, b, strict_output_strides=False)
            self.assertIn("empty_strided_cuda((125, 121), (121, 1)", code)
            self.assertEqual(code.count("@helion.kernel"), 1)

    @config.patch(shape_padding=True, force_shape_pad=True)
    def test_unpadded_product_keeps_its_orientation(self):
        def gate(x, g, w):
            return (x * F.silu(g)) @ w.mT

        t = self.tensor
        with (
            patch.object(pad_mm, "has_triton_for_device", return_value=True),
            patch.object(pad_mm, "_pad_pass_measured", return_value=True, create=True),
        ):
            # The padded copy had fixed rows, which let the product run
            # as hl.tile([4096, 136]). Without it the dot reads the gate's
            # own buffer. Its rows can still take the same orientation.
            w = t(4096, 8192)
            producer, dot = helion_sources(gate, t(129, 8192), t(129, 8192), w)
            self.assertNotIn("hl.load(", producer)
            self.assertIn("hl.tile([4096, 129])", dot)
            self.assertIn("in1[tile_r, tile_x]", dot)

            # The scheduler stores this relu too. In the new shape its
            # estimate would move the relu into the K loop:
            #     tmp4 = torch.relu(tmp3)
            #     acc = torch.addmm(acc, tmp0, tmp4.to(torch.bfloat16))
            def relu(x, w):
                return x.relu() @ w.mT

            producer, dot = helion_sources(relu, t(129, 8192), w)
            self.assertIn("torch.relu(", producer)
            self.assertNotIn("torch.relu(", dot)
            self.assertIn("hl.tile([4096, 129])", dot)

            # Over a shorter K loop this relu alone would join the dot.
            # Its own kernel costs less than the transpose saves.
            producer, dot = helion_sources(relu, t(278, 2048), t(4096, 2048))
            self.assertNotIn("torch.relu(", dot)
            self.assertIn("hl.tile([4096, 278])", dot)

            # With N=2048 both shapes take one wave of 128-row tiles.
            (dot,) = helion_sources(relu, t(385, 2048), t(2048, 2048))
            self.assertIn("torch.relu(", dot)
            self.assertIn("hl.tile([385, 2048])", dot)

            # The rule for short M was measured on inputs. The gelu can
            # write its rows as they are.
            producer, dot = helion_sources(
                lambda x, w: F.gelu(x) @ w.mT, t(35, 1776), t(16256, 1776)
            )
            self.assertIn("hl.tile([35, 16256])", dot)

    @config.patch(shape_padding=True, force_shape_pad=True)
    def test_unpadded_product_behind_two_views(self):
        # Attention merges its heads into [1, S, H * D] and the linear
        # layer flattens that again. The stored [1, S, H, D] is contiguous,
        # so the projection reads whole rows through both views. Checking
        # only the first one would leave hl.tile([129, 7168]).
        def project(p, v, w):
            heads, s, d = v.shape
            y = torch.bmm(p, v).view(1, heads, s, d).transpose(1, 2)
            return F.linear(y.reshape(1, s, -1).contiguous(), w)

        t = self.tensor
        with (
            patch.object(pad_mm, "has_triton_for_device", return_value=True),
            patch.object(pad_mm, "_pad_pass_measured", return_value=True, create=True),
        ):
            *_, dot = helion_sources(
                project, t(128, 129, 129), t(128, 129, 128), t(7168, 16384)
            )
            self.assertIn("hl.tile([7168, 129])", dot)

    @config.patch(shape_padding=True, force_shape_pad=True)
    def test_layout_of_two_required_k_pads(self):
        t = self.tensor
        with (
            patch.object(pad_mm, "has_triton_for_device", return_value=True),
            patch.object(pad_mm, "_pad_pass_measured", return_value=True, create=True),
        ):
            # Only a row of N values starts at a sector boundary for
            # padded K=40. At K=48 keep the contiguous copy of w.
            for m, n, k, shape in (
                (4736, 1056, 35, (40, 1056)),
                (4736, 1056, 43, (1056, 48)),
                (192, 1056, 35, (1056, 40)),  # few reads of B
                (8192, 160, 1009, (160, 1016)),  # K-major pair width
                (8192, 288, 1009, (288, 1016)),
                (4736, 1056, 1030, (1056, 1032)),  # pitch padding
                (4735, 1056, 35, (1056, 40)),  # M also padded
            ):
                with self.subTest(m=m, n=n, k=k):
                    code = helion_output_code(torch.mm, t(m, k), t(n, k).mT)
                    self.assertIn(f"empty_strided_cuda({shape}", code)
                    if shape == (40, 1056):
                        self.assertIn("empty_strided_cuda((40, 1056), (1056, 1)", code)
                        self.assertEqual(code.count("@helion.kernel"), 3)

            def shared(x, w):
                return x @ w.mT, F.pad(w, (0, 5)).float().sum()

            code = helion_output_code(shared, t(4736, 35), t(1056, 35))
            self.assertIn("empty_strided_cuda((1056, 40)", code)
            self.assertNotIn("empty_strided_cuda((40, 1056)", code)

    @config.patch(shape_padding=True, force_shape_pad=True)
    def test_only_pad_k_contiguous_rows(self):
        t = self.tensor
        with (
            patch.object(pad_mm, "has_triton_for_device", return_value=True),
            patch.object(pad_mm, "_pad_pass_measured", return_value=True, create=True),
        ):
            # Both inputs need aligned rows. Keep the original matrix
            # addend, with one rounding after the FP32 accumulation.
            left, right, dot = helion_sources(
                torch.addmm, t(127, 251), t(127, 509), t(251, 509).mT
            )
            self.assertIn("hl.tile([127, 512])", left)
            self.assertIn("hl.tile([251, 512])", right)
            self.assertIn("hl.tile([127, 251])", dot)
            self.assertIn("in2[tile_y, tile_x]", dot)
            self.assertNotIn("hl.load(", dot)
            self.assertNotIn("torch.where(", dot)

            def total(a, b):
                return (a @ b).sum(-1)

            copy, dot, fold = helion_sources(
                total, t(4096, 509), t(509, 1024), autotune_effort="full"
            )
            self.assertIn("hl.tile(509)", dot)

            def maximum(a, b):
                y = torch.bmm(a, b).float()
                return y, y.amax(-1)

            # B is already aligned. Its K pad would be a second copy.
            copy, dot, fold = helion_sources(maximum, t(8, 1024, 125), t(8, 125, 1024))
            self.assertIn("hl.load(", copy)
            self.assertIn("hl.tile(125)", dot)
            self.assertIn("torch.amax(", fold)

    @config.patch(shape_padding=True, force_shape_pad=True)
    def test_padded_copies_with_the_original_bias(self):
        # The copies align the rows. The product only reads the original
        # rows and columns, so the bias needs no zeros past them.
        t = self.tensor

        def scaled(bias, x, s, w):
            return torch.addmm(bias, x * s, w)

        def into(bias, a, w, out):
            return torch.addmm(bias, a, w, out=out)

        def shared(bias, x, s, w, u):
            y = x * s
            return torch.addmm(bias, y, w) + torch.addmm(bias, y, u)

        x, s, w = t(99, 151), t(99, 151), t(151, 76)
        a, b = t(50, 3073), t(3073, 3289)
        with (
            patch.object(pad_mm, "has_triton_for_device", return_value=True),
            patch.object(pad_mm, "_pad_pass_measured", return_value=True, create=True),
        ):
            for fn, args, k in (
                # A computed operand needs the zeros past its last K.
                (scaled, (t(99, 76), x, s, w), 152),
                (scaled, (t(76), x, s, w), 152),
                (scaled, (t(99, 1), x, s, w), 152),
                # Both operands need zeros past K.
                (torch.addmm, (t(50, 3289), a, b), 3080),
                (into, (t(50, 3289), a, b, t(50, 3289)), 3080),
                # The columns of x.T and the rows of w need another pitch.
                (torch.addmm, (t(1393, 95), t(216, 1393).mT, t(216, 95)), 216),
            ):
                with self.subTest(fn=fn, bias=args[0].shape):
                    *_, dot = helion_sources(fn, *args)
                    m, n = args[1].size(0), args[-1 if fn is scaled else 2].size(1)
                    self.assertIn(f"hl.tile([{m}, {n}])", dot)
                    self.assertIn(f"hl.tile({k})", dot)
                    self.assertNotIn("hl.load(", dot)
                    self.assertNotIn("torch.where(", dot)

            sources = helion_sources(shared, t(99, 76), x, s, w, t(151, 76))
            copies = [code for code in sources if "hl.tile([104, 152])" in code]
            self.assertEqual(len(copies), 1)
            self.assertNotIn("out1", copies[0])

            # The rows of the copy of x.T run along K, whether only this
            # product or also x @ u with all 104 rows reads it.
            args = t(99, 76), t(151, 99).mT, w, t(151, 76)
            for fn in (
                lambda b, x, w, u: torch.addmm(b, x, w).relu(),
                lambda b, x, w, u: (torch.addmm(b, x, w).relu(), (x @ u).relu()),
                lambda b, x, w, u: ((x @ u).relu(), torch.addmm(b, x, w).relu()),
            ):
                sources = helion_sources(fn, *args)
                copies = [code for code in sources if "hl.tile([104, 152])" in code]
                self.assertEqual(len(copies), 1)
                self.assertNotIn("out1", copies[0])

    @config.patch(shape_padding=True, force_shape_pad=True)
    def test_padded_product_that_keeps_its_tile(self):
        # tcgen05 takes 3 columns from 128 rows on, and no 58 rows. Without
        # its tile the cropped dot would load one element at a time.
        def fn(bias, x, s, w):
            return torch.addmm(bias, x * s, w)

        def twice(bias, x, s, w):
            return torch.addmm(bias, x * s, w, beta=2, alpha=3)

        def residual(bias, x, s, w):
            return (x * s) @ w + bias

        with (
            patch.object(pad_mm, "has_triton_for_device", return_value=True),
            patch.object(pad_mm, "_pad_pass_measured", return_value=True, create=True),
        ):
            for m, n, padded in (
                (103, 3, [104, 8]),
                (58, 76, [64, 80]),
                # These have a tile as they are.
                (103, 5, None),
                (1499, 3, None),
                # These have none with or without the padding.
                (9, 4, None),
            ):
                x, w = self.tensor(m, 1021), self.tensor(1021, n)
                for bias in (self.tensor(n), self.tensor(m, n)):
                    with self.subTest(m=m, n=n, bias=bias.shape):
                        *_, dot, last = helion_sources(fn, bias, x, x, w)
                        self.assertIn(f"hl.tile([{m}, {n}])", last)
                        self.assertNotIn("hl.load(", last)
                        if padded is None:
                            self.assertIn("torch.addmm(", last)
                        else:
                            self.assertIn(f"hl.tile({padded})", dot)
                            self.assertIn("out0[tile_y, tile_x] = acc\n", dot)
                            self.assertNotIn("torch.addmm(", last)

            x, w, bias = self.tensor(103, 1021), self.tensor(1021, 3), self.tensor(3)
            *_, last = helion_sources(twice, bias, x, x, w)
            for factor in ("= 2.0", "= 3.0"):
                self.assertIn(factor, last)

            # A program's own view keeps its rows. Only the columns get padding.
            def rows(bias, x, w):
                return torch.addmm(bias, x[:104], w)

            x1, w1 = self.tensor(200, 1024), self.tensor(1024, 3)
            code = helion_output_code(rows, bias, x1, w1)
            self.assertIn("reinterpret_tensor(arg1_1, (104, 1024), (1024, 1), 0)", code)

            # Eager rounds the product of a @ b + r before the add, too.
            *_, dot, last = helion_sources(residual, bias, x, x, w)
            self.assertIn("hl.tile([104, 8])", dot)
            self.assertIn("out0[tile_y, tile_x] = acc.to(torch.bfloat16)", dot)
            self.assertIn("hl.tile([103, 3])", last)

    def test_cropped_product_keeps_its_values(self):
        def fn(bias, x, s, w):
            rows = torch.cat([bias, bias.new_zeros(5, 4)], 1)
            padded = torch.cat([rows, bias.new_zeros(3, 12)])
            y = torch.addmm(
                padded,
                F.pad(x * s, (0, 1, 0, 3)),
                F.pad(w, (0, 4, 0, 1)),
                beta=2,
            )
            return aten.slice.Tensor(aten.slice.Tensor(y, 0, 0, -3), 1, 0, -4).relu()

        shapes = (5, 8), (5, 7), (5, 7), (7, 8)
        with (
            fake_cuda(),
            FAKE_MODE,
            V.set_fake_mode(FAKE_MODE),
            helion_config.patch(backend="cute"),
        ):
            gm = make_fx(fn)(*starmap(self.tensor, shapes))
            self.assertTrue(remove_matmul_padding(gm.graph))
        gm.graph.lint()
        (dot,) = gm.graph.find_nodes(op="call_function", target=aten.addmm.default)
        bias = gm.graph.find_nodes(op="placeholder")[0]
        self.assertIs(dot.args[0], bias)
        self.assertEqual([n.meta["val"].shape for n in dot.args[1:]], [(5, 8), (8, 8)])
        self.assertEqual(dot.meta["val"].shape, (5, 8))
        cats = gm.graph.find_nodes(op="call_function", target=aten.cat.default)
        self.assertFalse(cats)
        gm.recompile()
        args = [torch.randn(size) for size in shapes]
        torch.testing.assert_close(gm(*args), fn(*args))

    @config.patch(shape_padding=True, force_shape_pad=True, inplace_padding=True)
    def test_inplace_pad_matrix_view(self):
        def fn(x, w, d):
            return (x @ w.mT).relu() @ d.mT

        t = self.tensor
        d = t(128, 1081)
        with (
            patch.object(pad_mm, "has_triton_for_device", return_value=True),
            patch.object(pad_mm, "_pad_pass_measured", return_value=True, create=True),
        ):
            # Inductor allocates and fills the seven extra columns, including
            # those in the last row, before the second product reads them.
            code = helion_output_code(fn, t(80, 128), t(1081, 128), d)
            # Inductor may use as_strided or reinterpret_tensor for this view.
            self.assertRegex(
                code,
                r"empty_strided_cuda\(\(80, 1088\), \(1088, 1\).*"
                r"\(80, 1081\), \(1088, 1\)",
            )
            kernels = SOURCE_RE.findall(code)
            fill = next(kernel for kernel in kernels if "hl.tile([80, 7])" in kernel)
            self.assertIn("out0[tile_y, tile_x]", fill)
            self.assertRegex(
                code, r"reinterpret_tensor\(buf\d+, \(80, 7\), \(1088, 1\), 1081\)"
            )
            dot = kernels[-1]
            self.assertIn("hl.tile(1088)", dot)
            self.assertIn("in0[tile_y, tile_r]", dot)
            self.assertRegex(
                code, r"reinterpret_tensor\(buf\d+, \(80, 1088\), \(1088, 1\)"
            )

            # The same pitch on an input promises no trailing storage.
            # The last row ends exactly at the end of this allocation.
            x = t(79 * 1088 + 1081).as_strided((80, 1081), (1088, 1))
            code = helion_output_code(torch.mm, x, d.mT)
            # Keep K=1081 and only copy the right operand. The existing
            # pitch of x is enough when its logical K is unchanged.
            self.assertIn("for tile_r in hl.tile(1081):", code)
            self.assertIn("empty_strided_cuda((128, 1088), (1088, 1)", code)
            self.assertNotIn("empty_strided_cuda((80, 1088), (1088, 1)", code)
            self.assertNotIn("reinterpret_tensor(arg0_1, (80, 1088)", code)

    @config.patch(shape_padding=True, force_shape_pad=True)
    def test_reuse_padded_operand(self):
        def fn(x, g, u):
            return (x @ g.mT).relu() * (x @ u.mT)

        t = self.tensor
        with (
            patch.object(pad_mm, "has_triton_for_device", return_value=True),
            patch.object(pad_mm, "_pad_pass_measured", return_value=True, create=True),
        ):
            sources = helion_sources(fn, t(256, 509), t(768, 509), t(768, 509))
        (dot,) = [source for source in sources if "torch.addmm(" in source]
        self.assertEqual(dot.count("for tile_r in hl.tile(512)"), 1)
        self.assertEqual(dot.count("torch.addmm("), 2)
        self.assertNotIn("out1[", "".join(sources))

    @config.patch(shape_padding=True, force_shape_pad=True)
    def test_reuse_instead_of_trimming_k(self):
        def shared_left(x, g, u):
            return (x @ g).relu() * (x @ u)

        def shared_right(x, g, u):
            wt = x.mT
            return (g @ wt).relu() * (u @ wt)

        t = self.tensor
        with (
            patch.object(pad_mm, "has_triton_for_device", return_value=True),
            patch.object(pad_mm, "_pad_pass_measured", return_value=True, create=True),
        ):
            for fn, args in (
                (shared_left, (t(256, 509), t(509, 768), t(509, 768))),
                (shared_right, (t(768, 509), t(256, 509), t(256, 509))),
            ):
                with self.subTest(fn=fn.__name__):
                    sources = helion_sources(fn, *args, autotune_effort="full")
                    code = "".join(sources)
                    self.assertNotIn("out1[", code)
                    self.assertEqual(code.count("for tile_r in hl.tile("), 1)
                    self.assertEqual(code.count("torch.addmm("), 2)

    def test_price_whole_matmul_tiles(self):
        def rows(x, w):
            y = F.pad(x, (0, 0, 0, 1)) @ w
            return aten.slice.Tensor(y, 0, 0, -1).sum(0)

        def shared(x, w, dy):
            dx = F.pad(dy.sin().mT, (0, 1)) @ F.pad(x, (0, 0, 0, 1))
            return rows(x, w), dx

        t = self.tensor
        # The same row copy costs a launch in isolation, but is needed
        # on K by the other product. A long K pays even for a new copy.
        x, w, dy = t(127, 768), t(1024, 768).mT, t(127, 512)
        self.check_padding(rows, x, w, removed=True)
        self.check_padding(shared, x, w, dy)

        # So it is by a product that reads the copy of dy without the last
        # row, to add a matrix of 511 rows.
        def biased(x, w, dy, bias):
            dx = torch.addmm(
                torch.cat([bias, bias.new_zeros(1, 768)]),
                F.pad(dy.sin().mT, (0, 1, 0, 1)),
                F.pad(x, (0, 0, 0, 1)),
            )
            return aten.slice.Tensor(dx, 0, 0, -1).relu(), rows(x, w)

        with (
            fake_cuda(),
            FAKE_MODE,
            V.set_fake_mode(FAKE_MODE),
            helion_config.patch(backend="cute"),
        ):
            graph = make_fx(biased)(x, w, t(127, 511), t(511, 768)).graph
            self.assertTrue(remove_matmul_padding(graph))
        graph.lint()
        for target, shape in (
            (aten.addmm.default, (511, 768)),
            (aten.mm.default, (128, 1024)),
        ):
            (dot,) = graph.find_nodes(op="call_function", target=target)
            self.assertEqual(dot.meta["val"].shape, shape)

        def transposed(x, w, dy, extra_reader):
            view = x.permute(1, 0)
            dx = F.pad(view, (0, 1)) @ F.pad(dy.sin(), (0, 0, 0, 1))
            if extra_reader:
                reader = view if extra_reader == "same" else x.permute(1, 0)
                return rows(x, w), dx, reader.cos()
            other = F.pad(view, (0, 1)) @ F.pad(dy.cos(), (0, 0, 0, 1))
            return rows(x, w), dx, other

        def leading(x, w, dy):
            dx = F.pad(dy.sin(), (0, 1)) @ F.pad(x.permute(1, 0), (1, 0))
            return rows(x, w), dx

        with config.patch(loop_ordering_after_fusion=True):
            self.check_padding(transposed, x, w, dy, None)
            for use in ("same", "separate"):
                self.check_padding(transposed, x, w, dy, use, removed=True, remaining=2)
            self.check_padding(leading, x, w, t(512, 767), removed=True, remaining=2)
        with config.patch(loop_ordering_after_fusion=False):
            self.check_padding(transposed, x, w, dy, None, removed=True, remaining=4)

        def returned(x, w, dy):
            copy = F.pad(x, (0, 0, 0, 1))
            return rows(x, w), F.pad(dy.sin().mT, (0, 1)) @ copy, copy

        self.check_padding(returned, x, w, dy, removed=True, remaining=2)

        def cropped(x, w):
            y = F.pad(x, (0, 0, 0, 1)) @ w
            return aten.slice.Tensor(y, 0, 0, -1).relu()

        self.check_padding(cropped, t(127, 1152), t(1152, 2048), removed=True)
        self.check_padding(rows, t(127, 2048), t(2048, 2048))
        # A tiny dot cannot repay an extra launch. With no K splitting
        # allowed even a deep K cannot help this narrow single-CTA tile.
        self.check_padding(rows, t(127, 2048), t(2048, 16), removed=True)
        deep = t(127, 16384), t(16384, 16)
        self.check_padding(rows, *deep)
        with patch.object(post_grad, "split_k_reduction", return_value="none"):
            self.check_padding(rows, *deep, removed=True)

    @config.patch(loop_ordering_after_fusion=True)
    def test_new_k_pad_before_transposed_reader(self):
        def fn(h, z, w):
            x = aten.slice.Tensor(h, 1, 0, 15).permute(1, 0)
            a = F.pad(x.permute(1, 0), (0, 1)) @ F.pad(z, (0, 0, 0, 1))
            b = F.pad(x, (0, 0, 0, 1)) @ w
            return a, aten.slice.Tensor(b, 0, 0, -1).sum(0)

        t = self.tensor
        with (
            fake_cuda(),
            FAKE_MODE,
            V.set_fake_mode(FAKE_MODE),
            helion_config.patch(backend="cute"),
        ):
            gm = make_fx(fn)(t(2048, 16), t(256, 15).mT, t(2048, 4096))
            first = next(
                iter(gm.graph.find_nodes(op="call_function", target=aten.mm.default))
            )
            original = first.args[0]
            # The second product visits the new pad of x.T before the
            # mutation regions have been recomputed for the graph.
            self.assertTrue(remove_matmul_padding(gm.graph))
            gm.graph.lint()
            self.assertIsNot(first.args[0], original)

    def test_k_padding_preserves_context(self):
        def fn(a, b):
            return F.pad(a, (0, 3)) @ F.pad(b, (0, 0, 0, 3))

        with (
            fake_cuda(),
            FAKE_MODE,
            V.set_fake_mode(FAKE_MODE),
            helion_config.patch(backend="cute"),
        ):
            gm = make_fx(fn)(self.tensor(128, 125), self.tensor(125, 256))
            graph = gm.graph
            pads = list(
                graph.find_nodes(
                    op="call_function", target=aten.constant_pad_nd.default
                )
            )
            custom = {"stream": 2, "mempool": 7, "mempool_device": 0}
            pads[0].meta["custom"] = custom
            self.assertTrue(remove_matmul_padding(graph))
            graph.lint()
            for target in (aten.constant_pad_nd.default, aten.slice.Tensor):
                (new,) = graph.find_nodes(op="call_function", target=target)
                self.assertEqual(new.meta["custom"], custom)

    def test_move_small_output_pad(self):
        def columns(a, b):
            y = a @ F.pad(b, (0, 3))
            return aten.slice.Tensor(y, -1, 0, -3).relu()

        def rows(a, b):
            y = torch.bmm(F.pad(a, (0, 0, 0, 3)), b)
            return aten.slice.Tensor(y, 1, 0, -3).relu()

        t = self.tensor
        with (
            fake_cuda(),
            FAKE_MODE,
            V.set_fake_mode(FAKE_MODE),
            helion_config.patch(backend="cute"),
        ):
            for fn, inputs, dot, padding in (
                (columns, (t(40, 256), t(61, 256).mT), aten.mm.default, [0, 3, 0, 0]),
                (rows, (t(3, 29, 64), t(3, 40, 64).mT), aten.bmm.default, [0, 0, 0, 3]),
            ):
                with self.subTest(fn=fn.__name__):
                    graph = make_fx(fn)(*inputs).graph
                    self.assertTrue(remove_matmul_padding(graph))
                    graph.lint()
                    (pad,) = graph.find_nodes(
                        op="call_function", target=aten.constant_pad_nd.default
                    )
                    (product,) = graph.find_nodes(op="call_function", target=dot)
                    self.assertEqual(pad.args, (product, padding))
                    self.assertEqual(
                        product.args, tuple(graph.find_nodes(op="placeholder"))
                    )

            # pad_mm marks its replacement slice with original_aten. Even
            # then the caller could read past it with as_strided.
            graph = make_fx(lambda a, b: (a @ F.pad(b, (0, 3)))[:, :-3].t())(
                t(40, 256), t(61, 256).mT
            ).graph
            for node in graph.find_nodes(op="call_function", target=aten.slice.Tensor):
                node.meta["original_aten"] = aten.mm.default
            self.assertFalse(remove_matmul_padding(graph))

        # A 16 x 4 input and its 16 x 8 copy cost 384 bytes. Four
        # columns of zeros on the output of the dot cost 448 bytes.
        self.check_padding(
            lambda a, b: torch.topk((a @ F.pad(b, (0, 4)))[:, :-4], 2).values,
            t(56, 16),
            t(4, 16).mT,
        )
        # The padded 8-column product already has a direct tcgen05 path.
        self.check_padding(columns, t(1024, 16), t(5, 16).mT)
        # The last three columns can hold NaNs from inf * 0.
        self.check_padding(
            lambda a, b: (a @ F.pad(b, (0, 3))).sum(), t(40, 256), t(61, 256).mT
        )
        self.check_padding(columns, t(40, 256), t(61, 257)[:, :256].mT)
        self.check_padding(
            lambda a, b, c: torch.addmm(c, a, F.pad(b, (0, 3)))[:, :-3].relu(),
            t(40, 256),
            t(61, 256).mT,
            t(1),
        )

    def test_drop_padded_rows(self):
        # Only the rows of w need another pitch. x keeps its four rows.
        def padded(x, w):
            product = torch.bmm if x.ndim == 3 else torch.mm
            y = product(F.pad(x, (0, 0, 0, 4)), F.pad(w, (0, 7)))
            y = aten.slice.Tensor(y, x.ndim - 2, 0, -4)
            return aten.slice.Tensor(y, x.ndim - 1, 0, -7).relu()

        t = self.tensor
        with (
            fake_cuda(),
            FAKE_MODE,
            V.set_fake_mode(FAKE_MODE),
            helion_config.patch(backend="cute"),
        ):
            for x, w in ((t(4, 40), t(40, 809)), (t(3, 4, 40), t(3, 40, 809))):
                with self.subTest(shape=x.shape):
                    graph = make_fx(padded)(x, w).graph
                    self.assertTrue(remove_matmul_padding(graph))
                    graph.lint()
                    a, b = graph.find_nodes(op="placeholder")
                    (pad,) = graph.find_nodes(
                        op="call_function", target=aten.constant_pad_nd.default
                    )
                    (crop,) = graph.find_nodes(
                        op="call_function", target=aten.slice.Tensor
                    )
                    (product,) = pad.users
                    self.assertEqual(pad.args[:2], (b, [0, 7]))
                    self.assertEqual(product.args, (a, pad))
                    self.assertEqual(crop.args[0], product)
                    self.assertEqual(product.meta["val"].shape[-2:], (4, 816))
                    self.assertEqual(crop.meta["val"].shape[-2:], (4, 809))

    @config.patch(shape_padding=True, force_shape_pad=True)
    def test_small_output_pad_keeps_column_reduction(self):
        def fn(a, b, pre):
            h = (a @ b).float() * torch.erf(pre.float())
            d = h.to(a.dtype)
            return d, d.float().sum(0)

        t = self.tensor
        with (
            patch.object(pad_mm, "has_triton_for_device", return_value=True),
            patch.object(pad_mm, "_pad_pass_measured", return_value=True, create=True),
        ):
            dot, reduction = helion_sources(fn, t(40, 256), t(61, 256).mT, t(40, 61))
        self.assertIn("hl.tile([40, 61])", dot)
        self.assertNotIn("torch.erf(", dot)
        self.assertIn("torch.erf(", reduction)
        self.assertIn("torch.sum(", reduction)

    @config.patch(shape_padding=True, force_shape_pad=True)
    def test_keep_padding_that_folds_batch_into_rows(self):
        t = self.tensor
        with (
            patch.object(pad_mm, "has_triton_for_device", return_value=True),
            patch.object(pad_mm, "_pad_pass_measured", return_value=True, create=True),
        ):
            x = t(3, 53, 256).transpose(0, 1)
            w = t(512, 256).t().expand(53, -1, -1)

            def private(x, w):
                return torch.bmm(x, w).relu()

            # Packing the transposed rows lets bmm use one large mm.
            kernels = helion_sources(private, x, w)
            dot = next(src for src in kernels if "torch.addmm(" in src)
            self.assertIn("hl.tile([424, 512])", dot)

            # A dense left operand can already fold the batch. A
            # distinct weight per batch cannot share a single mm.
            (dense,) = helion_sources(private, t(53, 3, 256), w)
            self.assertIn("hl.tile([159, 512])", dense)
            (batched,) = helion_sources(private, x, t(53, 512, 256).mT)
            self.assertIn("hl.tile([53, 3, 512])", batched)

            # A full row tile needs no pack. Returning the product
            # itself must not expose an eight-row batch stride.
            (large,) = helion_sources(
                private,
                t(1001, 4, 256).transpose(0, 1),
                t(512, 256).t().expand(4, -1, -1),
            )
            self.assertIn("hl.tile([4, 1001, 512])", large)
            (returned,) = helion_sources(torch.bmm, x, w)
            self.assertIn("hl.tile([53, 3, 512])", returned)

    def test_private_padding_only(self):
        def fn(x, w):
            a = F.pad(x, (0, 1))
            b = F.pad(x, (0, 1))
            c = F.pad(x, (0, 1))
            d = F.pad(x, (0, 1))
            e = F.pad(x, (0, 1), value=1.0)
            y = a @ w, b @ w, c @ w, d @ w, e @ w
            x.zero_()
            return (*y, a, b.mT, F.pad(x, (0, 1)) @ w)

        with fake_cuda(), FAKE_MODE:
            gm = make_fx(fn)(self.tensor(8, 15), self.tensor(16, 32))
            reuse_matmul_padding(gm)
        gm.graph.lint()
        products = gm.graph.find_nodes(op="call_function", target=aten.mm.default)
        a, b, c, d, e, after = (node.args[0] for node in products)
        self.assertIs(c, d)
        self.assertEqual(len({a, b, c, e, after}), 5)

    def test_padded_output_strides(self):
        def fn(a, b):
            n = b.size(2)
            y = torch.bmm(F.pad(a, (0, 0, 0, 1)), F.pad(b, (0, 96 - n)))
            y = aten.slice.Tensor(y, 1, 0, 127)
            if n < 96:
                y = aten.slice.Tensor(y, 2, 0, n)
            return y.relu(), y

        for n, recorded in ((91, True), (96, True), (91, False)):
            with (
                self.subTest(n=n, recorded=recorded),
                fake_cuda(),
                FAKE_MODE,
                V.set_fake_mode(FAKE_MODE),
                helion_config.patch(backend="cute"),
                config.patch(strict_output_strides=False),
            ):
                gm = make_fx(fn)(self.tensor(3, 127, 128), self.tensor(3, n, 128).mT)
                out = gm.graph.output_node()
                # pad_mm transfers the matched bmm to the last slice.
                out.args[0][1].meta["original_aten"] = aten.bmm.default
                plain = (127 * n, n, 1)
                if recorded:
                    out.meta["user_visible_output_idxs"] = [0, 1]
                    out.meta["original_output_strides"] = [plain, plain]
                self.assertTrue(remove_matmul_padding(gm.graph))
                if recorded:
                    # Keep the batch and row pitch together. Padding only
                    # M would change the batch pitch for no row benefit.
                    direct = (128 * 96, 96, 1) if n < 96 else plain
                    self.assertEqual(
                        out.meta["original_output_strides"], [plain, direct]
                    )
                else:
                    self.assertNotIn("original_output_strides", out.meta)

    def check_padding(self, fn, *args, removed=False, remaining=0, mode=FAKE_MODE):
        with (
            fake_cuda(),
            mode,
            V.set_fake_mode(mode),
            helion_config.patch(backend="cute"),
        ):
            gm = make_fx(fn)(*args)
            graph = gm.graph
            before = str(graph)
            self.assertIn("constant_pad_nd", before)
            self.assertEqual(remove_matmul_padding(graph), removed)
            graph.lint()
            if removed:
                targets = [n.target for n in graph.nodes]
                self.assertEqual(targets.count(aten.constant_pad_nd.default), remaining)
                self.assertNotIn(aten.cat.default, targets)
                self.assertNotIn(aten.slice.Tensor, targets)
            else:
                self.assertEqual(str(graph), before)
            return graph

    def test_baddbmm(self):
        # pad_mm does not pad baddbmm. Spell out the broadcast bias and
        # require the original operands, coefficients and updated metadata.
        def fn(bias, a, b):
            padded = torch.cat([bias, bias.new_zeros(7)])
            y = torch.baddbmm(padded, a, F.pad(b, (0, 7)), alpha=2, beta=3)
            return aten.slice.Tensor(y, 2, 0, 121).relu()

        t = self.tensor
        graph = self.check_padding(
            fn, t(121), t(3, 125, 128), t(3, 121, 128).mT, removed=True
        )
        (dot,) = graph.find_nodes(op="call_function", target=aten.baddbmm.default)
        self.assertEqual(dot.args, tuple(graph.find_nodes(op="placeholder")))
        self.assertEqual(dot.kwargs, {"alpha": 2, "beta": 3})
        self.assertEqual(dot.meta["val"].shape, (3, 125, 121))

    def test_explicit_slice(self):
        # A new tensor can lose the pad. A view of the product can
        # expose all 128 columns, including NaNs from inf * 0.
        def prefix(x):
            return aten.slice.Tensor(x, 1, 0, 121)

        def fn(reader, a, b):
            return reader(a @ F.pad(b, (0, 7)))

        def view_dtype(y):
            # Viewing pairs of bf16 values as int32 needs an even row
            # stride. The padded stride is 128, the unpadded one 121.
            x = aten.slice.Tensor(prefix(y), 1, 0, 120)
            return x.view(torch.int32).clone()

        def past_split(y):
            first = aten.unsafe_split(prefix(y), 60, 1)[0]
            return first.as_strided((125, 128), (128, 1)).relu()

        a, b = self.tensor(125, 128), self.tensor(121, 128).t()
        zeros = functools.partial(torch.zeros, 125, 121, dtype=a.dtype, device=a.device)
        for reader, removed in (
            (lambda y: prefix(y).relu(), True),
            (lambda y: (prefix(y).relu(), prefix(y).neg()), True),
            (lambda y: (prefix(y).relu(), y.sum()), False),
            (lambda y: aten.slice.Tensor(y, 1, 1, 122).relu(), False),
            (lambda y: aten.slice.Tensor(y, 1, 0, 120).relu(), False),
            (prefix, False),
            (past_split, False),
            (view_dtype, False),
            (lambda y: prefix(y).t().unsqueeze(0), False),
            (lambda y: prefix(y).add_(1).relu(), False),
            # copy_ writes its first operand and only reads the second.
            (lambda y: zeros().copy_(prefix(y)), True),
            (lambda y: prefix(y).copy_(zeros()).relu(), False),
            (lambda y: prefix(y).as_strided((125, 128), (128, 1)).relu(), False),
            (lambda y: strided_copy(prefix(y), [125, 128], [128, 1]), False),
        ):
            with self.subTest(reader=reader):
                self.check_padding(functools.partial(fn, reader), a, b, removed=removed)

    def test_unsafe_operands(self):
        def prefix(x):
            return aten.slice.Tensor(x, 1, 0, 121).relu()

        def write(a, b):
            padded = F.pad(b, (0, 7))
            b.t().add_(1)
            return prefix(a @ padded)

        def ignored_bias(a, b):
            # CUDA addmm with beta=0 ignores even a higher-rank bias.
            bias = a.new_ones((1, 1, 1))
            return prefix(torch.addmm(bias, a, F.pad(b, (0, 7)), beta=0))

        def short_bias(a, b):
            # Only column zero has a bias. Dropping the cat would add
            # one to every column via broadcasting.
            bias = torch.cat([a.new_ones(1), a.new_zeros(127)])
            return prefix(torch.addmm(bias, a, F.pad(b, (0, 7))))

        a, b = self.tensor(125, 128), self.tensor(121, 128).t()
        for fn in (
            write,
            short_bias,
            ignored_bias,
            lambda a, b: prefix(a @ F.pad(b, (7, 0))),
            lambda a, b: prefix(a @ F.pad(b, (0, 7), value=1)),
            lambda a, b: aten.slice.Tensor(a @ F.pad(b, (0, 121)), 1, 0, 242, 2).relu(),
            lambda a, b: (
                F.pad(aten.slice.Tensor(a, 1, 0, 125), (0, 3))
                @ F.pad(aten.slice.Tensor(b, 0, 0, 127), (0, 0, 0, 1))
            ),
            lambda a, b: prefix(F.pad(a, (0, 0, 0, 3)) @ F.pad(b, (0, 7))),
        ):
            with self.subTest(fn=fn):
                self.check_padding(fn, a, b)

    def test_rows(self):
        def fn(a, b):
            y = F.pad(a, (0, 0, 0, 3)) @ b
            return aten.slice.Tensor(y, 0, 0, -3).relu()

        t = self.tensor
        self.check_padding(fn, t(125, 128), t(128, 128), removed=True)
        mode, m = symbolic_size(125)
        self.check_padding(fn, t(m, 128, mode=mode), t(128, 128, mode=mode), mode=mode)

    def test_moved_input_write(self):
        def fn(a, b):
            y = F.pad(a, (0, 0, 0, 3)) @ b
            a.add_(1)
            return aten.slice.Tensor(y, 0, 0, 125).relu()

        with (
            fake_cuda(),
            FAKE_MODE,
            V.set_fake_mode(FAKE_MODE),
            helion_config.patch(backend="cute"),
        ):
            graph = make_fx(fn)(self.tensor(125, 128), self.tensor(128, 128)).graph
            compute_mutation_region_ids(graph)
            (product,) = graph.find_nodes(op="call_function", target=aten.mm.default)
            (write,) = graph.find_nodes(op="call_function", target=aten.add_.Tensor)
            # A preceding pass moves the write after the pad but before the mm.
            # The product must still read the old value of a.
            product.prepend(write)
            graph.lint()
            self.assertFalse(remove_matmul_padding(graph))

    def test_computed_k_tail(self):
        def fn(a, b, s):
            return F.pad((2 * (s[0] - a)).T, (0, 3)) @ F.pad(b, (0, 0, 0, 3))

        t = self.tensor
        self.check_padding(fn, t(125, 128), t(125, 128), t(1))

    def test_chained_products(self):
        # Trimming the first product leaves a 121-column matrix.
        # Its old shape would let the second dot drop a necessary K pad.
        def fn(a, b, c):
            x = aten.slice.Tensor(a @ F.pad(b, (0, 7)), 1, 0, 121)
            return F.pad(x, (0, 7)) @ c

        t = self.tensor
        graph = self.check_padding(
            fn, t(125, 128), t(121, 128).t(), t(128, 128), removed=True, remaining=1
        )
        first, second = graph.find_nodes(op="call_function", target=aten.mm.default)
        self.assertEqual(first.meta["val"].shape, (125, 121))
        self.assertIs(second.args[0].target, aten.constant_pad_nd.default)


@skipUnlessBackends(["cute"])
class TestMatmulReduction(TestCase):
    @staticmethod
    def aligned_matrices(m, n, k):
        a = cuda_tensor(m, k, dtype=torch.bfloat16)
        b = cuda_tensor(n, k, dtype=torch.bfloat16)
        return a, b.mT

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
                if fn is not reversed_rows:
                    self.assertNotIn(".index", sources[0])
                    self.assertIn(".index" if fn is rows else "hl.arange(", sources[1])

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

    def test_partials_beside_a_bias(self):
        """The threads that reduce a tile of the product cannot load b. The next
        kernel reduces, unless the tile also stores the product with b."""

        def total(x, w, b):
            return torch.nn.functional.linear(x, w.mT, b).float().sum(0)

        def largest(x, w, b):
            return torch.nn.functional.linear(x, w.mT, b).float().amax(0)

        def rows(x, w, b):
            return torch.nn.functional.linear(x, w.mT, b).float().sum(1)

        def stored(x, w, b):
            y = torch.nn.functional.linear(x, w.mT, b)
            return y, y.float().sum(0)

        x = cuda_tensor(4096, 256, dtype=torch.float16)
        w = cuda_tensor(256, 12800, dtype=torch.float16)
        b = cuda_tensor(12800, dtype=torch.float16)
        for fn, inside in (
            (total, False),
            (largest, False),
            (rows, False),
            (stored, True),
        ):
            with self.subTest(fn=fn.__name__):
                dot, fold = helion_sources(fn, x, w, b)
                self.assertIn("in2[tile_x]", dot)
                self.assertEqual("ws = torch.empty(" in dot, inside)
                self.assertIn(
                    "in0[tile_x, :]" if fn is rows else "in0[:, tile_x]", fold
                )

        # A constant needs no load.
        def shifted(x, w):
            one = torch.ones((), dtype=x.dtype, device=x.device)
            return torch.addmm(one, x, w).float().sum(0)

        dot, _ = helion_sources(shifted, x, w)
        self.assertIn("ws = torch.empty(", dot)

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

    def test_column_sum_over_split_axis(self):
        # [outer, n, inner] addresses the same columns as [outer * inner, n].
        # The two reduced dims need not be adjacent.
        def plain(a, b):
            y = a @ b
            z = y.unflatten(0, (4, -1)).transpose(1, 2)
            return y, z.float().sum((0, -1))

        def epilogue(a, b):
            y = torch.einsum("mk,kn->mn", a, b)
            z = y.unflatten(0, (4, -1)).transpose(1, 2).relu()
            return z.transpose(1, 2).flatten(0, 1), z.float().sum((0, 2))

        for fn, transpose in ((plain, False), (epilogue, False), (epilogue, True)):
            with (
                self.subTest(fn=fn.__name__, transpose=transpose),
                patch.object(HelionChoices, "transpose_matmul", return_value=transpose),
            ):
                dot, fold = helion_sources(fn, *self.matrices())
                self.assertIn("ws[tile_y.begin // 128", dot)
                self.assertEqual("torch.relu(" in dot, fn is epilogue)
                self.assertIn("in0[:, tile_x]", fold)

    def test_column_sum_over_mixed_axes_keeps_split(self):
        # Same extents, but the inner 4 values now come from different
        # columns. The partials of a column sum cannot be used.
        def mixed(a, b):
            y = (a @ b).view(1024, 1024, 4).relu()
            return y, y.float().sum((0, 2))

        def shared(a, b):
            y = (a @ b).unflatten(0, (4, -1)).transpose(1, 2)
            z = y.relu()
            return y * 2, z, z.float().sum((0, 2))

        self.assertNotIn("return ws", helion_output_code(mixed, *self.matrices()))
        code = helion_output_code(shared, *self.matrices())
        self.assertNotIn("return ws", code)
        self.assertEqual(code.count("torch.sum("), 2)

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

    def test_reshape_keeps_the_reduction_domain(self):
        a, b = self.matrices()
        dot, fold = helion_sources(
            lambda a, b: (a @ b).view(4096, -1, 32).sum((1, 2)), a, b
        )
        self.assertIn("ws[tile_y, tile_x.id] = torch.sum(", dot)
        self.assertIn("in0[tile_x, :]", fold)
        code = helion_output_code(lambda a, b: (a @ b).view(4096, -1, 32).sum(2), a, b)
        self.assertNotIn("return ws", code)

    def test_reshape_keeps_direct_bias_in_dot(self):
        a = cuda_tensor(1008, 2048, dtype=torch.bfloat16)
        b = cuda_tensor(1024, 2048, dtype=torch.bfloat16)

        def check(width, bias, in_dot):
            def fn(a, b, v):
                y = (a @ b).view(1008, 8, 128) + bias(v)
                return y.flatten(1), y.float().square().mean((1, 2))

            v = cuda_tensor(width, dtype=torch.bfloat16)
            with self.subTest(width=width):
                dot, reduction = helion_sources(fn, a, b.mT, v)
                self.assertEqual("in2[" in dot, in_dot)
                self.assertEqual(" + " in reduction, not in_dot)

        check(1024, lambda v: v.view(1, 8, 128), True)
        check(8, lambda v: v.view(1, 8, 1), False)
        check(2048, lambda v: v[::2].view(1, 8, 128), False)

    def test_permuted_split_axis_stays_outside_dot(self):
        def fn(a, b, v):
            h = (a @ b).view(1008, 8, 128) + v.transpose(1, 2)
            return h.flatten(1), h.float().square().mean((1, 2))

        a = cuda_tensor(1008, 2048, dtype=torch.bfloat16)
        b = cuda_tensor(1024, 2048, dtype=torch.bfloat16)
        v = cuda_tensor(1008, 128, 8, dtype=torch.bfloat16)
        dot, *rest = helion_sources(fn, a, b.mT, v)
        self.assertNotIn("in2[", dot)
        self.assertIn(" + ", "".join(rest))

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
                # Clipped BF16 tiles only store the product.
                stores = 2 if dtype is torch.float32 else 1
                self.assertEqual(dot.count("[tile_y, tile_x] = "), stores)
                self.assertNotIn("torch.addmm(", reader)

    def test_rejected_reduction_view_restores_loops(self):
        original = Scheduler.can_fuse
        trials = []

        def reject(scheduler, producer, reader, shared):
            trials.append([reader.get_ranges()])
            return False

        def try_pair(scheduler, producer, reader, *args, **kwargs):
            before = reader.get_ranges()
            result = original(scheduler, producer, reader, *args, **kwargs)
            if trials and len(trials[-1]) == 1:
                trials[-1] += [before, reader.get_ranges()]
            return result

        a, b = self.matrices()
        with (
            patch.object(Scheduler, "can_fuse", try_pair),
            patch.object(InductorChoices, "can_fuse", reject),
        ):
            helion_sources(lambda a, b: (a @ b).view(4096, -1, 32).sum((1, 2)), a, b)
        merged = [t for t in trials if len(t[0][1]) < len(t[1][1])]
        self.assertTrue(merged)
        for _, before, after in merged:
            self.assertEqual(before, after)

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
    def test_concatenated_bias_with_scalar_input_copies(self):
        def product(a, b, left, right):
            bias = torch.cat((left, right))
            y = torch.addmm(bias, a, b) if a.ndim == 2 else torch.baddbmm(bias, a, b)
            return y, y.float().sum(-1)

        def half(*shape):
            return cuda_tensor(*shape, dtype=torch.float16)

        # The two column loops can share a launch. The row sum still
        # reads both parts after the dot and bias have rounded together.
        a, b = half(67, 128), half(128, 258)[:, ::2]
        left, right = half(65), half(64)
        dot, row = helion_sources(product, a, b, left, right, shape_padding=False)
        self.assertEqual(dot.count("torch.addmm("), 2)
        self.assertNotIn("acc.to(", dot)
        self.assertNotIn("acc1.to(", dot)
        self.assertIn("sum(", row)

        batched, row = helion_sources(
            product,
            half(3, 67, 128),
            half(3, 128, 130)[:, :, 1:],
            left,
            right,
            shape_padding=False,
        )
        self.assertIn("torch.baddbmm(", batched)
        self.assertIn("extra_mask=", batched)
        self.assertNotIn("acc.to(", batched)
        self.assertIn("sum(", row)

        def packed(a, b, left, right):
            return torch.addmm(torch.cat((left, right)), a, b)

        # Retain direct tile loads. Also pack when the smaller tile's
        # extra reads cost more than the launch and bias round trip.
        for x, w, first, second in (
            (a, half(129, 128).mT, left, right),
            # Reading alternate columns doubles the traffic from B.
            (half(256, 512), half(512, 1024)[:, ::2], half(256), half(256)),
            (half(512, 1024), half(1024, 2048)[:, ::2], half(512), half(512)),
        ):
            bias, native = helion_sources(
                packed, x, w, first, second, shape_padding=False
            )
            self.assertNotIn("torch.addmm(", bias)
            self.assertEqual(native.count("torch.addmm("), 1)

        # Equal pieces can share block sizes across the two loops.
        (equal,) = helion_sources(
            packed, a, half(128, 256)[:, ::2], half(64), half(64), shape_padding=False
        )
        self.assertEqual(equal.count("torch.addmm("), 2)
        self.assertIn("hl.register_block_size(", equal)

        # Packing a full bias split across rows costs a round trip
        # for every output element. Both row ranges can read it in place.
        rows = helion_sources(
            packed, a, b, half(33, 129), half(34, 129), shape_padding=False
        )
        self.assertEqual(len(rows), 1)
        self.assertIn("torch.addmm(", rows[0])

        # A computed piece still rounds in the bias buffer.
        def padded(a, b, p, q):
            return torch.addmm(torch.cat((p + q, p.new_zeros(64))), a, b)

        bias, native = helion_sources(padded, a, b, left, half(65), shape_padding=False)
        self.assertNotIn("torch.addmm(", bias)
        self.assertEqual(native.count("torch.addmm("), 1)

    def test_concatenated_bias_constants(self):
        def product(a, b, left, right, mask):
            bias = torch.cat((left, right))
            tail = torch.full((64,), fill, dtype=a.dtype, device=a.device)
            if kind == "pad":
                bias = torch.nn.functional.pad(bias, (64, 0), value=fill)
            elif kind == "where":
                bias = torch.where(mask, tail, bias)
            else:
                bias = torch.cat((bias, tail))
            return torch.addmm(bias, a, b, beta=3)

        for dtype in (torch.float16, torch.bfloat16):
            a = cuda_tensor(67, 128, dtype=dtype)
            left = cuda_tensor(32, dtype=dtype)
            mask = cuda_tensor(64, dtype=torch.bool)
            for kind in ("cat", "pad", "where"):
                with self.subTest(dtype=dtype, kind=kind):
                    cols = 64 if kind == "where" else 128
                    b = cuda_tensor(128, cols * 2, dtype=dtype)[:, ::2]
                    args = (a, b, left, cuda_tensor(32, dtype=dtype), mask)
                    # Pack the bias to round the fill before multiplying.
                    fill = 1.0004
                    bias, dot = helion_sources(product, *args, shape_padding=False)
                    self.assertNotIn("torch.addmm(", bias)
                    self.assertEqual(dot.count("torch.addmm("), 1)
                    self.assertNotIn("1.0004", dot)

    def test_returned_row_reduction_input(self):
        # Put h = a @ b + r beside the statistics when a full-matrix r
        # would constrain the dot's tile. A broadcast vector stays cheap.
        def fn(a, b, r):
            h = a @ b + r
            return h, h.float().square().mean(-1)

        for rows, width, k, bias, backend, with_row in (
            (1000, 1020, 2048, False, "cute", True),
            # The epilogue ring cannot stage a residual on a partial
            # row tile. A producer may still load it at another width.
            (1000, 4096, 4096, False, "cute", True),
            (1024, 4096, 4096, False, "cute", False),
            (1000, 1024, 512, False, "cute", True),
            (1000, 1024, 2048, False, "cute", True),
            (1024, 992, 2048, False, "cute", True),
            (1152, 1024, 2048, False, "cute", True),
            # A warp MMA can use whole tiles. On a long grid the
            # exposed tail costs less than storing the extra matrix.
            (96, 320, 640, False, "cute", False),
            (628352, 256, 384, False, "cute", False),
            # A skinny product may transpose or lose the epilogue.
            (16, 1024, 2048, False, "cute", False),
            (16, 4096, 14336, False, "cute", True),
            (16, 4096, 14336, True, "cute", False),
            (64, 2048, 4096, False, "cute", True),
            (64, 512, 2048, False, "cute", True),
            (16, 8192, 8192, False, "cute", True),
            # A broadcast alone needs no matrix. An empty backend
            # plan leaves the regular scheduler choice intact.
            (1000, 1024, 2048, True, "cute", False),
            (1000, 1024, 2048, False, "triton", False),
        ):
            with self.subTest(rows=rows, width=width, k=k, bias=bias, backend=backend):
                a = cuda_tensor(rows, k, dtype=torch.bfloat16)
                b = cuda_tensor(width, k, dtype=torch.bfloat16)
                residual = (width,) if bias else (rows, width)
                r = cuda_tensor(*residual, dtype=torch.bfloat16)
                dot, row = helion_sources(fn, a, b.mT, r, backend=backend)
                self.assertIn("torch.addmm(", dot)
                self.assertIn("torch.sum(", row)
                self.assertEqual("in2[" in dot, not with_row)
                self.assertEqual(" + " in row, with_row)

    @config.patch(shape_padding=False)
    def test_independent_matmul_store(self):
        def fn(a, w, x, b):
            v = x + b
            return v.relu(), v + a @ w.T

        def hypot(a, w, x):
            return torch.hypot(x, x), a @ w.T + x

        a = cuda_tensor(127, 512, dtype=torch.bfloat16)
        w = cuda_tensor(384, 512, dtype=a.dtype)
        x = cuda_tensor(127, 384, dtype=a.dtype)
        # The independent store can use an entire tile or a device
        # scalar with x, but not a row staged for the accumulator.
        for shape, count in (((384,), 2), ((1,), 1), ((127, 384), 1)):
            with self.subTest(shape=shape):
                b = cuda_tensor(*shape, dtype=a.dtype)
                kernels = helion_sources(fn, a, w, x, b)
                self.assertEqual(len(kernels), count)
        self.assertEqual(len(helion_sources(hypot, a, w, x)), 2)

        def scalar(a, w, x, b):
            return (x + b).relu(), x + a @ w.T

        integer = cuda_tensor(1, dtype=torch.int32).squeeze()
        self.assertEqual(len(helion_sources(scalar, a, w, x, integer)), 2)
        # Realizing x + b hides the row read from the relu node.
        with config.patch(realize_reads_threshold=0):
            row = cuda_tensor(384, dtype=a.dtype)
            self.assertEqual(len(helion_sources(fn, a, w, x, row)), 2)

    def test_batched_matmul_with_vectors_in_its_epilogue(self):
        def attention(q, k, x, bias, total):
            p = (x + bias.permute(2, 0, 1)).float().exp() / total[..., None]
            return p, torch.bmm(q, k).float() * p

        def product(*args):
            return attention(*args)[1]

        def both(*args):
            p, y = attention(*args)
            return p.to(args[0].dtype), y

        def backward(q, k, x, bias, total):
            # Its sum over a row flattens the loops to [12 * rows, rows].
            p = (x + bias.permute(2, 0, 1)).float().softmax(-1)
            grad = torch.bmm(q, k).float()
            grad = torch._softmax_backward_data(grad, p, -1, torch.float32)
            return p.to(q.dtype), grad.to(q.dtype)

        # total[tile_z, tile_y] keeps an FP32 result off tcgen05. Few rows do
        # not pay for another launch. The warp MMA can then store p as well.
        for fn, rows, count in (
            (product, 512, 2),
            (backward, 512, 5),
            (product, 64, 1),
            (both, 64, 1),
        ):
            with self.subTest(fn=fn.__name__, rows=rows):
                q = cuda_tensor(12, rows, 64, dtype=torch.bfloat16)
                k = cuda_tensor(12, 64, rows, dtype=q.dtype)
                x = cuda_tensor(12, rows, rows, dtype=q.dtype)
                bias = cuda_tensor(rows, rows, 12, dtype=q.dtype)
                total = cuda_tensor(12, rows, dtype=torch.float32)
                sources = helion_sources(fn, q, k, x, bias, total)
                self.assertEqual(len(sources), count)
                (dot,) = [src for src in sources if "torch.baddbmm(" in src]
                self.assertEqual("torch.exp(" in dot, count == 1)

    @config.patch(shape_padding=False)
    def test_row_statistics_with_several_matrix_inputs(self):
        def add(a, b, r, s):
            h = a @ b + r + s
            return h, h.float().square().mean(-1)

        def select(a, b, r, mask):
            h = torch.where(mask, a @ b, r)
            return h, h.float().square().mean(-1)

        a = cuda_tensor(1000, 2048, dtype=torch.bfloat16)
        b = cuda_tensor(1024, 2048, dtype=a.dtype)
        r = cuda_tensor(1000, 1024, dtype=a.dtype)
        for fn, dtype in ((add, a.dtype), (select, torch.bool)):
            with self.subTest(dtype=dtype):
                other = cuda_tensor(1000, 1024, dtype=dtype)
                dot, row = helion_sources(fn, a, b.mT, r, other)
                self.assertIn("torch.addmm(", dot)
                self.assertNotIn("in2[", dot)
                self.assertIn("torch.sum(", row)
                self.assertIn("torch.where(" if fn is select else " + ", row)

    @config.patch(comprehensive_padding=True, padding_stride_threshold=0)
    def test_residual_placement_with_pointwise_reader(self):
        def fn(a, b, r):
            h = a @ b + r
            return h, h.float().square().mean(-1), h.relu()

        # Both readers can use the same sum even when the dot has padding
        # between rows. With whole tiles the dot can keep the residual.
        for rows, width, late_ordering, with_row in (
            (1000, 1024, True, True),
            (1000, 1020, True, True),
            (1000, 1020, False, True),
            (1024, 1024, True, False),
        ):
            with (
                self.subTest(rows=rows, width=width, late_ordering=late_ordering),
                config.patch(loop_ordering_after_fusion=late_ordering),
            ):
                a = cuda_tensor(rows, 2048, dtype=torch.bfloat16)
                b = cuda_tensor(width, 2048, dtype=a.dtype)
                r = cuda_tensor(rows, width, dtype=a.dtype)
                code = helion_output_code(fn, a, b.mT, r)
                dot, row = SOURCE_RE.findall(code)
                self.assertIn("torch.addmm(", dot)
                self.assertIn("torch.sum(", row)
                self.assertEqual("in2[" in dot, not with_row)
                self.assertEqual(" + " in row, with_row)
                if with_row:
                    self.assertIn("torch.relu(", row)
                if width == 1020:
                    self.assertIn("empty_strided_cuda((1000, 1020), (1024, 1)", code)

    def test_residual_placement_with_reordered_reader(self):
        def flipped(h):
            return h.flip(-1)

        def transposed(h):
            return h.mT.contiguous()

        def shifted(h):
            return h + h.roll(1, 1)

        def fn(read, a, b, r):
            h = a @ b + r
            return h, h.float().square().mean(-1), read(h)

        a = cuda_tensor(1000, 2048, dtype=torch.bfloat16)
        b = cuda_tensor(1024, 2048, dtype=a.dtype)
        r = cuda_tensor(1000, 1024, dtype=a.dtype)
        for read in (flipped, transposed, shifted):
            with self.subTest(reader=read.__name__):
                dot, *readers = helion_sources(functools.partial(fn, read), a, b.mT, r)
                self.assertIn("torch.addmm(", dot)
                self.assertIn("in2[", dot)
                self.assertTrue(any("torch.sum(" in s for s in readers))

    @skipUnlessBackends(["cute"])
    def test_residual_placement_reads_input_offset(self):
        def fn(a, b, r):
            h = a @ b + r
            return h, h.float().square().mean(-1)

        a = cuda_tensor(128, 1024, dtype=torch.bfloat16)
        b = cuda_tensor(1024 * 3072 + 8, dtype=torch.bfloat16)
        r = cuda_tensor(128, 3072, dtype=torch.bfloat16)
        for offset in (0, 8):
            right = b[offset : offset + 1024 * 3072].view(1024, 3072)
            dot, row = helion_sources(fn, a, right, r)
            self.assertEqual("in2[" in dot, offset != 0)
            self.assertEqual(" + " in row, offset == 0)

    def test_repeated_matmul_epilogue(self):
        def fn(a, b, u, d):
            x = (a @ b).float()
            y = x / (torch.exp(-x) + 1.0)
            return y * u, y * d, x * u * d

        def sources(m, launch):
            a = cuda_tensor(m, 256, dtype=torch.bfloat16)
            b = cuda_tensor(256, 4096, dtype=a.dtype)
            u, d = [cuda_tensor(m, 4096, dtype=a.dtype) for _ in range(2)]
            rates = MatmulRates(scalar=40e12, bandwidth=7e12, mma=1e15, launch=launch)
            with patch("helion.inductor.choices.matmul_rates", return_value=rates):
                return helion_sources(fn, a, b, u, d, shape_padding=False)

        # The repeated loads, exp and arithmetic have to outweigh a launch.
        # On GB300: 2.8 against 5.6 us split at 32 rows, 6.3 against 4.8 us at
        # 128 rows, 112 against 48 us at 4096 rows.
        self.assertEqual(len(sources(32, 1e-6)), 1)
        self.assertEqual(len(sources(128, 1e-6)), 2)
        dot, stores = sources(4096, 1e-6)
        self.assertIn("torch.addmm(", dot)
        self.assertNotIn("torch.exp(", dot)
        self.assertEqual(stores.count("torch.exp("), 1)
        self.assertIn("out2[tile_x]", stores)
        self.assertEqual(len(sources(4096, 1e-3)), 1)

        # The same FX origin at transposed indices still needs both sines.
        def transposed(a, b, u):
            x = (a @ b).float()
            g = u.sin()
            return x * g, x * g.T

        a = cuda_tensor(4096, 256, dtype=torch.bfloat16)
        b = cuda_tensor(256, 4096, dtype=a.dtype)
        u = cuda_tensor(4096, 4096)
        rates = MatmulRates(scalar=40e12, bandwidth=7e12, mma=1e15)
        with patch("helion.inductor.choices.matmul_rates", return_value=rates):
            code = helion_sources(transposed, a, b, u, shape_padding=False)
            (joint,) = code
            self.assertEqual(joint.count("torch.sin("), 2)

        def dead(a, b, u):
            x = (a @ b).float()
            g = u.sin()
            return x * g.pow(0), x * g

        with patch("helion.inductor.choices.matmul_rates", return_value=rates):
            (joint,) = helion_sources(dead, a, b, u, shape_padding=False)
            self.assertEqual(joint.count("torch.sin("), 1)
            # Halves of a row are still contiguous.
            left, right = cuda_tensor(4096, 8192, dtype=a.dtype).chunk(2, dim=1)
            _, stores = helion_sources(fn, a, b, left, right, shape_padding=False)
            self.assertEqual(stores.count("torch.exp("), 1)

    def test_separate_matmul_epilogue(self):
        # A training step recomputes y = x @ w.T + b for the activation and
        # for its gradient. Both stores need tanh(y).
        def step(x, w, b, g):
            y = torch.addmm(b, x, w.T)
            t = y.tanh()
            return y * t, g * (1 - t * t)

        def saved(x, w, b, g):
            y = torch.addmm(b, x, w.T)
            return y, y * y.tanh()

        def single(x, w, b, g):
            y = torch.addmm(b, x, w.T)
            return y * y.tanh()

        def chained(x, w, b, g):
            y = torch.addmm(b, x, w.T)
            h = y * y.tanh()
            return y, h, y * h

        rates = MatmulRates(scalar=40e12, bandwidth=7.1e12, mma=1.25e15)
        for fn, m, n, k, count in (
            (step, 1031, 3072, 768, 2),
            (step, 512, 3072, 768, 2),
            (saved, 1024, 3072, 768, 2),
            # Another kernel reuses h. The epilogue computes it twice.
            (chained, 769, 2080, 3344, 2),
            # A single store keeps the tiles of the plain dot.
            (single, 1024, 3072, 768, 1),
            # Few outputs: a launch costs more than the epilogue.
            (step, 128, 1024, 256, 1),
            # The epilogue overlaps the multiply-adds of the next tile.
            (step, 2048, 16384, 4096, 1),
            (saved, 16384, 3072, 768, 1),
        ):
            x, w, b, g = [
                cuda_tensor(*shape, dtype=torch.bfloat16)
                for shape in ((m, k), (n, k), (n,), (m, n))
            ]
            with (
                self.subTest(fn=fn.__name__, m=m, n=n, k=k),
                patch("helion.inductor.choices.matmul_rates", return_value=rates),
            ):
                sources = helion_sources(fn, x, w, b, g)
                self.assertEqual(len(sources), count)
                self.assertIn("torch.addmm(", sources[0])
                # The dot keeps its bias. One loop computes tanh for all stores.
                self.assertIn("in2[tile_x]", sources[0])
                self.assertEqual("torch.tanh(" in sources[0], count == 1)
                self.assertEqual("".join(sources).count("torch.tanh("), 1)

    def test_inputs_of_a_separate_matmul_epilogue(self):
        def relu(x, w, b, g):
            y = torch.addmm(b, x, w.T)
            return y.relu(), torch.where(y > 0, g, 0)

        def halves(x, w, b, g):
            y = x @ w.T
            up, grad = g.chunk(2, dim=1)
            return F.silu(y) * up, torch.ops.aten.silu_backward(grad, y)

        def vector(x, w, b, g):
            y = x @ w.T
            return y * b, y + b

        rates = MatmulRates(scalar=40e12, bandwidth=7.1e12, mma=1.25e15)
        for fn, m, n, k, width, count in (
            # Each loop of the epilogue adds the bias again.
            (relu, 1024, 3072, 768, 3072, 2),
            # On the clipped tiles of 278 rows, reading halves of a row
            # beside acc costs the CTA pair.
            (halves, 278, 1280, 320, 2560, 2),
            # A row vector is not another matrix.
            (vector, 127, 3072, 768, 3072, 1),
        ):
            x, w, b, g = [
                cuda_tensor(*shape, dtype=torch.bfloat16)
                for shape in ((m, k), (n, k), (n,), (m, width))
            ]
            with (
                self.subTest(fn=fn.__name__),
                patch("helion.inductor.choices.matmul_rates", return_value=rates),
            ):
                dot, *stores = helion_sources(fn, x, w, b, g, shape_padding=False)
                self.assertEqual(1 + len(stores), count)
                self.assertIn("torch.addmm(", dot)

    def test_matmul_epilogue_that_leaves_sms_idle(self):
        # Only a dot with a single result can add up the products of slices of
        # K, or share its tiles between two CTAs. Both use SMs that have no
        # tile of the output.
        def results(b, x, w):
            h = torch.addmm(b, x, w)
            return h, F.silu(h)

        def reduced(b, x, w):
            h = torch.addmm(b, x, w)
            return h, F.silu(h).float().sum(-1)

        rates = MatmulRates(scalar=40e12, bandwidth=7.1e12, mma=1.25e15)
        for fn, m, n, k, count in (
            # Slices of K.
            (results, 128, 128, 4096, 2),
            (results, 960, 8, 14720, 2),
            (reduced, 128, 128, 4096, 2),
            # A short loop does not pay for another launch.
            (results, 128, 128, 1024, 1),
            # Two slices per tile would wait for the same reads of w.
            (results, 64, 4096, 4096, 1),
            # Two CTAs per tile.
            (results, 640, 640, 16384, 2),
            (results, 1280, 512, 4096, 2),
            (results, 640, 448, 2048, 1),
            # One column does not run on tcgen05.
            (results, 148, 1, 6000, 1),
            # These tiles take several waves, so no SM is idle.
            (results, 4096, 4096, 1024, 1),
        ):
            args = [
                cuda_tensor(*shape, dtype=torch.bfloat16)
                for shape in ((n,), (m, k), (k, n))
            ]
            with (
                self.subTest(fn=fn.__name__, m=m, n=n, k=k),
                patch("helion.inductor.choices.matmul_rates", return_value=rates),
            ):
                dot, *rest = helion_sources(fn, *args)
                self.assertEqual(1 + len(rest), count)
                self.assertEqual("out1" in dot, count == 1)

    def test_matmul_epilogue_with_a_matrix(self):
        def accumulate(x, w, g):
            return x @ w + g

        def grad(x, w, g):
            return torch.ops.aten.gelu_backward(x @ w, g, approximate="tanh")

        rates = MatmulRates(scalar=40e12, bandwidth=7.1e12, mma=1.25e15)
        for fn, m, n, k, column_major, count in (
            (accumulate, 1024, 3072, 768, True, 1),
            (accumulate, 384, 3072, 768, True, 1),
            # The plain dot runs on pairs of CTAs that do not stage g.
            (accumulate, 278, 2048, 8192, True, 2),
            (accumulate, 278, 2048, 2048, False, 2),
            # One CTA per tile either way.
            (accumulate, 139, 2048, 2048, True, 1),
            # Threads load rows of 2002 bytes one value at a time.
            (accumulate, 701, 1001, 512, True, 2),
            (accumulate, 300, 301, 512, True, 1),
            # Whole tiles stage g and compute beside the next product.
            (grad, 1024, 3072, 768, True, 1),
            (grad, 4096, 3072, 768, True, 1),
            # Masked loads of g on clipped tiles stall the math.
            (grad, 394, 3072, 768, True, 2),
        ):
            x = cuda_tensor(m, k, dtype=torch.bfloat16)
            w = cuda_tensor(k, n, dtype=x.dtype)
            if column_major:
                w = cuda_tensor(n, k, dtype=x.dtype).T
            g = cuda_tensor(m, n, dtype=x.dtype)
            with (
                self.subTest(fn=fn.__name__, m=m, n=n, k=k),
                patch("helion.inductor.choices.matmul_rates", return_value=rates),
            ):
                dot, *rest = helion_sources(fn, x, w, g)
                self.assertEqual(1 + len(rest), count)
                self.assertIn("torch.addmm(", dot)

        def bias_grad(y, g, w, x):
            d = torch.ops.aten.gelu_backward(g @ w, y)
            return d.T @ x, d.sum(0)

        # Inductor sums 278 rows in chunks of 70. The tiles of the dot have 128,
        # so the epilogue would stay there for nothing.
        sizes = (278, 3072), (278, 768), (768, 3072), (278, 768)
        y, g, w, x = (cuda_tensor(*size, dtype=torch.float16) for size in sizes)
        sources = helion_sources(bias_grad, y, g, w, x, shape_padding=False)
        self.assertTrue(any("torch.erf(" in src for src in sources))
        for src in sources:
            self.assertFalse("torch.addmm(" in src and "torch.erf(" in src, src)

    def test_matmul_epilogue_with_rows_that_threads_store(self):
        # TMA stores rows of 680 bf16 values. Threads store those of 677, and with
        # two results one element at a time.
        def both(x, w):
            h = x @ w
            return h, F.silu(h)

        x = cuda_tensor(9129, 512, dtype=torch.bfloat16)
        for n, together in ((677, False), (680, True)):
            w = cuda_tensor(512, n, dtype=x.dtype)
            self.assertEqual(len(helion_sources(both, x, w)) == 1, together)

    def test_swapped_matmul_loads_an_epilogue_matrix_in_columns(self):
        # The dot runs as (w.T @ x.T).T. The threads of a warp hold neighbors of
        # g, also where its rows are 2049 elements apart.
        x = cuda_tensor(100, 512, dtype=torch.bfloat16)
        w = cuda_tensor(512, 2048, dtype=x.dtype)
        for pitch in (2048, 2049):
            g = cuda_tensor(100, pitch, dtype=x.dtype)[:, :2048]
            (dot,) = helion_sources(lambda x, w, g: F.gelu(x @ w + g), x, w, g)
            self.assertIn("hl.tile([2048, 100])", dot)

    def test_matmul_epilogue_beside_other_products(self):
        # The bias would join a third product with two ragged matrices.
        def fn(a, w, a1, w1, a2, w2, b):
            return F.gelu(a @ w + a1 @ w1.T + F.linear(a2.T, w2, b))

        dtype = torch.bfloat16
        *dots, last = helion_sources(
            fn,
            cuda_tensor(4322, 21, dtype=dtype),
            cuda_tensor(21, 1241, dtype=dtype),
            cuda_tensor(4322, 21, dtype=dtype),
            cuda_tensor(1241, 21, dtype=dtype),
            cuda_tensor(21, 4322, dtype=dtype),
            cuda_tensor(1241, 21, dtype=dtype),
            cuda_tensor(1241, dtype=dtype),
        )
        for dot in dots:
            self.assertNotIn("torch.erf(", dot)
        self.assertIn("torch.erf(", last)
        self.assertNotIn("torch.addmm(", last)

    def test_matmul_epilogue_beside_a_product_of_its_loop(self):
        def total(a, w, b, u, x):
            return F.gelu(a @ w + b @ u + x)

        def returned(a, w, b, u, x):
            y = a @ w
            return F.gelu(y + b @ u + x), y

        def centered(a, w, b, u, x):
            y = a @ w
            return F.gelu(y + b @ u - y.mean(0))

        def chained(a, w, b, u, x):
            y = a @ w
            return F.gelu(y + y @ u + x)

        def bf16(*size):
            return cuda_tensor(*size, dtype=torch.bfloat16)

        a, b, x = bf16(4322, 21), bf16(4322, 21), bf16(1241)
        w, u = bf16(21, 1241), bf16(21, 1241)
        for fn, args, dots in (
            # The sum does not load a @ w if the loop of b @ u also computes
            # it. One kernel takes 22.4 us, with the products apart 33.2 us.
            (total, (a, w, b, u, x), 2),
            (returned, (a, w, b, u, x), 2),
            # Threads would load a matrix x: 31.7 us together, 29.2 us apart.
            (total, (a, w, b, u, bf16(4322, 1241)), 0),
            # Other sums keep loading a @ w.
            (total, (a, w, bf16(4322, 32), bf16(32, 1241), x), 0),
            (centered, (a, w, b, u, x), 0),
            (chained, [bf16(m, 65) for m in (4322, 65, 65, 65, 4322)], 0),
        ):
            with self.subTest(fn=fn, shapes=[tuple(t.shape) for t in args]):
                *_rest, last = helion_sources(fn, *args, shape_padding=False)
                self.assertEqual(last.count("torch.addmm("), dots)

    def test_matmul_epilogues_of_ragged_mlps(self):
        def gemma(x, scale, gate, up, down):
            h = (x.float() * x.float().square().mean(-1, keepdim=True).rsqrt()).to(
                x.dtype
            )
            h = h * scale
            gated = F.gelu(F.linear(h, gate), approximate="tanh") * F.linear(h, up)
            return x + F.linear(gated, down)

        def gelu_mlp(x, w1, b, w2, g):
            y = torch.addmm(b, x, w1)
            h = F.gelu(y, approximate="tanh")
            dy = torch.ops.aten.gelu_backward(g @ w2.T, y, approximate="tanh")
            return h @ w2, h.T @ g, dy @ w1.T, x.T @ dy, dy.sum(0)

        def bert(x, w1, b, w2, g):
            y = torch.addmm(b, x, w1.T)
            h = F.gelu(y)
            dy = torch.ops.aten.gelu_backward(g @ w2, y)
            return h @ w2.T, g.T @ h, dy @ w1, dy.T @ x, dy.sum(0)

        def swiglu(x, w1, w2, w3, g):
            y, u, dh = x @ w1.T, x @ w2.T, g @ w3
            act = F.silu(y)
            dy = torch.ops.aten.silu_backward(dh * u, y)
            return dy.T @ x, (dh * act).T @ x, g.T @ (act * u)

        # The last tile of 278 rows is clipped, so the matmuls store their
        # products. Two of them have the same M, N and K, but one runs as
        # (w @ x.T).T and shares no loop with the other.
        for fn, sizes in (
            (gemma, [(2, 139, 1152), (1152,), *[(6912, 1152)] * 2, (1152, 6912)]),
            (gelu_mlp, [(278, 768), (768, 3072), (3072,), (3072, 768), (278, 768)]),
            (bert, [(278, 768), (3072, 768), (3072,), (768, 3072), (278, 768)]),
            (swiglu, [(278, 2048), *[(8192, 2048)] * 2, (2048, 8192), (278, 2048)]),
        ):
            with self.subTest(fn=fn.__name__):
                args = [cuda_tensor(*size, dtype=torch.bfloat16) for size in sizes]
                sources = helion_sources(fn, *args, shape_padding=False)
                activation = re.compile(r"torch\.(tanh|erf|exp|sigmoid)\(")
                self.assertTrue(any(map(activation.search, sources)))
                for src in sources:
                    self.assertFalse(
                        "torch.addmm(" in src and activation.search(src), src
                    )

    def test_matmul_epilogue_with_a_later_reader(self):
        def alone(b, x, w):
            h = torch.addmm(b, x, w.T)
            return h, torch.sigmoid(h)

        def reduced(b, x, w):
            h, s = alone(b, x, w)
            return h, s, h.float().square().mean(-1)

        # The sum of h needs a kernel in any case, which can load b as well.
        x = cuda_tensor(65, 56, dtype=torch.bfloat16)
        w = cuda_tensor(644, 56, dtype=x.dtype)
        b = cuda_tensor(65, 645, dtype=x.dtype)[:, :644]
        (dot,) = helion_sources(alone, b, x, w)
        self.assertIn("in2[", dot)
        dot, _reader = helion_sources(reduced, b, x, w)
        self.assertNotIn("in2[", dot)

        def mirrored(b, x, w):
            h = torch.addmm(b, x, w.T)
            return h, h.flip(-1)

        # This kernel reads h[y, 643 - x] and cannot add b to h[y, x].
        dot, _reader = helion_sources(mirrored, b, x, w)
        self.assertIn("in2[", dot)

        def several(b, x, w):
            h, s = alone(b, x, w)
            return h, s, h * s

        # Every store of the epilogue loads b again.
        x = cuda_tensor(240, 56, dtype=torch.bfloat16)
        w = cuda_tensor(1001, 56, dtype=x.dtype)
        b = cuda_tensor(240, 1001, dtype=x.dtype)
        dot, _reader = helion_sources(several, b, x, w)
        self.assertNotIn("torch.exp(", dot)

        def relu_grad(g, w, h, x):
            d = torch.ops.aten.threshold_backward(g @ w, h, 0)
            return d.T @ x, d.sum(0), h.clone()

        # The sum reads 139 rows in chunks of 70 and cannot compute d. One more
        # launch costs more than the loads of h: 3.0 us together, 3.4 us apart.
        # The dot of 1024 columns runs as (w.T @ g.T).T. Its warps load h in
        # contiguous columns: 3.6 us together, 3.9 us apart.
        for k, n in ((256, 512), (512, 1024)):
            sizes = (139, k), (k, n), (139, n), (139, 1024)
            args = [cuda_tensor(*size, dtype=torch.bfloat16) for size in sizes]
            dot, *_rest = helion_sources(relu_grad, *args)
            self.assertIn("torch.where(", dot)

    def test_matmul_epilogue_loads_do_not_depend_on_their_order(self):
        # The rows of g are off by one element, so every thread loads its own
        # value. h is FP32 and has no plan. It must not take that of g.
        x, w = (cuda_tensor(size, 256, dtype=torch.bfloat16) for size in (300, 1024))
        g = cuda_tensor(300, 1025, dtype=x.dtype)[:, 1:]
        h = cuda_tensor(300, 1024)
        epilogue_loss = choices.epilogue_loss
        losses = []

        def both_orders(dot, tile, matrices, rates):
            for order in matrices, matrices[::-1]:
                losses.append(epilogue_loss(dot, tile, order, rates))
            return losses[-1]

        with patch.object(choices, "epilogue_loss", both_orders):
            helion_sources(lambda x, w, g, h: x @ w.T + g + h, x, w, g, h)
        self.assertEqual(len(set(losses)), 1)

    def test_matmul_epilogue_written_in_place(self):
        def fn(b, x, w, out):
            torch.addmm(b, x, w.T, out=out)
            return F.silu(out), out

        x = cuda_tensor(969, 376, dtype=torch.bfloat16)
        w = cuda_tensor(4913, 376, dtype=x.dtype)
        b = cuda_tensor(969, 4913, dtype=x.dtype)
        dot, reader = helion_sources(fn, b, x, w, torch.empty_like(b))
        self.assertNotIn("torch.exp(", dot)
        self.assertNotIn("in2[", dot)
        self.assertIn("torch.exp(", reader)

    def test_matmul_store_coordinates(self):
        def repad(a, b):
            y = a @ b
            return F.pad(y[:-1, :-3], (0, 3, 0, 1)), F.pad(
                y.T[:-3, :-1], (0, 1, 0, 3)
            ).T

        def offset(a, b):
            return a @ b + torch.arange(b.size(1), device=b.device, dtype=b.dtype)

        def offset_then_round(a, b):
            y = torch.mm(a, b, out_dtype=torch.float32)
            col = torch.arange(b.size(1), device=b.device, dtype=y.dtype)
            return (y + col).bfloat16()

        def select(a, b, mask):
            return torch.where(mask, a @ b, 0.0)

        a = cuda_tensor(160, 128, dtype=torch.bfloat16)
        b = cuda_tensor(128, 80, dtype=torch.bfloat16)
        for fn in (repad, offset, offset_then_round):
            with self.subTest(fn=fn):
                dot, post = helion_sources(fn, a, b, shape_padding=False)
                self.assertIn("torch.addmm(", dot)
                self.assertNotIn(".index", dot)
                self.assertIn(".index", post)

        def batched_offset(x, y):
            return torch.bmm(x, y) + torch.arange(
                y.size(2), device=y.device, dtype=y.dtype
            )

        # A unit batch lowers to a matrix. A real batch keeps a third
        # tile, which can supply the coordinates of a fragment store.
        dot, post = helion_sources(
            batched_offset, a[None], b[None], shape_padding=False
        )
        self.assertIn("torch.addmm(", dot)
        self.assertIn(".index", post)
        x = cuda_tensor(4, 128, 128, dtype=a.dtype)
        (batched,) = helion_sources(batched_offset, x, x, shape_padding=False)
        self.assertIn("torch.baddbmm(", batched)
        self.assertIn(".index", batched)

        # A predicate loaded from memory needs no tile coordinates.
        mask = cuda_tensor(160, 80, dtype=torch.bool)
        (dot,) = helion_sources(select, a, b, mask, shape_padding=False)
        self.assertIn("torch.where(", dot)

    @skipUnlessBackends(["cute"])
    def test_scalar_of_a_product_beside_it(self):
        # The second kernel reduces the product and reads the scalar first.
        # Tracing that scalar back to the dot as if it were a copy of the
        # product found no element to follow.
        def product(reader):
            return lambda x, w: reader(x @ w)

        x = cuda_tensor(2048, 1000, dtype=torch.bfloat16)
        w = cuda_tensor(1000, 16, dtype=torch.bfloat16)
        for reader in (
            lambda y: y.amax() - y,
            lambda y: y.mean() * y,
            lambda y: (y.amax(), y.amax() == y),
        ):
            sources = helion_sources(product(reader), x, w)
            self.assertEqual(len(sources), 2)
            self.assertIn("torch.addmm(", sources[0])

    @skipUnlessBackends(["cute"])
    def test_short_k_addmm_reads_k_whole(self):
        # A product too small for a loop over K takes the warp MMA with or
        # without a bias. In
        #     for tile_r in hl.tile(9):
        #         acc = torch.baddbmm(acc, tmp0, tmp1)
        # it would sum K in each output's thread, with no MMA to search.
        def one(x, w, u, b):
            return torch.baddbmm(b, x, w).relu()

        def pair(x, w, u, b):
            return torch.baddbmm(b, x, w) * torch.baddbmm(b, x, u)

        def matrix(x, w, u, b):
            return torch.addmm(b, x[0], w[0])

        def fp32(x, w, u, b):
            return torch.bmm(x, w, out_dtype=torch.float32)

        # [m, k, n]: K below an MMA step, a K the MMA pads, and small
        # matrices, which would loop over a K of 128 by Inductor's rule.
        for dtype, (m, k, n) in (
            (torch.bfloat16, (340, 9, 367)),
            (torch.float16, (32, 31, 64)),
            (torch.bfloat16, (32, 128, 64)),
        ):
            x, w, u = (
                cuda_tensor(4, *shape, dtype=dtype)
                for shape in ((m, k), (k, n), (k, n))
            )
            b = cuda_tensor(n, dtype=dtype)
            for fn in (one, pair, matrix, fp32):
                if k == 128 and fn is matrix:
                    continue
                with self.subTest(fn=fn.__name__, dtype=dtype, k=k):
                    (source,) = helion_sources(fn, x, w, u, b, shape_padding=False)
                    self.assertNotIn("for tile_r in", source)
                    self.assertEqual(source.count("hl.dot("), 2 if fn is pair else 1)
                    # Only the biased sum is rounded.
                    self.assertNotRegex(source, r"torch\.b?mm\(")
                    params = {
                        one: (x, w, b),
                        pair: (x, w, u, b),
                        matrix: (x[0], w[0], b),
                        fp32: (x, w),
                    }[fn]
                    out = (m, n) if fn is matrix else (4, m, n)
                    out_dtype = torch.float32 if fn is fp32 else dtype
                    with cpu_render_target():
                        bound = cpu_bind(
                            PyCodeCache.load(source).kernel,
                            (
                                *(torch.empty(p.shape, dtype=dtype) for p in params),
                                torch.empty(out, dtype=out_dtype),
                            ),
                        )
                        code = bound.to_code(bound.config_spec.default_config())
                    name = "bf16" if dtype == torch.bfloat16 else "f16"
                    self.assertIn(f"mma_{name}(", code)

    def test_addmm_beside_a_removed_no_op(self):
        # Inductor removes the no-op and gives the baddbmm its metadata. The
        # product still has to reach the bias in fp32.
        def followed_by(no_op):
            return lambda b, x, w: no_op(torch.baddbmm(b, x, w))

        no_ops = (
            lambda y: y + 0,
            lambda y: y * 1,
            lambda y: 0 + y - 0,
            lambda y: y.clone(),
            lambda y: y.contiguous(),
            lambda y: y.view(y.shape),
            lambda y: (y + 0).relu(),
        )
        t = functools.partial(cuda_tensor, dtype=torch.bfloat16)
        args = t(367), t(4, 340, 9), t(4, 9, 367)
        for i, no_op in enumerate(no_ops):
            with self.subTest(i=i):
                (source,) = helion_sources(followed_by(no_op), *args)
                self.assertIn("hl.dot(", source)
                self.assertNotIn("torch.bmm(", source)
        # Eager rounds this product before the add.
        (source,) = helion_sources(lambda b, x, w: torch.bmm(x, w) + b + 0, *args)
        self.assertIn("torch.bmm(", source)

    def test_cat_of_shared_addmm_readers(self):
        def fn(x, w, b, side):
            p, q = torch.addmm(b, x, w).chunk(2, 1)
            h, t = p.sigmoid(), q.tanh()
            y = torch.cat((h * t, h + t), 1)
            return (h - t, y, y.sum(0)) if side else (y, y.sum(0))

        args = [
            cuda_tensor(*shape, dtype=torch.bfloat16)
            for shape in ((32, 128), (128, 128), (128,))
        ]
        dot, parts, total = helion_sources(lambda x, w, b: fn(x, w, b, True), *args)
        self.assertIn(" + acc", dot)
        self.assertEqual(parts.count("torch.sigmoid("), 1)
        self.assertEqual(parts.count("torch.tanh("), 1)
        self.assertNotIn("torch.sigmoid(", total)
        self.assertEqual(total.count("torch.sum("), 1)

        # With no side output the sum still writes y in the same kernel.
        _, fused = helion_sources(lambda x, w, b: fn(x, w, b, False), *args)
        self.assertIn("torch.sigmoid(", fused)
        self.assertIn("torch.sum(", fused)

        # The add is inlined into a broadcast. It has the right shape
        # but no loop of its own in which to write the slices.
        def broadcast(x, w, b, z):
            p, q = torch.addmm(b, x, w).chunk(2, 1)
            h, t = p.sigmoid(), q.tanh()
            y = torch.cat((h * t, h + t), 1)
            return (h + 1) * z, y, y.sum(0)

        z = cuda_tensor(4, 32, 64, dtype=torch.bfloat16)
        _, side, fused = helion_sources(broadcast, *args, z)
        self.assertIn("torch.sigmoid(", side)
        self.assertIn("torch.sigmoid(", fused)
        self.assertIn("torch.sum(", fused)

        # With a sole reader the reduction can avoid storing the cat.
        def one_reader(x, w, b):
            p, q = torch.addmm(b, x, w).chunk(2, 1)
            h, t = p.sigmoid(), q.tanh()
            return h - t, torch.cat((h * t, h + t), 1).sum(0)

        _, side, reduction = helion_sources(one_reader, *args)
        self.assertNotIn("out1[", side)
        self.assertIn("torch.sum(", reduction)

    def test_addmm_keeps_its_bias(self):
        # addmm(bias, a, b) is rounded once, after the bias. The kernel that
        # takes the residual reads that value and not a rounded product.
        def addmm(a, b, bias, residual):
            h = torch.addmm(bias, a, b) + residual
            return h, h.float().square().mean(-1)

        def linear(a, b, bias, residual):
            h = torch.nn.functional.linear(a, b.mT, bias).mT + residual.mT
            return h.mT, h.float().square().mean(0)

        def baddbmm(a, b, bias, residual):
            h = torch.baddbmm(bias, a[None], b[None]) + residual
            return h.squeeze(0), h.float().square().mean(-1)

        def scaled(a, b, bias, residual):
            h = torch.addmm(bias, a, b) * residual
            return h, h.float().square().mean(-1)

        def halves(*shape):
            return cuda_tensor(*shape, dtype=torch.bfloat16)

        args = halves(1000, 2048), halves(1024, 2048).mT
        bias, residual = halves(1024), halves(1000, 1024)
        for fn in (addmm, linear, baddbmm, scaled):
            with self.subTest(fn=fn.__name__):
                dot, row = helion_sources(fn, *args, bias, residual)
                self.assertIn("in2[tile_x].to(torch.float32)", dot)
                self.assertNotIn("in3", dot)
                self.assertNotIn("acc.to(", dot)
                self.assertIn("in_out0[tile_x, :]", row)
                self.assertNotIn("[:]", row)

        # A stored product of eight columns takes all of K in one tile. This
        # one accumulates in fp32, which only a loop over K does on an MMA.
        a, b = halves(1000, 512), halves(8, 512).mT
        (code,) = helion_sources(torch.addmm, halves(8), a, b)
        self.assertIn("for tile_r in hl.tile(512):", code)
        self.assertIn(" + acc", code)

        # A softmax over rows has a kernel of its own. It would add the bias to
        # the product that the dot rounded and stored.
        dot, softmax = helion_sources(
            lambda a, b, bias: torch.addmm(bias, a, b).softmax(-1), *args, bias
        )
        self.assertIn("tmp3 = tmp2 + acc", dot)
        self.assertIn("] = tmp3.to(torch.bfloat16)", dot)
        self.assertNotIn("in1", softmax)

        # With a vector bias a skinny dot can swap its operands with
        # the residual still attached. For a pair grid, dropping the
        # residual may pay for the extra store as the K loop grows.
        for m, n, k, separate in (
            (32, 6144, 3328, False),
            (192, 768, 3072, True),
            (16384, 768, 512, False),
            (16384, 768, 3072, True),
        ):
            with self.subTest(m=m, n=n, k=k):
                dot, row = helion_sources(
                    addmm, halves(m, k), halves(n, k).mT, halves(n), halves(m, n)
                )
                self.assertEqual("in3[" in dot, not separate)
                self.assertEqual("in_out0[" in row, separate)

        # One kernel for the bias and its reader needs no store between them.
        def chained(a, b, bias, residual, c):
            return (torch.addmm(bias, a, b) + residual) @ c

        def activated(a, b, bias, residual, c):
            return F.gelu(torch.addmm(bias, a, b)) @ c

        for fn in (chained, activated):
            with self.subTest(fn=fn.__name__):
                first, _ = helion_sources(fn, *args, bias, residual, halves(1024, 256))
                self.assertEqual(first.count("out0["), 1)
                self.assertNotIn("acc.to(", first)
                self.assertIn("tmp3 = tmp2 + acc", first)

        # Views of both keep one kernel too.
        def viewed(a, b, bias, residual):
            y = F.linear(a, b.mT, bias)
            return y.view(a.size(0), 8, -1) + residual.view(a.size(0), 8, -1)

        (dot,) = helion_sources(viewed, *args, bias, residual)
        self.assertIn("in3[tile_y, tile_x]", dot)

        # The dot also takes the partial sums of the rounded h.
        dot, fold = helion_sources(
            lambda a, b, bias: (h := torch.addmm(bias, a, b), h.float().sum(-1)),
            halves(4096, 512),
            halves(512, 1024),
            bias,
        )
        self.assertIn("tmp4 = tmp3.to(torch.bfloat16)", dot)
        self.assertIn("ws[tile_y, tile_x.id] = torch.sum(tmp5, -1)", dot)
        self.assertNotIn("in1", fold)

        # A sum over rows is split, and its first kernel could take the bias
        # and leave the dot to store the product in fp32.
        for backend in ("cute", "triton"):
            with self.subTest(backend=backend):
                dot, *_ = helion_sources(
                    lambda a, b, bias: torch.addmm(bias, a, b).float().sum(0),
                    halves(512, 2048),
                    halves(2048, 1000),
                    halves(1000),
                    backend=backend,
                )
                self.assertIn("out0[tile_y, tile_x] = tmp3.to(torch.bfloat16)", dot)

        # pad_mm pads the bias as well. Its parts would split the dot's loop.
        def padded(a, b, bias):
            return torch.addmm(torch.cat([bias, bias.new_zeros(5)]), a, b)

        bias_kernel, dot = helion_sources(padded, *args, halves(1019))
        self.assertNotIn("torch.addmm(", bias_kernel)
        self.assertIn("for tile_y, tile_x in hl.tile([1000, 1024]):", dot)
        self.assertIn("in2[tile_x].to(torch.float32)", dot)

        # The residual cannot leave torch.addmm(residual, a, b).
        dot, row = helion_sources(
            lambda a, b, r: (h := torch.addmm(r, a, b), h.float().square().mean(-1)),
            *args,
            residual,
        )
        self.assertIn("in2[tile_y, tile_x]", dot)
        self.assertNotIn(" + ", row)

    @config.patch(shape_padding=False)
    def test_addmm_row_alignment(self):
        def product(bias, a, b):
            op = torch.addmm if a.ndim == 2 else torch.baddbmm
            return op(bias, a, b)

        # The reduction reads 483 elements per row, stepping over five more.
        # The next batch must start after all 200 padded rows.
        for batch in ((), (3,)):
            with self.subTest(batch=batch):
                args = (
                    cuda_tensor(483, dtype=torch.bfloat16),
                    cuda_tensor(*batch, 200, 128, dtype=torch.bfloat16),
                    cuda_tensor(*batch, 483, 128, dtype=torch.bfloat16).mT,
                )
                size = (*batch, 200, 483)
                padded = (200 * 488, 488, 1) if batch else (488, 1)
                dense = (200 * 483, 483, 1) if batch else (483, 1)
                code = helion_output_code(
                    lambda *args: product(*args).float().square().sum(-1), *args
                )
                self.assertEqual(code.count("@helion.kernel"), 2)
                self.assertIn(f"empty_strided_cuda({size}, {padded}", code)

                for fn in (product, lambda *args: product(*args).mT):
                    code = helion_output_code(fn, *args)
                    self.assertIn(f"empty_strided_cuda({size}, {dense}", code)
                    self.assertNotIn(f"empty_strided_cuda({size}, {padded}", code)

    def test_returned_reduction_input_with_split_axis(self):
        def fn(a, b, residual):
            y = torch.einsum("mk,kn->mn", a, b).view(a.size(0), 8, -1)
            h = y + residual.view_as(y)
            return h.flatten(1), h.float().square().mean((1, 2))

        for m, with_reduction in ((1000, True), (1024, False)):
            with self.subTest(m=m):
                a = cuda_tensor(m, 2048, dtype=torch.bfloat16)
                b = cuda_tensor(1024, 2048, dtype=torch.bfloat16)
                r = cuda_tensor(m, 1024, dtype=torch.bfloat16)
                dot, reduction = helion_sources(fn, a, b.mT, r)
                self.assertEqual(" + " in reduction, with_reduction)
                self.assertEqual(" + " in dot, not with_reduction)
                self.assertIn("torch.sum(", reduction)
                if with_reduction:
                    self.assertIn("in_out0[tile_x, :] =", reduction)

    def test_grouped_residual_placement(self):
        def fn(a, b, r):
            h = (a @ b).view(a.size(0), 8, -1) + r
            return h.flatten(1), h.float().square().mean((1, 2))

        # The pointwise may have a different loop nest than the dot,
        # so the final grouping alone does not tell us how it scored.
        decisions = []
        prefer = helion.inductor.choices.prefer_plain_matmul

        def record(*args, **kwargs):
            decisions.append(prefer(*args, **kwargs))
            return decisions[-1]

        with patch.object(helion.inductor.choices, "prefer_plain_matmul", record):
            for m in (1000, 1024):
                decisions.clear()
                a = cuda_tensor(m, 2048, dtype=torch.bfloat16)
                b = cuda_tensor(1024, 2048, dtype=torch.bfloat16)
                r = cuda_tensor(m, 8, 128, dtype=torch.bfloat16)
                dot, row = helion_sources(fn, a, b.mT, r)
                self.assertIn("torch.addmm(", dot)
                self.assertIn("torch.sum(", row)
                self.assertEqual(set(decisions), {m == 1000})

    def test_transposed_residual_stays_with_dot(self):
        def fn(a, b, residual):
            h = torch.nn.functional.linear(a, b.mT).mT + residual.mT
            return h.mT, h.float().square().mean(0)

        # A transposed product with a single matrix input can already
        # load it at the narrower physical width. No extra store is due.
        a = cuda_tensor(16384, 8192, dtype=torch.bfloat16)
        b = cuda_tensor(1280, 8192, dtype=torch.bfloat16)
        r = cuda_tensor(16384, 1280, dtype=torch.bfloat16)
        dot, reduction = helion_sources(fn, a, b.mT, r)
        self.assertIn("hl.tile([1280, 16384])", dot)
        self.assertIn(" + ", dot)
        self.assertNotIn(" + ", reduction)

    def test_transposed_residual_with_a_second_step(self):
        def fn(a, b, r):
            h = (a @ b + r) * 2
            return h, h.float().square().mean(-1)

        a = cuda_tensor(16384, 8192, dtype=torch.bfloat16)
        b = cuda_tensor(1280, 8192, dtype=a.dtype)
        r = cuda_tensor(16384, 1280, dtype=a.dtype)
        dot, row = helion_sources(fn, a, b.mT, r)
        self.assertIn("hl.tile([1280, 16384])", dot)
        self.assertNotIn("in2[", dot)
        self.assertIn(" + ", row)

    def test_returned_row_stats_keep_transposed_product(self):
        def fn(a, b, bias, residual):
            h = torch.addmm(bias, a, b) + residual
            return h, *torch.var_mean(h.float(), dim=1, correction=0)

        for m, n, k, transposed_b, with_row in (
            (16384, 768, 3072, True, True),
            (16384, 768, 3072, False, True),
            (18432, 768, 3072, True, False),
            (16384, 768, 512, True, False),
            (16384, 256, 3072, True, True),
            (2048, 2560, 2560, True, False),
        ):
            with self.subTest(m=m, n=n, k=k, transposed_b=transposed_b):
                a = cuda_tensor(m, k, dtype=torch.bfloat16)
                b = (
                    cuda_tensor(n, k, dtype=torch.bfloat16).mT
                    if transposed_b
                    else cuda_tensor(k, n, dtype=torch.bfloat16)
                )
                bias = cuda_tensor(n, dtype=torch.bfloat16)
                residual = cuda_tensor(m, n, dtype=torch.bfloat16)
                dot, row = helion_sources(fn, a, b, bias, residual)
                self.assertEqual("in3[" in dot, not with_row)
                self.assertEqual("in_out0[tile_x, :]" in row, with_row)
                self.assertIn("torch.sum(", row)

    def test_returned_row_stats_require_dense_dot_reads(self):
        m, n, k = 16384, 768, 3072

        def tensor(*shape):
            return cuda_tensor(*shape, dtype=torch.bfloat16)

        def check(a, b, left=(), right=()):
            def fn(a, b, bias, residual):
                h = torch.addmm(bias, a[left], b[right].mT) + residual
                return h, *torch.var_mean(h.float(), dim=1, correction=0)

            dot, row = helion_sources(fn, a, b, tensor(n), tensor(m, n))
            self.assertIn("in3[", dot)
            self.assertNotIn("in_out0", row)

        for extra, cols, view in (
            (0, k + 16, (slice(None), slice(k))),
            (1, k, (slice(1, None),)),
            (0, 2 * k, (slice(None), slice(None, None, 2))),
        ):
            with self.subTest(extra=extra, cols=cols):
                check(tensor(m + extra, cols), tensor(n, k), left=view)
                check(tensor(m, k), tensor(n + extra, cols), right=view)
        check(tensor(k, m).mT, tensor(n, k))

    def test_returned_row_stats_keep_explicit_rounding(self):
        def fn(a, b, bias, residual):
            h = ((a @ b).float() + bias.float() + residual.float()).bfloat16()
            return h, *torch.var_mean(h.float(), dim=1, correction=0)

        a = cuda_tensor(16384, 3072, dtype=torch.bfloat16)
        b = cuda_tensor(768, 3072, dtype=torch.bfloat16)
        bias = cuda_tensor(768, dtype=torch.bfloat16)
        residual = cuda_tensor(16384, 768, dtype=torch.bfloat16)
        dot, row = helion_sources(fn, a, b.mT, bias, residual)
        self.assertIn(".to(torch.bfloat16)", dot)
        self.assertIn("in0[tile_x, :].to(torch.float32)", row)
        self.assertNotIn("in_out0", row)

    @config.patch(shape_padding=False)
    def test_one_cta_residual_with_misaligned_inputs(self):
        def fn(a, b, r):
            h = a @ b + r
            return h, h.float().sum(-1)

        m, n, k = 64, 265, 4160
        a = cuda_tensor(m, k, dtype=torch.bfloat16)
        r = cuda_tensor(m, n, dtype=a.dtype)
        b = cuda_tensor(k, n, dtype=a.dtype)
        bt = cuda_tensor(n, k, dtype=a.dtype)
        for weight, staged in ((b, True), (bt.mT, False)):
            with self.subTest(stride=weight.stride()):
                dot, row = helion_sources(fn, a, weight, r)
                self.assertEqual("in2[" in dot, staged)
                self.assertEqual(" + " in row, not staged)

    @config.patch(shape_padding=False)
    def test_masked_residual_counts_active_ctas(self):
        def fn(a, b, r):
            h = a @ b + r
            return h, h.float().square().mean(-1)

        # Seven row tiles, the last half full. All seven issue loads.
        a = cuda_tensor(1664, 1152, dtype=torch.bfloat16)
        b = cuda_tensor(3456, 1152, dtype=a.dtype)
        r = cuda_tensor(1664, 3456, dtype=a.dtype)
        dot, row = helion_sources(fn, a, b.mT, r)
        self.assertIn("in2[", dot)
        self.assertNotIn(" + ", row)

    @config.patch(shape_padding=False)
    def test_residual_staging_on_a_partial_wave(self):
        def fn(a, b, r, bias):
            h = a @ b + r + bias
            return h, h.float().square().mean(-1)

        n, k = 1024, 2048
        b = cuda_tensor(k, n, dtype=torch.bfloat16)
        bias = cuda_tensor(n, dtype=b.dtype)
        for m, staged in ((8064, False), (8192, True)):
            with self.subTest(m=m):
                a = cuda_tensor(m, k, dtype=b.dtype)
                r = cuda_tensor(m, n, dtype=b.dtype)
                dot, row = helion_sources(fn, a, b, r, bias)
                self.assertEqual("in3[" in dot, staged)
                self.assertEqual(" + " in row, not staged)

    @config.patch(shape_padding=False)
    def test_row_sum_prices_partial_writes_and_fold(self):
        def fn(a, b, r):
            h = a @ b + r
            return h, h.float().sum(-1)

        m, k = 8128, 1536
        a = cuda_tensor(m, k, dtype=torch.bfloat16)
        for n, partials in ((512, False), (1024, True)):
            with self.subTest(n=n):
                b = cuda_tensor(n, k, dtype=a.dtype)
                r = cuda_tensor(m, n, dtype=a.dtype)
                dot, row = helion_sources(fn, a, b.mT, r)
                self.assertEqual("return ws" in dot, partials)
                self.assertEqual("in2[" in dot, partials)
                self.assertEqual(" + " in row, not partials)

    @config.patch(shape_padding=False)
    def test_row_sum_stages_residual_only_with_aligned_rows(self):
        def fn(a, b, r, bias):
            h = a @ b + r + bias
            return h, h.float().sum(-1)

        m, k = 8192, 2048
        a = cuda_tensor(m, k, dtype=torch.bfloat16)
        for n, offset, partials in (
            (1024, 0, True),
            (1024, 1, False),
            (1024, 8, True),
            (1023, 0, False),
        ):
            with self.subTest(n=n, offset=offset):
                b = cuda_tensor(n, k, dtype=a.dtype)
                storage = cuda_tensor(m * n + offset, dtype=a.dtype)
                r = storage[offset:].view(m, n)
                bias = cuda_tensor(n, dtype=a.dtype)
                dot, row = helion_sources(fn, a, b.mT, r, bias)
                self.assertEqual("return ws" in dot, partials)
                self.assertEqual("in2[" in dot, partials)
                self.assertEqual(" + " in row, not partials)
                self.assertIn("torch.sum(", row)

    def test_returned_row_sum_keeps_matmul_partials(self):
        def fn(a, b, bias, residual):
            h = torch.addmm(bias, a, b) + residual
            return h, h.float().sum(-1)

        a = cuda_tensor(16384, 3072, dtype=torch.bfloat16)
        b = cuda_tensor(768, 3072, dtype=torch.bfloat16)
        bias = cuda_tensor(768, dtype=torch.bfloat16)
        residual = cuda_tensor(16384, 768, dtype=torch.bfloat16)
        dot, fold = helion_sources(fn, a, b.mT, bias, residual)
        self.assertIn("in3[", dot)
        self.assertIn("return ws", dot)
        self.assertIn("torch.sum(", fold)

    def test_column_sum_leaves_left_operand(self):
        # silu(x) is first looped over [M, N, K] to fuse into the dot. The
        # dot then takes the sum over M, which swaps its loops to [N, M, K]
        # and leaves no room for a prologue. Comparing the two in Inductor's
        # reorder round raised in its tiling analysis on PyTorch 2.16.
        def fn(x, w):
            y = F.silu(x) @ w
            z = y.unflatten(0, (2, -1)).transpose(1, 2)
            return y, z.float().sum((0, 2))

        x, w = TestMatmulReduction.aligned_matrices(2560, 3840, 96)
        act, dot, fold = helion_sources(fn, x, w)
        self.assertIn("torch.exp(", act)
        self.assertIn("return ws", dot)
        self.assertIn("torch.sum(", fold)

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

    @config.patch(
        shape_padding=True,
        force_shape_pad=True,
        comprehensive_padding=True,
        pad_outputs=False,
    )
    def test_baddbmm_returned_transpose_stride(self):
        def fn(bias, x, w):
            z = torch.baddbmm(bias, x, w)
            return z.float().sum(-2), z.mT

        for dtype in (torch.bfloat16, torch.float16):
            bias = cuda_tensor(4, dtype=dtype)
            x = cuda_tensor(8, 958, 3260, dtype=dtype)
            w = cuda_tensor(8, 3260, 4, dtype=dtype)
            for strict in (False, True):
                with self.subTest(dtype=dtype, strict=strict):
                    code = helion_output_code(
                        fn, bias, x, w, strict_output_strides=strict
                    )
                    # The reduction can round a private batch pitch to 3840.
                    # The returned view must still step by 958 * 4 elements.
                    self.assertIn("(8, 4, 958), (3832, 1, 4)", code)
                    self.assertNotIn("(8, 958, 4), (3840, 4, 1)", code)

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
        self.assertEqual(src.count("torch.sum("), 2)
        self.assertNotIn("in1[()]", src)

    def test_batched_operand_collective(self):
        def product(a, w):
            return torch.bmm(a, torch.tanh(w)).float().amax(-1)

        # Only the K tail leaves a collective free to mask the row edge.
        # With a whole K tile, staging tanh outside keeps the fast dot.
        for k, fused in ((21, True), (64, False)):
            a = cuda_tensor(4, 526, k, dtype=torch.float16)
            w = cuda_tensor(4, k, 319, dtype=a.dtype)
            with self.subTest(k=k):
                sources = helion_sources(product, a, w, shape_padding=False)
                dot = next(
                    src
                    for src in sources
                    if "torch.baddbmm(" in src or "torch.addmm(" in src
                )
                self.assertEqual("torch.tanh(" in dot, fused)
                if fused:
                    # amax is separate. The transformed dot can stage both
                    # inputs even though its default config uses scalar FMAs.
                    with cpu_render_target():
                        kernel = PyCodeCache.load(dot).kernel
                        args = (
                            torch.empty(w.shape, dtype=w.dtype),
                            torch.empty(a.shape, dtype=a.dtype),
                            torch.empty(4, 526, 319, dtype=a.dtype),
                        )
                        bound = cpu_bind(kernel, args)
                        gen = bound.config_spec.create_config_generation()
                        _, seed = next(iter(gen.seed_flat_config_pairs()))
                        self.assertIn("cute.gemm(collective_mma", bound.to_code(seed))

    def test_batched_collective_rereads(self):
        def product(a, w):
            return torch.bmm(torch.relu(a[..., : w.size(1)]), w)

        a = cuda_tensor(128, 513, 1032, dtype=torch.float16)
        w = cuda_tensor(128, 1025, 512, dtype=a.dtype)
        transform, dot = helion_sources(product, a, w, shape_padding=False)
        self.assertIn("torch.relu(", transform)
        self.assertIn("torch.baddbmm(", dot)

    def test_batched_pointwise_row_pitch(self):
        def product(a, w):
            return torch.bmm(a, torch.tanh(w)).float().amax(-1)

        # A pitch only between batches leaves a [4, 10208] producer
        # that cannot follow the dot's [4, M, 319, 32] loops. Keep
        # the transformed rows aligned until the scheduler decides.
        w = cuda_tensor(4, 32, 319, dtype=torch.float16)
        a = cuda_tensor(4, 288, 32, dtype=w.dtype)
        sources = helion_sources(product, a, w, shape_padding=False)
        dot = next(src for src in sources if "torch.baddbmm(" in src)
        self.assertIn("torch.tanh(", dot)

        # A second reader forces tanh to be stored regardless of the
        # product's schedule. Check the pitch of that intermediate.
        def shared(a, w):
            weight = torch.tanh(w)
            return torch.bmm(a, weight).float().amax(-1), weight.sum()

        code = helion_output_code(shared, a, w, shape_padding=False)
        self.assertIn("empty_strided_cuda((4, 32, 319), (10240, 320, 1)", code)

        # A K-major weight can already supply aligned rows. Keep it
        # K-major instead of making the producer transpose it.
        wt = cuda_tensor(4, 319, 32, dtype=w.dtype)
        code = helion_output_code(
            lambda a, w: product(a, w.mT), a, wt, shape_padding=False
        )
        self.assertIn("empty_strided_cuda((4, 32, 319), (10240, 1, 32)", code)

        # A unit trailing stride and an aligned row stride do not
        # suffice if a transpose leaves a 319-element batch stride.
        a = cuda_tensor(8, 288, 1024, dtype=w.dtype)
        wt = cuda_tensor(1024, 8, 319, dtype=w.dtype)
        code = helion_output_code(
            lambda a, w: torch.bmm(a, torch.tanh(w.transpose(0, 1))),
            a,
            wt,
            shape_padding=False,
        )
        self.assertIn("empty_strided_cuda((8, 1024, 319), (327680, 320, 1)", code)

    def test_batched_operand_column_edge(self):
        def product(a, w):
            return torch.bmm(a, torch.tanh(w))

        a = cuda_tensor(4, 256, 64, dtype=torch.float16)
        # Hold the input strides fixed. Only the logical output width
        # decides whether an integral number of MMA columns fits.
        w = cuda_tensor(4, 64, 320, dtype=a.dtype)
        for n, fused in ((319, False), (320, True)):
            with self.subTest(n=n):
                sources = helion_sources(product, a, w[..., :n], shape_padding=False)
                dot = next(src for src in sources if "torch.baddbmm(" in src)
                self.assertEqual("torch.tanh(" in dot, fused)

    def test_batched_operand_tile_edges(self):
        def product(a, b, c, w, bias):
            return torch.baddbmm(bias, torch.addcmul(b, a, c), w)

        for m, count in ((288, 2), (256, 1)):
            a, b, c = [cuda_tensor(4, m, 1024, dtype=torch.bfloat16) for _ in range(3)]
            w = cuda_tensor(4, 512, 1024, dtype=a.dtype).mT
            bias = cuda_tensor(512, dtype=a.dtype)
            sources = helion_sources(product, a, b, c, w, bias, shape_padding=False)
            self.assertEqual(len(sources), count)
            self.assertIn("torch.addcmul(", sources[0])
            self.assertIn("torch.baddbmm(", sources[-1])

    def test_operand_prologue_with_converted_input(self):
        def product(x, w):
            return x.to(w.dtype) @ w.mT

        for batch in ((), (3,)):
            for m, n, kernels in ((119, 101, 2), (128, 128, 1)):
                x = cuda_tensor(*batch, m, 256, dtype=torch.float32)
                w = cuda_tensor(*batch, n, 256, dtype=torch.bfloat16)
                with self.subTest(batch=batch, m=m, n=n):
                    sources = helion_sources(product, x, w, shape_padding=False)
                    self.assertEqual(len(sources), kernels)
                    self.assertIn("to(torch.bfloat16)", sources[0])
                    self.assertIn(
                        "torch.baddbmm(" if batch else "torch.addmm(", sources[-1]
                    )

    def test_widened_products_read_16_bit_inputs(self):
        # The product of two BF16 values is exact in FP32. Each loop
        # below reads the 16-bit matrices, also past a stored FP32 copy.
        def returned(x, w):
            y = x.float()
            return y, y @ w.float().T

        def after_a_product(x, w):
            return (x @ w.T).float() @ w.float()

        programs = {
            "mm": lambda x, w: x.float() @ w.float().T,
            "linear": lambda x, w: F.linear(x.float(), w.float()),
            "gram": lambda x, w: (y := x.float()) @ y.T,
            "slice": lambda x, w: x[:, 8:].float() @ w.float()[:, 8:].T,
            "batch": lambda x, w: (
                x.view(4, 256, 1024).float() @ w.view(4, 128, 1024).float().mT
            ),
            "returned": returned,
            "after a product": after_a_product,
        }
        for dtype, precision in (
            (torch.bfloat16, "ieee"),
            (torch.float16, "ieee"),
            (torch.bfloat16, "tf32"),
        ):
            x = cuda_tensor(1024, 1024, dtype=dtype)
            w = cuda_tensor(512, 1024, dtype=dtype)
            for name, fn in programs.items():
                with (
                    self.subTest(dtype=dtype, precision=precision, name=name),
                    patch.object(
                        torch.backends.cuda, "matmul", fp32_precision=precision
                    ),
                ):
                    sources = helion_sources(fn, x, w, shape_padding=False)
                    dots = [
                        src for src in sources if "bmm(acc" in src or "mm(acc" in src
                    ]
                    self.assertEqual(len(dots), 2 if name == "after a product" else 1)
                    for dot in dots:
                        self.assertRegex(dot, r"acc = torch\.\w+\(acc, tmp\d, tmp\d\)")
                        self.assertNotIn(".to(torch.float32)", dot)
                        self.assertNotIn("dot_precision", dot)

    def test_widened_products_with_a_bias(self):
        def linear(b, x, w, **scales):
            return torch.addmm(b.float(), x.float(), w.float().T, **scales)

        def batch(b, q, k, **scales):
            return torch.baddbmm(b, q.float(), k.float().mT, **scales)

        x = cuda_tensor(1024, 1024, dtype=torch.bfloat16)
        w = cuda_tensor(512, 1024, dtype=torch.bfloat16)
        b = cuda_tensor(512, dtype=torch.bfloat16)
        q = cuda_tensor(8, 256, 128, dtype=torch.float16)
        c = cuda_tensor(8, 256, 256)
        for beta, alpha in ((1, 1), (0.5, -2), (0, 1), (0, 3)):
            for fn, args in ((linear, (b, x, w)), (batch, (c, q, q.clone()))):
                with self.subTest(fn=fn.__name__, beta=beta, alpha=alpha):
                    (src,) = helion_sources(
                        functools.partial(fn, beta=beta, alpha=alpha),
                        *args,
                        shape_padding=False,
                    )
                    self.assertRegex(src, r"acc = torch\.\w+\(acc, tmp\d, tmp\d\)")
                    # beta=0 ignores the bias, even where it holds NaNs.
                    self.assertEqual("in2" in src, beta != 0)
                    for factor in {beta, alpha} - {0, 1}:
                        self.assertIn(f" = {float(factor)}", src)

    def test_products_with_one_widened_input_stay_fp32(self):
        # FP32 values need not fit 16 bits, nor does BF16 times 0.1.
        x = cuda_tensor(512, 1024, dtype=torch.bfloat16)
        h = cuda_tensor(512, 1024, dtype=torch.float16)
        w = cuda_tensor(512, 1024)
        for fn, args in (
            (lambda x, w: x.float() @ w.T, (x, w)),
            (lambda w, x: w @ x.float().T, (w, x)),
            (lambda x, y: x.float() @ (y.float() * 0.1).T, (x, x.clone())),
            (lambda x, h: x.float() @ h.float().T, (x, h)),
        ):
            sources = helion_sources(fn, *args, shape_padding=False)
            self.assertIn('dot_precision="ieee"', sources[-1])

    def test_widened_product_after_a_write(self):
        def fn(x, w):
            y = x.float()
            x.add_(1)
            return y @ w.float().T

        with fake_cuda(), FAKE_MODE, V.set_fake_mode(FAKE_MODE):
            x, w = (cuda_tensor(64, 64, dtype=torch.bfloat16) for _ in range(2))
            # y holds the old x. Without the write, the product reads x.
            for written in (True, False):
                gm = make_fx(fn)(x, w)
                if not written:
                    (write,) = gm.graph.find_nodes(
                        op="call_function", target=torch.ops.aten.add_.Tensor
                    )
                    gm.graph.erase_node(write)
                for node in gm.graph.find_nodes(
                    op="call_function", target=torch.ops.aten._to_copy.default
                ):
                    node.target = torch.ops.prims.convert_element_type.default
                    node.args, node.kwargs = (node.args[0], torch.float32), {}
                self.assertEqual(multiply_before_widening(gm.graph), not written)
                gm.graph.lint()

    def test_widened_product_keeps_its_values_and_annotations(self):
        # x.float() is dense, so as_strided() reads all of it. The same strides
        # on x = base[:, ::2] would read every element of half of base.
        # alpha=0 leaves out the product. With an inf in x, a product times zero
        # would be NaN.
        def strided(b, x, w):
            return x.float().as_strided((64, 64), (64, 1)) @ w.float()

        def transposed(b, x, w):
            return x.float().T @ w.float()

        def add(b, x, w, **scale):
            return torch.addmm(b, x.float().T, w.float(), **scale)

        cases = (
            (strided, {}, False),
            (transposed, {}, True),
            (add, {"alpha": 0}, False),
            (add, {"alpha": 0, "beta": 0}, False),
            (add, {"alpha": 2, "beta": 3}, True),
        )
        with fake_cuda(), FAKE_MODE, V.set_fake_mode(FAKE_MODE):
            x = cuda_tensor(64, 128, dtype=torch.bfloat16)[:, ::2]
            w, b = cuda_tensor(64, 64, dtype=x.dtype), cuda_tensor(64, 64)
            for fn, scale, rewritten in cases:
                with self.subTest(fn=fn.__name__, **scale):
                    gm = make_fx(functools.partial(fn, **scale))(b, x, w)
                    for node in gm.graph.find_nodes(
                        op="call_function", target=torch.ops.aten._to_copy.default
                    ):
                        node.target = torch.ops.prims.convert_element_type.default
                        node.args, node.kwargs = (node.args[0], torch.float32), {}
                    for node in gm.graph.nodes:
                        node.meta["custom"] = {"stream": 1}
                    self.assertEqual(multiply_before_widening(gm.graph), rewritten)
                    for node in gm.graph.nodes:
                        self.assertEqual(node.meta["custom"], {"stream": 1}, node)

    def test_widened_product_matches_eager(self):
        class Run(torch.fx.Interpreter):
            # mm.dtype runs on CUDA only. FP32 holds each product exactly.
            def call_function(self, target, args, kwargs):
                if target is torch.ops.aten.mm.dtype:
                    return args[0].float() @ args[1].float()
                return super().call_function(target, args, kwargs)

        def product(view, **scale):
            return lambda b, x, w: torch.addmm(b, view(x.float()), w.float(), **scale)

        views = {
            "as_strided": lambda y: y.as_strided((8, 8), (8, 1)),
            "diagonal": lambda y: y.diagonal().expand(8, 8),
            "expand_reshape": lambda y: y.narrow(0, 0, 1).expand(8, 8).reshape(8, 8),
            "slice_transpose": lambda y: y.narrow(0, 0, 8).T,
            "unfold": lambda y: y.unfold(0, 8, 1).select(0, 0),
        }
        base = torch.arange(-64, 64).view(8, 16).to(torch.bfloat16)
        base[3, 4] = float("inf")
        w = torch.arange(-32, 32).view(8, 8).to(base.dtype)
        bias = torch.ones(8, 8)
        bias[1, 2], bias[5, 6] = float("nan"), float("inf")
        # Zero skips the product or the bias, as an int and as a float. Two of the
        # views are replayed on x, and three keep the fp32 cast. The interpreter
        # takes milliseconds for each.
        scales = itertools.product((0, 0.0, 2), (0, 0.0, 3))
        for (name, view), (alpha, beta) in itertools.product(views.items(), scales):
            with self.subTest(view=name, alpha=alpha, beta=beta):
                fn = product(view, alpha=alpha, beta=beta)
                with fake_cuda(), FAKE_MODE, V.set_fake_mode(FAKE_MODE):
                    gm = make_fx(fn)(
                        cuda_tensor(8, 8),
                        cuda_tensor(8, 16, dtype=base.dtype)[:, ::2],
                        cuda_tensor(8, 8, dtype=base.dtype),
                    )
                    for node in gm.graph.find_nodes(
                        op="call_function", target=torch.ops.aten._to_copy.default
                    ):
                        node.target = torch.ops.prims.convert_element_type.default
                        node.args, node.kwargs = (node.args[0], torch.float32), {}
                    multiply_before_widening(gm.graph)
                args = bias, base[:, ::2], w
                torch.testing.assert_close(
                    Run(gm).run(*args), fn(*args), rtol=0, atol=0, equal_nan=True
                )

    def test_fused_operand_runs_as_a_tcgen05_prologue(self):
        # The plan prices a fused transform as a tcgen05 dot. The backend
        # must accept the kernel's transform as an operand prologue, or
        # the kernel runs on a warp MMA instead.
        plans = []

        def record(*args, plan=choices._matmul_plan, **kwargs):
            plans.append(plan(*args, **kwargs))
            return plans[-1]

        def left(fn, x, w, *extra):
            return fn(x, *extra) @ w.T

        def right(fn, x, w, *extra):
            return x @ fn(w, *extra).T

        d = torch.bfloat16
        x = cuda_tensor(512, 1024, dtype=d)
        w = cuda_tensor(768, 1024, dtype=d)
        shapes = {
            "tile_y, tile_x": torch.empty(512, 768, dtype=d),
            "tile_y, tile_r": torch.empty(512, 1024, dtype=d),
            "tile_r, tile_x": torch.empty(768, 1024, dtype=d).T,
            "tile_y": torch.empty(512, dtype=d),
            "tile_x": torch.empty(768, dtype=d),
            "tile_r": torch.empty(1024, dtype=d),
            "()": torch.empty((), dtype=d),
        }
        for product, u in ((left, 512), (right, 768)):
            row = cuda_tensor(u, dtype=d)
            col = cuda_tensor(1024, dtype=d)
            for name, fn, *extra in (
                ("clamp", lambda x: x.clamp(-1, 1)),
                ("hardswish", F.hardswish),
                ("pow", lambda x: x.abs().pow(1.7)),
                ("row scale", lambda x, s: x * s[:, None], row),
                ("row std", lambda x, s: x * torch.rsqrt(s[:, None] + 1e-5), row),
                ("softmax", lambda x, s: (x - s[:, None]).exp() / s[:, None], row),
                ("column scale", torch.mul, col),
                ("one scale", torch.mul, row[0]),
                ("matrix scale", torch.mul, cuda_tensor(u, 1024, dtype=d)),
            ):
                with (
                    self.subTest(product=product.__name__, name=name),
                    patch.object(choices, "inline_operand", return_value=True),
                    patch.object(choices, "_matmul_plan", record),
                ):
                    (src,) = helion_sources(
                        functools.partial(product, fn),
                        x,
                        w,
                        *extra,
                        shape_padding=False,
                    )
                    self.assertTrue(plans[-1].tile.operand_prologue)
                    args = [
                        shapes[re.search(rf"\b{arg}\[(.*?)\]", src)[1]]
                        for arg in re.findall(r"(\w+): torch.Tensor", src)
                    ]
                    with gb300_target():
                        bound = cpu_bind(PyCodeCache.load(src).kernel, args)
                        self.assertTrue(bound.config_spec.tcgen05.prologue_active)

    def test_few_rows_store_a_sum_before_a_matmul(self):
        # 16 rows run transposed. For (x + y) @ w that needs w stored as
        # [N, K]. A product with the sum in its K loop ran
        #     dot_acc = dot_acc + dot_product_0
        # under every configuration for a w of [K, N].
        x = cuda_tensor(16, 768, dtype=torch.bfloat16)
        w = cuda_tensor(768, 1152, dtype=torch.bfloat16)
        wide = cuda_tensor(16, 768)
        for fn, args, kernels in (
            (lambda x, y, w: (x + y) @ w, (x, x.clone(), w), 2),
            (lambda x, y, w: (x + y) @ w.T, (x, x.clone(), w.T.contiguous()), 1),
            (lambda x, w: x.bfloat16() @ w, (wide, w), 2),
            (lambda x, w: x.relu() @ w, (x, w), 1),
        ):
            with self.subTest(args=[tuple(a.shape) for a in args], kernels=kernels):
                self.assertEqual(len(helion_sources(fn, *args)), kernels)

    def test_few_rows_store_a_cast_before_a_matmul_with_an_activation(self):
        # The transposed run of 16 rows stores the product as it is. With the
        # cast of w in the K loop and relu(acc) behind it, every configuration
        # ran dot_acc = dot_acc + dot_product_0.
        x = cuda_tensor(16, 512, dtype=torch.bfloat16)
        half = cuda_tensor(2048, 512, dtype=torch.bfloat16)
        wide = cuda_tensor(2048, 512)
        tiny = cuda_tensor(512, 512, dtype=torch.int8)
        for fn, args, kernels in (
            (lambda x, w: (x @ w.bfloat16().T).relu(), (x, wide), 2),
            (lambda x, w: x @ w.bfloat16().T, (x, wide), 1),
            # One row has no loop over M: x.relu() reads x[tile_r].
            (lambda x, w: x.relu() @ w.bfloat16().T, (x[:1], tiny), 1),
            # A w of [N, K] in the dtype of the dot stays in its own box.
            (lambda x, w: (x @ (w * 0.5).T).relu(), (x, half), 1),
            (lambda x, w: (x @ (w * 0.5)).relu(), (x, half.T.contiguous()), 2),
            (lambda x, w: (x.relu() @ w).relu(), (x, half.T.contiguous()), 1),
        ):
            with self.subTest(args=[tuple(a.shape) for a in args], kernels=kernels):
                self.assertEqual(len(helion_sources(fn, *args)), kernels)

    def test_few_rows_with_two_transforms_run_on_a_warp_mma(self):
        # The tensor cores take two transforms if both matrices store K together,
        # and only over whole tiles of 64 rows. Another loop with both runs on
        #     cute.gemm(warp_mma, acc_frag, a_frag, b_frag, acc_frag)
        # over 16 rows, and storing one of them only adds a launch.
        half = torch.bfloat16
        x, wide = cuda_tensor(16, 512, dtype=half), cuda_tensor(2048, 512)
        rows = cuda_tensor(2048, 512, dtype=half)
        columns = cuda_tensor(512, 2048, dtype=half)
        for fn, w, kernels in (
            (lambda x, w: x.relu() @ (w * 0.5), columns, 1),
            (lambda x, w: (x.relu() @ (w * 0.5)).relu(), columns, 1),
            (lambda x, w: (x.relu() @ w.bfloat16().T).relu(), wide, 1),
            (lambda x, w: x.relu() @ (w * 0.5).T, rows, 2),
        ):
            with self.subTest(w=w.shape, dtype=w.dtype, kernels=kernels):
                self.assertEqual(len(helion_sources(fn, x, w)), kernels)

    def test_planned_operand_tiles_reach_tcgen05(self):
        # Where the plan covers a transform in the K loop, the search must
        # start from tcgen05 kernels. Otherwise it may only find
        #     dot_acc = dot_acc + dot_product_0
        # which ran 40 to 180 times slower than storing the transform.
        d = torch.bfloat16
        relu = "{0} = torch.relu({0}.to(torch.float32)).to(torch.bfloat16)"
        convert = "{0} = {0}.to(torch.bfloat16)"
        add = "{0} = {0} + in2[{1}]"

        def kernel(m, n, k, batch, change, residual, act):
            z = "tile_z, " if batch else ""
            plus = f" + in3[{z}tile_y, tile_x].to(torch.float32)" if residual else ""
            acc = "torch.relu(acc)" if act else "acc"
            sizes = [batch, m, n] if batch else [m, n]
            return f"""import torch
import helion
import helion.language as hl

@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def kernel(in0: torch.Tensor, in1: torch.Tensor, in2: torch.Tensor, in3: torch.Tensor, out0: torch.Tensor) -> None:
    for {z}tile_y, tile_x in hl.tile({sizes}):
        acc = hl.zeros([{z}tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile({k}):
            a = in0[{z}tile_y, tile_r]
            b = in1[{z}tile_r, tile_x]
            {change}
            acc = torch.{"baddbmm" if batch else "addmm"}(acc, a, b)
        out0[{z}tile_y, tile_x] = ({acc}{plus}).to(torch.bfloat16)
"""

        def covered(m, n, k, batch, change, side, residual=False, act=False, by_k=True):
            z = "tile_z, " if batch else ""
            lead = (batch,) if batch else ()
            left = "a" in side
            inputs = {relu: (d,), convert: (torch.float32,), add: (d, d)}[change]
            a = torch.empty(*lead, m, k, dtype=inputs[0] if left else d)
            b = torch.empty(*lead, n, k, dtype=inputs[0] if "b" in side else d).mT
            if not by_k:
                b = b.contiguous()
            peer, name = (b, "b") if left else (a, "a")
            with fake_cuda():
                tile = choices._matmul_plan(
                    m,
                    n,
                    k,
                    d,
                    torch.device("cuda", 0),
                    batch=batch or 1,
                    prologue_left=left,
                    prologue_inputs=inputs,
                    peer_inputs=inputs if side == "ab" else None,
                    epilogue_load=residual,
                    epilogue=act,
                    prologue_by_k=by_k if side == "ab" else left or by_k,
                    **{f"{name}_strides": peer.stride(), f"{name}_offset": 0},
                ).tile
            index = f"{z}tile_y, tile_r" if left else f"{z}tile_r, tile_x"
            change = "\n            ".join(change.format(x, index) for x in side)
            code = kernel(m, n, k, batch, change, residual, act)
            out = torch.empty(*lead, m, n, dtype=d)
            args = (a, b, a if left else b, torch.empty_like(out), out)
            planned = tile.collective_prologue is None and not tile.scalar_prologue
            return planned, code, args

        def reaches_tcgen05(code, args, count=1):
            with gb300_target():
                bound = cpu_bind(PyCodeCache.load(code).kernel, args)
                configs = ConfigGeneration(bound.config_spec).seed_flat_config_pairs()
                for _, candidate in itertools.islice(configs, count):
                    emitted = bound.to_code(Config(**candidate.config))
                    if "cute.gemm(" in emitted and "tcgen05_" in emitted:
                        return True
            return False

        # Each comment below names one way to a tile, or a reason to miss it. A bind
        # and a render take a second or more, so render only one plain operand, a
        # sum of two, a few rows, a batch of them and a partial tile of K.
        rendered = {
            (256, 192, 768, 0, relu, "a"),
            (264, 1024, 128, 0, add, "a"),
            (1, 1024, 1024, 0, convert, "b"),
            (16, 256, 128, 4, relu, "b"),
            (128, 128, 80, 4, relu, "b"),
        }
        for case, whole in (
            # Whole K tiles, with a partial tile at the end of M and N.
            ((256, 192, 768, 0, relu, "a"), True),
            ((256, 200, 768, 0, relu, "a"), True),
            # No candidate clips M in one CTA yet. The transform stays.
            ((100, 100, 1024, 0, relu, "a"), True),
            ((512, 768, 1024, 0, relu, "a"), True),
            ((512, 768, 1000, 0, relu, "a"), False),
            # A separate box for the converted or added input. Enough pairs
            # clip N as well where M needs them.
            ((512, 256, 1024, 0, convert, "a"), True),
            ((512, 256, 1024, 0, add, "a"), True),
            ((512, 1000, 1024, 0, convert, "a"), False),
            ((512, 1000, 1024, 0, convert, "b"), False),
            ((136, 1024, 1024, 0, add, "a"), False),
            ((264, 1024, 128, 0, add, "a"), True),
            ((1000, 1000, 128, 0, add, "a"), False),
            ((264, 256, 128, 0, add, "a"), False),
            # A residual in the epilogue rules out the transform's own box.
            ((512, 128, 1024, 0, relu, "b", True), True),
            ((512, 126, 1024, 0, relu, "b", True), False),
            ((512, 126, 1024, 0, relu, "a", True), False),
            ((520, 128, 1024, 0, relu, "a", True), False),
            # So does a transform of the other operand.
            ((512, 128, 1024, 0, relu, "ab"), True),
            ((512, 128, 1024, 0, relu, "ab", False, False, False), False),
            ((512, 128, 1024, 0, relu, "ab", True), True),
            ((512, 126, 1024, 0, relu, "ab"), False),
            ((2, 1024, 1024, 0, relu, "ab"), False),
            # Few rows run transposed.
            ((2, 1024, 1024, 0, relu, "a"), True),
            ((1, 1024, 1024, 0, convert, "b"), True),
            ((1, 1024, 1024, 0, convert, "b", True), False),
            # That stores the product as it is, without relu(acc). A bf16 input
            # that stores K together stays in its own box, with one more op.
            ((16, 2048, 512, 0, convert, "b"), True),
            ((16, 2048, 512, 0, convert, "b", False, True), False),
            ((16, 2048, 512, 0, relu, "b", False, True), True),
            ((16, 2048, 512, 0, relu, "b", False, True, False), False),
            ((16, 2048, 512, 0, relu, "a", False, True, False), True),
            ((16, 2048, 512, 4, relu, "b", False, True), False),
            # The sum x + y runs transposed for a w of [N, K] only.
            ((16, 1152, 768, 0, add, "a"), True),
            ((16, 1152, 768, 0, add, "a", False, False, False), False),
            # A converted input needs 8 columns.
            ((1024, 8, 1024, 0, convert, "a"), True),
            ((1024, 4, 1024, 0, convert, "a"), False),
            ((1024, 4, 1024, 0, relu, "a"), True),
            # A batch, also with its few rows transposed.
            ((128, 128, 128, 4, relu, "a"), True),
            ((128, 128, 80, 4, relu, "b"), False),
            ((16, 256, 128, 4, relu, "b"), True),
            ((16, 160, 128, 4, relu, "b"), False),
            # Pairs of 128 rows clip M and N, but not beside a residual.
            ((200, 120, 128, 8, relu, "b"), True),
            ((128, 72, 128, 4, relu, "a"), True),
            ((200, 128, 128, 8, relu, "a", True), False),
            ((200, 128, 128, 8, convert, "b"), False),
            # Narrow tiles divide N: 64 x 8 and 128 x 64. Repair widens the
            # 8 columns under a longer N.
            ((64, 136, 128, 16, relu, "b"), True),
            ((256, 192, 256, 8, relu, "b"), True),
            ((64, 504, 1024, 16, relu, "b"), False),
            # Batches of 8 and 16 with 2x2 pairs per matrix.
            ((300, 504, 128, 8, relu, "a"), False),
            ((300, 504, 128, 16, relu, "a"), True),
            ((300, 504, 128, 16, relu, "b", True), True),
        ):
            with self.subTest(case=case):
                planned, code, args = covered(*case)
                self.assertEqual(planned, whole)
                if case in rendered:
                    self.assertEqual(reaches_tcgen05(code, args), whole)

        # The plan may miss a tile that the search finds, but must not
        # promise one that it does not.
        rounds = itertools.cycle(itertools.product((relu, add), "ab", (False, True)))
        shapes = ((256, 200, 0), (136, 257, 32))
        found = 0
        for (m, n, batch), (change, side, residual) in zip(
            shapes, rounds, strict=False
        ):
            case = (m, n, 128, batch, change, side, residual)
            planned, code, args = covered(*case)
            if planned:
                found += 1
                with self.subTest(case=case):
                    self.assertTrue(reaches_tcgen05(code, args))
        self.assertGreater(found, 1)

    @config.patch(shape_padding=False)
    def test_transforms_and_bias_that_share_a_tile(self):
        # A short product keeps its tiles with one transform or the bias.
        half = torch.bfloat16

        def linear(x, w, b):
            y = torch.addmm(b.to(half), F.silu(x).to(half), w.to(half).T)
            return y.chunk(2, 1)

        def activations(x, w):
            return x.relu() @ w.relu().T

        args = cuda_tensor(2, 1152), cuda_tensor(6912, 1152), cuda_tensor(6912)
        silu, dot, bias = helion_sources(linear, *args)
        self.assertIn("torch.exp(", silu)
        self.assertRegex(dot, r"tmp\d = tmp\d\.to\(torch.bfloat16\)\n")
        self.assertIn("out0[tile_y, tile_x] = acc\n", dot)
        self.assertNotIn("torch.addmm(", bias)

        # The kernel of a reader adds the bias.
        sources = helion_sources(lambda *args: linear(*args)[0] * 2, *args)
        self.assertEqual(len(sources), 3)

        # The scheduler makes the same choice for a product and a sum.
        x, w, b = cuda_tensor(2, 1152, dtype=half), args[1], cuda_tensor(6912)
        dot, bias = helion_sources(lambda x, w, b: x @ w.to(half).T + b, x, w, b)
        self.assertRegex(dot, r"tmp\d = tmp\d\.to\(torch.bfloat16\)\n")
        self.assertNotIn("torch.addmm(", bias)

        # 1000 columns end in a partial tile, so the weight is stored.
        args = cuda_tensor(2, 1024), cuda_tensor(1000, 1024), cuda_tensor(1000)
        *_, dot = helion_sources(linear, *args)
        self.assertRegex(dot, r"in2\[tile_x\].*\n(?:.*\n)*.*out0\[")

        # Training returns the converted weight, through its transpose, to the
        # backward graph. It is stored either way.
        def saved(x, w, b):
            w = w.to(half).T
            return torch.addmm(b.to(half), x, w), w

        args = cuda_tensor(2, 1152, dtype=half), cuda_tensor(6912, 1152)
        self.assertEqual(len(helion_sources(saved, *args, cuda_tensor(6912))), 2)

        for m, n, kernels in ((1024, 1024, 1), (1000, 1000, 2), (2, 1024, 2)):
            with self.subTest(m=m, n=n):
                x, w = [cuda_tensor(d, 1024, dtype=half) for d in (m, n)]
                self.assertEqual(len(helion_sources(activations, x, w)), kernels)

    @config.patch(shape_padding=False)
    def test_transform_that_the_scheduler_keeps_out(self):
        # 300 columns end in a partial tile, which takes relu(w) or s but not both.
        # relu(w) is the larger to store, so the next kernel reads s.
        def scaled(x, w, s):
            return (x @ w.relu().T) * s

        shapes = (1000, 4096), (300, 4096), (300,)
        args = [cuda_tensor(*shape, dtype=torch.bfloat16) for shape in shapes]
        dot, scale = helion_sources(scaled, *args)
        self.assertIn("torch.addmm(", dot)
        self.assertNotIn("torch.addmm(", scale)

        # The scheduler can keep relu(w) out though can_fuse() takes the pair, for
        # a cycle. The dot reads s then, not a third kernel.
        def closes_cycle(scheduler, node1, node2):
            return node1.get_name() == "op0"

        with patch.object(Scheduler, "will_fusion_create_cycle", closes_cycle):
            _, dot = helion_sources(scaled, *args)
        self.assertRegex(dot, r"torch.addmm\((?:.*\n)*.*in2\[tile_x\]")

        # It can also let relu(w) in later, as for a limit on the peak memory. The
        # dot reads s by then, and keeps its tiles without relu(w).
        ask = choices.fuse_repeated_operand

        def late(*args):
            return len(args[-1].get_nodes()) > 1 and ask(*args)

        with patch.object(choices, "fuse_repeated_operand", late):
            _, dot = helion_sources(scaled, *args)
        self.assertRegex(dot, r"torch.addmm\((?:.*\n)*.*in2\[tile_x\]")

    def test_emitted_casts(self):
        # torch.compile rounds the half() of x.half().float() twice:
        #     tmp1 = tmp0.to(torch.float16)
        #     tmp2 = tmp1.to(torch.float32)
        graph = torch.fx.Graph()
        ops = graph.placeholder("ops")
        value = graph.call_method("load", (ops, "in0", 0))
        for dtype in (torch.float16, torch.float16, torch.float32):
            value = graph.call_method("to_dtype", (ops, value, dtype))
        body = SimpleNamespace(get_nodes=lambda: graph.nodes)
        self.assertEqual(choices.emitted_casts(body), 2)

    @config.patch(shape_padding=False)
    def test_wide_reads_of_a_transform(self):
        # Each tile of 256 columns reads x again, as fp32 twice the bytes. A dot
        # of 16 columns reads it once. It keeps both conversions in one kernel.
        def layer(x, w, b):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return F.linear(x, w, b)

        def residual(x, w, y):
            return (x + y) @ w.T

        def activation(x, w, y):
            return x.relu() @ w.T

        half, full = torch.bfloat16, torch.float32
        for fn, m, n, k, dtype, other, kernels in (
            (layer, 8192, 4096, 1024, full, (4096,), 3),
            (layer, 8192, 4096, 1024, half, (4096,), 2),
            (layer, 32000, 16, 1152, full, (16,), 1),
            (layer, 2, 32000, 4096, half, (32000,), 2),
            (residual, 8192, 4096, 1024, half, (8192, 1024), 2),
            (residual, 8192, 256, 4096, half, (8192, 4096), 1),
            (activation, 2048, 2048, 1024, half, (1,), 1),
        ):
            with self.subTest(fn=fn.__name__, m=m, n=n, dtype=dtype):
                x = cuda_tensor(m, k, dtype=dtype)
                w = cuda_tensor(n, k, dtype=full if fn is layer else half)
                y = cuda_tensor(*other, dtype=full if fn is layer else half)
                self.assertEqual(len(helion_sources(fn, x, w, y)), kernels)

    @config.patch(shape_padding=False)
    def test_store_operand_that_loses_tcgen05(self):
        def left(fn):
            return lambda x, w: fn(x) @ w.mT

        def product(m, n, k, source, *, batch=()):
            x = cuda_tensor(*batch, m, k, dtype=source)
            other = source if source == torch.float32 else torch.bfloat16
            return x, cuda_tensor(*batch, n, k, dtype=other)

        half, full = torch.bfloat16, torch.float32
        for name, fn, args, kernels in (
            # A masked K tail leaves a warp MMA that waits for its own
            # loads at every step. Few steps cost less than a launch.
            ("tail", left(torch.relu), product(256, 256, 1000, half), 2),
            ("short tail", left(torch.relu), product(256, 256, 100, half), 1),
            # One pass over N repeats nothing.
            ("one pass", left(F.gelu), product(8192, 256, 4096, half), 1),
            ("two passes", left(F.gelu), product(4096, 1024, 8192, half), 2),
            (
                "scalar",
                lambda x, w: x.bfloat16() @ w.bfloat16().mT,
                (*product(256, 256, 512, full)[:1], cuda_tensor(100, 512, dtype=half)),
                2,
            ),
        ):
            with self.subTest(name=name):
                sources = helion_sources(fn, *args)
                self.assertEqual(len(sources), kernels)

        # Tiles of 8 columns read x again for each of them, which costs less
        # than a launch only under a short K.
        for batch, n, k, kernels in ((16, 136, 128, 1), (32, 72, 2048, 2)):
            with self.subTest(batch=batch, n=n, k=k):
                x, w = product(64, n, k, half, batch=(batch,))
                sources = helion_sources(lambda x, w: x @ torch.relu(w).mT, x, w)
                self.assertEqual(len(sources), kernels)

        # An exact fp32 dot stages both tiles in shared memory. With relu(x)
        # in its loop every output loads both operands from global memory. The
        # outputs of a batch always do. They wait for a conversion, but relu
        # hides beside the loads.
        def rounded(x):
            return x.half().float()

        with patch.object(torch.backends.cuda, "matmul", fp32_precision="ieee"):
            for fn, m, n, k, batch, kernels in (
                (F.relu, 256, 256, 1024, (), 2),
                (F.relu, 64, 64, 128, (), 1),
                (F.relu, 1024, 1024, 16, (), 1),
                (F.relu, 256, 256, 256, (8,), 1),
                (rounded, 256, 256, 256, (8,), 1),
                (rounded, 49, 153, 2048, (4,), 2),
            ):
                with self.subTest(fn=fn.__name__, m=m, n=n, k=k, batch=batch):
                    args = product(m, n, k, full, batch=batch)
                    sources = helion_sources(left(fn), *args)
                    self.assertEqual(len(sources), kernels)

        # x[:, ::2] keeps thread loads in the dot. Its stored rows are dense,
        # and the plain dot copies a large w at an odd pitch itself.
        for m, n, k, pitch, kernels in (
            (2787, 336, 1027, 350, 2),
            (64, 64, 1024, 64, 2),
            (64, 64, 1024, 78, 1),
            (64, 64, 128, 64, 1),
        ):
            with self.subTest(m=m, n=n, k=k, pitch=pitch, stride=2):
                x = cuda_tensor(m, 2 * k, dtype=half)
                w = cuda_tensor(k, pitch, dtype=half)[:, :n]
                sources = helion_sources(lambda x, w: torch.relu(x[:, ::2]) @ w, x, w)
                self.assertEqual(len(sources), kernels)
                self.assertEqual("torch.relu(" in sources[-1], kernels == 1)

        # A quantized w has one scale for every 64 columns. In the K loop each
        # thread would load it at tile_r.index // 64, once per output row.
        def dequantized(x, w, scale):
            groups = w.view(4096, 64, 64) * scale[..., None]
            return x @ groups.view(4096, 4096).to(x.dtype).mT

        w = cuda_tensor(4096, 4096, dtype=torch.int8)
        args = cuda_tensor(16, 4096, dtype=half), w, cuda_tensor(4096, 64, dtype=half)
        *_, dot = sources = helion_sources(dequantized, *args)
        self.assertEqual(len(sources), 2)
        self.assertNotIn("torch.int8", dot)

        # relu(x[y, :]) stays in registers where K is read whole. The
        # plain TF32 dot stages both rows for a warp MMA, and a longer K
        # reaches tcgen05.
        with patch.object(torch.backends.cuda, "matmul", fp32_precision="tf32"):
            for m, n, k, batch, kernels in (
                (256, 1024, 57, (), 2),
                (1140, 72, 12, (), 2),
                (256, 256, 57, (16,), 2),
                (16, 16, 57, (), 1),
                (384, 384, 384, (), 2),
                (384, 384, 80, (), 1),
            ):
                with self.subTest(m=m, n=n, k=k, batch=batch, precision="tf32"):
                    args = product(m, n, k, full, batch=batch)
                    sources = helion_sources(left(F.relu), *args)
                    self.assertEqual(len(sources), kernels)

            # The warp MMA takes x * y from two tiles staged side by side.
            for m, n, k, kernels in (
                (384, 384, 384, 1),
                (512, 768, 1024, 2),
                (585, 248, 24, 2),
            ):
                with self.subTest(m=m, n=n, k=k, precision="tf32", inputs=2):
                    x, w = product(m, n, k, full)
                    sources = helion_sources(
                        lambda x, y, w: (x * y) @ w.mT, x, torch.clone(x), w
                    )
                    self.assertEqual(len(sources), kernels)

            # A plain dot copies large columns of A at an odd pitch into
            # aligned rows. It reads aligned columns as they are, on the same
            # warp MMA as the dot with a transform.
            for pitch, kernels in ((857, 2), (864, 1)):
                with self.subTest(pitch=pitch, precision="tf32"):
                    a = cuda_tensor(1024, pitch)[:, :857].T
                    w = cuda_tensor(1024, 768)
                    sources = helion_sources(lambda a, w: a @ torch.relu(w), a, w)
                    self.assertEqual(len(sources), kernels)

        # The columns of A are contiguous and their pitch is not aligned.
        # The plain dot runs the same warp MMA.
        a = cuda_tensor(2, 24, 529, dtype=torch.float16).mT
        w = cuda_tensor(2, 24, 9414, dtype=torch.float16)
        r = cuda_tensor(2, 529, 9414, dtype=torch.float16)
        (source,) = helion_sources(
            lambda a, w, r: torch.bmm(a, torch.relu(w)) + r, a, w, r
        )
        self.assertIn("torch.relu(", source)

        # Position embeddings before the projections of an attention. The
        # projections share the sum in one loop over K.
        def projections(x, pos, q, k, v):
            y = x + pos
            return y @ q.mT, y @ k.mT, x @ v.mT

        x, pos = [cuda_tensor(100, 256, dtype=half) for _ in range(2)]
        weights = [cuda_tensor(256, 256, dtype=half) for _ in range(3)]
        sources = helion_sources(projections, x, pos, *weights)
        products = [src for src in sources if "torch.addmm(" in src]
        self.assertIn(" + ", products[0])
        self.assertEqual(sources, products)

        # A residual keeps the box of the transform from ending early. With
        # rows of 252 bytes it has a kernel of its own as well.
        x = cuda_tensor(8192, 512, dtype=half)
        for n, kernels in ((126, 3), (128, 1)):
            with self.subTest(n=n, residual=True):
                w = cuda_tensor(n, 512, dtype=half)
                r = cuda_tensor(8192, n, dtype=half)
                sources = helion_sources(
                    lambda x, w, r: x @ torch.relu(w).mT + r, x, w, r
                )
                self.assertEqual(len(sources), kernels)

    def test_operand_prologue_with_offset_peer(self):
        a = cuda_tensor(4608, 128, dtype=torch.float16)
        b = cuda_tensor(4608, 128, dtype=torch.float16)
        for offset in (0, 1, 8):
            w = cuda_tensor(128 * 384 + offset, dtype=a.dtype)
            w = w[offset:].view(128, 384)
            with self.subTest(offset=offset):
                sources = helion_sources(lambda x, y, z: (x * y) @ z, a, b, w)
                self.assertEqual(len(sources), 2 if offset == 1 else 1)
                self.assertIn(" * ", sources[0])
                self.assertIn("torch.addmm(", sources[-1])

    @config.patch(assert_indirect_indexing=False, shape_padding=False)
    def test_indirect_matmul_operand(self):
        a = cuda_tensor(4096, 128, dtype=torch.float16)
        w = cuda_tensor(128, 4096, dtype=a.dtype)
        rows = cuda_tensor(4096, dtype=torch.long)
        k = cuda_tensor(128, dtype=torch.long)
        for name, fn in (
            ("left", lambda x, y, i: x[:, i] @ y),
            ("right", lambda x, y, i: x @ y[i]),
            ("embedding", lambda x, y, i: x @ F.embedding(i, y)),
        ):
            with self.subTest(name=name):
                gather, dot = helion_sources(fn, a, w, k, autotune_effort="full")
                self.assertRegex(gather, r"in\d+\[[^\]]*tmp\d+")
                self.assertIn("[tile_y, tile_r]", dot)
                self.assertIn("[tile_r, tile_x]", dot)
                self.assertIn("torch.addmm(", dot)

        # An MMA shares the rows of a gather from 17 rows and columns on. With
        # fewer each output would load y[i[r], x] itself. The plain dot has a
        # fast path at an odd K too.
        for m, n, d, kernels in (
            (16, 1024, 1024, 2),
            (16, 1024, 1001, 2),
            (1024, 16, 1024, 2),
            (17, 1024, 1024, 1),
        ):
            with self.subTest(m=m, n=n, k=d):
                sources = helion_sources(
                    lambda x, y, i: x @ y[i],
                    cuda_tensor(m, d, dtype=a.dtype),
                    cuda_tensor(d, n, dtype=a.dtype),
                    cuda_tensor(d, dtype=torch.long),
                )
                self.assertEqual(len(sources), kernels)

        # A row lookup keeps K contiguous for the backend's row copy.
        (dot,) = helion_sources(
            lambda x, y, i: F.embedding(i, x) @ y, a, w, rows, autotune_effort="full"
        )
        self.assertRegex(dot, r"in\d+\[tmp\d+, tile_r\]")
        self.assertIn("torch.addmm(", dot)

        # A broadcast bias also omits the K axis, but its address is direct.
        b = cuda_tensor(4096, dtype=a.dtype)
        (dot,) = helion_sources(
            lambda x, y, z: x @ (y + z), a, w, b, autotune_effort="full"
        )
        self.assertRegex(dot, r"in\d+\[tile_x\]")
        self.assertIn("torch.addmm(", dot)

    @config.patch(assert_indirect_indexing=False, shape_padding=False)
    def test_batched_indirect_matmul_operand(self):
        def right(a, w, idx):
            return torch.bmm(a, w.index_select(1, idx))

        # Price the three forms of the K loop: a collective with
        # packet-strided loads, scalar updates and warp fragments.
        for m, k in ((24, 2044), (24, 2048), (64, 2044)):
            with self.subTest(m=m, k=k):
                a = cuda_tensor(4, m, 2048, dtype=torch.float16)
                w = cuda_tensor(4, k, 1536, dtype=a.dtype)
                i = cuda_tensor(k, dtype=torch.long)
                gather, dot = helion_sources(
                    right, a[:, :, :k], w, i, autotune_effort="full"
                )
                self.assertRegex(gather, r"in\d+\[tile_y\]")
                self.assertIn("[tile_z, tile_r, tile_x]", dot)
                self.assertIn("torch.baddbmm(", dot)

        # A collective gathering columns of A also loses packed loads.
        a = cuda_tensor(4, 24, 2048, dtype=torch.float16)
        w = cuda_tensor(4, 2044, 256, dtype=a.dtype)
        i = cuda_tensor(2044, dtype=torch.long)
        gather, dot = helion_sources(
            lambda x, y, j: x.index_select(2, j) @ y,
            a,
            w,
            i,
            autotune_effort="full",
        )
        self.assertRegex(gather, r"in\d+\[tile_x\]")
        self.assertIn("[tile_z, tile_y, tile_r]", dot)

        # A short gather costs less than a separate launch.
        a = cuda_tensor(4, 24, 128, dtype=torch.float16)
        w = cuda_tensor(4, 124, 128, dtype=a.dtype)
        i = cuda_tensor(124, dtype=torch.long)
        (dot,) = helion_sources(right, a[:, :, :124], w, i, autotune_effort="full")
        self.assertRegex(dot, r"in\d+\[tile_r\]")
        self.assertIn("torch.baddbmm(", dot)

    @config.patch(assert_indirect_indexing=False, shape_padding=False)
    def test_short_k_gather_is_stored(self):
        # The warp MMA reads the whole rows in1[tile_y, :] of a short K, and
        # not in1[tmp1, :] of an index tmp1 = in0[tile_y].
        a = cuda_tensor(4, 340, 9, dtype=torch.bfloat16)
        w = cuda_tensor(4, 9, 1400, dtype=a.dtype)
        i = cuda_tensor(340, dtype=torch.long)
        for fn, args in (
            (lambda x, y, i: x[:, i] @ y, (a, w, i)),
            (lambda x, y, i: x[i] @ y, (a[0], w[0], i)),
        ):
            gather, dot = helion_sources(fn, *args)
            self.assertRegex(gather, r"in\d+\[tile_y\]")
            self.assertRegex(dot, r"in\d+\[(tile_z, )?tile_y, :\]")

    @config.patch(assert_indirect_indexing=False, shape_padding=False)
    def test_batched_indirect_matmul_cost(self):
        # The scale depends on the batch. Only w reads K.
        def scaled(a, w, s, e):
            return torch.bmm(a, w * s[e].unsqueeze(1))

        a = cuda_tensor(4, 64, 2048, dtype=torch.float16)
        w = cuda_tensor(4, 2048, 1536, dtype=a.dtype)
        s = cuda_tensor(8, 1536, dtype=a.dtype)
        e = cuda_tensor(4, dtype=torch.long)
        (dot,) = helion_sources(scaled, a, w, s, e, autotune_effort="full")
        self.assertRegex(dot, r"in\d+\[tile_z\]")
        self.assertIn("[tile_z, tile_r, tile_x]", dot)
        self.assertIn("torch.baddbmm(", dot)

        # Rereads alone are cheaper than splitting. Repeating the
        # transform in every batch tips the balance.
        def transformed(a, w, i):
            return torch.bmm(a, torch.atan(w.index_select(1, i)))

        a = cuda_tensor(4, 64, 512, dtype=torch.float16)
        w = cuda_tensor(4, 512, 1552, dtype=a.dtype)
        i = cuda_tensor(512, dtype=torch.long)
        gather, dot = helion_sources(transformed, a, w, i, autotune_effort="full")
        self.assertIn("torch.atan(", gather)
        self.assertIn("[tile_z, tile_r, tile_x]", dot)

    @config.patch(assert_indirect_indexing=False, shape_padding=False)
    def test_indirect_matmul_operand_with_unaligned_peer(self):
        def product(x, w, i, r):
            return F.gelu(x) @ w.index_select(0, i) + r

        x = cuda_tensor(126, 4095, dtype=torch.float16).mT
        w = cuda_tensor(126, 4096, dtype=x.dtype)
        i = cuda_tensor(126, dtype=torch.long)
        r = cuda_tensor(4095, 4096, dtype=x.dtype)
        *inputs, dot = helion_sources(product, x, w, i, r, autotune_effort="full")
        self.assertRegex("\n".join(inputs), r"in\d+\[tmp\d+, tile_x\]")
        self.assertIn("[tile_r, tile_x]", dot)
        self.assertIn("torch.addmm(", dot)

        # Neither pitch nor K permits an aligned row after the split.
        a = cuda_tensor(4095, 126, dtype=x.dtype)
        b = cuda_tensor(126, 4093, dtype=x.dtype)
        *_, dot = helion_sources(
            lambda x, y, j: x @ y[j], a, b, i, autotune_effort="full"
        )
        self.assertRegex(dot, r"in\d+\[tmp\d+, tile_x\]")

        # The left input can be reused across the tile of a short dot.
        a = cuda_tensor(128, 128, dtype=x.dtype)
        b = cuda_tensor(128, 4093, dtype=x.dtype)
        j = cuda_tensor(128, dtype=torch.long)
        (dot,) = helion_sources(
            lambda x, y, idx: x @ y.index_select(0, idx),
            a,
            b,
            j,
            autotune_effort="full",
        )
        self.assertRegex(dot, r"in\d+\[tmp\d+, tile_x\]")
        self.assertIn("torch.addmm(", dot)

    @config.patch(
        assert_indirect_indexing=False, shape_padding=False, comprehensive_padding=False
    )
    def test_gather_staging_cost(self):
        a = cuda_tensor(256, 128, dtype=torch.float16)
        i = cuda_tensor(128, dtype=torch.long)

        def product(x, w, idx):
            return x @ w.index_select(0, idx)

        # Aligned rows let the next kernel read the stored result.
        w = cuda_tensor(128, 4096, dtype=a.dtype)
        gather, dot = helion_sources(product, a, w, i, autotune_effort="full")
        self.assertRegex(gather, r"in\d+\[tmp\d+, tile_x\]")
        self.assertIn("[tile_r, tile_x]", dot)

        # Without stride padding a second copy would erase the savings.
        w = cuda_tensor(128, 4093, dtype=a.dtype)
        (dot,) = helion_sources(product, a, w, i, autotune_effort="full")
        self.assertRegex(dot, r"in\d+\[tmp\d+, tile_x\]")
        self.assertIn("torch.addmm(", dot)

        # The repeated exp costs more than one round trip but less
        # than the two needed to store and then stage these rows.
        (dot,) = helion_sources(
            lambda x, y, j: x @ torch.exp(y.index_select(0, j)),
            a,
            w,
            i,
            autotune_effort="full",
        )
        self.assertRegex(dot, r"in\d+\[tmp\d+, tile_x\]")
        self.assertIn("torch.exp(", dot)
        self.assertIn("torch.addmm(", dot)

    def test_operand_prologue_with_sliced_peer(self):
        a = cuda_tensor(4608, 128, dtype=torch.float16)
        b = cuda_tensor(4608, 128, dtype=torch.float16)

        def product(x, y, w):
            return (x * y) @ w[1:].view(128, 384)

        # With assume_aligned_inputs, the wrapper copies w to offset 0.
        # Otherwise the same graph may later receive w at offset 0.
        for offset, align in ((0, False), (7, False), (7, True)):
            w = cuda_tensor(128 * 384 + 1 + offset, dtype=a.dtype)[offset:]
            with self.subTest(offset=offset, align=align):
                sources = helion_sources(product, a, b, w, assume_aligned_inputs=align)
                self.assertEqual(len(sources), 2)

    def test_operand_prologue_with_broadcast_peer(self):
        a = cuda_tensor(2, 4608, 128, dtype=torch.float16)
        b = cuda_tensor(2, 4608, 128, dtype=torch.float16)

        def product(x, y, w):
            return torch.bmm(x * y, w.expand(2, 128, 384))

        for offset in (0, 1):
            w = cuda_tensor(128 * 384 + offset, dtype=a.dtype)[offset:]
            with self.subTest(offset=offset):
                sources = helion_sources(product, a, b, w.view(128, 384))
                self.assertEqual(len(sources), 2 if offset == 1 else 1)

    @config.patch(shape_padding=False)
    def test_plan_reads_the_pitch_of_a_stored_operand(self):
        # Inductor pads rows of more than 1024 elements to 128 bytes. The plan of
        # gelu(x) @ gelu(w).T asked about rows of 1032 elements instead of these:
        #     buf1 = empty_strided_cuda((1024, 1030), (1088, 1), torch.bfloat16)
        guessed = []

        def record(operand, pending=choices.pending_strides):
            guessed.append(pending(operand))
            return guessed[-1]

        for k, pitch in ((1001, 1008), (1030, 1088)):
            x = cuda_tensor(4096, k, dtype=torch.bfloat16)
            w = cuda_tensor(1024, k, dtype=x.dtype)
            guessed.clear()
            with self.subTest(k=k), patch.object(choices, "pending_strides", record):
                code = helion_output_code(
                    lambda x, w: F.gelu(x) @ F.gelu(w).T, x, w, shape_padding=False
                )
                self.assertIn(f"((1024, {k}), ({pitch}, 1), torch.bfloat16)", code)
                self.assertIn((1, pitch), guessed)

    def test_joint_placement_of_two_transforms(self):
        # Two column tiles of 512 can share gelu(x[y, r]), so the loop computes it
        # about once, unless the loop transforms w as well. The rows of w are
        # few. A dot of two stored operands took 39 us on GB300, and this one 32.
        x = cuda_tensor(8192, 2048, dtype=torch.bfloat16)
        w = cuda_tensor(1024, 2048, dtype=x.dtype)
        u, v = (
            cuda_tensor(1024, 64, dtype=x.dtype),
            cuda_tensor(64, 2048, dtype=x.dtype),
        )
        for name, fn, args in (
            ("gelu", lambda x, w: F.gelu(x) @ F.gelu(w).T, (x, w)),
            ("cast", lambda x, w: F.gelu(x) @ w.to(x.dtype).T, (x, w.float())),
            ("product", lambda x, u, v: F.gelu(x) @ (u @ v).T, (x, u, v)),
        ):
            with self.subTest(name=name):
                first, dot = helion_sources(fn, *args)
                rows = "[1024, 2048]" if name == "product" else str(1024 * 2048)
                self.assertIn(f"hl.tile({rows})", first)
                self.assertEqual(dot.count("torch.erf("), 1)

        # Few rows of x keep the narrow tile, and both operands are stored.
        silu, cast, dot = helion_sources(
            lambda x, w: F.silu(x) @ w.to(x.dtype).T, x[:2048], w.float()
        )
        self.assertIn("torch.exp(", silu)
        self.assertIn(".to(torch.bfloat16)", cast)
        self.assertNotIn(".to(torch.float32)", dot)

    def test_operand_prologue_with_scalar_peer(self):
        # The scale is cheaper to repeat than to write and reread x * s.
        # The narrow weight has no aligned copy in the plain dot.
        x = cuda_tensor(512, 3285, dtype=torch.bfloat16).T
        s = cuda_tensor(3285, 1, dtype=x.dtype)
        w = cuda_tensor(512, 13, dtype=x.dtype)
        sources = helion_sources(lambda a, s, b: (a * s) @ b, x, s, w)
        self.assertEqual(len(sources), 1)
        self.assertIn(" * ", sources[0])
        self.assertIn("torch.addmm(", sources[0])

    def test_operand_prologue_with_strided_peer(self):
        x = cuda_tensor(128, 1025, dtype=torch.float16)[:, :1024]
        w = cuda_tensor(1024, 138, dtype=x.dtype)[:, :128]
        sources = helion_sources(lambda a, b: torch.relu(a) @ b, x, w)
        self.assertEqual(len(sources), 2)
        self.assertIn("torch.addmm(", sources[-1])

    def test_aligned_operand_rows(self):
        # Both loads need aligned rows. The computed operand writes
        # those rows directly. Only the other input needs a copy.
        a = cuda_tensor(336, 451, dtype=torch.bfloat16)
        w = cuda_tensor(512, 451, dtype=torch.bfloat16)
        for side, fn in (
            ("A", lambda x, y: F.linear(F.gelu(x), y)),
            ("B", lambda x, y: F.linear(x, F.gelu(y))),
        ):
            with self.subTest(side=side):
                src = helion_output_code(fn, a, w, autotune_effort="full")
                self.assertEqual(src.count("@helion.kernel"), 3)
                self.assertIn("empty_strided_cuda((336, 451), (456, 1)", src)
                if side == "A":
                    self.assertIn("empty_strided_cuda((451, 512), (1, 456)", src)
                else:
                    self.assertIn("empty_strided_cuda((512, 451), (456, 1)", src)

    def test_aligned_tf32_operand_rows(self):
        # TMA loads the rows of a TF32 operand if they have whole 16-byte words.
        # A stored tanh(w) of 159 columns has rows of 640 bytes, not of 636.
        x, w = cuda_tensor(13368, 1214), cuda_tensor(1214, 159)
        with patch.object(torch.backends.cuda, "matmul", fp32_precision="tf32"):
            code = helion_output_code(lambda x, w: x @ torch.tanh(w), x, w)
        self.assertEqual(code.count("@helion.kernel"), 2)
        self.assertIn("empty_strided_cuda((1214, 159), (160, 1)", code)

    def test_transposed_private_rows(self):
        a = cuda_tensor(451, 335, dtype=torch.bfloat16)
        w = cuda_tensor(512, 451, dtype=torch.bfloat16)
        code = helion_output_code(lambda a, w: F.gelu(a).T @ w.T, a, w)
        self.assertIn("empty_strided_cuda((451, 335), (336, 1)", code)
        self.assertIn("empty_strided_cuda((451, 512), (1, 456)", code)

    def test_sliced_matrix_partner(self):
        # A's physical rows run over M. B needs staging even though
        # the slice's logical K is already aligned.
        a = cuda_tensor(520, 335, dtype=torch.bfloat16)
        w = cuda_tensor(496, 527, dtype=torch.bfloat16)
        code = helion_output_code(
            lambda a, w: F.gelu(a).T @ w[:, :520].T,
            a,
            w,
            autotune_effort="full",
        )
        self.assertIn("empty_strided_cuda((520, 335), (336, 1)", code)
        self.assertIn("empty_strided_cuda((520, 496), (1, 520)", code)

    def test_visible_operand_layout(self):
        def product(a, w):
            x = F.gelu(a)
            return F.linear(x, w), x

        a = cuda_tensor(336, 451, dtype=torch.bfloat16)
        w = cuda_tensor(512, 451, dtype=torch.bfloat16)
        src = helion_output_code(product, a, w, autotune_effort="full")
        self.assertIn("empty_strided_cuda((336, 451), (451, 1)", src)
        self.assertNotIn("(456, 1)", src)
        self.assertNotIn("(1, 456)", src)

    def test_avoid_unpaired_staging(self):
        def product(x, w):
            return F.linear(F.gelu(x), w)

        # A producer that stays inside the dot cannot supply aligned
        # rows. Staging only w would insert an unused copy.
        x = cuda_tensor(2560, 33, dtype=torch.bfloat16)
        w = cuda_tensor(496, 33, dtype=torch.bfloat16)
        (src,) = helion_sources(product, x, w)
        self.assertIn("torch.erf(", src)
        # There is no suitable MMA for the short K, or no way to
        # stage a row-major B with an unaligned physical row.
        for k, n in ((9, 512), (451, 516)):
            with self.subTest(k=k):
                x = cuda_tensor(336, k, dtype=torch.bfloat16)
                b = cuda_tensor(k, n, dtype=torch.bfloat16)
                code = helion_output_code(lambda x, b: F.gelu(x) @ b, x, b)
                self.assertNotIn(f"({((k + 7) // 8) * 8}, 1)", code)

        # Staging the large graph input first must not qualify it as
        # a private transform when deciding whether to copy the other.
        for m, n in ((1024, 256), (256, 1024)):
            with self.subTest(m=m):
                x = cuda_tensor(m, 451, dtype=torch.bfloat16)
                w = cuda_tensor(n, 451, dtype=torch.bfloat16)
                code = helion_output_code(lambda x, w: x @ w.T, x, w)
                self.assertNotIn("(1, 456)", code)
                self.assertNotIn("(456, 1)", code)

    def test_aligned_intermediate_product(self):
        def statistics(x, w, residual):
            h = x @ w.T
            return h + residual, h.float().square().mean(-1)

        x = cuda_tensor(8832, 528, dtype=torch.bfloat16)
        w = cuda_tensor(483, 528, dtype=torch.bfloat16)
        residual = cuda_tensor(8832, 483, dtype=torch.float32)
        code = helion_output_code(statistics, x, w, residual)
        self.assertEqual(code.count("@helion.kernel"), 2)
        self.assertIn("empty_strided_cuda((8832, 483), (488, 1)", code)
        self.assertIn("empty_strided_cuda((8832, 483), (483, 1)", code)
        self.assertIn("hl.tile([8832, 483])", code)

        # Inductor aligns rows of more than 1024 values to 128 bytes.
        def softmax(x, w):
            return torch.softmax(x @ w.T, -1, dtype=torch.float32)

        w = cuda_tensor(1030, 528, dtype=torch.bfloat16)
        code = helion_output_code(softmax, x, w)
        self.assertIn("empty_strided_cuda((8832, 1030), (1088, 1)", code)

        for fn in (
            lambda x, w: x @ w.T,
            lambda x, w: (x @ w.T).T,
            lambda x, w: (x @ w.T).relu(),
        ):
            code = helion_output_code(fn, x, w)
            self.assertNotIn("(488, 1)", code)
            self.assertEqual(code.count("@helion.kernel"), 1)

    def test_projected_load_cost(self):
        def product(a, w):
            b, h, s, d = a.shape
            y = a.transpose(1, 2).contiguous().reshape(b * s, h * d)
            return F.linear(y, w)

        def scaled(a, w):
            return product(a * 0.5, w)

        # Storing in input stride order would leave the same gather
        # in the K loop. A small dot cannot repay even one extra launch.
        for m, k, n, split in ((127, 2048, 2048, True), (64, 64, 128, False)):
            a = cuda_tensor(1, 8, m, k // 8, dtype=torch.bfloat16)
            w = cuda_tensor(n, k, dtype=torch.bfloat16)
            for fn in (product, scaled):
                with self.subTest(m=m, fn=fn):
                    sources = helion_sources(fn, a, w)
                    self.assertEqual(len(sources), 2 if split else 1)
                    self.assertEqual("in0[tile_y, tile_r]" in sources[-1], split)
                    self.assertEqual("tile_r.index //" in sources[-1], not split)

    def test_projected_load_reshape_matrix(self):
        # Reshaping two axes into two different extents also mixes
        # them in the K loop if the input strides survive the copy.
        x = cuda_tensor(1024, 4096, dtype=torch.bfloat16)
        w = cuda_tensor(2048, 2048, dtype=torch.bfloat16)
        _, dot = helion_sources(lambda x, w: (x.T * 2.0).reshape(2048, 2048) @ w, x, w)
        self.assertIn("in0[tile_y, tile_r]", dot)

        # Two transforms can both be stored. Neither has a layout when the
        # other asks for one, and TMA needs aligned rows from both.
        x = cuda_tensor(5, 84, 286, dtype=torch.bfloat16)
        w, scale = (cuda_tensor(5, 286, 2106, dtype=x.dtype) for _ in range(2))
        code = helion_output_code(lambda x, w, s: x.relu() @ (w * s), x, w, scale)
        self.assertIn("empty_strided_cuda((5, 84, 286), (24192, 288, 1)", code)
        self.assertIn("empty_strided_cuda((5, 286, 2106), (604032, 2112, 1)", code)

    def test_projected_load_underfilled_grid(self):
        def product(x, w):
            return x @ torch.sin(w).repeat_interleave(2, 0)

        # The transform underfills a wave on the right operand. A
        # fragment spanning all rows must not erase that cost.
        x = cuda_tensor(16, 1024, dtype=torch.bfloat16)
        w = cuda_tensor(512, 1024, dtype=torch.bfloat16)
        _, dot = helion_sources(product, x, w)
        self.assertIn("in1[tile_r, tile_x]", dot)

    def test_projected_load_with_offset(self):
        x = cuda_tensor(2048, 2056, dtype=torch.bfloat16)
        w = cuda_tensor(2048, 2048, dtype=torch.bfloat16)
        (source,) = helion_sources(lambda x, w: (x[:, 8:] * 2.0) @ w, x, w)
        self.assertIn("in0[tile_y, tile_r]", source)

    def test_projected_load_with_inplace_epilogue(self):
        def product(x, w, v, b):
            return v @ b + (x * 2.0) @ w

        # With an extra matrix load the transform cannot clip M.
        # A full tile keeps the multiply in the K loop.
        for m, split in ((127, True), (128, False)):
            x = cuda_tensor(m, 2048, dtype=torch.bfloat16)
            w = cuda_tensor(2048, 2048, dtype=torch.bfloat16)
            v = cuda_tensor(m, 32, dtype=torch.bfloat16)
            b = cuda_tensor(32, 2048, dtype=torch.bfloat16)
            with self.subTest(m=m):
                sources = helion_sources(product, x, w, v, b)
                self.assertEqual(len(sources), 3 if split else 2)
                self.assertIn("in_out0[", sources[-1])
                self.assertIn("torch.addmm(", sources[-1])
                self.assertEqual(" * " in sources[-1], not split)
                (single,) = helion_sources(lambda x, w: (x * 2.0) @ w, x, w)
                self.assertIn(" * ", single)

    def test_operand_with_warp_mma(self):
        # A contiguous K=9 row loads the tail element by element. With
        # pitch 16 a packet would straddle K, so a padded MMA cannot
        # share gelu(a[y, :]) across the columns of its fragment.
        w = cuda_tensor(768, 9, dtype=torch.bfloat16)
        for pitch, count in ((9, 1), (16, 2)):
            a = cuda_tensor(1024, pitch, dtype=torch.bfloat16)
            for transpose in (False, True):
                with (
                    self.subTest(pitch=pitch, transpose=transpose),
                    patch.object(
                        HelionChoices, "transpose_matmul", return_value=transpose
                    ),
                ):
                    sources = helion_sources(
                        lambda x, w: F.gelu(x[:, :9]) @ w.T, a, w, shape_padding=False
                    )
                    self.assertEqual(len(sources), count)

        # Only the TF32 dot shares x[m, k] * y[m, k] across a fragment.
        x, y, b = (cuda_tensor(384, 384, dtype=torch.float32) for _ in range(3))
        for precision, count in (("tf32", 1), ("ieee", 2)):
            with (
                self.subTest(precision=precision),
                patch.object(torch.backends.cuda, "matmul", fp32_precision=precision),
            ):
                sources = helion_sources(
                    lambda x, y, w: (x * y) @ w.T, x, y, b, shape_padding=False
                )
                self.assertEqual(len(sources), count)

        # M-major A precludes TMA. A warp can still share an input
        # across its rows. Repeating erf over those fragments costs
        # more than writing the intermediate once.
        with patch.object(torch.backends.cuda, "matmul", fp32_precision="tf32"):
            for fn, count in (
                (lambda x, w: x.T @ torch.relu(w).T, 1),
                (lambda x, w: x.T @ F.gelu(w).T, 2),
            ):
                with self.subTest(count=count):
                    sources = helion_sources(fn, x, b, shape_padding=False)
                    self.assertEqual(len(sources), count)

    def test_masked_tf32_operand_reuse(self):
        # The collective can stage x[r, y] * scale[y, r] once per
        # fragment, even with all three edges masked. Writing a separate
        # buffer instead can leave the plain dot with scalar FP32 FMAs.
        x = cuda_tensor(513, 2049)
        scale = cuda_tensor(2049, 513)
        w = cuda_tensor(513, 127)
        for precision, count in (("tf32", 1), ("ieee", 2)):
            with (
                self.subTest(precision=precision),
                patch.object(torch.backends.cuda, "matmul", fp32_precision=precision),
            ):
                sources = helion_sources(
                    lambda a, b, c: (a.T * b) @ c, x, scale, w, shape_padding=False
                )
                self.assertEqual(len(sources), count)
                self.assertEqual(" * " in sources[-1], count == 1)

    def test_operand_without_matrix_tile(self):
        # Without a representative MMA tile the transform in
        # acc = torch.addmm(acc, sin(a[tile_y, tile_r]), w[...])
        # can run for every output column. A single small dot
        # still saves a launch by keeping it in the loop.
        for m, n, k, count in ((384, 384, 1024, 2), (8, 8, 16, 1)):
            a = cuda_tensor(m, k, dtype=torch.float32)
            w = cuda_tensor(k, n, dtype=torch.float32)
            sources = helion_sources(lambda a, w: torch.sin(a) @ w, a, w)
            self.assertEqual(len(sources), count)
            self.assertIn("torch.sin(", sources[0])
            if count > 1:
                self.assertNotIn("torch.sin(", sources[-1])

    def test_dense_input_reuse(self):
        def product(a, w):
            return F.linear(F.gelu(a), w)

        # With few input rows, a wave of transforms costs more than
        # storing the intermediate once. At the same N and K, enough
        # rows fill the wave and make a separate pass cost more.
        for m, n, split in (
            (256, 512, True),
            (2048, 512, True),
            (9216, 512, False),
            # A complete cluster shares the transform across two pairs.
            (8192, 768, True),
            (8192, 1024, False),
            (1024, 1024, True),
        ):
            with self.subTest(m=m, n=n):
                a = cuda_tensor(m, 4096, dtype=torch.bfloat16)
                w = cuda_tensor(n, 4096, dtype=torch.bfloat16)
                sources = helion_sources(product, a, w)
                self.assertEqual(len(sources), 2 if split else 1)
                self.assertIn("torch.erf(", sources[0])
                self.assertIn("torch.addmm(", sources[-1])

    def test_operand_reuse_after_unit_axis_removal(self):
        # In both orientations Inductor reads buf[k] over [x, k].
        # Recover the missing output dimension before costing the dot.
        a = cuda_tensor(1, 4096, dtype=torch.bfloat16)
        w = cuda_tensor(6144, 4096, dtype=torch.bfloat16)
        for side, fn in (
            ("A", lambda x, y: F.gelu(x) @ y.T),
            ("B", lambda x, y: y @ F.gelu(x).T),
        ):
            with self.subTest(side=side):
                transform, product = helion_sources(fn, a, w)
                self.assertIn("torch.erf(", transform)
                self.assertNotIn("torch.erf(", product)

    def test_short_operand_launch(self):
        # A[tile_y, tile_r] is transformed across the short input tile
        # in a swapped dot. Multiplication fits under the saved launch.
        a = cuda_tensor(16, 4096, dtype=torch.bfloat16)
        w = cuda_tensor(4096, 4096, dtype=torch.bfloat16)
        (src,) = helion_sources(lambda a, w: (a * a) @ w.T, a, w)
        self.assertIn("torch.addmm(", src)
        self.assertIn(" * ", src)

    def test_missing_operand_rates(self):
        for dtype in (torch.bfloat16, torch.float32):
            a = cuda_tensor(256, 4096, dtype=dtype)
            w = cuda_tensor(512, 4096, dtype=dtype)
            with patch("helion.inductor.choices.matmul_rates", return_value=None):
                (src,) = helion_sources(lambda a, w: F.linear(F.gelu(a), w), a, w)
            self.assertIn("torch.erf(", src)
            self.assertIn("torch.addmm(", src)

    def test_broadcast_rsqrt_reuse(self):
        def fn(x, var, w):
            return (x.float() * torch.rsqrt(var + 1e-5)).to(x.dtype) @ w

        # For a short reduction, the saved launch can pay for a
        # repeated transform. Its cost grows with K, the launch does not.
        for k, split in ((128, False), (512, True)):
            with self.subTest(k=k):
                x = cuda_tensor(128, k, dtype=torch.bfloat16)
                var = cuda_tensor(128, 1, dtype=torch.float32)
                w = cuda_tensor(1024, k, dtype=torch.bfloat16).t()
                sources = helion_sources(fn, x, var, w)
                self.assertEqual(len(sources), 2 if split else 1)
                self.assertIn("torch.rsqrt(", sources[0])
                self.assertIn("torch.addmm(", sources[-1])
                self.assertEqual("torch.rsqrt(" in sources[-1], not split)

    def test_gelu_reuse_on_either_operand(self):
        # A K loop that computes both transforms took 19.5 us on GB300 for
        # gelu(a) @ abs(b) with 8512x512x512, and 13.0 with a kernel for gelu(a).
        for m, n in ((8512, 512), (512, 8512)):
            a = cuda_tensor(m, 512, dtype=torch.bfloat16)
            b = cuda_tensor(512, n, dtype=torch.bfloat16)
            w = cuda_tensor(n, 512, dtype=torch.bfloat16)
            for fn, rhs in (
                (lambda a, b: F.gelu(a) @ b.abs(), b),
                (lambda a, b: a.abs() @ F.gelu(b), b),
                (lambda a, w: F.linear(a.abs(), F.gelu(w)), w),
            ):
                with self.subTest(m=m, n=n, rhs=rhs.shape):
                    first, dot = helion_sources(fn, a, rhs)
                    self.assertIn("torch.erf(", first)
                    self.assertIn("torch.abs(", dot)
                    self.assertIn("torch.addmm(", dot)
                    self.assertNotIn("torch.erf(", dot)

    def test_transform_that_the_k_loop_repeats(self):
        # With 4096 rows the K loop computes gelu(x) 2.4 times, which costs more
        # than the round trip through memory. With 8192 rows it computes gelu(x)
        # 1.2 times. So it does the longer gelu_backward(g, h), whose own kernel
        # would load both g and h as well.
        w = cuda_tensor(1024, 4096, dtype=torch.bfloat16)
        backward = torch.ops.aten.gelu_backward
        for m, inputs, fn, kernels in (
            (4096, 1, lambda x, w: F.gelu(x) @ w.T, 2),
            (8192, 1, lambda x, w: F.gelu(x) @ w.T, 1),
            (8192, 2, lambda g, h, w: backward(g, h) @ w.T, 1),
        ):
            with self.subTest(m=m, inputs=inputs):
                xs = [cuda_tensor(m, 4096, dtype=w.dtype) for _ in range(inputs)]
                sources = helion_sources(fn, *xs, w)
                self.assertEqual(len(sources), kernels)
                self.assertIn("torch.erf(", sources[0])

    def test_two_cheap_operands(self):
        a = cuda_tensor(4096, 256, dtype=torch.bfloat16)
        b = cuda_tensor(4096, 256, dtype=torch.bfloat16)
        (source,) = helion_sources(lambda a, b: a.relu() @ b.abs().T, a, b)
        dot = source.index("torch.addmm(")
        self.assertLess(source.index("torch.relu("), dot)
        self.assertLess(source.index("torch.abs("), dot)
        self.assertNotIn(".expand(", source)
        # The tensor cores do not take both for a b that stores its rows together.
        # That kernel took 23.5 us, and two with abs(b) stored first 14.2 us.
        b = b.T.contiguous()
        self.assertEqual(len(helion_sources(lambda a, b: a.relu() @ b.abs(), a, b)), 2)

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
                self.assertIn("0.25", source)
                if m == 1 or n == 1:
                    self.assertIn("torch.sum(", source)
                    continue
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
        (dot,) = helion_sources(scores, q, k)
        self.assertIn("torch.erf(", dot)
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

    @skipUnlessBackends(["cute"])
    def test_head_split_joins_a_product_that_stores_it(self):
        def split(y, seq, head):
            return y.view(-1, seq, y.size(1) // head, head).transpose(1, 2)

        def heads(seq, head):
            return lambda x, w: split(x @ w, seq, head).contiguous()

        def biased(x, w, b):
            return split(torch.addmm(b, x, w), 512, 64).contiguous()

        def projections(x, *weights):
            return tuple(split(x @ w, 77, 64).contiguous() for w in weights)

        def merge(q, k, v):
            y = torch.bmm(torch.bmm(q, k), v)
            return y.view(-1, 4, *y.shape[1:]).transpose(1, 2).flatten(2)

        def bf16(*shape):
            return cuda_tensor(*shape, dtype=torch.bfloat16)

        # The TMA store writes 128 or 64 rows by 32 columns at a time. Only
        # runs that hold such boxes let the dot's tile store the split.
        x, w = bf16(2048, 768), bf16(768, 768)
        (dot,) = helion_sources(heads(512, 64), x, w)
        self.assertIn("% 512", dot)
        self.assertIn("% 64", dot)
        y = bf16(4 * 77, 768)
        for fn, args in (
            # 77 tokens leave no run of 64 rows, 16-column heads none of 32.
            (heads(77, 64), (y, w)),
            (heads(512, 16), (x, w)),
            # K = 1000 ends in a tail, which the split's store cannot take.
            (heads(512, 64), (bf16(2048, 1000), bf16(1000, 768))),
            (biased, (x, w, bf16(768))),
        ):
            with self.subTest(rows=args[0].size(0), k=args[0].size(1)):
                dot, copy = helion_sources(fn, *args)
                self.assertIn("out0[tile_y, tile_x]", dot)
                self.assertNotIn("torch.addmm(", copy)
        sources = helion_sources(projections, y, w, bf16(768, 768), bf16(768, 768))
        for source in sources:
            self.assertFalse("torch.addmm(" in source and " % " in source)

        # SIMT stores each element at any address. A plain matrix has no
        # runs to check, not even in a batch of 2**29 elements.
        (dot,) = helion_sources(heads(77, 64), y.float(), w.float())
        self.assertIn("% 77", dot)
        q, k = bf16(32, 4096, 128), bf16(32, 128, 4096)
        self.assertEqual(len(helion_sources(lambda q, k: q @ k * 0.5, q, k)), 1)

        # The heads of a batched product merge the same way.
        q, v = bf16(32, 256, 64), bf16(32, 256, 64)
        *_, dot = helion_sources(merge, q, q.mT, v)
        self.assertIn("torch.baddbmm(", dot)
        self.assertIn(" % 4", dot)
        v = bf16(32, 256, 16)
        *_, dot, copy = helion_sources(merge, q, q.mT, v)
        self.assertIn("out0[tile_z, tile_y, tile_x]", dot)
        self.assertNotIn("torch.baddbmm(", copy)

    @skipUnlessBackends(["cute"])
    def test_transposed_epilogue_has_another_input(self):
        a = cuda_tensor(16384, 3072, dtype=torch.bfloat16)
        b = cuda_tensor(768, 3072, dtype=torch.bfloat16)
        v = cuda_tensor(768, dtype=torch.bfloat16)
        r = cuda_tensor(16384, 768, dtype=torch.bfloat16)

        def fn(a, b, v, r):
            h = (a @ b).mT + v[:, None] + r.mT
            return h.mT, h.float().square().mean(0)

        dot, row = helion_sources(fn, a, b.mT, v, r)
        self.assertIn("hl.tile([768, 16384])", dot)
        self.assertIn("in_out0[tile_x, :]", row)


class TestMatmulPlan(TestCase):
    @skipUnlessBackends(["cute"])
    def test_shared_loop_tile(self):
        def plan(
            m,
            n,
            k,
            *destinations,
            rhs=False,
            combined=(),
            layouts=(),
            pad=0,
            plain=True,
        ):
            rows, cols = (m + pad, k + pad) if rhs else (k + pad, n + pad)
            return inductor_plan.matmul_plan(
                MatmulFacts(
                    torch.bfloat16,
                    torch.bfloat16,
                    False,
                    10,
                    148,
                    m=m,
                    n=n,
                    k=k,
                    products_per_loop=(len(destinations),),
                    shared_rhs=rhs,
                    combined_rows=combined,
                    output_strides=destinations,
                    plain_products=plain,
                    member_strides=tuple(
                        (1, rows) if col else (cols, 1) for col in layouts
                    ),
                )
            )

        def dense(p):
            self.assertEqual(p.tile.loop_tile, (p.tile.bm, p.tile.bn))

        row = ((512, 1, 2),)
        # x.T @ a, x.T @ b read rows of M and N even on a short K tail.
        dense(plan(2048, 512, 43, row, row, layouts=(False, False)))
        # The tile narrows to a short extent, so 64 rows or 64 columns are
        # whole tiles as well. CTA pairs clip 616 rows, if K fills a tile.
        for m, n, k in ((64, 64, 48), (64, 512, 48), (2048, 64, 48), (616, 768, 768)):
            dense(plan(m, n, k, row, row, layouts=(True, True)))
        # Register MMA runs a partial tile of a short K, and a small grid.
        for m, n, k in ((192, 64, 48), (64, 96, 48), (300, 256, 256)):
            p = plan(m, n, k, row, row, layouts=(True, True))
            self.assertNotEqual(p.tile.loop_tile, (p.tile.bm, p.tile.bn))
        # A permutation writes a non-matrix index. A duplicate destination
        # instead leaves the warp DAG on an edge, and the tensor-memory DAG
        # on whole tiles.
        self.assertIsNone(plan(127, 512, 256, row, ((0, 0, 2),)).tile.loop_tile)
        duplicate = row * 2
        edge = plan(127, 512, 256, row, duplicate)
        self.assertEqual(edge.tile.loop_tile, (16, 8))
        self.assertEqual(plan(128, 512, 256, row, duplicate).tile.loop_tile, (128, 128))
        self.assertEqual(plan(192, 96, 1024, row, duplicate).tile.loop_tile, (64, 32))
        # The stacked members pipeline cannot mix A @ B with A @ C.T,
        # and a third N-major weight needs whole single-CTA tiles.
        for layouts in ((True, False), (False, False, False)):
            p = plan(127, 512, 256, *(row,) * len(layouts), layouts=layouts)
            self.assertEqual(p.tile.loop_tile, edge.tile.loop_tile)
        dense(plan(1151, 512, 256, row, row, row, layouts=(True,) * 3))
        # Only the pair can use dual-B. Its one combined store must have
        # aligned rows even when the shared input is on the right.
        dense(plan(512, 127, 256, (), (), rhs=True, combined=(1024,)))
        for pitches in ((1026,), (1024, 1024)):
            p = plan(512, 127, 256, (), (), rhs=True, combined=pitches)
            self.assertEqual(p.tile.loop_tile, edge.tile.loop_tile)
        p = plan(127, 512, 256, (), (), (), combined=(1024,))
        self.assertEqual(p.tile.loop_tile, edge.tile.loop_tile)

        self.assertIsNone(plan(128, 512, 256, (), (), combined=(0,)).tile.loop_tile)
        # A pointwise store keeps the original grid. The tensor-memory
        # DAG can tile 128 rows by 80 columns, but not the transpose.
        self.assertEqual(
            plan(128, 80, 256, (), (), rhs=True, combined=(256, 256)).tile.loop_tile,
            (128, 16),
        )
        p = plan(96, 512, 256, (), (), rhs=True, combined=(192, 192))
        self.assertEqual(p.tile.loop_tile, edge.tile.loop_tile)
        self.assertEqual(
            plan(96, 512, 256, row, row, rhs=True, plain=False).tile.loop_tile,
            edge.tile.loop_tile,
        )

        # The swapped fragment has its rows on the original N axis.
        column = ((1, 512, 2),)
        p = plan(512, 127, 256, column, column, rhs=True, layouts=(False, True))
        self.assertEqual(p.tile.loop_tile, (8, 16))

        # The warp DAG masks pairs or single elements of a partial tile, so an
        # output fits whatever its pitch is. Packets of 16 bytes stage the
        # inputs. They may cross the end of a row or column, but not of K.
        for pitch in (4, 8):
            out = ((1, pitch, 2),)
            p = plan(4, 512, 1024, out, out, rhs=True)
            self.assertEqual(p.tile.loop_tile, (16, 8))
        padded, whole = ((40, 1, 2),), ((36, 1, 2),)
        for layouts, expected in (((False, False), (16, 8)), ((True, True), None)):
            p = plan(300, 36, 36, padded, whole, layouts=layouts, pad=4)
            self.assertEqual(p.tile.loop_tile, expected)

    @skipUnlessBackends(["cute"])
    def test_shared_loop_layouts(self):
        def permuted(x, a, b):
            y = (x @ a).view(x.size(0), -1, 32)
            return y.transpose(0, 1).contiguous(), x @ b

        def duplicated(x, a, b):
            y, z = x @ a, x @ b
            return y, z, z.relu()

        def mixed(x, a, b):
            return x @ a, x @ b.T

        # A product keeps its own kernel if its tile can store the
        # permutation. For 127 rows none can, and a copy follows the pair.
        # A duplicate store permits warp MMA. Wider projections favor
        # separate dense products.
        for fn, m, k, count in (
            (permuted, 128, 256, 1),
            (permuted, 127, 256, 2),
            (duplicated, 127, 256, 2),
            (duplicated, 1025, 2048, 1),
            (mixed, 2049, 8192, 1),
        ):
            with self.subTest(fn=fn, m=m, k=k):
                x = cuda_tensor(m, k, dtype=torch.bfloat16)
                a, b = (cuda_tensor(k, k, dtype=torch.bfloat16) for _ in range(2))
                sources = helion_sources(fn, x, a, b, shape_padding=False)
                self.assertEqual(max(s.count("torch.addmm(") for s in sources), count)

        def transposed(x, g, u):
            return x.T @ g.T, x.T @ u.T

        x = cuda_tensor(43, 2048, dtype=torch.bfloat16)
        g, u = (cuda_tensor(512, 43, dtype=torch.bfloat16) for _ in range(2))
        sources = helion_sources(
            transposed, x, g, u, shape_padding=False, loop_ordering_after_fusion=False
        )
        self.assertEqual(max(s.count("torch.addmm(") for s in sources), 1)

    def test_matmul_tile_geometry(self):
        def plan(m, n, k, batch=1, major=10, aux_offset=0):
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
                    aux_offset=aux_offset,
                )
            ).tile

        tile = plan(1008, 1024, 528, 7)
        self.assertIsNotNone(tile)
        self.assertEqual((tile.programs, tile.waves), (112, 2))
        self.assertTrue(plan(1008, 1024, 2048).aux_load)
        self.assertTrue(tile.aux_load)
        self.assertFalse(plan(1008, 1024, 2048).aux_epilogue)
        self.assertTrue(plan(1024, 1024, 2048).aux_epilogue)
        self.assertTrue(plan(1024, 1024, 112).aux_epilogue)
        self.assertFalse(plan(1024, 1024, 2048, aux_offset=1).aux_epilogue)
        self.assertTrue(plan(1024, 1032, 2048).aux_load)
        self.assertFalse(plan(1024, 1021, 2048).aux_load)
        self.assertFalse(plan(1024, 1024, 2048, aux_offset=1).aux_load)
        self.assertTrue(plan(1152, 1024, 528).aux_load)
        # A full N cluster shares the A transform. The last pair
        # of an incomplete cluster can only share within that pair.
        for m, n, k, batch, columns, ctas in (
            (8192, 1024, 4096, 1, 1024, 4),
            (8192, 768, 4096, 1, 512, 2),
            (8192, 1024, 4112, 1, 256, 2),
            (8192, 1024, 4096, 2, 256, 2),
        ):
            operand = plan(m, n, k, batch)
            self.assertEqual((operand.a_columns, operand.a_ctas), (columns, ctas))
            self.assertEqual((operand.bm, operand.bn, operand.ctas), (256, 256, 2))
        # The transformed M can use the narrower N side of a swapped
        # dot. A short dimension pads to a supported tile.
        for m, width in ((1, 8), (11, 16), (24, 32)):
            narrow = plan(m, 4096, 4096)
            self.assertEqual(narrow.a_rows, width)
            self.assertEqual(narrow.bm, 128)
        self.assertIsNone(plan(1024, 1024, 1))
        self.assertIsNone(plan(1024, 1024, 512, major=9))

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

    @skipUnlessBackends(["cute"])
    def test_batched_vector_product_keeps_its_rows(self):
        # One query and 196 keys of 48 batches, stored as [sequence,
        # batch * width]. The columns of k are farther apart than its batches.
        def batched(x):
            return x.view(-1, 48, 64).transpose(0, 1)

        def row(q, k, r):
            return torch.bmm(batched(q), batched(k).mT).relu()

        def column(q, k, r):
            return torch.bmm(batched(k), batched(q).mT).relu()

        def biased(q, k, r):
            return torch.baddbmm(r, batched(q), batched(k).mT).relu()

        def scaled(q, k, r):
            # Attention often scales its scores this way, ignoring r.
            h = torch.baddbmm(r, batched(q), batched(k).mT, beta=0, alpha=0.125)
            return h.relu()

        def wide(q, k, r):
            h = torch.bmm(batched(q), batched(k).mT, out_dtype=torch.float32)
            return h.relu()

        def decode(q, k, r):
            return (q.view(4, 12, 1, 64) @ k.view(4, 12, 196, 64).mT).relu()

        def scalar(q, k, r):
            return torch.bmm(batched(q), batched(q).mT).relu()

        for dtype in (torch.bfloat16, torch.float32):
            q, k = [cuda_tensor(n, 48 * 64, dtype=dtype) for n in (1, 196)]
            r = cuda_tensor(48, 1, 196, dtype=dtype)
            cases = [row, column, biased, scaled, decode, scalar]
            for fn in cases if dtype == torch.float32 else [*cases, wide]:
                with self.subTest(fn=fn.__name__, dtype=dtype):
                    (source,) = helion_sources(fn, q, k, r, shape_padding=False)
                    self.assertIn("torch.sum(", source)

        def product(q, k):
            return torch.bmm(batched(q), batched(k).mT)

        # A returned product keeps the strides of eager.
        code = helion_output_code(product, q, k)
        self.assertIn("(48, 1, 196), (196, 196, 1)", code)
        code = helion_output_code(lambda q, k: product(q, k).transpose(0, 1), q, k)
        self.assertIn("(1, 48, 196), (196, 196, 1)", code)
        # The softmax of an internal one reads whole rows in one kernel.
        product, softmax = helion_sources(
            lambda q, k: product(q, k).softmax(-1), q, k, shape_padding=False
        )
        self.assertIn("torch.sum(", product)
        self.assertIn("[tile_x, :]", softmax)

    @skipUnlessBackends(["cute"])
    def test_attention_with_one_query(self):
        # The pooling head of a vision encoder. Returning the weights
        # takes the softmax out of scaled_dot_product_attention.
        def pool(probe, x, w, b, out, bias):
            return F.multi_head_attention_forward(
                probe,
                x,
                x,
                768,
                12,
                w,
                b,
                None,
                None,
                False,
                0.0,
                out,
                bias,
                training=False,
                need_weights=True,
            )

        sizes = ((1, 4, 768), (196, 4, 768), (2304, 768), (2304,), (768, 768), (768,))
        args = [cuda_tensor(*size, dtype=torch.bfloat16) for size in sizes]
        sources = helion_sources(pool, *args, shape_padding=False)
        # The product of the query and the keys also scales the query.
        self.assertTrue(any("in hl.tile([4, 12, 196]):" in s for s in sources))

    def test_matmul_rates_separate_tf32(self):
        # Even when a float32 dot uses TF32 tensor cores, add and tanh
        # in its epilogue still issue on the scalar pipelines.
        name = "NVIDIA GB300"
        simd = datasheet_tops(torch.float32, is_tf32=False, device_name=name)
        tf32 = datasheet_tops(torch.float32, is_tf32=True, device_name=name)
        assert simd and tf32 and simd < tf32
        dot = {"ieee": simd, "tf32": tf32}
        # The first setting that a process compiles with must not
        # leave its dot rate to the programs of the other one.
        for order in (("ieee", "tf32"), ("tf32", "ieee")):
            fresh = functools.cache(utils._get_device_tflops.__wrapped__)
            with (
                patch.object(utils, "_get_device_info_key", return_value=name),
                patch.object(utils, "get_device_dram_gbps", return_value=8000),
                patch.object(utils, "_get_device_tflops", fresh),
                patch.object(torch.cuda, "is_available", return_value=True),
            ):
                for precision in order:
                    with (
                        self.subTest(order=order, precision=precision),
                        patch.object(
                            torch.backends.cuda, "matmul", fp32_precision=precision
                        ),
                    ):
                        rates = matmul_rates(torch.float32, torch.device("cuda:0"))
                        assert rates is not None
                        self.assertEqual(rates.scalar, simd * 1e12 / 2)
                        self.assertEqual(rates.mma, dot[precision] * 1e12 / 2)

    def test_matmul_rates_without_datasheet(self):
        pytest.importorskip("triton")
        # Triton prices a GPU that PyTorch's table lacks, such as GB200.
        # The scalar work after a BF16 dot must not take the TF32 rate.
        device = torch.device("cuda:0")
        props = SimpleNamespace(clock_rate=1_500_000)
        for order in (("ieee", "tf32"), ("tf32", "ieee")):
            fresh = functools.cache(utils._get_device_tflops.__wrapped__)
            with (
                patch.object(utils, "_get_device_info_key", return_value="Unlisted"),
                patch.object(utils, "get_device_dram_gbps", return_value=8000),
                patch.object(utils, "_get_device_tflops", fresh),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "device") as select,
                patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)),
                patch.object(torch.cuda, "get_device_properties", return_value=props),
                patch("triton.testing.get_max_simd_tflops", return_value=80) as simd,
                patch("triton.testing.get_max_tensorcore_tflops", return_value=640),
            ):
                for precision in order:
                    for dtype in (torch.float32, torch.bfloat16):
                        scalar_dot = dtype == torch.float32 and precision == "ieee"
                        with (
                            self.subTest(order=order, precision=precision, dtype=dtype),
                            patch.object(
                                torch.backends.cuda, "matmul", fp32_precision=precision
                            ),
                        ):
                            rates = matmul_rates(dtype, device)
                            assert rates is not None
                            self.assertEqual(rates.scalar, 40e12)
                            self.assertEqual(rates.mma, 40e12 if scalar_dot else 320e12)
                select.assert_called_with(device)
                simd.assert_called_with(torch.float32, props.clock_rate)

    def test_rates_leave_no_device_list_behind(self):
        # A kernel bound without a GPU asks for them as well. An empty list
        # would stay for the next torch.compile of a fake cuda:0 tensor.
        cached = device_interface.caching_worker_device_properties
        with (
            patch.dict(cached, clear=True),
            patch.object(torch.cuda, "is_available", return_value=False),
        ):
            self.assertIsNone(matmul_rates(torch.bfloat16, torch.device("cuda:0")))
            self.assertEqual(cached, {})

    def test_skinny_k_major_orientation(self):
        def transposes(n, k, sms=152, pitch=None, offset=0):
            return inductor_plan.matmul_plan(
                MatmulFacts(
                    torch.bfloat16,
                    torch.bfloat16,
                    False,
                    10,
                    sms,
                    m=49,
                    n=n,
                    k=k,
                    a_strides=(k, 1),
                    b_strides=(1, pitch or k),
                    b_offset=offset,
                )
            ).transpose

        # The leading dimension of the weight and the available SMs
        # matter even at fixed M, N and K.
        self.assertTrue(transposes(4032, 4096))
        self.assertFalse(transposes(4032, 4096, sms=96))
        self.assertFalse(transposes(4032, 4096, pitch=4104))
        self.assertFalse(transposes(4032, 4096, offset=8))
        self.assertTrue(transposes(4032, 4096, offset=16))
        self.assertFalse(transposes(6528, 14648))
        # A separate pair model can still favor the transpose.
        self.assertFalse(transposes(8192, 14648))
        self.assertTrue(transposes(8192, 4096))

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
        # Only a gap between physical rows is row padding. A gap
        # between batches or between adjacent elements is not.
        self.assertEqual(memory_order(72 * r + c, [r, c], ranges, padded=True), [r, c])
        for index in (200704 * y + c + 64 * r, 200704 * y + 2 * c + 128 * r):
            self.assertIsNone(memory_order(index, [y, c, r], ranges, padded=True))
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
