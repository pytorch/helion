from __future__ import annotations

import ast
import contextlib
import functools
import gc
import importlib
import importlib.util
import inspect
import math
import os
import pathlib
import pickle
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import TYPE_CHECKING
import unittest
from unittest.mock import patch

import pytest
import torch
from torch._dynamo.utils import counters
from torch._higher_order_ops.foreach_map import foreach_map
from torch._inductor import config
from torch._inductor import metrics
from torch._inductor.choices import InductorChoices
from torch._inductor.codecache import PyCodeCache
from torch._inductor.codegen import common
from torch._inductor.test_case import TestCase
from torch._inductor.test_operators import realize
from torch._inductor.utils import fresh_cache
from torch._inductor.utils import needs_fallback_due_to_atomic_add_limitations
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V
import torch.nn.functional as F
from torch.testing._internal.common_utils import instantiate_parametrized_tests
from torch.testing._internal.common_utils import parametrize
from torch.testing._internal.common_utils import subtest
import torch.utils._pytree as pytree

from helion._compat import requires_torch_version
from helion._testing import DEVICE
from helion._testing import _has_cute_dsl
from helion._testing import code_and_output
from helion._testing import in_ref_eager_mode
from helion._testing import onlyBackends
from helion._testing import skipIfFbTriton
from helion._testing import skipIfFn
from helion._testing import skipIfLowVRAM
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessPackageMetadata
from helion._testing.inductor_cpu import restored_triton_libdevice
from helion._testing.inductor_cpu import stock_inductor_fusion
from helion.runtime.settings import _get_backend

if not requires_torch_version("2.16"):
    # helion.inductor uses the Inductor of torch 2.16, e.g. config.strict_reduction.
    pytest.skip("helion.inductor needs torch 2.16", allow_module_level=True)

# After the check: torch 2.13 and 2.14 do not have it.
from torch._inductor.choices import register_inductor_choices
from torch._inductor.choices import registered_inductor_choices
from torch._inductor.choices import unregister_inductor_choices
from torch._inductor.lowering import user_lowerings
from torch._inductor.runtime.hints import DeviceProperties

import helion
from helion import exc
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.cute.inductor_plan import transposed_product_wins
from helion._compiler.cute.tcgen05.search_plan import tcgen05_copies_n_major_b
from helion._compiler.cute.tcgen05.search_plan import (
    tcgen05_transposes_epilogue_bound_product,
)
from helion._compiler.cute.tcgen05.search_plan import (
    tcgen05_transposes_misaligned_a_rows,
)
from helion._compiler.cute.tcgen05.search_plan import (
    tcgen05_transposes_misaligned_b_rows,
)
from helion._compiler.cute.tcgen05.search_plan import (
    tcgen05_transposes_misaligned_batched_output,
)
from helion._compiler.cute.tcgen05.search_plan import tcgen05_transposes_n_edge_b_rows
from helion._compiler.cute.tcgen05.search_plan import (
    tcgen05_transposes_skinny_batched_product,
)
from helion._compiler.cute.tcgen05.search_plan import tcgen05_transposes_skinny_product
from helion._compiler.cute.tcgen05.search_plan import (
    tcgen05_transposes_wide_tf32_product,
)
from helion.autotuner.base_cache import AutotuneCacheBase
from helion.autotuner.benchmark_prelude import PreludeSearchFailed
from helion.autotuner.benchmark_prelude import active_prelude
from helion.autotuner.benchmark_prelude import followed_in_sequence
from helion.autotuner.benchmark_prelude import is_followed_in_sequence
from helion.autotuner.config_spec import ConfigSpec
import helion.inductor
from helion.inductor import choices as choices_module
from helion.inductor import config as helion_config
from helion.inductor import dynamo as helion_dynamo
from helion.inductor import fusion_plan
from helion.inductor import kernel_sequence
from helion.inductor import tuner
from helion.inductor.choices import _UNFUSED_REINDEX
from helion.inductor.choices import HelionChoices
from helion.inductor.codegen import kernel as kernel_codegen
from helion.inductor.codegen import scheduling as scheduling_module
from helion.inductor.codegen.kernel import exact_cast
from helion.inductor.codegen.kernel import partials_sum_source
from helion.inductor.codegen.kernel import stock_persistent_variant
from helion.inductor.codegen.scheduling import sum_partials
from helion.inductor.lowering import bucketize as bucketize_lowering
from helion.inductor.lowering import softmax_division
from helion.inductor.lowering.mm import register_mm
from helion.inductor.support import MIX_ORDER_FINISHES
from helion.inductor.support import MIX_ORDER_REDUCTION
from helion.inductor.support import mix_order_split
import helion.language as hl
from helion.runtime.kernel import BoundKernel
from helion.runtime.kernel import Kernel
from helion.runtime.structural_policy import StructuralPolicyError

if TYPE_CHECKING:
    from collections.abc import Iterator

SOURCE_RE = re.compile(r'helion_\w+_source = """\\\n(.*?)"""', re.DOTALL)
DOT_RE = re.compile(r"torch\.(?:addmm|baddbmm|mm|bmm)\(")


@pytest.fixture(autouse=True)
def _stock_inductor_fusion() -> Iterator[None]:
    # The tests expect Inductor's fusion at its open-source defaults, which
    # fbcode's builds of PyTorch change (stock_inductor_fusion()).
    with stock_inductor_fusion():
        yield


# Inductor's split of a reduction scales with the GPU's SMs. Tests whose
# expected kernels were measured on a GB300, an H100 and an A10G (80 SMs and
# up) take other splits on smaller GPUs and partitions, such as the 16 SMs of
# an H100's MIG slice.
needs_80_sms = skipIfFn(
    lambda: torch.cuda.get_device_properties(DEVICE).multi_processor_count < 80,
    "the expected splits are those of a GPU of 80 SMs or more",
)


# Inductor lowers matmuls natively for a backend through
# InductorChoices.use_native_matmul (pytorch/pytorch#204025).
needs_native_matmul = unittest.skipUnless(
    "use_native_matmul" in vars(InductorChoices),
    "torch without InductorChoices.use_native_matmul",
)


def transposes(m: int, n: int, k: int, *, b_n_major: bool = False) -> bool:
    """Whether helion.inductor's pair-tile rule transposes a 16-bit m x n x k RC (RR)
    product on this GPU."""
    return transposed_product_wins(m, n, k, torch.device(DEVICE), b_n_major=b_n_major)


def skinny_transposes(m: int, n: int, k: int, *, b_n_major: bool) -> bool:
    """Whether tcgen05_transposes_skinny_product() transposes a skinny product on this
    GPU."""
    props = DeviceProperties.create(torch.device(DEVICE))
    return props.major == 10 and tcgen05_transposes_skinny_product(
        m,
        n,
        k,
        torch.bfloat16,
        a_strides=(k, 1),
        b_strides=(n, 1) if b_n_major else (1, k),
        num_sms=props.multi_processor_count,
    )


def misaligned_transposes(m: int, n: int, k: int) -> bool:
    """Whether tcgen05_transposes_misaligned_b_rows() transposes an RR product on this
    GPU."""
    props = DeviceProperties.create(torch.device(DEVICE))
    return props.major == 10 and tcgen05_transposes_misaligned_b_rows(
        m,
        n,
        k,
        torch.bfloat16,
        a_strides=(k, 1),
        b_strides=(n, 1),
        num_sms=props.multi_processor_count,
    )


def n_edge_transposes(m: int, n: int, k: int) -> bool:
    """Whether tcgen05_transposes_n_edge_b_rows() transposes an RR product on this GPU."""
    props = DeviceProperties.create(torch.device(DEVICE))
    return props.major == 10 and tcgen05_transposes_n_edge_b_rows(
        m,
        n,
        k,
        torch.bfloat16,
        a_strides=(k, 1),
        b_strides=(n, 1),
        num_sms=props.multi_processor_count,
    )


def misaligned_a_transposes(m: int, n: int, k: int) -> bool:
    """Whether tcgen05_transposes_misaligned_a_rows() transposes an RR product on this
    GPU."""
    props = DeviceProperties.create(torch.device(DEVICE))
    return props.major == 10 and tcgen05_transposes_misaligned_a_rows(
        m,
        n,
        k,
        torch.bfloat16,
        a_strides=(k, 1),
        b_strides=(n, 1),
        num_sms=props.multi_processor_count,
    )


def skinny_batched_transposes(batch: int, m: int, n: int, k: int) -> bool:
    """Whether tcgen05_transposes_skinny_batched_product() transposes an M-major a's
    bmm on this GPU."""
    props = DeviceProperties.create(torch.device(DEVICE))
    return props.major == 10 and tcgen05_transposes_skinny_batched_product(
        batch,
        m,
        n,
        k,
        torch.bfloat16,
        a_strides=(m * k, 1, m),
        b_strides=(k * n, n, 1),
        num_sms=props.multi_processor_count,
    )


def epilogue_bound_transposes(m: int, n: int, k: int) -> bool:
    """Whether tcgen05_transposes_epilogue_bound_product() transposes an RC product on
    this GPU."""
    props = DeviceProperties.create(torch.device(DEVICE))
    return props.major == 10 and tcgen05_transposes_epilogue_bound_product(
        m,
        n,
        k,
        torch.bfloat16,
        a_strides=(k, 1),
        b_strides=(1, k),
        num_sms=props.multi_processor_count,
    )


def misaligned_bmm_transposes(batch: int, m: int, n: int, k: int) -> bool:
    """Whether tcgen05_transposes_misaligned_batched_output() transposes an RC bmm on
    this GPU."""
    props = DeviceProperties.create(torch.device(DEVICE))
    return props.major == 10 and tcgen05_transposes_misaligned_batched_output(
        batch,
        m,
        n,
        k,
        torch.bfloat16,
        a_strides=(k, 1),
        b_strides=(1, k),
        num_sms=props.multi_processor_count,
    )


def wide_tf32_transposes(m: int, n: int, k: int) -> bool:
    """Whether tcgen05_transposes_wide_tf32_product() transposes a tf32 RC product on
    this GPU."""
    props = DeviceProperties.create(torch.device(DEVICE))
    return props.major == 10 and tcgen05_transposes_wide_tf32_product(
        m,
        n,
        k,
        torch.float32,
        a_strides=(k, 1),
        b_strides=(1, k),
        num_sms=props.multi_processor_count,
    )


def copies_b(m: int, n: int, k: int) -> bool:
    """Whether tcgen05_copies_n_major_b() copies an RR product's b K-major on this GPU."""
    props = DeviceProperties.create(torch.device(DEVICE))
    return props.major == 10 and tcgen05_copies_n_major_b(
        m,
        n,
        k,
        torch.bfloat16,
        a_strides=(k, 1),
        b_strides=(n, 1),
        num_sms=props.multi_processor_count,
    )


# The transposed copy of a pad: one load, one store, nothing computed.
TRANSPOSED_COPY = re.compile(r"tmp0 = in0\[tile_y, tile_x\][^\n]*\n\s+out0\[")


def glu_backward_cat(a0, a1, a2, dtype=torch.bfloat16):
    """A GLU backward's output as better-benchmark's sum_9680481803dd stores
    it, the cat of two halves of a0's channels computed from three inputs,
    stored in `dtype`, and its sum over N and W."""
    c = a0.size(1)
    add = (a0 + a1).float()
    sig = torch.sigmoid(a2[:, c:].float())
    m2 = (1.0 - sig) * sig * a2[:, :c].float() * add
    y = torch.cat([sig * add, m2], 1).to(dtype)
    return y, y.sum([0, 2]).float()


def randn(*shape, dtype=torch.bfloat16):
    return torch.randn(shape, device=DEVICE, dtype=dtype)


# For the tests of a loop over tile_r, its accumulators and their combine across
# blocks: by default a reduction is one block, a persistent reduction, at any
# length, and those that loop as Triton's do (choices.LOOPED_REDUCTIONS) up to
# Triton's 1024 elements of an inner reduction or 64 of another
# (HelionChoices.should_use_persistent_reduction()).
looped = config.patch({"triton.persistent_reductions": False})


def conv_inplace(x, w):
    """A conv's output that its kernel adds 1 to and stores again, an in-place
    buffer (buf1 takes over the conv's buf0), and its rdims' mean square."""
    y = torch.nn.functional.conv2d(x, w, padding=1) + 1.0
    return y, y.pow(2).mean(-1)


# The kernel helion.inductor writes for a conv's output y [8, 16, 32, 513],
# updated in place with y[:, :, :8] * 2, and the amax of each rdim of it
# (TestPersistentLoad.test_masked_load_of_an_in_place_buffer_reads_its_parameter,
# rendered on CPU): the masked load reads y through the in-place parameter.
IN_PLACE_MASKED_UPDATE_KERNEL = """\
import torch
import helion
import helion.language as hl

@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def kernel(in_out0: torch.Tensor, out0: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile([128, 32]):
        tmp9 = in_out0[tile_y, tile_x, :].to(torch.float32)
        tmp0 = (tile_x.index).to(torch.int64)
        tmp1 = hl.full([], 8, dtype=torch.int64)
        tmp2 = tmp0 < tmp1
        tmp3 = hl.load(in_out0, [tile_y, tile_x, slice(None)], extra_mask=tmp2.reshape([tile_x, 1])).to(torch.float32)
        tmp4 = 2.0
        tmp5 = tmp3 * tmp4
        tmp6 = 0.0
        tmp7 = tmp2.reshape([tile_x, 1])
        tmp8 = torch.where(tmp7, tmp5, tmp6)
        tmp10 = torch.where(tmp7, tmp8, tmp9)
        in_out0[tile_y, tile_x, :] = tmp10.to(torch.bfloat16)
        tmp11 = torch.amax(tmp10, -1)
        out0[tile_y, tile_x] = tmp11
"""


def pin_blocks(r_block: int, **short_split):
    """A patch of helion.kernel that pins each kernel's blocks: 1 for its outer
    tiles and r_block for the tile of each inner loop (tile_r, or a mix-order
    kernel's tile_x). A split's first kernel tiles its x and
    chunks of R,
        for tile_y, tile_x in hl.tile([8, 64]):
    its second kernel x alone. Blocks that a kernel registers are 1, too. `short_split`
    pins more options of a mix-order kernel whose last split is shorter."""
    kernel = helion.kernel

    def pinned(fn=None, **kwargs):
        if fn is None:  # @helion.kernel(backend=..., ...)
            return functools.partial(pinned, **kwargs)
        source = inspect.getsource(fn)
        loops = re.findall(r"for (.*) in hl\.tile\((?!.*block_size=)", source)
        ones = source.count("hl.register_block_size(")
        if not ones:
            ones = loops.pop(0).count(",") + 1
        blocks = [1] * ones + [r_block] * len(loops)
        more = short_split if "tile_y.id" in source else {}
        config = helion.Config(block_sizes=blocks, **more)
        return kernel(fn, config=config, **kwargs)

    return patch("helion.kernel", pinned)


@contextlib.contextmanager
def pin_config(**values):
    """Pin every kernel written inside to helion.Config(**values), and give the
    list of the kernels it was used for."""
    kernel, pinned = helion.kernel, []

    def with_config(fn=None, **kwargs):
        if fn is None:  # @helion.kernel(backend=..., ...)
            return functools.partial(with_config, **kwargs)
        pinned.append(fn)
        return kernel(fn, config=helion.Config(**values), **kwargs)

    with patch("helion.kernel", with_config):
        yield pinned


def split_as_on_gb300():
    """A patch of the device properties that Inductor's split of a reduction
    reads (Reduction.num_splits(), InductorChoices.reduction_split_factor()):
    a GB300's SM count and major, so that a test of what
    HelionChoices.reduction_split_factor() decides where Inductor would not
    split sees the same split on any GPU. Over fewer outputs than twice the
    SM count, Inductor splits an inner rdim of more than 8192 values below
    sm_100, and of more than 32768 (40960 over as many outputs as SMs) from
    sm_100 on: an H100 splits the BatchNorms over 12544 values that a B200 or
    a GB300 leaves whole."""
    device_properties = DeviceProperties.create

    def create(cls, device):
        props = device_properties(device)
        return props._replace(multi_processor_count=152, major=10)

    return patch.object(DeviceProperties, "create", classmethod(create))


# The load of x in test_masked_view: through its own view, tiled as the output.
MASKED_VIEW_LOAD = r"hl\.load\(in0, \[tile_y, tile_x\], extra_mask=tmp\d+\)"


class PersistentChoices(InductorChoices):
    """Choices that make every reduction persistent."""

    @staticmethod
    def should_use_persistent_reduction(features, cooperative_reduction):
        return True


class StockPersistentChoices(InductorChoices):
    """Choices that make stock Inductor compile the persistent kernel it
    benchmarks against its loop under config.triton.multi_kernel
    (stock_persistent_variant()), and only that one."""

    @staticmethod
    def should_use_persistent_reduction(features, cooperative_reduction):
        return stock_persistent_variant(features, cooperative_reduction)


@helion.kernel(backend="triton", autotune_effort="none", static_shapes=True)
def _checked_ids(x: torch.Tensor, limit: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        torch._assert_async(torch.all(x[tile] < limit), "id out of range")
        out[tile] = x[tile] + 1
    return out


@helion.kernel(autotune_effort="none", static_shapes=True, torch_compile_fusion=True)
def add_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(autotune_effort="none", static_shapes=True)
def scale_kernel(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] * 0.1
    return out


class InductorBackendTestCase(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # torch.compile(backend="helion") finds the name through helion's
        # torch_dynamo_backends entry point (pyproject.toml), which its sources
        # on the path without its package metadata do not have.
        if "helion" not in torch._dynamo.list_backends():
            torch._dynamo.register_backend(
                helion.inductor.dynamo_backend, name="helion"
            )

    def setUp(self):
        super().setUp()
        settings = {
            "native_matmul": True,
            "autotune_effort": "none",
            # The lane's backend, which onlyBackends reads from HELION_BACKEND
            # as @helion.kernel does (Triton when unset), where helion.inductor's
            # own default is CuTe.
            "backend": "cute" if _get_backend() == "cute" else "triton",
        }
        self.enterContext(helion_config.patch(settings))

    @staticmethod
    def torch_compile(fn, **kwargs):
        """torch.compile(fn, backend="helion"), with assert_indirect_indexing
        as Inductor's config has it around this call. backend="helion" turns it
        off (DEFAULT_OPTIONS), and options win over the config, so without it a
        test's a[i] @ b would compile with no bounds check of i where
        test_matmul_unsupported expects "Unsupported: check_bounds"."""
        options = {"assert_indirect_indexing": config.assert_indirect_indexing}
        return torch.compile(fn, backend="helion", options=options, **kwargs)

    def compile(
        self,
        fn,
        *args,
        expected=None,
        tol=None,
        atol=None,
        rtol=None,
        backend="triton",
        expect_helion=True,
    ):
        """Run compiled `fn`, check it against FP32 eager, and return the Helion
        kernel sources. Every kernel is Helion's: no Triton kernel."""
        if backend == "cute" and not _has_cute_dsl():
            self.skipTest("requires CuTeDSL")
        with (
            helion_config.patch(backend=backend),
            self.assertNoLogs("torch._inductor.scheduler", level="CRITICAL"),
        ):
            result, codes = run_and_get_code(
                self.torch_compile(fn, fullgraph=True), *args
            )
        if expected is None:
            low = (torch.float16, torch.bfloat16)
            expected = fn(*(a.float() if a.dtype in low else a for a in args))
            expected = pytree.tree_map(lambda e, r: e.to(r.dtype), expected, result)
        self.assertEqual(
            result,
            expected,
            atol=tol if atol is None else atol,
            rtol=tol if rtol is None else rtol,
        )
        self.result = result
        self.code = "\n".join(codes)
        self.assertNotIn("async_compile.triton(", self.code)
        sources = SOURCE_RE.findall(self.code)
        if expect_helion:
            self.assertTrue(sources)
            self.assertNotRegex(self.code, r"extern_kernels\.\w*mm\w*\(")
        return sources

    def stock_inductor(self, fn, *args):
        """`fn`'s output from stock Inductor (cuda_backend "triton"). It reseeds
        after, so that the next compile draws Inductor's seeds from the same
        state: a dropout mask can be compared with stock Inductor's."""
        torch._dynamo.reset()
        torch.manual_seed(0)
        with config.patch(cuda_backend="triton"):
            result = torch.compile(fn, fullgraph=True)(*args)
        torch._dynamo.reset()
        torch.manual_seed(0)
        return result

    def stock_persistent(self, fn, *args):
        """`fn`'s output from stock Inductor's persistent kernel where its
        multi_kernel bound has one (StockPersistentChoices), the kernel of
        stock's own numerics that a persistent Welford of helion.inductor
        computes as well (HelionKernel.welford())."""
        torch._dynamo.reset()
        with (
            # multi_kernel off: no looped kernel benchmarked beside it
            # (stock_persistent_variant() still asks its rule with it on).
            config.patch(
                {
                    "cuda_backend": "triton",
                    "fx_graph_cache": False,
                    "triton.multi_kernel": 0,
                }
            ),
            V.set_choices_handler(StockPersistentChoices()),
        ):
            result = torch.compile(fn, fullgraph=True)(*args)
        torch._dynamo.reset()
        return result

    def check_partials_sum(self, backend):
        """The Helion kernel that sums a mix-order reduction's partials over
        its splits (partials_sum_source(), HelionKernel.
        mix_order_partial_finishes()) matches torch.sum on a float32 [97, 512]
        workspace (splits % 8 == 1, testing the unrolled float64 tail) and a
        [12, 256] workspace (splits < 16 plain float64 fallback). Because each
        group of 8 splits is pre-summed in a balanced float32 tree and every
        tile_r reduction runs in float64, 1.0 followed by 4095 values of
        2**-30 (so each group sums to 2**-27 and each 2-group tile sums to
        2**-26, below half of 1.0's ulp 2**-23, which a float32 accumulator
        leaves at 1.0, ~32 ulp off) and 4096 values of 0.1 in one tile of 512
        groups (4096 splits) both sum to the float64 sum within an ulp. So do
        16389 splits of 32 columns by the graph that takes many splits of few
        columns (sum_partials()), whose reduction Inductor splits."""
        with helion_config.patch(backend=backend, autotune_effort="none"):
            source = partials_sum_source(97, 512)
            small_source = partials_sum_source(12, 256)
            long_source = partials_sum_source(4096, 512)
            two = partials_sum_source(97, 512, [torch.bfloat16, torch.float32], [])
        for src, shape in ((source, (97, 512)), (small_source, (12, 256))):
            kernel = PyCodeCache.load(src).kernel
            ws = torch.randn(shape, device=DEVICE)
            torch.testing.assert_close(kernel(ws), ws.sum(0), rtol=1e-5, atol=1e-4)
        # Both sums are 161 + 96 = 257. The first one is rounded to a bf16, 256.
        ws = torch.ones(2, 97, 512, device=DEVICE)
        ws[:, 0] = 161
        results = torch.full((2, 512), torch.nan, device=DEVICE)
        PyCodeCache.load(two).kernel(*ws, *results)
        self.assertEqual(results.unique(dim=1).tolist(), [[256.0], [257.0]])
        tiny = torch.full((4096, 512), 2.0**-30, device=DEVICE)
        tiny[0] = 1.0
        tenths = torch.full((4096, 512), 0.1, device=DEVICE)
        for values, block_sizes in ((tiny, [32, 2]), (tenths, [8, 512])):
            run = (
                PyCodeCache.load(long_source)
                .kernel.bind((values,))
                .compile_config(helion.Config(block_sizes=block_sizes))
            )
            expected = values.double().sum(0)
            torch.testing.assert_close(
                run(values).double(),
                expected,
                rtol=0,
                atol=float(torch.finfo(torch.float32).eps * expected.abs().max()),
            )
        table = torch.rand(2**14 + 5, 32, device=DEVICE)
        exact = table.double().sum(0)
        ulp = float(torch.finfo(torch.float32).eps * exact.abs().max())
        sources = self.compile(
            sum_partials,
            table,
            expected=exact.float(),
            atol=ulp,
            rtol=0,
            backend=backend,
        )
        self.assertGreater(len(sources), 1)

    def skip_searches(self):
        """Compile graphs as for a search, and run their kernels at the default configs."""
        header = kernel_codegen._kernel_header

        def unsearched(*args, **kwargs):
            return header(*args, **{**kwargs, "searches": False})

        self.enterContext(helion_config.patch(autotune_effort="quick"))
        self.enterContext(patch.object(kernel_codegen, "_kernel_header", unsearched))

    def check_split_partials(self, backend):
        """A mix-order kernel of so many splits of few columns that a graph of its
        own sums them (define_partials_graph()), called on two slices of the
        workspace, beside float64 sums. The second slice begins at byte 1114180, no
        multiple of 16. Every kernel runs at its default config."""

        def fn(x, w):
            y = x * w
            return y.sum(1), y.sum(0), (y * x).sum(0)

        options = {"triton.mix_order_reduction": True, "alignment_asserts_inputs": True}
        self.enterContext(config.patch(options))
        self.skip_searches()
        x = torch.rand(2**21 + 128, 17, device=DEVICE)
        w = torch.rand(17, device=DEVICE)
        exact = fn(x.double(), w.double())
        self.compile(
            fn,
            x,
            w,
            expected=tuple(total.float() for total in exact),
            atol=0,
            rtol=2e-6,
            backend=backend,
        )
        calls = re.findall(r" = partials_sum_16385_17_cuda\d+\(", self.code)
        self.assertEqual(len(calls), 2)

    def check_ends_of_sums(self, backend, *shape):
        """The launch that ends the sums over x of a loop (partial_reductions()):
        one that is rounded, one with keepdim that is rounded and widened, one that is cast
        to uint8, one that fp32 rounds between two integer types, and two that are parts of
        a cat. All values are integers, so that only the casts round."""

        def fn(x):
            y = x * x.sum(-1, keepdim=True)
            down = y.sum(0).bfloat16()
            there_and_back = (y * x).sum(0, keepdim=True).bfloat16().float()
            # Of negative sums, too
            last_bits = (x * 2).sum(0).to(torch.uint8)
            # A negative sum wraps around to 32 bits, and fp32 holds 24 of them.
            wrapped = (x * 5).sum(0).int().to(torch.uint32).long()
            parts = torch.cat((x.sum(0), (x * 3).sum(0)))
            return y, down, there_and_back, last_bits, wrapped.float().long(), parts

        self.skip_searches()
        x = torch.randint(-3, 4, shape, device=DEVICE).float()
        sources = self.compile(fn, x, expected=fn(x), atol=0, rtol=0, backend=backend)
        self.assertEqual(len(sources), 2)
        self.assertEqual(sources[1].count("] = acc"), 6)

    def check_implicit_values(self, backend):
        """A value that no cast of the program rounds keeps its fp32 value for
        the readers in its kernel, as where a stock kernel takes it from a
        register (its second pass over a row of 8192 reads it from memory)."""

        def threshold(x):
            y = x.sum((0, 2))
            return y, y >= 6

        # 35 values of 170/1024 and one of 186/1024 (all bf16 values) sum
        # exactly, in any order, to 5.9921875, which bf16 rounds to 6.0.
        x = torch.full((3, 16, 12), 170 / 1024, device=DEVICE, dtype=torch.bfloat16)
        x[0, :, 0] = 186 / 1024
        expected = torch.full_like(x[0, :, 0], 6), torch.zeros_like(x[0, :, 0]).bool()
        self.assertEqual(self.stock_inductor(threshold, x), expected)
        self.compile(threshold, x, expected=expected, tol=0, backend=backend)

        # The scale of the largest value, 7.015625, keeps the product of that
        # value within 448. Of the stored 7, it would be 64 and give 449.
        def scale(x, y):
            z = x + y
            m = z.abs().amax(-1, keepdim=True)
            s = (448.0 / m.float()).log2().floor().exp2()
            return z, z.float() * s

        for r in (128, 8192):
            x = torch.full((64, r), 7.0, device=DEVICE, dtype=torch.bfloat16)
            expected = x, torch.full_like(x, 224.5, dtype=torch.float32)
            y = torch.full_like(x, 1 / 64)
            self.compile(scale, x, y, expected=expected, tol=0, backend=backend)

        # Under emulate_precision_casts a reader takes the value as stored, also
        # from an op that Inductor lowers without rounding its result. 257, which
        # bf16 rounds to 256, is no maximum.
        def first_max(a, b, c):
            z = torch.addcmul(a, b, c)
            return z, torch.argmax(z, -1)

        a = torch.full((64, 128), 256.0, device=DEVICE, dtype=torch.bfloat16)
        b, c = torch.zeros_like(a), torch.ones_like(a)
        b[:, 1] = 1
        result, _ = self.under_emulation(first_max, a, b, c, backend=backend)
        self.assertEqual(result, first_max(a, b, c))

    def check_padded_softmax(self, backend):
        """Swin's windowed attention pads the softmax of its scores, a bias
        and a mask over rdims of 49 to the 56 x 56 tiles of its batched
        matmul: the softmax of the scores padded with -inf
        (helion.inductor.lowering.padded_softmax) is one kernel over rdims of
        56 that writes the pad's zeros too, where the reductions and the pad
        took two. An rdim of -inf is NaN in eager's softmax, and stays NaN
        padded."""
        scores = torch.randn(16, 4, 56, 56, device=DEVICE, dtype=torch.bfloat16)
        bias = torch.randn(4, 49, 49, device=DEVICE, dtype=torch.bfloat16)
        mask = torch.randn(16, 49, 49, device=DEVICE, dtype=torch.bfloat16)

        def fn(scores, bias, mask):
            x = scores[:, :, :49, :49] + bias + mask[:, None]
            p = torch.softmax(x.float(), -1).to(torch.bfloat16)
            return F.pad(p.reshape(-1, 49, 49), [0, 7, 0, 7])

        (source,) = self.compile(fn, scores, bias, mask, tol=1e-2, backend=backend)
        self.assertIn("torch.amax(", source)
        x = torch.randn(4, 8, device=DEVICE)
        x[1] = float("-inf")
        (source,) = self.compile(
            lambda x: F.pad(torch.softmax(x, -1), [0, 2, 0, 1]),
            x,
            tol=1e-5,
            backend=backend,
        )
        self.assertIn("torch.amax(", source)

        def through_complex(x):
            return F.pad(torch.softmax(x, -1).to(torch.complex64).float(), [0, 2])

        self.compile(through_complex, x, tol=1e-5, backend=backend)

    def check_two_step_variance(self, backend):
        def fn(x):
            return torch.var_mean(x, -1, correction=0)

        x = torch.randn(17, 5, 3, device=DEVICE)
        self.compile(fn, x, tol=1e-5, backend=backend)
        y = torch.randn(2, 37, device=DEVICE, dtype=torch.bfloat16).t()
        self.compile(fn, y, expected=fn(y), tol=0, backend=backend)

    def check_pow(self, backend):
        """Floating-point ops.pow lowers to torch.pow(a, b) with scalar operands
        promoted to 0-d tensors, covering scalar bases (sinusoidal positional
        encodings), non-integer scalar exponents, and tensor-tensor powers
        across float32, float64 and bfloat16."""
        exponents = (
            torch.arange(0, 1024, 2, device=DEVICE, dtype=torch.float32) / 1024.0
        )
        (source,) = self.compile(
            lambda t: torch.pow(10000.0, t) + torch.pow(t + 0.5, 1.5),
            exponents,
            tol=1e-4,
            backend=backend,
        )
        self.assertIn("torch.pow(", source)
        self.assertIn("hl.full([], tmp", source)

        base = torch.tensor(
            [2.0, 0.0, -2.0, -2.0, -2.0, 1.0, 0.5, float("nan"), 10000.0, 3.0],
            device=DEVICE,
            dtype=torch.float32,
        )
        power = torch.tensor(
            [3.0, 0.0, 2.0, 3.0, 0.5, float("nan"), -2.0, 0.0, 0.5, 0.0],
            device=DEVICE,
            dtype=torch.float32,
        )
        for u, v, tol in (
            (base, power, 1e-5),
            (base.double(), power.double(), 1e-12),
            (
                (torch.rand(64, device=DEVICE, dtype=torch.bfloat16) + 0.1),
                (torch.rand(64, device=DEVICE, dtype=torch.bfloat16) * 2.0),
                1e-2,
            ),
        ):
            (source,) = self.compile(torch.pow, u, v, tol=tol, backend=backend)
            self.assertIn("torch.pow(", source)

    def check_rounded_product(self, backend):
        def fn(x, y):
            return torch.addcmul(torch.full_like(x, 2), x, y, value=-2)

        # The first product rounds to 1 in fp32 before scaling by -2.
        for dtype in (torch.float32, torch.float64):
            x = torch.tensor([1.0001, 1.00000001, 0.9999], device=DEVICE, dtype=dtype)
            y = torch.tensor([0.9999, 0.99999999, 1.0001], device=DEVICE, dtype=dtype)
            x = x[:, None].repeat(1, 17).t()
            self.compile(fn, x, y, expected=fn(x, y), tol=0, backend=backend)

    def check_rounded_division(self, backend):
        # An approximate 33 / 33 falls just below 1.
        def fn(x, y):
            return torch.addcdiv(torch.full_like(x, -1), x, y)

        y = torch.tensor([33.0, 41.0, -33.0], device=DEVICE)
        x = (y[:, None] * torch.arange(-18, 19, device=DEVICE)).t()
        self.compile(fn, x, y, expected=fn(x, y), tol=0, backend=backend)
        a, b = x.half(), y.half()
        self.compile(fn, a, b, expected=fn(a, b), tol=0, backend=backend)

        # Even with narrow loads, addcdiv needs the fp32 quotient,
        # while trunc must round it to the result dtype before truncating.
        def narrow(x, y):
            return (
                fn(x, y),
                torch.div(x, y, rounding_mode="trunc"),
                torch.div(x, 41.0, rounding_mode="trunc"),
            )

        with config.patch({"triton.codegen_upcast_to_fp32": False}):
            for dtype in (torch.float16, torch.bfloat16):
                a = torch.tensor([33, 2144, 2048, 41], device=DEVICE, dtype=dtype)
                b = torch.tensor([33, 65, 3, 41], device=DEVICE, dtype=dtype)
                self.compile(
                    narrow, a, b, expected=narrow(a, b), tol=0, backend=backend
                )

    def check_float_trunc_division(self, backend):
        def fn(x, y):
            return (
                torch.div(x, y, rounding_mode="trunc"),
                torch.div(x, 41.0, rounding_mode="trunc"),
                torch.div(x, 3.0000001, rounding_mode="trunc"),
                torch.div(2209, y, rounding_mode="trunc"),
                torch.div(2209.0, y, rounding_mode="trunc"),
            )

        x = torch.tensor([33.0, 41.0, 2144.0], device=DEVICE)
        x = x[:, None].repeat(1, 17).t()
        y = torch.tensor([33.0, 41.0, 65.0], device=DEVICE)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            a, b = x.to(dtype), y.to(dtype)
            self.compile(fn, a, b, expected=fn(a, b), tol=0, backend=backend)

        def mixed(x, y):
            return x // y, torch.div(x, y, rounding_mode="trunc")

        # Promotion to fp16 rounds both int tensors and wider 0-d floats.
        for x, y in (
            (
                torch.tensor([2049], device=DEVICE),
                torch.tensor([3.0], device=DEVICE).half(),
            ),
            (
                torch.tensor([65.0, 2144.0], device=DEVICE).half(),
                torch.tensor(65.01, device=DEVICE),
            ),
        ):
            self.compile(mixed, x, y, expected=mixed(x, y), tol=0, backend=backend)

    def check_float_floor_division(self, backend):
        # 1 / 0.1 rounds up to 10 in fp32, but 1 // 0.1 is 9.
        def fn(x, y):
            return torch.div(x, y, rounding_mode="floor"), x // 0.1, 0.1 // y

        x = torch.arange(-25, 26, device=DEVICE, dtype=torch.float32).view(3, 17).t()
        # Large quotients need the floor rounded to the output dtype
        # before the correction to the nearest whole number.
        x[0, 0], x[1, 0], x[1, 2] = -2592, -2740, -1618
        y = torch.tensor([0.1, -0.1, 0.057281494140625], device=DEVICE)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            a, b = x.to(dtype), y.to(dtype)
            self.compile(fn, a, b, expected=fn(a, b), tol=0, backend=backend)

    def check_rounded_quotients(self, backend):
        """An fp64 quotient that is rounded to fp32 has the bits of eager's
        (helion.inductor.lowering.rounded_quotients): subnormal quotients, an x next to
        each bound, infinities and zeros of both signs. Where eager has a NaN, it is one."""

        def fn(x, y):
            wide = x.double()
            # 147 * 2**-30 / (49 * 2**120) is the middle of two subnormal numbers.
            small = torch.full((), 147 * 2.0**-30, dtype=torch.float64, device=DEVICE)
            return (
                (448.0 / torch.clamp(wide, min=1e-12)).float(),
                (-5.0 / torch.clamp(wide, 1e-30, 1e30)).float(),
                (1.5 / torch.clamp(wide, max=-0.25)).float(),
                (1 / wide).float(),
                # The bound is subnormal in fp32, and so is the quotient at 3.3e38. Both
                # stay in fp64.
                (1.0 / torch.clamp(wide, min=1e-38)).float(),
                (1.5 / torch.clamp(wide, min=3.3e38)).float(),
                (small / wide).float(),
                # A product with the reciprocal, which rounds that middle the other way.
                (147 * 2.0**-30 / wide).float(),
                # One number for each x but NaN.
                (2.0 / torch.clamp(wide.abs(), max=-0.25)).float(),
                (448.0 / torch.clamp(-wide.abs(), min=1e-12)).float(),
                (448.0 / torch.clamp((-x.abs()).double(), min=1e-12)).float(),
                (y.double() / torch.clamp((-x.abs()).double(), min=0.5)).float(),
                # A product with 1 / 98: another value than the quotient for some of the
                # multiples of 49 * 2**-149.
                (wide / 98.0).float(),
                (torch.clamp(wide, max=1e-12) / y.double()).float(),
                # Views between the steps.
                (448.0 / torch.clamp(wide[:, None], min=1e-12))
                .expand(-1, 3)
                .t()
                .float(),
            )

        bounds = [1e-12, 1e-30, 1e30, 0.25, 0.0, 2.0**-126, 49 * 2.0**120, 2.0**127]
        bounds += [1e-38, 3.3e38]
        near = torch.tensor(bounds, device=DEVICE).view(torch.int32)[:, None]
        near = (near + torch.arange(-2, 3, device=DEVICE)).int().view(torch.float32)
        generator = torch.Generator(DEVICE).manual_seed(0)
        bits = torch.randint(
            -(2**31), 2**31, (4096,), device=DEVICE, generator=generator
        )
        drawn = bits.int().view(torch.float32)
        others = torch.tensor([math.inf, math.nan, -0.0], device=DEVICE)
        multiples = torch.arange(1, 4096, 2, device=DEVICE) * 49 * 2.0**-149
        x = torch.cat([near.ravel(), -near.ravel(), drawn, others, -others, multiples])
        y = torch.tensor([3.0, -0.0, 2.0**127, 1e-40], device=DEVICE)[:, None]

        self.compile(fn, x, y, expected=fn(x, y), tol=0, backend=backend)
        for result, expected in zip(self.result, fn(x, y), strict=True):
            same = result.view(torch.int32) == expected.view(torch.int32)
            self.assertTrue((same | (result.isnan() & expected.isnan())).all())

    def check_softmax_reciprocal(self, backend):
        """A softmax divides its exps by their sum, which lies in [1, rdim]
        or is NaN, so helion.inductor.lowering.softmax_division multiplies
        them by the sum's reciprocal: the same values bit for bit. Ref eager
        mode keeps the division: its kernels run in eager PyTorch, whose
        float32 division rounds the quotient once. Over an rdim of 1000 (one
        block) with an x of only -inf, one with +inf and one with NaN, the
        same with an add in the softmax's kernel, and over an rdim of 40000
        (a loop): the outputs match eager, and equal those of the division
        (the lowering declined) bit for bit."""
        x = torch.randn(32, 1000, device=DEVICE)
        x[0] = float("-inf")
        x[1, 3] = float("inf")
        x[2, 5] = float("nan")
        y = torch.randn(32, 1000, device=DEVICE)
        cases = [
            (lambda x: torch.softmax(x, -1), (x,)),
            (lambda x, y: torch.softmax(x, -1) * 3.0 + y, (x, y)),
            (lambda x: torch.softmax(x, -1), (torch.randn(4, 40000, device=DEVICE),)),
        ]
        for i, (fn, args) in enumerate(cases):
            with self.subTest(i):
                sources = self.compile(fn, *args, tol=1e-5, backend=backend)
                if in_ref_eager_mode():
                    self.assertNotIn("torch.reciprocal(", "\n".join(sources))
                else:
                    self.assertIn("torch.reciprocal(", "\n".join(sources))
                product = self.result
                torch._dynamo.reset()
                with (
                    fresh_cache(),
                    patch.object(
                        softmax_division, "reciprocal_applies", return_value=False
                    ),
                ):
                    self.compile(fn, *args, tol=1e-5, backend=backend)
                self.assertNotIn("torch.reciprocal(", self.code)
                self.assertTrue(
                    torch.equal(
                        product.view(torch.int32), self.result.view(torch.int32)
                    )
                )

    def check_transposed_pads(self, case, backend):
        """A pad and its transpose of a pointwise value Inductor stores for
        them (helion.inductor.lowering.transposed_pads): the CE backward is
        computed into the pad, the transpose copies it, and a
        third kernel writes the fill; a value the graph returns too stays
        stored, and one kernel pads it twice."""
        dtype = torch.float32 if case == "fp32_view" else torch.bfloat16
        shape = (2, 6) if case == "fp32_view" else (12,)
        v = 37
        logits = torch.randn(*shape, 40, device=DEVICE, dtype=dtype)[..., :v]
        grad = torch.randn(*shape, v, device=DEVICE, dtype=dtype)
        a, b = (torch.rand(*shape, 1, device=DEVICE) for _ in range(2))
        label = torch.randint(-1, v, shape, device=DEVICE)
        scale = torch.rand((), device=DEVICE)

        def fn(logits, grad, a, b, label, scale):
            iota = torch.arange(v, device=label.device)
            hot = torch.where(iota == label[..., None], -1.0, 0.0)
            hot = hot * torch.where(label != -1, scale, 0.0)[..., None]
            s = hot.sum(-1, keepdim=True)
            g = grad.float() + (hot - torch.exp(logits.float() - a - b) * s)
            g = g.to(dtype).view(-1, v)
            padded = (F.pad(g.t(), (0, 0, 0, 3)), F.pad(g, (0, 3)))
            return (*padded, g) if case == "returned" else padded

        args = (logits, grad, a, b, label, scale)
        sources = self.compile(fn, *args, tol=2e-2, backend=backend)
        reduction = next(source for source in sources if "torch.sum(" in source)
        self.assertEqual(len(re.findall(r"out\d+\[[^\]]*\] = ", reduction)), 1)
        if case == "returned":
            self.assertEqual(len(sources), 2)
        else:
            self.assertEqual(len(sources), 3)
            # The transpose: one load, one store, nothing computed.
            self.assertTrue(any(TRANSPOSED_COPY.search(source) for source in sources))

    def assertUnsupported(self, names, fn, *args, backend="triton"):
        """Check that compiling `fn` fails with Unsupported: `names`."""
        if backend == "cute" and not _has_cute_dsl():
            self.skipTest("requires CuTeDSL")
        with (
            helion_config.patch(backend=backend),
            self.assertRaisesRegex(Exception, f"Unsupported: {re.escape(names)}"),
        ):
            self.torch_compile(fn, fullgraph=True)(*args)

    def check_randn(self, backend):
        # Two seeds and two offset expressions: one for the transposed
        # tensor and one for the noise broadcast over its first dimension.
        def fn(x):
            a = torch.randn_like(x, dtype=torch.float32)
            b = torch.randn(x.size(-1), device=x.device)
            return x + a + b

        x = torch.randn(127, 29, device=DEVICE, dtype=torch.bfloat16).t()
        expected = self.stock_inductor(fn, x)
        self.compile(fn, x, expected=expected, tol=1e-6, backend=backend)

    def check_randint(self, backend):
        # Stock Inductor's integers, bit for bit (rng.randint64()): ranges of
        # 2 (a random sign or channel swap) and 44100 (a random shift), the
        # second added to an int64 input.
        def fn(x):
            sign = torch.randint(0, 2, (x.size(0), 1), device=x.device) * 2 - 1
            shift = torch.randint(0, 44100, x.shape, device=x.device)
            return sign * x + shift

        x = torch.randint(-50, 50, (64, 1000), device=DEVICE)
        expected = self.stock_inductor(fn, x)
        (source,) = self.compile(fn, x, expected=expected, tol=0, backend=backend)
        self.assertIn("from helion.inductor.codegen.rng import randint64", source)
        self.assertRegex(source, r"randint64\(tmp\d+, tmp\d+, 0, 44100\)")

        # A range of more than 2**31 integers, whose remainder the helper's
        # int64 math would overflow, still fails the compile.
        def wide(x):
            return x + torch.randint(0, 2**40, x.shape, device=x.device)

        self.assertUnsupported("randint64", wide, x, backend=backend)

    def check_bmm_epilogue(self, backend):
        (source,) = self.compile(
            lambda a, b, bias: torch.relu(torch.bmm(a, b)) + bias,
            randn(3, 40, 72),
            randn(3, 72, 136),
            randn(136),
            backend=backend,
        )
        self.assertIn("for tile_z, tile_y, tile_x in hl.tile([3, 40, 136]):", source)
        self.assertIn("tmp0 = in0[tile_z, tile_y, tile_r]", source)
        self.assertIn("tmp1 = in1[tile_z, tile_r, tile_x]", source)
        self.assertIn("acc = torch.baddbmm(acc, tmp0, tmp1)", source)
        self.assertIn("out0[tile_z, tile_y, tile_x] = ", source)

    def check_mix_order_reduction(self, backend):
        """RMSNorm's backward, given rstd: its reduction over r and the reductions
        over x of its weight's and bias's gradients over [8192, 640] are one
        kernel, which reads x and g once (HelionScheduling.
        codegen_mix_order_reduction()): it loops over the x of each split of x,
        and sums the terms of each reduction over x into a partial, that the
        wrapper sums over the splits."""
        # On by default outside fbcode; Inductor marks the split (_split_size)
        # only with it on.
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))
        xnumel, rnumel = 8192, 640
        x = torch.randn(xnumel, rnumel, device=DEVICE)
        g = torch.randn(xnumel, rnumel, device=DEVICE)
        w = torch.randn(rnumel, device=DEVICE)
        rstd = torch.rand(xnumel, 1, device=DEVICE) + 0.5

        def fn(x, g, w, rstd):
            gw = g * w
            dot = (gw * x).sum(-1, keepdim=True)
            dx = gw * rstd - x * rstd.pow(3) * dot / rnumel
            # A product over x too, the partial that starts at 1 and
            # multiplies (codegen_split_x()).
            return dx, (g * x * rstd).sum(0), g.sum(0), (1 + 1e-4 * g * x).prod(0)

        (source,) = self.compile(fn, x, g, w, rstd, tol=1e-3, backend=backend)
        self.assertRegex(source, r"for tile_y in hl.tile\(\d+\):")
        self.assertRegex(source, r"for tile_x in hl.tile\(\d+\):")
        self.assertIn("in0[tile_y, tile_x, :]", source)
        self.assertRegex(source, r"part(\d) = part\1 \+ torch\.sum\(")
        self.assertRegex(source, r"part(\d) = part\1 \* torch\.prod\(")
        self.assertRegex(source, r"ws\[2, tile_y, :\] = part2")
        self.assertIn(".sum(dim=0)", self.code)

    def check_fusion_orders(self, backend):
        """The plan of a searched graph (fusion_plan), its kernels at their default
        configs: two splits that take two producers, a split that takes one which
        waits for a sum, and one whose sum over r reads its producer back. Whole
        numbers, whose sums are exact."""

        def chain(x, w):
            y = x * w
            z = y.relu()
            return y, z, z.sum(0), (z * x).sum(0)

        def small_operand(x, w):
            y = x - w * x.sum(0, keepdim=True)
            return y, y.sum(0), (y * x).sum(0), y.sum(-1)

        def split_first(x, w):
            y = x.relu() + w
            return y, y.sum(-1), (y * x).sum(0)

        x = torch.randint(-1, 2, (16384, 384), device=DEVICE, dtype=torch.float32)
        w = torch.randint(-1, 2, (1, 384), device=DEVICE, dtype=torch.float32)
        for fn in (chain, small_operand, split_first):
            with self.subTest(fn=fn.__name__):
                own, chosen = self.compile_as_searched(fn, x, w, backend=backend)
                self.assertNotEqual(own, chosen)

    def check_sums_in_loop(self, backend, *shapes):
        """The plan of a searched graph (mix_order), for an x of each of `shapes`: sums
        over x of what a kernel with a sum over r computes, added up in its loop, and
        one kernel for the casts of both. Whole numbers, whose sums are exact."""

        def fn(x, w):
            y = x * (x * w).sum(-1, keepdim=True)
            return y, y.sum(0).bfloat16(), (y * x).sum(0).bfloat16()

        def apart(a, p, q, x):
            # Neither sum of x needs the other. The first result fits into the buffer
            # of a.sum(), which CuTe would update once for each lane of a row.
            return a.sum(-1, True) + p * q, (x * p * q).sum(-1), x.sum(0)

        def ints(*shape):
            return torch.randint(-1, 2, shape, device=DEVICE).float()

        # The split of an odd number of rows depends on the GPU.
        self.enterContext(split_as_on_gb300())
        for x, r in shapes:
            split = mix_order_split(x, torch.device(DEVICE))
            tile, row, at = f"hl.tile({split})", "tile_y, tile_x", "tile_y"
            if x % split:
                tile = "hl.tile(tile_y.begin, tile_y.end)"
                row, at = "tile_x", "tile_y.id"
            loop_of_rows = f"for tile_x in {tile}:"
            with self.subTest(x=x, r=r):
                args = ints(x, r), ints(r)
                own, chosen = self.compile_as_searched(fn, *args, backend=backend)
                self.assertNotIn("part1", "\n".join(own))
                (loop,) = (s for s in chosen if f"ws[1, {at}, :] = part1" in s)
                self.assertIn(loop_of_rows, loop)
                self.assertIn(f"out0[{row}, :] = ", loop)
                (casts,) = (s for s in chosen if ".to(torch.bfloat16)" in s)
                self.assertIn("out1[tile_x] = ", casts)
            with self.subTest(x=x, r=r, apart=True):
                args = ints(x, 48), ints(x, 1), ints(x, 1), ints(x, r)
                _, chosen = self.compile_as_searched(apart, *args, backend=backend)
                (loop,) = (s for s in chosen if f"ws[0, {at}, :] = part0" in s)
                self.assertIn(loop_of_rows, loop)

    def compile_as_searched(self, fn, *args, **options):
        """The kernels of `fn` at their default configs in Inductor's plan, and in the
        plan of a searched graph (fusion_plan)."""
        ask, codes = fusion_plan._has_orders, []

        def searched(nodes):
            with helion_config.patch(autotune_effort="full"):
                return ask(nodes)

        for has_orders in (lambda nodes: False, searched):
            torch._dynamo.reset()
            with (
                config.patch(fx_graph_cache=False),
                patch.object(fusion_plan, "_has_orders", has_orders),
            ):
                codes.append(self.compile(fn, *args, tol=0, **options))
        torch._dynamo.reset()
        return codes

    def check_mix_order_result_order(self, backend):
        """A sum over x of t beside the one over the rest of t. The kernel runs
        over the rest as t is stored, and an aten op, or who gets the sum,
        reads it by its strides. Whole numbers, whose sums are exact."""
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))

        def matmul(s):
            return s.double() @ torch.ones(s.shape[1], 3, device=DEVICE).double()

        for shape, transposed, read in (
            ((8192, 12, 64), True, lambda s: s),
            ((8192, 12, 64), True, lambda s: s.cumsum(0)),
            ((8192, 12, 64), True, matmul),
            ((4096, 64, 64), True, lambda s: s),
            ((4096, 64, 64), True, lambda s: s.cumsum(0)),
            # Rows of 1030 values are stored 1056 apart for these two.
            ((4096, 12, 1030), True, matmul),
            ((4096, 12, 1030), False, lambda s: s.t() + s.new_ones(1030, 12)),
        ):

            def fn(x, w, transposed=transposed, read=read):
                t = x * w
                s = t.permute(2, 1, 0).sum(2) if transposed else t.sum(0)
                return read(s), t.sum((1, 2))

            x = torch.randint(-3, 4, shape, device=DEVICE, dtype=torch.float32)
            w = torch.randint(-2, 3, (1, *shape[1:]), device=DEVICE).float()
            aten = read is matmul  # no Helion backend multiplies FP64 matrices
            self.compile(fn, x, w, tol=0, backend=backend, expect_helion=not aten)
            if MIX_ORDER_FINISHES:
                self.assertIn("workspace_0", self.code)

    def under_emulation(self, fn, *args, backend):
        """`fn`'s output with Inductor's emulate_precision_casts on: from
        helion.inductor on Helion's `backend`, or from stock Inductor for
        backend None, with its Helion kernel sources."""
        if backend == "cute" and not _has_cute_dsl():
            self.skipTest("requires CuTeDSL")
        torch._dynamo.reset()
        if backend is None:
            with (
                config.patch(cuda_backend="triton", emulate_precision_casts=True),
                restored_triton_libdevice(),
            ):
                result = torch.compile(fn, fullgraph=True)(*args)
            torch._dynamo.reset()
            return result, []
        with (
            config.patch(emulate_precision_casts=True),
            helion_config.patch(backend=backend),
            restored_triton_libdevice(),
        ):
            result, codes = run_and_get_code(
                self.torch_compile(fn, fullgraph=True), *args
            )
        torch._dynamo.reset()
        sources = SOURCE_RE.findall("\n".join(codes))
        self.assertTrue(sources)
        for source in sources:
            self.assertIn("fp_contraction=False", source)
        return result, sources

    @staticmethod
    def ulps(result, expected):
        """The distance in units in the last place of each element of
        `result` from `expected` (equal dtypes), by the ranks of their bit
        patterns in float order: 0 for equal values and for two NaNs, an
        infinite distance for one NaN."""
        bits = torch.finfo(result.dtype).bits
        ints = {16: torch.int16, 32: torch.int32}[bits]

        def rank(t):
            i = t.contiguous().view(ints).to(torch.int64)
            return torch.where(i < 0, -(i + (1 << (bits - 1))), i)

        distance = (rank(result) - rank(expected)).abs().double()
        nan_r, nan_e = result.isnan(), expected.isnan()
        distance = torch.where(nan_r & nan_e, 0.0, distance)
        return torch.where(nan_r ^ nan_e, math.inf, distance)

    def check_explicit_casts(self, backend):
        """fx_passes.explicit_casts: a downcast that the program asks for
        rounds as in eager, one of a decomposition as in stock Inductor."""

        def narrow(x):
            y = x.bfloat16()
            return y, y.float() * 256.0, y.float() + x

        def stored(x):
            return x.bfloat16()

        def function(x):
            return torch.as_tensor(x, dtype=torch.bfloat16).float() * 256.0

        def chained(x):
            # Onto a bf16 midpoint, in some rows. pointless_convert drops the
            # first of two adjacent conversions.
            return x.half().bfloat16().float()

        def split(x):
            y = torch.cat([x, x[:, :1]], -1).bfloat16()
            return (y.float() * 256.0).sum(-1)

        def shared(x):
            # reuse_dtype_conversions takes the softmax's conversion for both.
            return F.softmax(x, -1, dtype=torch.bfloat16), x.bfloat16().float() * 256

        def fallback(x):
            with torch.fx.traceback.annotate({"fallback_to_eager": True}):
                y = x.bfloat16()
            return y.float() * 256.0

        def through_cuda(x):
            return (x.to(DEVICE).half().float() * 2).cpu()

        def mapped(x):
            x = x.to(DEVICE)
            return foreach_map(lambda t: t.bfloat16().float() * 256.0, [x])[0].cpu()

        def scales(x):
            return x.view(torch.float8_e8m0fnu).half().float()

        def jumps(x):
            # y = 5.99 and 5.991 round to 6.0, which moves every other result.
            # All of them read y in the kernel that stores it.
            y = (x * 2.0 + 1.0).bfloat16()
            part = torch.slice_scatter(torch.zeros_like(y), y[:, :8], -1, 0, 8)
            masked = torch.where((y <= 0) | (y >= 6), 0.0, x).sum(-1)
            branch = y.float() - 6.0
            guarded = torch.where(y >= 6, branch.sqrt(), 1.0)
            return y, part >= 6, masked, torch.argmax(y, -1), branch, guarded

        def overflows(x):
            y = (x * 2.0 + 1.0).half()
            return y, torch.isinf(y)

        near_six = torch.full((64, 33), 2.495, device=DEVICE)
        near_six[:, 20] = 2.4955
        ones = torch.full((8, 100), 1.001, device=DEVICE)
        ints = torch.full((8, 100), 257, dtype=torch.int32, device=DEVICE)
        # Just above a bf16 midpoint, onto which fp32 would round it. Eager goes
        # through fp32 in some nightlies, so the exact rounding is written out.
        fp64 = torch.full((8, 100), 1.0, dtype=torch.float64, device=DEVICE)
        fp64 += 2**-8 + 2**-30
        exact = torch.full((8, 100), 1 + 2**-7, dtype=torch.bfloat16, device=DEVICE)
        self.compile(stored, fp64, expected=exact, tol=0, backend=backend)
        for fn, x in (
            (narrow, ones),
            (narrow, ints),
            (function, ones),
            (chained, torch.linspace(0.99, 1.01, 4096, device=DEVICE)),
            (split, ones),
            (shared, ones),
            (through_cuda, ones.cpu()),
            (mapped, ones),
            (mapped, ones.cpu()),
            (jumps, near_six),
            (overflows, torch.full((64, 33), 40000.0, device=DEVICE)),
            (fallback, ones),
        ):
            # The FX cache ignores the annotation of fallback, whose graph is
            # that of function without it.
            with self.subTest(fn=fn.__name__, dtype=x.dtype), fresh_cache():
                self.compile(fn, x, expected=fn(x), tol=0, backend=backend)
        self.assertIn("torch.ops.prims.convert_element_type.default(", self.code)
        if backend == "triton":
            # Powers of two up to 2**127 and a NaN. CuTe refuses their bit cast.
            x = torch.arange(256, dtype=torch.uint8, device=DEVICE)
            self.compile(scales, x, expected=scales(x), tol=0, backend=backend)

        # The same graph once decomposed, which the partitioner's CSE and the
        # FX cache would merge.
        def implicit(x):
            return F.silu(x) + 2

        def explicit(x):
            a = x.float()
            return (a / (torch.exp(-a) + 1)).bfloat16() + 2

        def training(x):
            return implicit(x.detach()), explicit(x.detach()), x + 1

        x = torch.linspace(-6, 6, 4096, device=DEVICE, dtype=torch.bfloat16)
        wide, rounded = self.stock_inductor(implicit, x), explicit(x)
        self.assertFalse(torch.equal(wide, rounded))
        with (
            fresh_cache(),
            config.patch(fx_graph_cache=True, force_disable_caches=False),
        ):
            self.compile(implicit, x, expected=wide, tol=0, backend=backend)
            self.compile(explicit, x, expected=rounded, tol=0, backend=backend)
        self.compile(
            training,
            x.requires_grad_(),
            expected=(wide, rounded, x + 1),
            tol=0,
            backend=backend,
        )
        self.result[2].sum().backward()
        self.assertEqual(x.grad, torch.ones_like(x))

    def check_explicit_cast_in_attention(self, backend):
        # 11 * half(1 / 11) * 1.75 rounds to 1.7490234375. Inductor's SDPA
        # pattern would drop the cast, and cuDNN's SDPA returns 1.75.
        def attention(q, k, v):
            q, k, v = (t.permute(0, 2, 1, 3) for t in (q, k, v))
            scores = q @ k.transpose(-2, -1) / 8.0
            return torch.softmax(scores.float(), -1).half() @ v

        q = torch.zeros((2, 11, 4, 64), device=DEVICE, dtype=torch.float16)
        args = q, torch.zeros_like(q), torch.full_like(q, 1.75)
        expected = attention(*args)
        self.compile(attention, *args, expected=expected, tol=0, backend=backend)

    def check_emulated_pointwise(self, backend):
        """Under emulate_precision_casts each element of a bf16 or fp16
        pointwise chain is eager's bit for bit wherever stock Inductor's is,
        and otherwise no farther from eager (in ulps) than stock's: each op
        rounds its result to the dtype (the IR's round trips) and no product
        contracts into an add (fp_contraction=False). The chains multiply into
        adds, divide and call exp, tanh, erf (gelu), rsqrt and sigmoid, over
        normal numbers, zeros of both signs, infinities and NaN."""
        chains = {
            "mul_add_sigmoid": lambda x, y: ((x * 2.0 + y) * y).sigmoid() * x,
            "tanh_exp": lambda x, y: torch.tanh(x) * y + torch.exp(-x * x),
            "gelu_div": lambda x, y: F.gelu(x) * y - x / (y.abs() + 1),
            "rsqrt_fma": lambda x, y: torch.rsqrt(x.abs() + 1) * y + x * y,
        }
        for dtype in (torch.bfloat16, torch.float16):
            x = torch.randn(256, 256, device=DEVICE).to(dtype)
            y = torch.randn(256, 256, device=DEVICE).to(dtype)
            x.view(-1)[:6] = torch.tensor(
                [0.0, -0.0, math.inf, -math.inf, math.nan, 1e-3], dtype=dtype
            )
            for name, fn in chains.items():
                with self.subTest(dtype=dtype, chain=name):
                    eager = fn(x, y)
                    stock, _ = self.under_emulation(fn, x, y, backend=None)
                    helion, _ = self.under_emulation(fn, x, y, backend=backend)
                    stock_ulps = self.ulps(stock, eager)
                    helion_ulps = self.ulps(helion, eager)
                    worse = (helion_ulps > stock_ulps).sum().item()
                    self.assertEqual(worse, 0, name)

    def check_emulated_batch_invariance(self, backend):
        """A pointwise graph under the mode computes each element alone: the
        first 100 of 512 sets of inputs give the same bits on their own."""
        fn = lambda x, y: torch.tanh(x * y + x) * y  # noqa: E731
        x = torch.randn(512, 256, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(512, 256, device=DEVICE, dtype=torch.bfloat16)
        full, _ = self.under_emulation(fn, x, y, backend=backend)
        part, _ = self.under_emulation(fn, x[:100], y[:100], backend=backend)
        self.assertEqual(part, full[:100], atol=0, rtol=0)

    def check_emulated_unary_ops(self, backend):
        """Under the mode, every bf16 and fp16 bit pattern (NaN, infinities
        and denormals included) through a handful of unary ops: each element
        is no farther from eager, in ulps, than stock Inductor's with the
        mode. On H100 CuTe matched eager bit for bit on all of them, where
        stock's libdevice flushes denormal inputs of tanh, erf and log1p, and
        Triton matched stock bit for bit. On B200 with CUDA 13.0 this covers
        the two FP16 inputs whose FP32 intermediate rounds to a midpoint
        (±0.0014820098876953125). Sigmoid computes Triton's form on
        every backend (fp16: 2 elements 1 ulp off eager)."""
        ops = {
            "exp": torch.exp,
            "tanh": torch.tanh,
            "erf": torch.erf,
            "log1p": torch.log1p,
            "rsqrt": torch.rsqrt,
            "sigmoid": torch.sigmoid,
        }
        bits = torch.arange(-(1 << 15), 1 << 15, dtype=torch.int32, device=DEVICE)
        for dtype in (torch.bfloat16, torch.float16):
            x = bits.to(torch.int16).view(dtype)
            for name, fn in ops.items():
                with self.subTest(dtype=dtype, op=name):
                    eager = fn(x)
                    stock, _ = self.under_emulation(fn, x, backend=None)
                    helion, _ = self.under_emulation(fn, x, backend=backend)
                    stock_ulps = self.ulps(stock, eager)
                    helion_ulps = self.ulps(helion, eager)
                    worse = (helion_ulps > stock_ulps).sum().item()
                    self.assertEqual(worse, 0, name)

    def check_emulated_dequantize_sum(self, backend):
        # Both the product and its sum fit FP32 exactly. Rounding each
        # product to BF16 before summing leaves a nonzero residual.
        def fn(x, scales, zeros):
            dequantized = torch.ops.quantized_decomposed.dequantize_per_channel.default(
                x, scales, zeros, 0, -128, 127, torch.int8, out_dtype=torch.bfloat16
            )
            return dequantized.sum(dim=-1)

        x = torch.zeros(64, 128, dtype=torch.int8, device=DEVICE)
        x[:, :3] = torch.tensor([1, 2, -3], dtype=x.dtype, device=DEVICE)
        scales = torch.full((64,), 1.00390625, device=DEVICE)
        zeros = torch.zeros(64, dtype=torch.int32, device=DEVICE)
        expected = fn(x, scales, zeros)
        self.assertEqual(expected, torch.full_like(expected, -0.015625))
        result, _ = self.under_emulation(fn, x, scales, zeros, backend=backend)
        self.assertEqual(result, expected, atol=0, rtol=0)

    def check_emulated_reductions(self, backend):
        """Reductions under the mode: their sums run in another order than
        eager's and stock's, so neither is matched bit for bit; their error
        against a float64 reference is no larger than stock's (by its mean,
        within an eighth for the order) and within bf16's tolerance of eager.
        A LayerNorm (var_mean), a softmax (max, sum, division) and a
        sum of scaled values over r, over bf16."""
        x = torch.randn(64, 4096, device=DEVICE, dtype=torch.bfloat16) * 4 + 1
        w = torch.randn(4096, device=DEVICE, dtype=torch.bfloat16)
        cases = {
            "layer_norm": lambda x, w: F.layer_norm(x, (4096,), w, None),
            "softmax": lambda x, w: torch.softmax(x * w, -1),
            "scaled_sum": lambda x, w: (x * w + x).sum(-1),
        }
        for name, fn in cases.items():
            with self.subTest(case=name):
                reference = fn(x.double(), w.double())
                stock, _ = self.under_emulation(fn, x, w, backend=None)
                helion, _ = self.under_emulation(fn, x, w, backend=backend)
                self.assertEqual(helion, fn(x, w), atol=2e-2, rtol=2e-2)
                stock_err = (stock.double() - reference).abs().mean().item()
                helion_err = (helion.double() - reference).abs().mean().item()
                self.assertLessEqual(helion_err, stock_err * 1.125, name)


@skipIfNotCUDA()
@onlyBackends(["triton"])
@needs_native_matmul
@instantiate_parametrized_tests
class TestInductorMatmul(InductorBackendTestCase):
    def test_mm_source(self):
        (source,) = self.compile(
            lambda a, b, bias: torch.relu(a @ b + bias),
            randn(40, 72),
            randn(72, 136),
            randn(136),
        )
        self.assertExpectedInline(
            source,
            """\
import torch
import helion
import helion.language as hl

@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none", split_k_reduction="output")
def kernel(in0: torch.Tensor, in1: torch.Tensor, in2: torch.Tensor, out0: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile([40, 136]):
        acc = hl.zeros([tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(72):
            tmp0 = in0[tile_y, tile_r]
            tmp1 = in1[tile_r, tile_x]
            acc = torch.addmm(acc, tmp0, tmp1)
        tmp2 = in2[tile_x].to(torch.float32)
        tmp3 = acc + tmp2
        tmp4 = torch.relu(tmp3)
        out0[tile_y, tile_x] = tmp4.to(torch.bfloat16)
""",
        )
        self.assertIn(
            "helion_fused_add_mm_relu_0 = PyCodeCache.load("
            "helion_fused_add_mm_relu_0_source).kernel",
            self.code,
        )
        self.assertIn(
            "helion_fused_add_mm_relu_0(arg0_1, arg1_1, arg2_1, buf1)", self.code
        )

    @parametrize("native_matmul", [False, True])
    def test_other_cuda_backend(self, native_matmul):
        # With cuda_backend "triton", HelionChoices decides as InductorChoices
        # does, by triton.native_matmul: extern_kernels.mm(arg0_1, arg1_1,
        # out=buf0), or a Triton kernel with tl.dot.
        with config.patch(
            {"cuda_backend": "triton", "triton.native_matmul": native_matmul}
        ):
            _, (code,) = run_and_get_code(
                torch.compile(torch.mm), randn(40, 72), randn(72, 136)
            )
        self.assertEqual("tl.dot(" in code, native_matmul)
        self.assertEqual("extern_kernels.mm(" in code, not native_matmul)
        self.assertNotIn("helion_", code)

    @parametrize(
        "native_matmul",
        [
            True,
            subtest(
                False,
                decorators=[
                    skipIfFbTriton(
                        "fbtriton's TLX plugin adds its matmul templates to "
                        "tuned_mm, and for this mm (a where() prologue into a "
                        "transposed b) their compute_epilogue reads "
                        "IterationRangesRoot.symt, which torch 2.16 does not "
                        "have: LoweringException: AttributeError, stock "
                        "Inductor's too (fbtriton 3.9.0.dev20261113, "
                        "fbtriton-h100 CI, Nov 2026)"
                    )
                ],
            ),
        ],
    )
    def test_backward(self, native_matmul):
        # AOTAutograd compiles the backward graph at its first run, after
        # backend="helion" returned, in the autograd thread: under cuda_backend
        # "helion" from backend="helion"'s options, which Inductor patches around
        # the backward's compile as around the forward's, and with the config of
        # this thread, autotune_effort="none" from setUp and native_matmul. Its
        # dot, relu's backward times b.T, is
        #   helion_fused_mm_threshold_backward_0(le, tangents_1, permute, buf0)
        # and with native_matmul=False
        #   extern_kernels.mm(buf0, permute, out=buf1)
        self.enterContext(helion_config.patch(native_matmul=native_matmul))
        # cuBLAS may reduce the split-K partials of a bf16 GEMM in bf16
        # (allow_bf16_reduced_precision_reduction, on by default). On an A10G
        # it does for extern_kernels.mm(buf0, permute): a.grad[16, 16], 136
        # products that cancel to 0.0433 in FP32, came out 0.0126, off by about
        # one bf16 ulp of the partial sums (2**-5 between 4 and 8). Reduce in
        # FP32, as the Helion dot accumulates, so the check below holds on
        # every GPU.
        matmul = torch.backends.cuda.matmul
        reduction = (
            matmul.allow_bf16_reduced_precision_reduction,
            matmul.allow_bf16_reduced_precision_reduction_split_k,
        )
        matmul.allow_bf16_reduced_precision_reduction = False
        self.addCleanup(
            setattr, matmul, "allow_bf16_reduced_precision_reduction", reduction
        )
        a, b = randn(40, 72).requires_grad_(), randn(72, 136)
        out = self.torch_compile(lambda a, b: torch.relu(a @ b), fullgraph=True)(a, b)
        _, (code,) = run_and_get_code(lambda: out.sum().backward())
        (source,) = SOURCE_RE.findall(code)
        self.assertIn('autotune_effort="none"', source)
        self.assertEqual(bool(DOT_RE.search(source)), native_matmul)
        self.assertEqual("extern_kernels.mm(" in code, not native_matmul)
        a_ref = a.detach().float().requires_grad_()
        torch.relu(a_ref @ b.float()).sum().backward()
        self.assertEqual(a.grad, a_ref.grad.to(a.dtype), atol=2e-2, rtol=2e-2)

    def test_bmm_epilogue(self):
        self.check_bmm_epilogue("triton")

    def test_persistent_dot(self):
        # A K of 32 is one block: one torch.mm of in0[tile_y, :] and
        # in1[:, tile_x], with no loop over tile_r and no accumulator. As in
        # test_saved_bf16_output, the bf16 product is saved and rounded, here
        # by torch.mm, and the epilogue reads it in fp32.
        fn = lambda a, b: torch.nn.functional.silu(a @ b)  # noqa: E731
        a, b = randn(64, 32), randn(32, 48).requires_grad_()
        (source,) = self.compile(fn, a, b, expected=fn(a, b), tol=2e-2)
        self.assertExpectedInline(
            source,
            """\
import torch
import helion
import helion.language as hl

@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none", split_k_reduction="output")
def kernel(in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile([64, 48]):
        tmp0 = in0[tile_y, :]
        tmp1 = in1[:, tile_x]
        tmp2 = torch.mm(tmp0, tmp1)
        tmp3 = tmp2.to(torch.float32)
        tmp4 = -tmp3
        tmp5 = torch.exp(tmp4)
        tmp6 = 1.0
        tmp7 = tmp5 + tmp6
        tmp8 = tmp3 / tmp7
        out0[tile_y, tile_x] = tmp3.to(torch.bfloat16)
        out1[tile_y, tile_x] = tmp8.to(torch.bfloat16)
""",
        )

    def test_persistent_bmm(self):
        (source,) = self.compile(torch.bmm, randn(3, 40, 64), randn(3, 64, 136))
        self.assertIn("tmp2 = torch.bmm(tmp0, tmp1)", source)
        self.assertIn("out0[tile_z, tile_y, tile_x] = tmp2\n", source)
        self.assertNotIn("acc", source)

    def test_persistent_out_dtype(self):
        # An fp32 product of bf16 operands keeps its accumulator: torch.mm of the
        # bf16 tiles would round it to bf16.
        fn = lambda a, b: torch.mm(a, b, out_dtype=torch.float32)  # noqa: E731
        (source,) = self.compile(fn, randn(40, 32), randn(32, 136), tol=1e-3)
        self.assertIn("acc = torch.addmm(acc, tmp0, tmp1)", source)
        self.assertIn("out0[tile_y, tile_x] = acc\n", source)

    @parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_split_k_reduction_follows_torch_flags(self, dtype):
        # A 16-bit dot takes torch's reduced-precision flags for its dtype, an fp32
        # output included; an fp32 dot has none.
        name = "bf16" if dtype is torch.bfloat16 else "fp16"
        attr = f"allow_{name}_reduced_precision_reduction"
        matmul = torch.backends.cuda.matmul
        saved = getattr(matmul, attr), getattr(matmul, f"{attr}_split_k")
        a = torch.randn(40, 72, device=DEVICE, dtype=dtype)
        b = torch.randn(72, 136, device=DEVICE, dtype=dtype)
        fp32_out = lambda a, b: torch.mm(a, b, out_dtype=torch.float32)  # noqa: E731
        try:
            for flags, expected in (
                ((True, True), "output"),
                ((False, True), "accumulator"),
                ((False, False), "none"),
            ):
                if flags == (False, False) and in_ref_eager_mode():
                    # Ref mode runs the kernel's 16-bit mm eagerly, which torch
                    # refuses with allow_splitk=False outside its cuBLASLt backend.
                    continue
                setattr(matmul, attr, flags)
                for fn in (torch.mm, fp32_out):
                    torch._dynamo.reset()
                    (source,) = self.compile(fn, a, b, tol=2e-2)
                    self.assertIn(
                        f'autotune_effort="none", split_k_reduction="{expected}")',
                        source,
                    )
        finally:
            setattr(matmul, attr, saved)
        (source,) = self.compile(torch.mm, a.float(), b.float(), tol=2e-2)
        self.assertNotIn("split_k_reduction", source)

    def test_persistent_dot_epilogue_reads_fp32(self):
        # The epilogue reads the bf16 product in fp32, as it would from memory. In
        # bf16, + 1000 would round it to a multiple of 4.
        fn = lambda a, b: (a @ b + 1000) - 1000  # noqa: E731
        (source,) = self.compile(fn, randn(64, 32), randn(32, 48), tol=2e-2)
        self.assertIn("tmp2 = torch.mm(tmp0, tmp1)", source)
        self.assertIn("tmp3 = tmp2.to(torch.float32)", source)

    def test_saved_bf16_output(self):
        # silu's backward reads a @ b, so the bf16 product is saved and rounded.
        fn = lambda a, b: torch.nn.functional.silu(a @ b)  # noqa: E731
        a, b = randn(40, 72), randn(72, 136).requires_grad_()
        (source,) = self.compile(fn, a, b, expected=fn(a, b), tol=2e-2)
        self.assertExpectedInline(
            source,
            """\
import torch
import helion
import helion.language as hl

@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none", split_k_reduction="output")
def kernel(in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile([40, 136]):
        acc = hl.zeros([tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(72):
            tmp0 = in0[tile_y, tile_r]
            tmp1 = in1[tile_r, tile_x]
            acc = torch.addmm(acc, tmp0, tmp1)
        tmp2 = acc.to(torch.bfloat16)
        tmp3 = tmp2.to(torch.float32)
        out0[tile_y, tile_x] = tmp3.to(torch.bfloat16)
        tmp4 = -tmp3
        tmp5 = torch.exp(tmp4)
        tmp6 = 1.0
        tmp7 = tmp5 + tmp6
        tmp8 = tmp3 / tmp7
        out1[tile_y, tile_x] = tmp8.to(torch.bfloat16)
""",
        )

    def test_cast_epilogue(self):
        # Integers, so that the int32 cast is exact.
        a = torch.randint(-3, 4, (40, 72), device=DEVICE, dtype=torch.float32)
        b = torch.randint(-3, 4, (72, 136), device=DEVICE, dtype=torch.float32)
        (source,) = self.compile(lambda a, b: (a @ b).to(torch.int32) + 1, a, b)
        self.assertIn("tmp2 = acc.to(torch.int32)", source)

    def test_upcast_prologue(self):
        # a + 1 is computed in fp32, so the bf16 a is read as fp32.
        fn = lambda a, b: (a + 1).float() @ b.float()  # noqa: E731
        a, b = randn(40, 72), randn(72, 136)
        (source,) = self.compile(fn, a, b, tol=1e-3)
        self.assertIn("in0[tile_y, tile_r].to(torch.float32)", source)

    def test_out_dtype(self):
        fn = lambda a, b: torch.mm(a, b, out_dtype=torch.float32)  # noqa: E731
        a, b = randn(40, 72), randn(72, 136)
        (source,) = self.compile(fn, a, b, tol=1e-3)
        self.assertIn("out0[tile_y, tile_x] = acc\n", source)

    def test_operand_view_of_dynamic_input(self):
        x = randn(4, 40, 72)
        torch._dynamo.mark_dynamic(x, 0)
        # x[0] is a static [40, 72] view of the [s, 40, 72] input.
        (source,) = self.compile(lambda x, w: x[0] @ w, x, randn(72, 136))
        self.assertIn("in0[tile_y, tile_r]", source)
        self.assertRegex(
            self.code, r"reinterpret_tensor\(arg\d+_1, \(40, 72\), \(72, 1\), 0\)"
        )

    @config.patch(nan_asserts=True)
    def test_nan_asserts_check_the_tensor(self):
        base = randn(5, 9, 150)
        base[:, 8:] = float("nan")
        # bias holds no NaN, but its flat operand view spans base's NaN rows.
        bias = base[:, :8, :136]
        self.compile(
            lambda a, b, bias: (a @ b).reshape(5, 8, 136) + bias,
            randn(40, 72),
            randn(72, 136),
            bias,
        )
        self.assertIn("reinterpret_tensor(arg2_1, (6586, ), (1, ), 0)", self.code)
        self.assertIn("assert not arg2_1.isnan().any().item()", self.code)

    def test_horizontal(self):
        def fn(a, b, c):
            first, second = a @ b, a @ c
            return torch.relu(first - second + first * second)

        args = randn(40, 72), randn(72, 136), randn(72, 136)
        (source,) = self.compile(fn, *args)
        self.assertIn("acc1 = hl.zeros(", source)
        self.assertIn("acc1 = torch.addmm(acc1, tmp0, ", source)
        self.assertEqual(source.count("in0[tile_y, tile_r]"), 1)
        self.assertIn("in2[tile_r, tile_x]", source)

    def test_masked_epilogue_load(self):
        (source,) = self.compile(
            lambda a, b, first, second: a @ b + torch.cat((first, second)),
            randn(40, 72),
            randn(72, 136),
            randn(64),
            randn(72),
        )
        self.assertIn("hl.load(in2, [tile_x], extra_mask=", source)
        self.assertIn("hl.load(in3, [(-64) + tile_x.index], extra_mask=", source)

    @parametrize("case", ["horizontal", "vertical", "y_only"])
    def test_reduction_over_dot_loop(self, case):
        def horizontal(a, b):
            return a @ b, (a[:, :, None] * b[None]).sum(1)

        def vertical(a, b):
            # The sum reads the matmul output in a second K loop.
            c = a @ b
            return c, (c[:, :, None] * b[:, 0]).sum(-1)

        def y_only(a, b):
            return a @ b, a[:, :, None].expand(40, 72, 136).sum(1)

        # A sum over the dot's ranges reduces tile_r where the axis order puts it.
        fn, line = {
            "horizontal": (horizontal, r"acc1 = acc1 \+ torch\.sum\(tmp\d+, -2\)\n"),
            "vertical": (vertical, r"acc1 = acc1 \+ torch\.sum\(tmp\d+, -2\)\n"),
            "y_only": (y_only, r"torch\.sum\(tmp\d+, -1\)\.reshape\(\[tile_y, 1\]\)"),
        }[case]
        (source,) = self.compile(fn, randn(40, 72), randn(72, 136))
        self.assertRegex(source, line)

    @parametrize("case", ["pad", "tril", "constant", "vector", "permuted"])
    def test_operand(self, case):
        b = randn(72, 136)
        fn, a, lines = {
            # The mask needs tile_y and tile_r, and a [40, 72] view of the [36, 64]
            # input would leave its storage, so the load is flat. (With the CuTe
            # backend, the pad is a kernel of its own: test_pad_prologue.)
            "pad": (
                lambda a, b: torch.nn.functional.pad(a, (0, 8, 0, 4)) @ b,
                randn(36, 64),
                [".reshape([tile_y, 1])", "extra_mask="],
            ),
            "tril": (
                lambda a, b: a.tril() @ b,
                randn(40, 72),
                ["torch.where("],
            ),
            "constant": (
                lambda a, b: a @ torch.ones_like(b),
                randn(40, 72),
                [".expand(tile_r, tile_x)"],
            ),
            "vector": (
                lambda a, b: a @ b[:, :1].expand(72, 136),
                randn(40, 72),
                [".reshape([tile_r, 1]).expand(tile_r, tile_x)"],
            ),
            "permuted": (
                lambda a, b: a.permute(1, 0, 2).reshape(40, 72) @ b,
                randn(8, 40, 9),
                ["//"],
            ),
        }[case]
        (source,) = self.compile(fn, a, b)
        for line in lines:
            self.assertIn(line, source)

    def test_operand_constant_fp32(self):
        # A float32 constant operand reaches the dot with no cast to make it a
        # tensor: HelionCSEProxy.dot() takes its 0-d tensor, which dot_operand()
        # expands (a Python float has no expand()).
        a = torch.randn(40, 72, device=DEVICE)
        b = torch.randn(72, 136, device=DEVICE)
        (source,) = self.compile(lambda a, b: a @ torch.ones_like(b), a, b, tol=1e-2)
        self.assertIn(".expand(tile_r, tile_x)", source)

    @parametrize("case", ["none", "dynamic_view", "native_matmul_off", "size_1"])
    def test_matmul_fallback(self, case):
        # Declined when lowering, the matmul keeps its extern kernel, and its relu
        # is a Helion kernel.
        a, b = randn(32, 64), randn(64, 48)
        fn = lambda a, b: torch.relu(a @ b)  # noqa: E731
        args = [a, b]
        if case == "dynamic_view":
            # Static sizes, but the stride and offset of h[:, -1] hold dim 1.
            fn = lambda h, b: torch.relu(h[:, -1] @ b)  # noqa: E731
            args = [randn(32, 8, 64), b]
            torch._dynamo.mark_dynamic(args[0], 1)
        elif case == "native_matmul_off":
            self.enterContext(helion_config.patch(native_matmul=False))
        elif case == "size_1":
            # The Triton backend keeps this extern. CuTe covers the native
            # product in TestInductorCute.test_singleton_mm.
            args = [randn(1, 64), b]
        expect_dot = case == "none"
        sources = self.compile(
            fn, *args, expected=fn(*args), tol=2e-2, expect_helion=expect_dot
        )
        self.assertEqual(len([s for s in sources if DOT_RE.search(s)]), int(expect_dot))
        self.assertEqual("extern_kernels.mm(" in self.code, not expect_dot)

    def test_matmul_row_reduction(self):
        # A sum over the rows of a @ b with N <= 128: the dot and the sum are
        # Helion kernels of their own, not SIMDScheduling's fused row epilogue.
        # FP32, since in BF16 the sum adds a @ b rounded to BF16, unlike FP32 eager.
        a, b = randn(32, 64, dtype=torch.float32), randn(64, 48, dtype=torch.float32)
        sources = self.compile(lambda a, b: (a @ b).sum(-1), a, b, tol=1e-3)
        self.assertEqual([bool(DOT_RE.search(s)) for s in sources], [True, False])

    def test_matmul_unsupported(self):
        # Lowered to a dot, which a kernel that Helion cannot emit holds: a[i]
        # needs a bounds check, which Helion kernels lack (test_gathered_operand
        # has none).
        b = randn(64, 48)
        i = torch.randint(0, 80, (32,), device=DEVICE)
        self.assertUnsupported(
            "check_bounds", lambda a, i, b: a[i] @ b, randn(80, 64), i, b
        )
        self.assertUnsupported(
            "cpu_scalar_input",
            lambda a, b, c: a @ b + c,
            randn(32, 64),
            b,
            torch.tensor(2.0),
        )

    def test_gathered_operand(self):
        # a[i] @ b with assert_indirect_indexing=False (with it, the check of i
        # fails the compile, test_matmul_unsupported): the dot reads a's rows at
        # i[tile_y], [tile_y] against [tile_y, tile_r].
        a, b = randn(80, 64), randn(64, 48)
        i = torch.randint(0, 80, (32,), device=DEVICE)
        with config.patch(assert_indirect_indexing=False):
            (source,) = self.compile(lambda a, i, b: a[i] @ b, a, i, b, tol=2e-2)
        self.assertIn("torch.mm(", source)

    def test_cudagraph_tree(self):
        def fn(a, b):
            return torch.relu((a + 1) @ b), a.sum(dim=-1)

        args = [randn(32, 64), randn(64, 48)]
        counters.clear()
        with config.patch({"triton.cudagraphs": True}):
            compiled = self.torch_compile(fn, fullgraph=True)
            torch.compiler.cudagraph_mark_step_begin()
            result, (code,) = run_and_get_code(compiled, *args)
            self.assertEqual(result, fn(*args))
            for _ in range(2):
                torch.compiler.cudagraph_mark_step_begin()
                self.assertEqual(compiled(*args), fn(*args))
        self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)
        self.assertEqual(len(SOURCE_RE.findall(code)), 2)


def rotate_half_case():
    """RMSNorm then RoPE's rotate_half over head dims of 256, as Gemma's q/k
    norm, and its inputs: the cat cuts each persistent rdim at 128."""
    x = torch.randn(64, 8, 256, device=DEVICE)
    w = torch.randn(256, device=DEVICE)
    cos = torch.randn(64, 256, device=DEVICE)
    sin = torch.randn(64, 256, device=DEVICE)

    def fn(x, w, cos, sin):
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + w)
        rotated = torch.cat([-y[..., 128:], y[..., :128]], -1)
        return y * cos[:, None] + rotated * sin[:, None]

    return fn, (x, w, cos, sin)


def channel_cat_case():
    """GhostNet's cat of a passthrough x and relu(bn(y)) along the channels of
    channels-last tensors, and the mean of the cat over H and W (its
    squeeze-excitation pool): the cat cuts the channels in two equal parts."""
    x = torch.randn(64, 32, 8, 8, device=DEVICE).to(memory_format=torch.channels_last)
    y = torch.randn(64, 32, 8, 8, device=DEVICE).to(memory_format=torch.channels_last)
    w, b = torch.randn(32, device=DEVICE), torch.randn(32, device=DEVICE)

    def fn(x, y, w, b):
        out = torch.cat([x, torch.relu(y * w[:, None, None] + b[:, None, None])], 1)
        return out, out.mean([2, 3])

    return fn, (x, y, w, b)


def check_rdim_parts(test: InductorBackendTestCase, backend: str) -> None:
    def stats(a, b):
        t = torch.cat((a, b), -1).float()
        return t.amin(-1), t.amax(-1), t.sum(-1)

    # A gap between neighboring rdims, with offsets into the allocations.
    # The finite terms cancel across the cut, exactly in fp32. A NaN in
    # either half must reach both extrema, even in the combining step.
    a = torch.randint(1, 64, (37, 112), device=DEVICE, dtype=torch.float16)
    b = -a
    a[0, 8] = float("nan")
    b[1, 103] = float("nan")
    (source,) = test.compile(stats, a[:, 8:104], b[:, 8:104], backend=backend, tol=0)
    test.assertNotIn("extra_mask=", source)
    test.assertIn("torch.maximum(", source)
    test.assertIn("torch.minimum(", source)

    # Powers of two, whose products are exact in any order, and a bit in the one
    # half, in the other, or in none.
    def reduced(reduce, a, b):
        return reduce(torch.cat((a, b), -1), -1)

    exponents = torch.randint(0, 2, (37, 96), device=DEVICE)
    bits = torch.eye(37, 96, device=DEVICE, dtype=torch.bool)
    bits[:20] = False
    for reduce, part in ((torch.prod, exponents.float().exp2()), (torch.any, bits)):
        fn = functools.partial(reduced, reduce)
        (source,) = test.compile(fn, part, part.flip(0), backend=backend, tol=0)
        test.assertNotIn("extra_mask=", source)

    # An rdim of only -inf is nan, one with one finite part is that part's softmax.
    scores = torch.randn(37, 192, device=DEVICE)
    scores[0], scores[1, :96], scores[2, 96:] = (-math.inf,) * 3
    softmax = lambda a, b: torch.cat((a, b), -1).softmax(-1)  # noqa: E731
    halves = scores[:, :96].contiguous(), scores[:, 96:].contiguous()
    (source,) = test.compile(softmax, *halves, backend=backend, tol=1e-6)
    test.assertNotIn("extra_mask=", source)

    # A cat of a cat, and a result that takes over the buffer of the variance.
    def spread(a, b, c):
        return torch.cat((torch.cat((a, b), -1), c), -1).std(-1)

    thirds = [
        part.contiguous() for part in torch.randn(37, 96, device=DEVICE).split(32, 1)
    ]
    (source,) = test.compile(spread, *thirds, backend=backend, tol=1e-5)
    test.assertNotIn("extra_mask=", source)

    def norm(a, b):
        t = torch.cat((a, b), -1).float()
        var, mean = torch.var_mean(t, -1, correction=0, keepdim=True)
        return (t - mean) * torch.rsqrt(var + 1e-5)

    # Each part is constant along r. The global variance is nonzero;
    # summing deviations from each part's own mean would give zero.
    a = torch.zeros(37, 96, device=DEVICE, dtype=torch.bfloat16)
    b = torch.ones_like(a)
    (source,) = test.compile(norm, a, b, backend=backend, tol=1e-5)
    test.assertNotIn("extra_mask=", source)
    test.assertIn("out0[tile_x, :] =", source)
    test.assertIn("out1[tile_x, :] =", source)

    def affine_norm(a, b, w, bias):
        return F.layer_norm(torch.cat((a, b), -1).float(), (192,), w, bias)

    # Each sweep of 32 must advance within the right half of w and bias: the view
    # of w[96:192], in4[:], alongside b[tile_x, :].
    w = torch.arange(192, device=DEVICE, dtype=torch.float32) / 128
    pinned = helion.Config(block_sizes=[1], reduction_loops=[32])
    with patch("helion.kernel", functools.partial(helion.kernel, config=pinned)):
        (affine,) = test.compile(
            affine_norm, a, b, w, w.flip(0), backend=backend, tol=1e-5
        )
    test.assertNotIn("extra_mask=", affine)
    for i in range(2, 6):
        test.assertEqual(affine.count(f" = in{i}[:]\n"), 1)


def check_channel_cat_segments(test: InductorBackendTestCase, backend: str) -> None:
    """The cat's two parts are emitted as segments of the channel axis
    (HelionKernel.pointwise_segment()): the kernel tiles 32 channels, and
    reads and writes each part as a tile of its own parameter, with no
    select between them, where the whole axis of 64 read y flat behind a
    mask: hl.load(in1, [(-32) + tile_x.index + ...], extra_mask=...)."""
    # The cat fuses into the mean's kernel only once Inductor orders its loops
    # as the mean's (config.loop_ordering_after_fusion, whose default some
    # builds of torch turn off): without it they are two kernels.
    test.enterContext(config.patch(loop_ordering_after_fusion=True))
    fn, args = channel_cat_case()
    (source,) = test.compile(fn, *args, tol=1e-4, backend=backend)
    test.assertIn("for tile_y, tile_x in hl.tile([64, 32]):", source)
    test.assertNotIn("torch.where", source)
    # The parts' loads and stores are tiles; the unselected part of each
    # segment keeps a masked load, which nothing reads and Helion drops.
    test.assertRegex(source, r"tmp\d+ = in\d\[tile_y, :, tile_x\]\n")
    test.assertEqual(len(re.findall(r"out\d\[tile_y, :, tile_x\] = ", source)), 2)
    test.assertEqual(len(re.findall(r"out\d\[tile_y, tile_x\] = ", source)), 2)
    # So over an rdim past UNROLLED_RDIM_MAX, which stays whole.
    x, y = (torch.randn(4, 64, 3000, device=DEVICE) for _ in range(2))

    def cat_and_sum(x, y):
        out = torch.cat([x, torch.sigmoid(y)], 1)
        return out, out.sum(-1)

    (source,) = test.compile(cat_and_sum, x, y, tol=1e-4, backend=backend)
    test.assertIn("for tile_y, tile_x in hl.tile([4, 64]):", source)
    test.assertNotIn("torch.where", source)
    test.assertEqual(len(re.findall(r"= in\d\[tile_y, tile_x, :\]\n", source)), 2)
    # And over two batches, whose first two dims are one axis there.
    a, b = (torch.randn(2, 32, 3000, device=DEVICE) for _ in range(2))

    def batches_and_mean(a, b):
        out = torch.cat([torch.relu(a), torch.sigmoid(b)])
        return out, out.mean(-1)

    (source,) = test.compile(batches_and_mean, a, b, tol=1e-4, backend=backend)
    test.assertIn("for tile_x in hl.tile(64):", source)
    test.assertNotIn("torch.where", source)
    # A pad that cuts the other axis unequally keeps its mask in the segments.
    a, b = (torch.randn(256, 60, device=DEVICE) for _ in range(2))
    (source,) = test.compile(
        lambda a, b: torch.nn.functional.pad(torch.cat([a, b]).t(), (0, 0, 0, 4)),
        a,
        b,
        backend=backend,
    )
    test.assertIn("for tile_y, tile_x in hl.tile([256, 64]):", source)
    test.assertEqual(len(re.findall(r"load\(in\d, \[tile_y, tile_x\]", source)), 2)
    test.assertEqual(len(re.findall(r"out\d\[tile_y, tile_x\] = ", source)), 2)
    # Parts shorter than RDIM_SEGMENT_MIN stay one tile: torch.stack's four
    # parts of one element would turn the [1024, 4] tile into four stores of
    # every fourth element.
    a, b, c, d = (torch.randn(1024, device=DEVICE) for _ in range(4))
    (source,) = test.compile(
        lambda a, b, c, d: torch.stack([a, b, c, d], -1), a, b, c, d, backend=backend
    )
    test.assertNotIn("hl.tile([1024, 1])", source)


def check_norm_over_a_cat(test: InductorBackendTestCase, backend: str) -> None:
    """Norms over the rdims of a cat along r, whose sums read the whole rdim under
    the masks of the parts: the pass that writes them takes no slice of it
    (HelionScheduling.rdim_segments()). Over parts of 128 and 64 and of 100 and 28
    values. Over halves of 64 (one transposed), beside RoPE's rotate_half of the
    result, which reads both halves in each, the kernel has two rdims and no mask
    (check_rdim_parts())."""
    test.enterContext(pin_blocks(8))
    part = lambda *shape: torch.randn(*shape, device=DEVICE)  # noqa: E731
    pairs = (
        (part(48, 128), part(48, 64)),
        (part(48, 64), part(64, 48).T),
        (part(48, 100), part(48, 28)),
    )

    def rotated(a, b, w, v):
        x = torch.cat([a, b], 1)
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w
        return x + torch.cat([-x[:, 64:], x[:, :64]], 1) * v

    norm = lambda a, b, w, v: F.layer_norm(torch.cat([a, b], 1), w.shape, w, v)  # noqa: E731
    for a, b in pairs:
        w, v = part(2, a.shape[1] + b.shape[1])
        halves = a.shape == b.shape
        fn = rotated if halves else norm
        (source,) = test.compile(fn, a, b, w, v, tol=1e-4, backend=backend)
        test.assertNotRegex(source, "extra_mask=" if halves else r"\d+:\d+")
        a, b = a.bfloat16(), b.bfloat16()
        softmax = lambda a, b: torch.cat([a, b], 1).float().softmax(-1)  # noqa: E731
        test.compile(softmax, a, b, tol=1e-4, backend=backend)


def check_unequal_cat_segment_loops(
    test: InductorBackendTestCase, backend: str
) -> None:
    """A reduction that loops over tile_r, over a cat whose parts cut a
    pointwise axis unequally, is emitted as one top-level loop per part
    (HelionKernel.segment_axis() with loops), each reading its part as a view,
    where one loop over the whole axis loaded every part behind a mask and
    selected between them. A persistent rdim keeps one loop, which reads each
    part's rdims as spans, and so does an rdim that an index divides."""
    # ViT's LayerNorm of cat([cls, patches], 1): a persistent rdim of 96 over
    # x cut at 1 of 65; the patches are a bf16 view of a channels-last image,
    # read in the one loop as spans of 96 (span_subscript()).
    cls = torch.randn(1, 1, 96, device=DEVICE, dtype=torch.bfloat16)
    image = torch.randn(4, 96, 8, 8, device=DEVICE, dtype=torch.bfloat16)
    image = image.to(memory_format=torch.channels_last)
    w, b = torch.randn(96, device=DEVICE), torch.randn(96, device=DEVICE)

    def vit(cls, image, w, b):
        patches = image.flatten(2).transpose(1, 2)
        x = torch.cat([cls.expand(4, 1, 96), patches], 1)
        return x, torch.nn.functional.layer_norm(x.float(), [96], w, b)

    (source,) = test.compile(vit, cls, image, w, b, tol=1e-2, backend=backend)
    test.assertIn("for tile_y, tile_x in hl.tile([4, 65]):", source)
    test.assertRegex(
        source, r"hl\.load\(in\d, \[\(-1\) \+ tile_x\.index .*, slice\(None\)\]"
    )
    # DenseNet's BatchNorm statistics over a cat of 64 + 32 channels, NCHW
    # bf16, split into partials per image (HelionChoices.layout_split()):
    # the partials loop over each image's 3136 pixels, one loop per part,
    # each reading its part as a view.
    parts = [
        torch.randn(4, 64, 56, 56, device=DEVICE, dtype=torch.bfloat16),
        torch.randn(4, 32, 56, 56, device=DEVICE, dtype=torch.bfloat16),
    ]

    def stats(a, b):
        return torch.var_mean(torch.cat([a, b], 1), [0, 2, 3], correction=0)

    sources = test.compile(stats, *parts, tol=1e-2, backend=backend)
    (source,) = [s for s in sources if "hl.tile([4, 64])" in s]
    test.assertIn("for tile_y, tile_x in hl.tile([4, 32]):", source)
    test.assertEqual(source.count("for tile_r in hl.tile(3136):"), 2)
    test.assertRegex(source, r"in\d\[tile_y, tile_x, tile_r\]")
    # Over 64 + 32 + 32 channels the two loops over 32 share their blocks
    # (HelionKernel.shared_segment_blocks()); the loop over 64 keeps its own.
    parts.append(torch.randn(4, 32, 56, 56, device=DEVICE, dtype=torch.bfloat16))
    sources = test.compile(
        lambda a, b, c: torch.var_mean(torch.cat([a, b, c], 1), [0, 2, 3]),
        *parts,
        tol=1e-2,
        backend=backend,
    )
    (source,) = [s for s in sources if "hl.tile([4, 64])" in s]
    test.assertIn("block_x0 = hl.register_block_size(32)", source)
    test.assertEqual(
        source.count("hl.tile([4, 32], block_size=[block_y0, block_x0])"), 2
    )
    test.assertEqual(source.count("hl.tile(3136, block_size=block_r0)"), 2)
    # Unsplit (training, running statistics updated in place) over a cat of
    # 16 + 8 channels: its rdim of N * H * W = 3136 per channel reads each
    # image's run through r // 784 and r % 784, so the parts' loops would
    # read them flat too, and the kernel keeps one emission over the
    # channels: on CuTe one block of the rdim, whose parts load under their
    # channel masks (HelionScheduling.rolls_factory_rdim()); on Triton two
    # loops over it (Triton's rule loops a Welford over an rdim past 1024).
    parts = [
        torch.randn(4, 16, 28, 28, device=DEVICE, dtype=torch.float64),
        torch.randn(4, 8, 28, 28, device=DEVICE, dtype=torch.float64),
    ]
    mean, var = torch.zeros(24, device=DEVICE), torch.ones(24, device=DEVICE)
    weight, bias = torch.randn(24, device=DEVICE), torch.randn(24, device=DEVICE)

    def densenet(a, b, mean, var, weight, bias):
        x = torch.cat([a, b], 1).float()
        y = torch.nn.functional.batch_norm(x, mean, var, weight, bias, True, 0.1)
        return torch.relu(y), mean, var

    expected = densenet(*parts, mean.clone(), var.clone(), weight, bias)
    sources = test.compile(
        densenet,
        *parts,
        mean,
        var,
        weight,
        bias,
        expected=expected,
        tol=1e-4,
        backend=backend,
    )
    (source,) = [s for s in sources if "hl.tile(24)" in s]
    if backend == "cute":
        test.assertIn("rdim = hl.zeros([tile_x, 3136]).size(1)", source)
        test.assertNotIn("for tile_r", source)
    else:
        test.assertEqual(source.count("for tile_r in hl.tile(3136):"), 2)
    # A pointwise kernel keeps one tile over its unequal parts: a part of 3
    # along the stride-1 dim would be a strided run of 3 per y.
    a = torch.randn(64, 3, device=DEVICE)
    c = torch.randn(64, 61, device=DEVICE)
    (source,) = test.compile(
        lambda a, c: torch.cat([a, c], 1) * 2, a, c, backend=backend
    )
    test.assertNotIn("hl.tile([64, 3])", source)
    # So does an outer reduction, whose x is the stride-1 dim, over a y long
    # enough that its partial sums loop over tile_r (reads_strided_rdim()).
    a = torch.randn(2048, 3, device=DEVICE)
    c = torch.randn(2048, 61, device=DEVICE)
    sources = test.compile(
        lambda a, c: torch.cat([a, c], 1).sum(0), a, c, tol=1e-4, backend=backend
    )
    (source,) = [s for s in sources if "for tile_r in hl.tile(" in s]
    test.assertIsNone(re.search(r"hl\.tile\(\[\d+, 3\]\)", source))


# The tolerance of a BatchNorm over values of 1000 + 0.01 * randn() in float32
# against float64: any float32 mean is half a spacing of 1000 (3e-5) off at
# best, 3e-3 of the spread, so eager's outputs are some 1e-3 off.
OFFSET_TOL = 1e-2


def bn_affine(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """A BatchNorm in training without running statistics, then a ReLU."""
    return torch.relu(torch.nn.functional.batch_norm(x, None, None, w, b, True))


def bn_residual_relu(
    x: torch.Tensor, res: torch.Tensor, w: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    """A ResNet block's BatchNorm in training: the normalized x plus a
    residual of x's layout, then a ReLU."""
    y = torch.nn.functional.batch_norm(x, None, None, w, b, True)
    return torch.relu(y + res)


def flip_centered(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """x reversed along r less its sum, plus `z` reversed: an rdim that no
    input names (both loads are flipped), and `z`, read only after the
    reduction."""
    flipped = x.flip(-1)
    return flipped - flipped.sum(-1, keepdim=True) + z.flip(-1)


def batch_norm_relu(x, mean, var, weight, bias):
    """A training BatchNorm with its running statistics updated in place,
    then a ReLU."""
    y = torch.nn.functional.batch_norm(x, mean, var, weight, bias, True, 0.1)
    return torch.relu(y), mean, var


def mean_ulp(result: torch.Tensor, expected: torch.Tensor) -> float:
    """The mean error of float32 `result` against float64 `expected`, in
    spacings of float32 at `expected` (its nonzero elements)."""
    ref = expected.float().abs()
    spacing = torch.nextafter(ref, torch.full_like(ref, math.inf)) - ref
    keep = ref > 0
    error = (result.double() - expected).abs()[keep] / spacing.double()[keep]
    return error.mean().item()


def check_window_spans(test: InductorBackendTestCase, backend: str) -> None:
    """Swin's residual LayerNorm, roll by 3 and window partition over a [2, 14,
    14, 128] bf16 image: the window kernel reads the rolled tokens, whose
    flat index is 128 times a token of // and % of the tiles plus x, as spans
    of 128 (HelionKernel.span_subscript()), and writes each window's tokens as
    spans too: out0[span, tile_x] = ..."""
    x = torch.randn(2 * 14 * 14, 128, device=DEVICE, dtype=torch.bfloat16)
    shortcut = torch.randn(2, 14 * 14, 128, device=DEVICE, dtype=torch.bfloat16)
    w = torch.randn(128, device=DEVICE, dtype=torch.bfloat16)
    b = torch.randn(128, device=DEVICE, dtype=torch.bfloat16)

    def swin(x, shortcut, w, b):
        v = (shortcut + x.view(2, 196, 128)).view(2, 14, 14, 128)
        y = torch.nn.functional.layer_norm(v.float(), [128], w.float(), b.float())
        idx = torch.fmod(torch.arange(14, device=x.device) + 3, 14)
        y = y.to(torch.bfloat16)[:, idx][:, :, idx]
        y = y.view(2, 2, 7, 2, 7, 128).permute(0, 1, 3, 2, 4, 5).contiguous()
        return v, y.view(-1, 49, 128)

    sources = test.compile(swin, x, shortcut, w, b, tol=2e-2, backend=backend)
    window = "\n".join(sources)
    test.assertRegex(window, r"out\d\[[^\n]*%[^\n]*, tile_x\] = ")
    test.assertRegex(window, r"tmp\d+ = in\d\[[^\n]*%[^\n]*, tile_x\]")


def check_group_rdims(test: InductorBackendTestCase, backend: str) -> None:
    """Norms over groups, whose x is one axis over the groups of all y: what of an
    index cannot carry is outside its comparisons (HelionKernel.compare_high_part()).
    An RMSNorm over groups of 32 takes each group from one of three tensors, whole (a
    cat of 128, 256 and 128 elements, or of two halves), or cut (of 100, 300 and
    112), or reads it after a pad or a roll. Variances over groups of 3136 loop over
    each group."""
    part = lambda size: torch.randn(64, size, device=DEVICE)  # noqa: E731
    groups = lambda a, b: torch.cat([a, b], 1).view(64, 6, 3136).var(-1)  # noqa: E731
    test.enterContext(pin_blocks(8))
    parts = part(2 * 3136), part(4 * 3136)
    test.compile(groups, *parts, tol=1e-4, backend=backend)

    def rms(x, w):
        y = x.view(64, *w.shape)
        return y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6) * w

    def cat(*args):
        *parts, w = args
        return rms(torch.cat(parts, 1), w)

    w = torch.randn(32, 32, device=DEVICE)
    test.compile(cat, part(512), part(512), w, tol=1e-4, backend=backend)
    w = w[:16]
    for sizes in ((128, 256, 128), (100, 300, 112)):
        test.compile(cat, *map(part, sizes), w, tol=1e-4, backend=backend)
    for shift in (32, 48):
        pad = lambda x, w, shift=shift: rms(F.pad(x, (shift, 0)), w)  # noqa: E731
        test.compile(pad, part(512 - shift), w, tol=1e-4, backend=backend)
        roll = lambda x, w, shift=shift: rms(x.roll(shift, 1), w)  # noqa: E731
        test.compile(roll, part(512), w, tol=1e-4, backend=backend)


def check_group_variances(test: InductorBackendTestCase, backend: str) -> None:
    """Variances over groups of 2048 of a cat keep their loop, though each group
    names its rdim (HelionScheduling.create_kernel_choices()): values of 2**120 have
    a finite mean, a constant group has the variance 0, and with an infinity at
    index 5 the mean is nan, with one in the last element inf, as in eager."""

    def stats(a, b):
        x = torch.cat([a, b], 1).view(64, 4, 2048)
        return torch.var_mean(x, -1, correction=0)

    # So for rows of either part, whose mask is over the outer of two pointwise axes.
    def rows(a, b, c):
        x = torch.cat([a, b], 0).view(4, 64, 2048) + c.flip(-1)
        return torch.var_mean(x, -1, correction=0)

    test.enterContext(pin_blocks(8))
    huge = torch.full((64, 4096), 2.0**120, device=DEVICE)
    constant = (1 + torch.rand(64, 1, device=DEVICE)).expand(-1, 4096).contiguous()
    constant[0, 5] = constant[0, 4095] = torch.inf
    zeros = torch.zeros(4, 1, 2048, device=DEVICE)
    with config.patch({"split_reductions": False, "triton.multi_kernel": 1}):
        (source,) = test.compile(stats, huge, constant, tol=0, backend=backend)
        test.assertEqual(source.count("for tile_r"), 1)
        halves = huge.view(128, 2048), constant.view(128, 2048)
        (source,) = test.compile(rows, *halves, zeros, tol=0, backend=backend)
        test.assertEqual(source.count("for tile_r"), 1)


# One int32 holds the rank of 16 bits or 8 above an index of up to 65535, and an int64 that
# of any other value. Each type has its own rank, each width its own loop over tile_r.
ARG_KEYS = (
    (torch.bfloat16, False),
    (torch.bfloat16, True),
    (torch.float16, False),
    (torch.int8, False),
    (torch.int16, False),
    (torch.int32, False),
    (torch.float32, False),
    (torch.float32, True),
)


def check_arg_reduction_keys(test: InductorBackendTestCase, backend: str) -> None:
    """The argmax or argmin of a sum that reads a product (HelionKernel.arg_reduce()). Of
    two passes over the rdim, a max and then the first element equal to it, one fused
    x * 0.7 into the sum and the other did not, and a fifth of the rdims got int64's max
    for their index (CuTe, default config)."""

    def biased(x, y):
        z = x * 0.7
        return z, z - z.amax(-1, True), torch.argmax(z + y, -1), torch.argmin(z + y, -1)

    x, y = (torch.randn(256, 100, device=DEVICE) for _ in range(2))
    y[:8] = 0.0
    y[3] = -0.0  # which keeps the zeros of x[3] as they are
    x[0] = float("-inf")
    x[1] = float("inf")
    x[2] = 0.0
    x[3] = -0.0
    x[3, 50:] = 0.0
    x[4, [7, 30]] = float("nan")
    x[5, 9] = -float("nan")
    x[6, [8, 70]] = 50.0
    x[7, [8, 70]] = -50.0
    one_pass, second_pass = str(2**32 - 1), r"(tmp\d+) == (?!\1\b)tmp"
    for looped in (False, True):
        with config.patch({"triton.persistent_reductions": not looped}):
            (source,) = test.compile(biased, x, y, tol=1e-5, backend=backend)
        test.assertEqual("for tile_r" in source, looped)
        test.assertIn(one_pass, source)
        test.assertNotRegex(source, second_pass)
    # The first NaN of a row, whatever its bits: a selection keeps those of its input.
    nans = torch.tensor([0x7FC00000, 0x7FFFFFFF], dtype=torch.int32, device=DEVICE)
    x[4, [7, 30]] = nans.view(torch.float32)
    first = lambda x: (x.argmax(-1), x.argmin(-1))  # noqa: E731
    for dtype, looped in ARG_KEYS:
        z = x.to(dtype) if dtype.is_floating_point else (x[5:] * 40).clamp(-99, 99)
        z = z.to(dtype)
        with config.patch({"triton.persistent_reductions": not looped}):
            (source,) = test.compile(first, z, tol=0, backend=backend)
        test.assertIn(str(2**16 - 1 if dtype.itemsize <= 2 else 2**32 - 1), source)
        test.assertNotRegex(source, second_pass)
    # An index of more than 16 bits takes the int64.
    z = torch.zeros(2, 65537, dtype=torch.bfloat16, device=DEVICE)
    z[:, -1] = 1.0
    (source,) = test.compile(first, z, tol=0, backend=backend)
    test.assertIn(one_pass, source)
    # 256 + 1 is 256 in bf16, so the first element is a max, too.
    z = torch.full((64, 100), 256.0, dtype=torch.bfloat16, device=DEVICE)
    one = torch.zeros_like(z)
    one[:, 1] = 1.0
    fn = lambda z, one: (z + one).argmax(-1)  # noqa: E731
    test.compile(fn, z, one, expected=fn(z, one), tol=0, backend=backend)


def check_rdims_of_one_value(test: InductorBackendTestCase, backend: str) -> None:
    """Reductions of an rdim that holds one value n times
    (HelionKernel.reduce_one_value()). As reductions of the rdim, they took the
    values of the neighboring rows on the CuTe backend, or missed some of the n."""

    def reductions(rows):
        return (
            rows.sum(-1),
            rows.amax(-1),
            rows.amin(-1),
            rows.prod(-1),
            (rows > 0).any(-1),
            rows.argmax(-1),
            rows.var(-1),
            rows.softmax(-1),
        )

    def used_twice(x):
        rows = x.expand(64, 128)
        rows = rows * rows.sum(-1, keepdim=True)
        return rows.sum(-1)

    def of_integers(x):
        rows = x.expand(64, 129)
        return rows.sum(-1), rows.sum(-1, dtype=torch.int8), rows.prod(-1)

    def beside_the_row(x, y):
        x = x.expand_as(y)
        return x.sum(-1), y.sum(-1), (x * y).sum(-1)

    def by_index(x, y):
        # r + 4096 * x < 4096 * 32 as x < 32
        index = torch.arange(64 * 4096, device=x.device).view(64, 4096)
        return reductions(torch.where(index < 4096 * 32, x, y))

    def by_run(x):
        return x.expand(64, 4, 128).sum((1, 2)), x.expand(64, 4, 128).amax((1, 2))

    def over_runs(x, y):
        x = x.expand(4, 64, 128)
        return (x * y).sum((0, 2)), x.sum((0, 2)), x.amax((0, 2))

    def updated(x, y, s, m):
        total = s.expand_as(x).sum(-1, keepdim=True)
        m.copy_(m + total)
        return total, m, x + (y * s).sum(-1, keepdim=True), x.sum(0)

    def zeros(x):
        # 1 / 0.0 is inf, and 1 / -0.0 is -inf.
        return tuple(1 / x.expand(64, n).sum(-1) for n in (100, 128, 4096))

    def scattered(x, i):
        rows = x.expand(64, 128)
        out = torch.zeros(64, 128, device=x.device)
        return out.index_copy(0, i, rows * rows.sum(-1, keepdim=True)), rows.amax(-1)

    def added(x, i):
        rows = x.expand(64, 128)
        out = torch.zeros(64, 128, device=x.device)
        index = torch.cat((i[32:], i[:32]))
        total = rows.sum(-1, keepdim=True)
        return out.index_put((index,), rows * total, accumulate=True)

    x = torch.randint(-2, 3, (64, 1), device=DEVICE).float()
    special = x.clone()
    special[:3, 0] = torch.tensor([float("nan"), float("inf"), float("-inf")])
    y = torch.randint(-2, 3, (64, 128), device=DEVICE).float()
    with pin_config(block_sizes=[32]):
        for n in (128, 100):
            test.compile(
                lambda x, n=n: reductions(x.expand(64, n)),
                special,
                tol=1e-6,
                backend=backend,
            )
        test.compile(used_twice, x, backend=backend)
        # The sum passes the range of int32, and in int8 the count of 129 is -127.
        test.compile(of_integers, x.int() * 2**24 + 1, backend=backend)
        test.compile(beside_the_row, x, y, backend=backend)
    # A loop over the rdim.
    test.compile(by_index, special, x + 1, tol=1e-6, backend=backend)
    # With packets of 4 elements, a thread once added only one of each to the sum of x.
    packets = {"num_threads": [0, 32], "cute_vector_widths": [1, 4]}
    pins = packets if backend == "cute" else {}
    wide = torch.randint(-2, 3, (64, 4096), device=DEVICE).float()
    with (
        fresh_cache(),
        pin_config(block_sizes=[8, 1024], **pins) as pinned,
        config.patch({"triton.persistent_reductions": False}),
    ):
        test.compile(beside_the_row, x, wide, backend=backend)
    test.assertEqual(len(pinned), 1)
    test.compile(by_run, x[:, None] + y[:, :4, None], backend=backend)
    test.compile(over_runs, x, y.expand(4, 64, 128) * 1.0, backend=backend)
    test.compile(zeros, -torch.zeros(64, 1, device=DEVICE), backend=backend)
    # With tile_x of 128 or more lanes, a range of 128 without a reduction once took
    # them, and stored one element of each row.
    i = torch.randperm(64, device=DEVICE)
    with (
        fresh_cache(),
        pin_config(block_sizes=[128]) as pinned,
        config.patch(assert_indirect_indexing=False),
    ):
        test.compile(scattered, x, i, backend=backend)
        test.compile(added, x, i, backend=backend)
    test.assertGreaterEqual(len(pinned), 1)
    # In a loop that also sums over x, CuTe once added the sum to m 80 times.
    a, b = torch.randint(-2, 3, (2, 65536, 80), device=DEVICE).float()
    s, m = a[:, :1] + 1, b[:, :1] + 1
    expected = updated(a, b, s, m.clone())
    with config.patch({"triton.mix_order_reduction": True}):
        sources = test.compile(updated, a, b, s, m, expected=expected, backend=backend)
    (loop,) = (source for source in sources if "part0 = part0 + " in source)
    test.assertRegex(loop, r"\bin\d+\[tile_y, tile_x\] = ")


def check_index_comparisons(test: InductorBackendTestCase, backend: str) -> None:
    """Comparisons of an index that lose the tiles which cannot decide them
    (HelionKernel.compare_high_part()) select what they did, at pinned configs.
    Where one alone tells the lanes of an rdim apart, the rdim holds one value
    (HelionKernel.reduce_one_value())."""

    def lanes(a, b):
        i = torch.arange(384, device=a.device).view(48, 8)
        chosen = torch.where(i < 128, a, b)
        return chosen.sum(-1), chosen.amax(-1)

    # Another node of the kernel has the index than the one that compares it.
    def apart(a, b):
        i = realize(torch.arange(384, device=a.device)).view(48, 8)
        return torch.where(i < 128, a, b).sum(-1)

    def segments(a, b, c):
        x, r = (torch.arange(n, device=a.device) for n in (64, 8))
        chosen = torch.where(128 * (x[:, None] // 3) + x[:, None] + r < 640, a, b)
        return torch.cat([chosen, c.expand(64, 8)], 0).sum(-1)

    def constant_segments(a, b, c):
        i = torch.arange(0, 1024, 2, device=a.device).view(64, 8)
        tail = F.pad(c[0].expand(256), (256, 0)).view(64, 8)
        return (torch.where(i < 511, a, b) + tail).sum(-1)

    # The elements 127 and 128 are the last of one rdim and the first of the next.
    def bounds(a, b):
        i = torch.arange(384, device=a.device).view(48, 8)
        whole = torch.full((), 128, device=a.device)
        masks = (i <= 127, i > 127, whole > i, whole <= i, i <= 128, i >= 127)
        return [torch.where(mask, a, b).sum(-1) for mask in masks]

    a, b = torch.randn(2, 48, 1, device=DEVICE)
    values = torch.randn(3, 64, 1, device=DEVICE)
    with pin_config(block_sizes=[32]):
        test.compile(lanes, a, b, tol=1e-5, backend=backend)
        test.compile(apart, a, b, tol=1e-5, backend=backend)
        test.compile(
            bounds, torch.randn(48, 8, device=DEVICE), b, tol=1e-5, backend=backend
        )
        test.compile(segments, *values, tol=1e-5, backend=backend)
        test.compile(constant_segments, *values, tol=1e-5, backend=backend)

    def runs(a, b):
        i = torch.arange(48 * 4 * 12, device=a.device).view(48, 4, 12)
        return torch.where(i < 1152, a[:, None], b[:, None]).sum((1, 2))

    def moments(a, b):
        i = torch.arange(48 * 3136, device=a.device).view(48, 3136)
        return torch.var_mean(torch.where(i < 16 * 3136, a, b), -1)

    # One thread for all of tile_r, and tile_q on the launch's axis 0: the fold over
    # it takes four threads in a row.
    pins = {"num_threads": [32, 1], "loop_orders": [[1, 0]]}
    parts = torch.randn(2, 48, 12, device=DEVICE)
    with pin_config(block_sizes=[32, 16], **(pins if backend == "cute" else {})):
        test.compile(runs, *parts, tol=1e-5, backend=backend)
    with pin_config(block_sizes=[32, 16]):
        (source,) = test.compile(moments, a, b, tol=1e-4, backend=backend)
        test.assertNotIn("torch.sum(", source)

    def narrow(a, b):
        y, x = (torch.arange(n, device=a.device) for n in (8, 32))
        up = (32 * y[3:, None] + x).to(torch.uint8) < 64
        down = (224 - 32 * y[:5, None] + x).to(torch.uint8) < 224
        return [torch.where(mask, a, b).sum(-1) for mask in (up, down)]

    # The product wraps in int64 at 2, where the minimum is negative.
    def wraps(a, b):
        x, y = (torch.arange(n, device=a.device) for n in (16, 5))
        low = torch.minimum(x * (2**62 + 1), torch.full_like(x, 3))
        return torch.where(4 * y[:, None] + low < 4, a, b).sum(-1)

    a, b = torch.randn(5, 1, device=DEVICE), torch.randn(32, device=DEVICE)
    with pin_blocks(8):
        test.compile(narrow, a, b, tol=1e-5, backend=backend)
        test.compile(wraps, a, b[:16], tol=1e-5, backend=backend)


def check_split_axis(test: InductorBackendTestCase, backend: str) -> None:
    """MobileViT's unfold at a small shape: a cat of three [16, 4, 16, 40] bf16
    parts trimmed to 36 and copied to [16, 16, 3, 4, 36], beside a float sum
    over its first dim. The copy's y of 64 = 16 * k + s, which the stores
    divide by 16 and take modulo 16, is tiled as tile_w of 4 by tile_y of 16
    (HelionKernel.split_axes()): every load and store of it is a view. With
    float32 parts transposed in their last two dims, the stores divide x of
    576 = 16 * d + s instead, the innermost axis, whose runs of 16 float32
    values the split keeps whole 16-byte packets."""
    for dtype, transposed in ((torch.bfloat16, False), (torch.float32, True)):
        parts = [
            torch.randn(16, 4, 40, 16, device=DEVICE, dtype=dtype).transpose(2, 3)
            if transposed
            else torch.randn(16, 4, 16, 40, device=DEVICE, dtype=dtype)
            for _ in range(3)
        ]

        def unfold(a, b, c):
            cat = torch.cat([F.pad(p, (0, -4)) for p in (c, b, a)])
            out = cat.view(3, 16, 4, 16, 36).permute(1, 3, 0, 2, 4).contiguous()
            return out.view(256, 432), out.view(256, 432).float().sum(0)

        tol = 1e-2 if dtype == torch.bfloat16 else 1e-4
        sources = test.compile(unfold, *parts, tol=tol, backend=backend)
        (copy,) = [source for source in sources if "tile_w" in source]
        if transposed:
            # The innermost x of 576 splits too: each part's runs of 16
            # float32 values along it stay whole 16-byte packets.
            test.assertIn(
                "for tile_z, tile_y, tile_w, tile_x in hl.tile([16, 4, 36, 16]):",
                copy,
            )
        else:
            test.assertIn(
                "for tile_z, tile_w, tile_y, tile_x in hl.tile([16, 4, 16, 36]):",
                copy,
            )
        test.assertNotIn("//", copy)


def check_sliding_window_unfold(test: InductorBackendTestCase, backend: str) -> None:
    """A 1D sliding-window unfold over [4096, 192, 7] tiles where tile_y has
    unit stride and tile_z + tile_x selects the span: span_subscript() emits a
    2D view [span, tile_y] with extra_mask aligned to [tile_z, tile_x, 1] and
    load() permutes back to [tile_z, tile_y, tile_x], matching eager on both
    Triton and CuTe."""
    b, seq, chan, win = 16, 256, 192, 7
    pad = (win - 1) // 2
    x = torch.randn(b * seq, chan, device=DEVICE, dtype=torch.bfloat16)

    def unfold(x):
        unsq = x.view(b, seq, chan).permute(0, 2, 1).contiguous().unsqueeze(-1)
        padded = torch.ops.aten.constant_pad_nd.default(unsq, [0, 0, pad, pad], 0.0)
        i_l = torch.ops.prims.iota.default(
            seq,
            start=0,
            step=1,
            dtype=torch.int64,
            device=x.device,
            requires_grad=False,
        ).unsqueeze(0)
        i_k = torch.ops.prims.iota.default(
            win,
            start=0,
            step=1,
            dtype=torch.int64,
            device=x.device,
            requires_grad=False,
        ).unsqueeze(-1)
        idx = (i_l + i_k).unsqueeze(-1).unsqueeze(-1)
        zero = torch.ops.aten.full.default(
            [1, 1], 0, dtype=torch.int64, layout=torch.strided, device=x.device
        )
        gathered = torch.ops.aten.index.Tensor(padded, [None, None, idx, zero])
        return (
            gathered.permute(0, 1, 2, 4, 3, 5)
            .view(b, chan * win, seq)
            .permute(0, 2, 1)
            .view(b, seq, chan, win)
            .contiguous()
        )

    (source,) = test.compile(unfold, x, tol=0, backend=backend)
    test.assertIn(
        "[(-3) + tile_x.index + tile_z.index.reshape([tile_z, 1]), tile_y]",
        source,
    )
    test.assertIn(".permute(0, 2, 1)", source)


def check_split_axes(test: InductorBackendTestCase, backend: str) -> None:
    """MobileViT's fold after a LayerNorm at a small shape: a LayerNorm over 48
    channels of [128, 16, 48], whose result goes back to patches as
    view(32, 4, 16, 48).permute(0, 3, 2, 1) and view(-1, 4, 2, 2).permute(0, 2,
    1, 3). The normalize's store divides z of 128 by 32 and 64 and x of 16 by
    4, and its per-(z, x) statistics are read in runs of 16 along x: z is tiled
    as three tiles and x as two (HelionKernel.split_axes()), the runs of four
    float32 statistics a 16-byte packet each, and every load and store is a
    view."""
    x, a = (
        torch.randn(128, 16, 48, device=DEVICE, dtype=torch.bfloat16) for _ in range(2)
    )
    w, b = (torch.randn(48, device=DEVICE, dtype=torch.bfloat16) for _ in range(2))

    def fold(x, a, w, b):
        h = F.layer_norm((x + a).float(), (48,), w.float(), b.float())
        h = h.to(torch.bfloat16).view(32, 4, 16, 48)
        h = h.permute(0, 3, 2, 1).contiguous().view(-1, 4, 2, 2)
        return h.permute(0, 2, 1, 3).contiguous().view(32, 48, 8, 8)

    sources = test.compile(fold, x, a, w, b, tol=2e-2, backend=backend)
    (normalize,) = [source for source in sources if "tile_w" in source]
    test.assertIn(
        "for tile_v, tile_w, tile_z, tile_y, tile_u, tile_x in "
        "hl.tile([2, 2, 32, 48, 4, 4]):",
        normalize,
    )
    test.assertNotIn("//", normalize)
    test.assertNotIn("%", normalize)


def max_pool_offsets(x, kernel_size, stride, padding):
    """The int8 offsets of a max pool's maxima within their windows, as
    Inductor's low-memory max pool stores them: kh * kernel_size + kw."""
    _, indices = F.max_pool2d(
        x, kernel_size, stride, padding, ceil_mode=True, return_indices=True
    )
    width = x.shape[-1]
    ph = torch.arange(indices.shape[-2], device=x.device).view(-1, 1)
    pw = torch.arange(indices.shape[-1], device=x.device).view(1, -1)
    kh = indices // width - (ph * stride - padding)
    kw = indices % width - (pw * stride - padding)
    return (kh * kernel_size + kw).to(torch.int8)


def max_pool_gradient(
    kernel_size, stride, padding, start=0.0, dtype=torch.float32, computed=False
):
    """max_pool2d_with_indices_backward as torch._decomp writes it, over the
    offsets of Inductor's low-memory max pool, then the ReLU backward's where
    and the bias gradient's sum (better-benchmark's sum_cf864ca94168). An
    unbatched [C, H, W] mask takes the decomposition's unsqueezed form;
    `computed` offsets are a value of the graph rather than its input."""

    def fn(grad, offsets, mask):
        if computed:
            offsets = offsets.flip(-1).flip(-1)
        *batch, c, h, w = mask.shape
        b = batch[0] if batch else 1
        ph, pw = grad.shape[-2:]
        indices = torch.ops.prims._low_memory_max_pool_offsets_to_indices.default(
            offsets,
            [kernel_size] * 2,
            [h, w],
            [stride] * 2,
            [padding] * 2,
            [1, 1],
        )
        if not batch:
            grad, indices = grad.unsqueeze(0), indices.unsqueeze(0)
        full = torch.full((b * c, h * w), start, dtype=dtype, device=grad.device)
        g = grad.contiguous().view(b * c, ph * pw).to(dtype)
        index = indices.contiguous().view(b * c, ph * pw)
        y = torch.scatter_add(full, 1, index, g).view(*batch, c, h, w)
        y = y.to(grad.dtype) if dtype.is_floating_point else y.float()
        y = torch.where(mask, torch.zeros((), dtype=y.dtype, device=y.device), y)
        return y, y.sum([0, 2, 3] if batch else [1, 2]).float()

    return fn


# The max pools whose gradient check_max_pool_gradient() gathers, and those it
# leaves to the scatter: kernel, stride, padding, input size, the full's fill,
# the scatter's dtype.
MAX_POOL_GATHERS = (
    (2, 2, 0, (2, 16, 8, 8), 0.0, torch.float32),
    (3, 3, 1, (2, 16, 10, 7), 0.0, torch.float32),
    (2, 2, 0, (16, 8, 2), 0.0, torch.float32),
    (2, 2, 0, (1, 16, 4, 4), 0.0, torch.float32),
)
MAX_POOL_SCATTERS = (
    (3, 2, 1, (2, 16, 9, 7), 0.0, torch.float32),
    (2, 2, 0, (2, 16, 8, 8), 1.0, torch.float32),
    (2, 2, 0, (2, 16, 8, 8), -0.0, torch.float32),
    (2, 2, 0, (2, 16, 8, 8), 0, torch.int64),
)


def check_max_pool_gradient(
    test: InductorBackendTestCase, backend: str, cases: tuple = MAX_POOL_GATHERS
) -> None:
    """A max pool's gradient, scattered at its offsets' indices into zeros, is
    a gather where its windows do not overlap
    (helion.inductor.lowering.max_pool_gradient): no atomic add. Kernel 2
    and stride 2 over a channels-last bf16 [2, 16, 8, 8] puts each input
    position in one window, and the gather sits in the consumers' kernel,
    beside the where and the sum over [0, 2, 3]; so does kernel 3, stride 3
    and padding 1 over a non-square [2, 16, 10, 7]; an unbatched [16, 8, 2]
    takes the decomposition's unsqueezed form; -0.0 gradients come out +0.0,
    as from the scatter into +0.0. Overlapping windows (kernel 3,
    stride 2), a scatter into ones, into -0.0 (whose untouched zeros keep
    their sign) and of int64 values keep Inductor's scatter (cases
    MAX_POOL_SCATTERS: a test of their own, as each case is a compile)."""
    cl = torch.channels_last
    for kernel_size, stride, padding, size, start, dtype in cases:
        x = torch.randn(*size, device=DEVICE)
        memory_format = cl if len(size) == 4 else torch.contiguous_format
        x = x.to(memory_format=memory_format)
        offsets = max_pool_offsets(x, kernel_size, stride, padding)
        grad = torch.randn(offsets.shape, device=DEVICE, dtype=torch.bfloat16)
        mask = torch.rand(*size, device=DEVICE) < 0.5
        if not dtype.is_floating_point:
            grad = torch.randint(-100, 100, offsets.shape, device=DEVICE)
        elif len(size) == 3:
            # Unbatched, of pooled width 1 and float32 (a graph input whose
            # strides Inductor knows): a contiguous [16, 4, 1] has stride[1]
            # 1, which Inductor's lowering reads as channels-last in 4-D.
            grad = grad.float()
        elif size[0] == 1:
            # -0.0 gradients where the mask keeps them: +0.0, as the scatter
            # added them into +0.0, not -0.0.
            grad = torch.full(offsets.shape, -0.0, device=DEVICE)
            mask = torch.zeros(*size, device=DEVICE, dtype=torch.bool)
        fn = max_pool_gradient(kernel_size, stride, padding, start, dtype)
        # The index is indirect: no device assert of it (Inductor's check_bounds),
        # which a Helion kernel does not make, for the scatter and the gather.
        with config.patch(assert_indirect_indexing=False):
            sources = test.compile(
                fn,
                grad.to(memory_format=memory_format),
                offsets.to(memory_format=memory_format),
                mask.to(memory_format=memory_format),
                tol=2e-2,
                backend=backend,
            )
        code = "\n".join(sources)
        negative_zero = math.copysign(1.0, start) < 0
        overlapping = stride < kernel_size
        if start != 0 or negative_zero or overlapping or not dtype.is_floating_point:
            # The scatter stays: atomic adds, or for int64 an extern scatter.
            test.assertTrue(
                "hl.atomic_add(" in code or "aten.scatter_reduce_" in test.code
            )
            if negative_zero:
                expected = fn(grad.float(), offsets, mask)[0]
                test.assertEqual(test.result[0].signbit(), expected.signbit())
            continue
        test.assertNotIn("hl.atomic_add(", code)
        # The gather compares each window's int8 offset, in int32, with the
        # position's own offset in its window (window_gather()); the windows of
        # 2 x 2 pools over even inputs need no clamp (torch.minimum), the
        # padded kernel 3 / stride 3 pool's do.
        (gather,) = [s for s in sources if "torch.int32" in s]
        test.assertIn("torch.where(", gather)
        test.assertIn("torch.sum(", gather)
        test.assertEqual("torch.minimum(" in gather, padding > 0)
        if size[0] == 1:
            expected = fn(grad, offsets, mask)[0]
            test.assertEqual(test.result[0].signbit(), expected.signbit())
            test.assertFalse(test.result[0].signbit().any())


def check_max_pool_gradient_computed_offsets(
    test: InductorBackendTestCase, backend: str
) -> None:
    """Offsets that the graph computes, not its input: Inductor's own
    max_pool2d_with_indices_backward lowering gathers over the decoded
    indices, clamping each window index (helion.inductor.lowering.
    max_pool_gradient reads only a graph input's offsets)."""
    cl = torch.channels_last
    x = torch.randn(2, 16, 8, 8, device=DEVICE).to(memory_format=cl)
    offsets = max_pool_offsets(x, 2, 2, 0).to(memory_format=cl)
    grad = torch.randn(offsets.shape, device=DEVICE, dtype=torch.bfloat16)
    mask = (torch.rand(2, 16, 8, 8, device=DEVICE) < 0.5).to(memory_format=cl)
    with config.patch(assert_indirect_indexing=False):
        sources = test.compile(
            max_pool_gradient(2, 2, 0, computed=True),
            grad.to(memory_format=cl),
            offsets,
            mask,
            tol=2e-2,
            backend=backend,
        )
    code = "\n".join(sources)
    test.assertNotIn("hl.atomic_add(", code)
    test.assertIn("torch.minimum(", code)


def check_max_pool_gradient_written_indices(
    test: InductorBackendTestCase, backend: str
) -> None:
    """A max pool's decoded indices written in place before the full and the
    scatter_add: a user Triton kernel swaps each pair of windows' indices,
    which Inductor's reinplacing points at the indices' buffer. The scatter
    then adds each window's gradient at its neighbor's max, where the gather
    looks for an input position in its own window alone: the scatter stays,
    and the result is eager's. (Triton is imported here: the lanes without
    it, Metal's and TPU's, collect this module too.)"""
    if backend == "cute" and not _has_cute_dsl():
        test.skipTest("requires CuTeDSL")
    import triton
    import triton.language as tl

    @triton.jit
    def swap_index_pairs(ptr, n, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        values = tl.load(ptr + (offsets ^ 1), mask=offsets < n)
        tl.debug_barrier()
        tl.store(ptr + offsets, values, mask=offsets < n)

    cl = torch.channels_last
    x = torch.randn(2, 16, 8, 8, device=DEVICE).to(memory_format=cl)
    offsets = max_pool_offsets(x, 2, 2, 0).to(memory_format=cl)
    grad = torch.randn(offsets.shape, device=DEVICE).to(memory_format=cl)
    mask = (torch.rand(2, 16, 8, 8, device=DEVICE) < 0.5).to(memory_format=cl)

    def fn(grad, offsets, mask):
        b, c, h, w = mask.shape
        indices = torch.ops.prims._low_memory_max_pool_offsets_to_indices.default(
            offsets, [2, 2], [h, w], [2, 2], [0, 0], [1, 1]
        )
        index = indices.contiguous().view(b * c, -1)
        swap_index_pairs[(triton.cdiv(index.numel(), 64),)](
            index, index.numel(), BLOCK=64
        )
        full = torch.full((b * c, h * w), 0.0, device=grad.device)
        y = torch.scatter_add(full, 1, index, grad.contiguous().view(b * c, -1))
        y = torch.where(mask, 0.0, y.view(b, c, h, w))
        return y, y.sum([0, 2, 3])

    expected = fn(grad, offsets, mask)
    with (
        helion_config.patch(backend=backend),
        config.patch(assert_indirect_indexing=False),
    ):
        result, codes = run_and_get_code(
            test.torch_compile(fn, fullgraph=True), grad, offsets, mask
        )
    test.assertEqual(result, expected, atol=1e-4, rtol=1e-4)
    test.assertIn("hl.atomic_add(", "\n".join(codes))


@skipIfNotCUDA()
@onlyBackends(["triton", "cute"])
class TestInPlaceCopies(InductorBackendTestCase):
    def test_a_value_that_reads_its_target_elsewhere(self):
        # One kernel of the value and the copy loaded elements that others of its
        # CTAs had stored: 1.7 of 4.2 million sums were wrong.
        def transpose(x):
            x.copy_(x.t() + 1)

        def shift(x):
            x[1:].copy_((x * 2)[:-1])

        x = torch.randint(-3, 4, (2048, 2048), device=DEVICE).float()
        for fn in (transpose, shift):
            with self.subTest(fn=fn.__name__):
                expected, result = x.clone(), x.clone()
                fn(expected)
                self.torch_compile(fn, fullgraph=True)(result)
                self.assertEqual(result, expected, atol=0, rtol=0)


@skipIfNotCUDA()
@onlyBackends(["triton", "cute"])
class TestLoopOrders(InductorBackendTestCase):
    """Two kernels of reductions over r that pass over x in two orders. In a searched
    graph one of them takes the order of the other (match_loop_order()), and they fuse."""

    def setUp(self):
        super().setUp()
        self.skip_searches()

    def test_reductions_of_what_the_first_one_computes(self):
        a = torch.randn(300, 7, 129, device=DEVICE)
        w = torch.randn(7, 300, 129, device=DEVICE)

        def centered(a, w):
            y = a - a.mean(-1, keepdim=True)
            turned = y.permute(1, 0, 2)
            return y, turned.sum(-1), (turned * w).amax(-1)

        sources = self.compile(centered, a, w, tol=1e-3, backend=_get_backend())
        self.assertEqual(len(sources), 1)

    def test_an_update_in_place(self):
        a = torch.randn(300, 7, 129, device=DEVICE)

        def updated(a):
            old = a.permute(1, 0, 2).sum(-1)
            y = 3 * a - a.mean(-1, keepdim=True)
            a.copy_(y)
            return old, y.permute(1, 0, 2).sum(-1)

        expected = updated(after := a.clone())
        sources = self.compile(
            updated, a, expected=expected, tol=1e-3, backend=_get_backend()
        )
        self.assertEqual(len(sources), 1)
        self.assertEqual(a, after, atol=1e-5, rtol=1e-5)

    def test_values_rounded_to_their_buffer(self):
        # y is 1 - 2**-12 in float32, which bf16 and fp16 round to 1. An integer sum of
        # the float32 values adds up zeros.
        def fn(a):
            y = a - a.mean(-1, keepdim=True) * 2**-12
            return y, y.permute(1, 0, 2).sum(-1, dtype=torch.int32)

        for dtype in (torch.bfloat16, torch.float16):
            a = torch.ones(300, 7, 129, device=DEVICE, dtype=dtype)
            with self.subTest(dtype=dtype):
                sources = self.compile(
                    fn, a, expected=fn(a), tol=0, backend=_get_backend()
                )
                self.assertEqual(len(sources), 1)

    def test_a_later_reader_of_rounded_values(self):
        # The last result can join once the two reductions are one kernel, and reads y
        # from there.
        def fn(a, w):
            y = a - a.mean(-1, keepdim=True) * 2**-12
            s = (y.transpose(0, 1) * w).sum(-1)
            return y, s, (y + s.t()[..., None]).int()

        a = torch.ones(300, 7, 129, device=DEVICE, dtype=torch.bfloat16)
        w = torch.zeros(7, 300, 129, device=DEVICE, dtype=torch.bfloat16)
        sources = self.compile(
            fn, a, w, expected=fn(a, w), tol=0, backend=_get_backend()
        )
        self.assertEqual(len(sources), 1)
        self.assertTrue((self.result[2] == 1).all())

    def test_sums_over_x_read_what_the_buffer_holds(self):
        # Inductor's plan loads y for these sums. Here they are in the kernel that
        # computes y.
        def fn(a):
            y = a - a.mean(-1, keepdim=True) * 2**-12
            sums = y.int().float().sum(0), (y * a).int().float().sum(0)
            return y, *sums, y.int().sum(-1)

        a = torch.ones(65536, 384, device=DEVICE, dtype=torch.bfloat16)
        options = {"split_reductions": True, "triton.mix_order_reduction": True}
        # Triton can need minutes for such a loop over larger blocks of rows.
        with config.patch(options), pin_blocks(1):
            self.compile(fn, a, expected=fn(a), tol=0, backend=_get_backend())
        self.assertTrue((self.result[1] == 65536).all())

    def test_only_what_was_loaded_is_rounded(self):
        # Both sums read the float32 value of z in Inductor's kernels, too, and the second
        # one joins for y.
        def fn(a, b):
            y = a - a.mean(-1, keepdim=True)
            z = b - 2**-10
            p = z.sum(-1, dtype=torch.int32)
            return y, z, (z + y.transpose(0, 1)).sum(-1, dtype=torch.int32) - p

        a = torch.ones(300, 7, 128, device=DEVICE)
        b = torch.ones(7, 300, 128, device=DEVICE, dtype=torch.bfloat16)
        sources = self.compile(
            fn, a, b, expected=fn(a, b), tol=0, backend=_get_backend()
        )
        self.assertEqual(len(sources), 1)
        self.assertTrue((self.result[2] == 0).all())

    def test_the_mean_of_large_values(self):
        # A kernel that loops over r adds up a / 2048, and one that reads r as one block
        # adds up a, whose sum is infinite.
        def fn(a, w):
            v, m = torch.var_mean(a, -1, correction=0, keepdim=True)
            return v, m, ((a - m).permute(1, 0, 2) * w).sum(-1)

        a = torch.full((64, 16, 2048), 2.0**120, device=DEVICE)
        w = torch.ones(16, 64, 2048, device=DEVICE)
        self.compile(fn, a, w, expected=fn(a, w), tol=0, backend=_get_backend())


@skipIfNotCUDA()
@onlyBackends(["triton", "cute"])
class TestStridedInputs(InductorBackendTestCase):
    def test_views_that_leave_their_input(self):
        def fn(one, two, i):
            past = two.as_strided((3,), (2,))
            return (
                one.as_strided((3,), (1,)) + 1,
                # Starts two elements before `one`.
                one.as_strided((4,), (1,), 0) + 1,
                torch.as_strided_copy(one, (3,), (2,)) + 1,
                two.as_strided((2, 3), (3, 1)) + 1,
                past.sum(),
                one.as_strided((3,), (1,))[i],
                torch.cat([past * 2, two]),
                F.pad(past, (1, 2)) + 1,
            )

        data = torch.arange(1.0, 13.0, device=DEVICE)
        one, two = data[2:3], data[4:6]
        i = torch.tensor([2, 0, 1, 2], device=DEVICE)
        with config.patch(assert_indirect_indexing=False):
            self.compile(
                fn, one, two, i, expected=fn(one, two, i), backend=_get_backend()
            )

    def test_a_part_of_a_computed_value(self):
        # The views count from the start of the value's storage, not of the part.
        def fn(x, a, wide, w, v):
            y, z = x * 2, a + 1
            return (
                y[512:].as_strided((8,), (1,), 0) + 1,
                y[::2].as_strided((8,), (3,), 520) + 1,
                y[512:].as_strided((8,), (1,)) + 1,
                y.split(256)[1][2:].as_strided((8,), (1,), 0) + 1,
                y.view(2, 512).unbind(0)[1].as_strided((8,), (3,), 520) + 1,
                torch.as_strided_copy(z.t()[5:9], (6, 3), (2, 7), 1) + 1,
                (a[:, :1] - 1).expand(16, 16).as_strided((6,), (2,), 1) + 1,
                # Inductor pads rows of this length in buffers of its own choice.
                (wide * 2)[8:].as_strided((2, 1031), (1031, 1), 0) + 1,
                torch.as_strided_copy((wide * 3)[8:], (2, 1031), (1031, 1), 0) + 1,
                torch.as_strided_copy(wide * 5, (2, 1031), (1031, 1), 0) + 1,
                # The view counts elements of half the size.
                (x * 7)[512:].view(torch.int16).as_strided((8,), (1,), 1) + 1,
                torch.mv(w, v)[6:].as_strided((4,), (1,), 0) + 1,
            )

        args = [
            torch.randint(-8, 9, size, device=DEVICE).float()
            for size in ((1024,), (16, 16), (16, 1031), (16, 64), (64,))
        ]
        self.compile(fn, *args, expected=fn(*args), backend=_get_backend(), tol=0)

    def test_a_dynamic_input_shorter_than_its_view(self):
        def fn(x):
            return x.as_strided((3,), (1,)).flip(0) + 1

        data = torch.arange(6.0, device=DEVICE)
        compiled = self.torch_compile(fn, fullgraph=True, dynamic=True)
        for size in (6, 2, 4):
            self.assertEqual(compiled(data[:size]), fn(data[:size]))

    def test_a_view_at_a_dynamic_offset(self):
        def fn(x, y, start):
            n = y.size(0)
            return x.as_strided((32,), (1,), n)[start - n : start + 3 - n] + 1

        x, y = torch.arange(64, device=DEVICE)[24:25], torch.zeros(9, device=DEVICE)
        for start in (7, 31):
            # Before x and past it. From the second length on y is dynamic, and
            # `start` would be, too, if Dynamo still knew the first one.
            torch._dynamo.reset()
            compiled = self.torch_compile(
                functools.partial(fn, start=start), fullgraph=True
            )
            for size in (5, 7, 6):
                got = compiled(x, y[:size]).tolist()
                self.assertEqual(got, [start + 1, start + 2, start + 3])

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_a_view_at_an_offset_that_a_kernel_computes(self):
        def fn(x):
            y = x.flip(0) + 1
            n = y[0].item()
            torch._check(n >= 0)
            torch._check(n <= 7)
            return y, x.as_strided((16,), (1,), n)[7 - n : 10 - n] + 1

        data = torch.arange(64, device=DEVICE)
        for size in (1, 2):
            torch._dynamo.reset()
            got = self.torch_compile(fn, fullgraph=True)(data[:size])
            self.assertEqual([t.tolist() for t in got], [[2, 1][-size:], [8, 9, 10]])


def check_one_hot(test: InductorBackendTestCase, backend: str) -> None:
    """The decomposition of one_hot asserts on the device that all class ids are in
    range. A failed assertion is in test_device_assertions.py: it ends the process."""
    x = torch.arange(96, device=DEVICE).view(12, 8) % 10
    # 4,096 ids of rows that are not contiguous: a loop accumulates the two checks.
    rows = torch.arange(32 * 129, device=DEVICE).view(32, 129) % 1000
    for fn, ids in (
        (lambda x: F.one_hot(x, 10), x),
        (lambda x: F.one_hot(x, 10).float().sum(0), x),
        (lambda x: F.one_hot(x[:, 1:], 1000).sum((0, 1)), rows),
        (lambda x: F.one_hot(x[:, 1:4], 10), x),
        (lambda x: F.one_hot(x, 10), x[:0]),
    ):
        sources = test.compile(fn, ids, expected=fn(ids), tol=0, backend=backend)
        checks = "\n".join(sources).count("torch._assert_async(")
        test.assertEqual(checks, 2)


def check_message_of_an_assertion(test: InductorBackendTestCase, backend: str) -> None:
    """The source of a kernel is rewritten and put into a string of the module that
    calls it: a message comes through as it is."""
    message = 'row __arg0__ of __arg99__: """" 100% \\n \n {x}'

    def fn(x: torch.Tensor) -> torch.Tensor:
        torch._assert_async(torch.all(x >= 0), message)
        return x * 2

    x = torch.arange(96.0, device=DEVICE)
    sources = test.compile(fn, x, expected=x * 2, tol=0, backend=backend)
    messages = [
        call.args[1].value
        for source in sources
        for call in ast.walk(ast.parse(ast.literal_eval(f'"""{source}"""')))
        if isinstance(call, ast.Call)
        and ast.unparse(call.func).endswith("_assert_async")
    ]
    test.assertEqual(messages, [message])


@skipIfNotCUDA()
@onlyBackends(["triton", "cute"])
class TestBucketize(InductorBackendTestCase):
    def setUp(self):
        super().setUp()
        # Without tuning ATen searches on Triton, and on CuTe where no probe waits for
        # another. The kernels that tuning would start from run without it, too.
        self.enterContext(
            patch.object(
                bucketize_lowering,
                "_outruns_untuned_kernel",
                lambda edges, values: False,
            )
        )

    def test_bucketize(self):
        def fn(x, edges):
            return (
                torch.bucketize(-x, edges),
                torch.bucketize(-x, edges, right=True, out_int32=True),
                torch.bucketize(x, edges[:0]),
                torch.bucketize(x, edges[:2], right=True),
                torch.bucketize(x + 0.0001, edges),
            )

        edges = torch.tensor([-2.0, 0, 0, 1, 3, 5], device=DEVICE)
        x = torch.tensor(
            [float("nan"), float("inf"), -float("inf"), -5, -3, -1, -0.0, 0, 1, 2, 3],
            device=DEVICE,
        )
        for dtype in (torch.float32, torch.float16):
            # x + 0.0001 is searched as computed, in fp32.
            self.compile(
                fn,
                x.to(dtype),
                edges.to(dtype),
                expected=fn(x, edges),
                backend=_get_backend(),
            )
            self.assertNotIn("aten.bucketize.Tensor(", self.code)

    @skipIfRefEager(
        "ref mode binds add_kernel without the host function that is traced"
    )
    def test_a_search_stays_out_of_a_helion_kernel(self):
        # As a part of add_kernel's epilogue it would not compile (search_apart()).
        def behind(x, y, edges):
            return torch.bucketize(add_kernel(x, y), edges)

        def behind_relu(x, y, edges):
            return torch.bucketize(add_kernel(x, y).relu(), edges)

        x, y = torch.randn(64, 128, device=DEVICE), torch.randn(64, 128, device=DEVICE)
        args = (x, y, torch.linspace(-2, 2, 31, device=DEVICE))
        for fn in (behind, behind_relu):
            self.compile(fn, *args, expected=fn(*args), backend=_get_backend())
            self.assertIn("binary_search(", self.code)

    def test_a_search_and_its_neighbors_read_one_value(self):
        # fp16 holds y as 1.0, which eager finds at edge 0. The kernel holds
        # 1 + 2**-12, behind edge 0. A position for the one minus the other would
        # be below -1, and its sqrt NaN.
        def fn(search, x, edges):
            y = x + 2**-12
            i = torch.bucketize(search(y), edges)
            return y, i, torch.sqrt(1 + i.float() - y[: len(i)].float())

        x = torch.ones(1000, device=DEVICE, dtype=torch.float16)
        edges = torch.tensor([1.0, 2.0], device=DEVICE, dtype=torch.float16)
        for search, as_computed in (
            (lambda y: y, True),
            (torch.abs, True),
            # The kernel over half of y loads it from the buffer.
            (lambda y: y.chunk(2)[0], False),
        ):
            compiled = functools.partial(fn, search)
            expected = compiled(x, edges)
            if as_computed:
                expected = (expected[0], *compiled(x.float(), edges.float())[1:])
            self.compile(compiled, x, edges, expected=expected, backend=_get_backend())

    def test_a_value_behind_a_reduction_is_searched_as_stored(self):
        # The kernel of the reduction stores 1 + 2**-12 as 1.0, which is at edge 0.
        def fn(x, edges):
            return torch.bucketize(x.amax(-1) + 2**-12, edges)

        x = torch.ones(64, 512, device=DEVICE, dtype=torch.float16)
        edges = torch.arange(1, 5, device=DEVICE).half()
        self.compile(fn, x, edges, expected=fn(x, edges), backend=_get_backend())
        self.assertIn("binary_search(", self.code)

    def test_values_among_their_own_fp32_copies(self):
        # Neither the values nor the edges are rounded, or both are.
        def fn(x):
            y = x.amax(-1) + 2**-12
            return torch.bucketize(y, y.float(), right=True)

        x = torch.arange(1, 65, device=DEVICE).half()[:, None].repeat(1, 512)
        self.compile(fn, x, expected=fn(x), backend=_get_backend())
        self.assertIn("binary_search(", self.code)

    def test_a_query_without_dims_beside_rows_of_edges(self):
        # Compared in fp16, y would be at edge 0, and the root NaN.
        def fn(s, rows):
            y = s + 2**-12
            i = torch.searchsorted(rows, y.expand(len(rows), 1))
            return i, torch.sqrt(1 + i.float() - y.float())

        s = torch.tensor(1.0, device=DEVICE, dtype=torch.float16)
        rows = torch.tensor([[1.0, 2.0]] * 64, device=DEVICE, dtype=torch.float16)
        expected = fn(s.float(), rows.float())
        self.compile(fn, s, rows, expected=expected, backend=_get_backend())
        self.assertIn("binary_search(", self.code)

    def test_a_search_under_emulation_takes_the_stored_value(self):
        # Inductor does not round the result of torch.add with an alpha.
        def fn(x, edges):
            y = torch.add(x, x, alpha=2**-12)
            return torch.bucketize(y, edges), torch.searchsorted(edges, y)

        x = torch.ones(64, device=DEVICE, dtype=torch.float16)
        edges = torch.tensor([1.0, 2.0], device=DEVICE, dtype=torch.float16)
        result, _ = self.under_emulation(fn, x, edges, backend=_get_backend())
        self.assertEqual(result, fn(x, edges))

    def test_queries_round_to_the_dtype_of_the_edges(self):
        # As fp16, 2049 is 2048, which eager finds at the first edge.
        edges = torch.tensor([2048, 2052], device=DEVICE, dtype=torch.float16)
        for x in (
            torch.arange(2040, 2060, device=DEVICE),
            torch.tensor(2049.0, device=DEVICE, dtype=torch.float64),
        ):
            with self.subTest(dtype=x.dtype):
                self.compile(
                    torch.bucketize,
                    x,
                    edges,
                    expected=torch.bucketize(x, edges),
                    backend=_get_backend(),
                )

    def test_padding_searches_inside_the_edges(self):
        # One kernel computes the search, for both pads. 100,000 edges for each of a million
        # rows of padding would be far outside of the GPU's memory.
        rows = torch.rand(16, 100000, device=DEVICE).sort().values
        x = torch.rand(16, 4, device=DEVICE)
        for dtype in (torch.int64, torch.int32):
            with self.subTest(dtype=dtype):
                search = functools.partial(
                    torch.searchsorted, out_int32=dtype == torch.int32
                )

                def padded(rows, x, search=search):
                    i = search(rows, x)
                    return F.pad(i, (0, 0, 1, 2**20)), F.pad(i.t(), (1, 2**20))

                expected = padded(rows, x)
                self.compile(padded, rows, x, expected=expected, backend=_get_backend())
                self.assertIn("binary_search(", self.code)

    def test_searches_over_powers_of_two(self):
        # More queries than threads: a search that does not look ahead.
        def fn(x, edges, rows):
            return (
                torch.bucketize(x, edges),
                torch.bucketize(x, edges, right=True),
                torch.searchsorted(rows, x.view(2, -1), out_int32=True),
                torch.searchsorted(rows, x.view(2, -1), right=True),
            )

        edges = torch.arange(256, device=DEVICE) // 2 + 0.0
        edges[-3:] = float("nan")
        rows = torch.arange(2048, device=DEVICE).view(2, 1024) / 8
        # Room for values between the first two edges, which edges[0] decides.
        edges[0] -= 1
        rows[:, 0] -= 1
        x = torch.randint(-4, 520, (2**19,), device=DEVICE) / 2
        x[:3] = torch.tensor([float("nan"), float("inf"), -float("inf")])
        self.compile(
            fn, x, edges, rows, expected=fn(x, edges, rows), backend=_get_backend()
        )
        self.assertIn("binary_search(", self.code)
        self.assertNotIn("lookahead=True", self.code)

    def test_searchsorted_mixed(self):
        def fn(x, edges):
            return torch.searchsorted(edges, x + 0.0001)

        edges = torch.ones(1, device=DEVICE)
        x = torch.ones(17, device=DEVICE, dtype=torch.float16)
        self.compile(fn, x, edges, expected=fn(x, edges), backend=_get_backend())
        self.assertIn("aten.searchsorted.Tensor(", self.code)

    def test_bucketize_mixed(self):
        def fn(x, edges):
            return torch.bucketize(x, edges), torch.bucketize(edges, x, right=True)

        # In fp16 all of them would be 1.
        x = torch.ones(17, device=DEVICE, dtype=torch.float16)
        for edges in ([1.0001], [0.9999, 1.0001]):
            edges = torch.tensor(edges, device=DEVICE)
            self.compile(fn, x, edges, expected=fn(x, edges), backend=_get_backend())
            self.assertNotIn("aten.bucketize.Tensor(", self.code)

    def test_bucketize_dtype_view(self):
        def fn(x, edges):
            b = edges.view(torch.int32)
            return torch.bucketize(x, b), torch.searchsorted(b, x)

        edges = torch.tensor([1.0, 2.0, 3.0], device=DEVICE)
        x = torch.full((17,), 1070000000, device=DEVICE, dtype=torch.int32)
        self.compile(
            fn,
            x,
            edges,
            expected=fn(x, edges),
            backend=_get_backend(),
            expect_helion=False,
        )
        self.assertNotIn("binary_search(", self.code)

    def test_bucketize_negative_offset(self):
        def fn(x, edges):
            return torch.bucketize(x, edges.as_strided((3,), (1,), 0))

        edges = torch.tensor([1.0, 2.0, 3.0], device=DEVICE)[2:]
        x = torch.full((17,), 1.5, device=DEVICE)
        self.compile(
            fn,
            x,
            edges,
            expected=fn(x, edges),
            backend=_get_backend(),
            expect_helion=False,
        )
        self.assertIn("aten.bucketize.Tensor(", self.code)

    def test_bucketize_storage_span(self):
        def fn(x, edges):
            return torch.bucketize(x, edges.as_strided((3,), (1,)))

        edges = torch.tensor([1.0, 2.0, 3.0], device=DEVICE)[:1]
        x = torch.full((17,), 1.5, device=DEVICE)
        self.compile(fn, x, edges, expected=fn(x, edges), backend=_get_backend())
        self.assertIn("binary_search(", self.code)

    @onlyBackends(["cute"])
    def test_untuned_searches_have_a_default_of_their_own(self):
        # Of the tensors of a launch the backend has to prove that they are apart.
        def fn(x, y, z, edges, weights):
            i = torch.bucketize(y, edges)
            nests = torch.bucketize(x.t(), edges), torch.bucketize(z.t(), edges)
            return *nests, i, weights[i]

        # The queries of y and of z are more than a wave of threads with up to 512 SMs.
        # A thread takes two of y, whose count four does not divide, and two of z,
        # whose rows of 100 have no packet of four for each of 32 threads. No packet
        # divides the 101 of x.
        x = torch.randn(101, 3000, device=DEVICE)
        y = torch.randn(2**20 + 2, device=DEVICE)
        z = torch.randn(100, 16385, device=DEVICE)
        edges = torch.linspace(-2, 2, 12, device=DEVICE)
        weights = torch.randn(13, device=DEVICE)
        accepted = []
        default = CuteBackend.unsearched_default_config

        def record(backend, bound):
            config = default(backend, bound)
            reference = bound.config_spec.default_config()
            accepted.append((config.block_sizes, reference.block_sizes))
            return config

        with patch.object(CuteBackend, "unsearched_default_config", record):
            self.compile(
                fn,
                x,
                y,
                z,
                edges,
                weights,
                expected=fn(x, y, z, edges, weights),
                backend="cute",
            )
        defaults = {tuple(blocks) for blocks, _ in accepted}
        self.assertEqual(defaults, {(4, 32), (4, 64), (256,)})
        for blocks, reference in accepted:
            self.assertNotEqual(blocks, reference)

    def test_queries_outside_their_input(self):
        def fn(x, y, edges):
            return (
                torch.bucketize(x.as_strided((3,), (1,)), edges),
                torch.bucketize(x.as_strided((3,), (1,), 0), edges),
                torch.bucketize(x.as_strided((3,), (0,), 3), edges),
                torch.searchsorted(edges, y.as_strided((2,), (2,))),
            )

        data = torch.arange(5.0, device=DEVICE)
        x, y = data[1:2], data[:2]
        edges = torch.tensor([0.5, 1.5, 2.5], device=DEVICE)
        self.compile(
            fn,
            x,
            y,
            edges,
            expected=fn(x, y, edges),
            backend=_get_backend(),
        )
        self.assertNotIn("aten.", self.code)

    def test_searchsorted(self):
        def fn(x, edges):
            return torch.searchsorted(edges[..., 1::2], x, side="right", out_int32=True)

        x = torch.arange(17, dtype=torch.int64, device=DEVICE).expand(2, 5, 17)
        edges = torch.arange(2 * 5 * 10, device=DEVICE).view(2, 10, 5).transpose(1, 2)
        self.compile(fn, x, edges, backend=_get_backend())
        self.assertNotIn("aten.searchsorted.Tensor(", self.code)


@skipIfNotCUDA()
@onlyBackends(["triton", "cute"])
@skipIfRefEager("reference mode searches no config")
class TestForeachLists(InductorBackendTestCase):
    """The loops of a list in one launch, at configs that a search can pick."""

    def run_at(self, options, fn, *args, expected):
        configs = []

        def stand_in(bound_kernel, args, **kwargs):
            config = bound_kernel.config_spec.default_config()
            config.config.update(options)
            configs.append(config)
            return SimpleNamespace(autotune=lambda skip_cache: config)

        # The kernel of the config before has the same source.
        torch._dynamo.reset()
        PyCodeCache.cache_clear()
        with (
            fresh_cache(),
            helion_config.patch(autotune_effort="quick", tune_in_subprocess=True),
            patch.object(tuner, "_in_tuner", True),
            patch.object(tuner, "default_autotuner_fn", stand_in),
        ):
            (source,) = self.compile(
                fn, *args, expected=expected, tol=0, backend=_get_backend()
            )
        self.assertEqual(len(configs), 1)
        self.assertEqual(source.count("block_size=block_x"), 3)

    @staticmethod
    def configs():
        if _get_backend() == "triton":
            return [{"block_sizes": [block]} for block in (1, 64, 256)]
        return [
            {
                "block_sizes": [block],
                "num_threads": [threads],
                "cute_vector_widths": [width],
            }
            for block, threads, width in ((1, 1, 1), (64, 32, 2), (256, 64, 4))
        ]

    def test_copies_of_other_lengths_and_types(self):
        def fn(a, b, c, d, w, x, y, z):
            torch._foreach_copy_([a, b, c, d], [w, x, y, z])
            return a, b, c, d

        # A matrix, a vector from its second element on, one element, and none, which
        # takes no loop.
        src = (
            torch.randn(19, 14, device=DEVICE),
            torch.randint(-99, 99, (133,), device=DEVICE, dtype=torch.int32)[1:],
            torch.randn(1, device=DEVICE),
            torch.empty(0, device=DEVICE),
        )
        dtypes = (torch.bfloat16, torch.float16, torch.float16, torch.float32)
        expected = tuple(x.to(d) for x, d in zip(src, dtypes, strict=True))
        for options in self.configs():
            with self.subTest(**options):
                dst = tuple(map(torch.empty_like, expected))
                self.run_at(options, fn, *dst, *src, expected=expected)
                self.assertEqual(dst, expected, atol=0, rtol=0)

    def test_one_element_is_updated_once(self):
        # The threads of the longer loops all load x, and the thread of its first
        # element alone stores it.
        def fn(x, y, z):
            torch._foreach_add_([x, y, z], 1)
            return x, y, z

        for options in self.configs():
            with self.subTest(**options):
                xs = tuple(torch.zeros(n, device=DEVICE) for n in (1, 517, 4))
                expected = tuple(map(torch.ones_like, xs))
                self.run_at(options, fn, *xs, expected=expected)
                self.assertEqual(xs, expected, atol=0, rtol=0)

    def test_one_element_is_added_once_at_an_index(self):
        def fn(x, y, z, out, i):
            xs = torch._foreach_add([x, y, z], 1)
            out.index_put_((i,), xs[0], accumulate=True)
            return out, xs[1], xs[2]

        xs = tuple(torch.zeros(n, device=DEVICE) for n in (1, 300, 4))
        place = torch.tensor([5], device=DEVICE)
        expected = torch.arange(300.0, device=DEVICE), *map(torch.ones_like, xs[1:])
        expected[0][5] += 1
        for options in self.configs():
            with (
                self.subTest(**options),
                config.patch(assert_indirect_indexing=False),
            ):
                out = torch.arange(300.0, device=DEVICE)
                self.run_at(options, fn, *xs, out, place, expected=expected)
                self.assertIn("hl.atomic_add(", self.code)

    def test_one_element_draws_a_number(self):
        def fn(x, y, z):
            xs = torch._foreach_add([x, y, z], 1)
            return tuple(torch.rand_like(x) + x for x in xs)

        # Leave the draws unchanged for the bitwise comparison. Adding
        # one to a draw can fuse with the RNG's conversion to float in
        # one kernel and round separately in the other.
        xs = tuple(torch.full((n,), -1.0, device=DEVICE) for n in (1, 300, 4))
        expected = self.stock_inductor(fn, *xs)
        for options in self.configs():
            with self.subTest(**options):
                torch.manual_seed(0)
                self.run_at(options, fn, *xs, expected=expected)


# The CuTe lane, where CuTe DSL is installed, runs this.
@skipIfNotCUDA()
@onlyBackends(["cute"])
class TestInductorCute(InductorBackendTestCase):
    def test_one_hot(self):
        check_one_hot(self, "cute")

    def test_message_of_an_assertion(self):
        check_message_of_an_assertion(self, "cute")

    def test_unsplit_sum_takes_what_it_reads(self):
        # c is computed in the kernel that sums it over the outermost dim
        # (whole_sum_takes()), which then does not read it back:
        #     tmp4 = tmp2.to(torch.bfloat16).to(torch.float32)
        #     out0[:, tile_x] = tmp4.to(torch.bfloat16)
        #     tmp5 = torch.sum(tmp4, -2)
        def add(a, b):
            c = a + b
            return c, c.view(128, -1).sum(0, dtype=torch.float32)

        def several(a, b):
            c = torch.where(a > 0, a * b - a, b)
            return c, c.view(128, -1).sum(0, dtype=torch.float32)

        a, b = (
            torch.randint(-8, 8, (1, 128, 64, 128), device=DEVICE).to(torch.bfloat16)
            for _ in range(2)
        )
        for fn in (add, several):
            (source,) = self.compile(fn, a, b, backend="cute")
            self.assertRegex(source, r"out0\[:, tile_x\] = ", fn.__name__)
            self.assertRegex(source, r"= torch\.sum\(tmp\d+, -2\)", fn.__name__)

    def test_unsplit_sum_reads_what_was_rounded(self):
        # The kernel that computes c sums it as its buffer holds it, rounded.
        def total(c, dtype):
            return c, c.view(128, -1).sum(0, dtype=dtype)

        # inf for 300 * 300 in fp16, 90000 in fp32
        def overflow(x):
            return total(x * 300, torch.float32)

        # 1 for 1 - 2**-10 in bf16, 0.99902 in fp32, which is 0 as an integer
        def whole(x):
            return total(x - 2**-10, torch.int32)

        # 2**24 for an x of 41 * 2**24 in bf16. Inductor computes x * (1 / 41), 16777215
        # in fp32, three of which do not cancel the fourth.
        def quotient(x):
            return total(x / 41.0, torch.float64)

        def filled(value, dtype):
            shape = (1, 128, 64, 128)
            return torch.full(shape, value, device=DEVICE, dtype=dtype)

        x = filled(0.0, torch.bfloat16)
        x[:, :3] = 41 * 2**24
        x[:, 3] = -3 * 41 * 2**24
        for fn, arg, value in (
            (overflow, filled(300.0, torch.float16), math.inf),
            (whole, filled(1.0, torch.bfloat16), 128),
            (quotient, x, 0),
        ):
            with self.subTest(fn=fn.__name__):
                expected = fn(arg)
                self.assertEqual(expected[1], torch.full_like(expected[1], value))
                sources = self.compile(
                    fn, arg, expected=expected, tol=0, backend="cute"
                )
                self.assertEqual(len(sources), 1)

    @needs_native_matmul
    def test_in_place_updates_read_the_old_values(self):
        def momentum(m, p, a, b):
            m.mul_(0.5).add_(a @ b)
            p.add_(m, alpha=-0.25)
            return m, p

        def integers(*shape, dtype=torch.float32):
            return torch.randint(-1, 2, shape, device=DEVICE).to(dtype)

        # One kernel updates m and p, and p needs the old m as well:
        #     in2[tile_y, tile_x] = in2[tile_y, tile_x] * 0.5 + acc
        # If a tcgen05 epilogue stores in2 first and loads it again for p, it
        # adds the product twice. Partial tiles store with ordinary writes,
        # whole tiles with TMA. Every value is exact.
        for rows, cols, inner in ((1000, 264, 488), (32, 512, 1536)):
            a = integers(rows, inner, dtype=torch.bfloat16)
            b = integers(inner, cols, dtype=torch.bfloat16)
            m, p = integers(rows, cols) * 2, integers(rows, cols)
            expected = momentum(m.clone(), p.clone(), a, b)
            with self.subTest(rows=rows, cols=cols, inner=inner):
                self.compile(
                    momentum, m, p, a, b, expected=expected, tol=0, backend="cute"
                )

    @needs_native_matmul
    def test_matmul_terminal_cast(self):
        # Each product is exact in BF16, so rounding it there or keeping
        # the FP32 accumulator gives one result. The values include ties
        # of round(y / 2), fractions to truncate and both INT8 limits.
        a = torch.zeros((257, 128), dtype=torch.bfloat16, device=DEVICE)
        b = torch.zeros((128, 512), dtype=a.dtype, device=DEVICE)
        a[:, :2] = 1
        b[0] = torch.arange(-256, 256, device=DEVICE)
        b[1] = torch.where(b[0].abs() < 64, 0.75, 1.0)

        def quantize(a, b):
            return (a @ b * 0.5).round().clamp(-128, 127).to(torch.int8)

        self.compile(quantize, a, b, backend="cute", expected=quantize(a, b), tol=0)
        for dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.float64):
            with self.subTest(dtype=dtype):

                def cast(a, b, target=dtype):
                    return (a @ b).to(target)

                self.compile(cast, a, b, backend="cute", expected=cast(a, b), tol=0)

        def wrap_then_widen(a, b):
            return (a @ b).to(torch.uint8).to(torch.int16)

        # -1 must pass through the byte value 255 before widening.
        self.compile(
            wrap_then_widen, a, b, backend="cute", expected=wrap_then_widen(a, b), tol=0
        )

    @needs_native_matmul
    @config.patch(shape_padding=False, emulate_precision_casts=False)
    def test_matmul_strided_int16_store(self):
        def fn(x, w, z):
            z.copy_((x @ w).to(torch.int16))
            return z

        # Read FP16 from an unaligned row and store only the even columns.
        buf = torch.randint(-1, 2, (128, 17), dtype=torch.float16, device=DEVICE)
        x = buf[:, 1:]
        w = torch.randint(-1, 2, (131, 16), dtype=x.dtype, device=DEVICE).T
        dst = torch.full((128, 262), -99, dtype=torch.int16, device=DEVICE)
        z = dst[:, ::2]
        expected = dst.clone()
        fn(x, w, expected[:, ::2])

        self.compile(fn, x, w, z, backend="cute", expected=expected[:, ::2], tol=0)
        self.assertEqual(self.result.stride(), z.stride())
        self.assertEqual(dst, expected)

    @needs_native_matmul
    def test_matmul_boolean_store(self):
        def fn(a, b, bias):
            y = torch.addmm(bias, a, b).relu()
            return y, y <= 0

        a = torch.randint(-1, 2, (117, 96), dtype=torch.bfloat16, device=DEVICE)
        b = torch.randint(-1, 2, (96, 192), dtype=a.dtype, device=DEVICE)
        bias = torch.randint(-1, 2, (192,), dtype=a.dtype, device=DEVICE)
        (source,) = self.compile(
            fn, a, b, bias, backend="cute", expected=fn(a, b, bias), tol=0
        )
        self.assertIn("torch.addmm(", source)
        self.assertIn(" <= ", source)

    @skipIfRefEager("Ref eager mode compiles no config")
    def test_a_refused_default_runs_the_reference_config(self):
        """The kernel of a compiled function runs from the autotuning reference
        config where CuTe refuses the default that a heuristic promoted, and
        logs the refusal."""
        default_config = ConfigSpec.default_config
        compile_config = BoundKernel.compile_config
        refused = []

        def promoted(spec):
            reference = spec.autotune_reference_config()
            spec.compiler_default_config = helion.Config(
                block_sizes=[2 * size for size in reference.block_sizes]
            )
            return default_config(spec)

        def compile_or_refuse(bound, config=None, **kwargs):
            reference = bound.config_spec.autotune_reference_config()
            if config is not None and config.block_sizes != reference.block_sizes:
                refused.append(config.block_sizes)
                raise exc.BackendUnsupported("cute", "a layout")
            return compile_config(bound, config, **kwargs)

        x = torch.randn(512, 1000, device=DEVICE)
        with (
            patch.object(ConfigSpec, "default_config", promoted),
            patch.object(BoundKernel, "compile_config", compile_or_refuse),
            self.assertLogs("helion.runtime.kernel", "WARNING") as logs,
        ):
            self.compile(lambda x: x.sum(-1), x, tol=1e-3, backend="cute")
        self.assertTrue(refused)
        self.assertIn("default config failed to compile", logs.output[0])

    @pytest.mark.slow
    @needs_native_matmul
    def test_matmul_reduction(self):
        if DeviceProperties.create(torch.device(DEVICE)).major != 10:
            self.skipTest("requires Blackwell matrix reduction scheduling")

        # Exact integer products. Changing the reduction order preserves
        # the sum, and a missing partial or a transposed store changes it.
        def check(m, n, dim, op, keepdim):
            with self.subTest(m=m, n=n, dim=dim, op=op, keepdim=keepdim):

                def fn(a, b):
                    y = a @ b
                    return y, op(y.float(), dim, keepdim=keepdim)

                a = torch.randint(-1, 2, (m, 64), dtype=torch.bfloat16, device=DEVICE)
                b = torch.randint(-1, 2, (64, n), dtype=a.dtype, device=DEVICE)
                sources = self.compile(
                    fn, a, b, backend="cute", expected=fn(a, b), tol=0
                )
                self.assertIn(f"torch.{op.__name__}(", sources[0])
                self.assertEqual(len(sources), 1 if n == 128 else 2)

        check(4096, 128, 1, torch.sum, False)
        check(4096, 128, 1, torch.sum, True)
        check(4096, 1024, 1, torch.sum, False)
        check(4096, 1024, 0, torch.sum, False)
        check(4160, 1024, 0, torch.sum, True)
        check(8064, 1024, 0, torch.sum, False)
        check(8192, 512, 1, torch.sum, False)
        check(256, 16384, 0, torch.amax, True)
        check(4096, 1024, 1, torch.sum, True)

    @pytest.mark.slow
    @needs_native_matmul
    def test_short_column_sum(self):
        if DeviceProperties.create(torch.device(DEVICE)).major != 10:
            self.skipTest("requires Blackwell matrix reduction scheduling")

        def fn(a, b):
            return (a @ b).float().sum(0, keepdim=True)

        a = torch.randint(-1, 2, (128, 512), dtype=torch.bfloat16, device=DEVICE)
        b = torch.randint(-1, 2, (512, 4096), dtype=a.dtype, device=DEVICE)
        (source,) = self.compile(fn, a, b, backend="cute", expected=fn(a, b), tol=0)
        self.assertIn("out0[tile_x] = torch.sum(", source)

    @pytest.mark.slow
    @needs_native_matmul
    @skipIfRefEager("pin the dot and fold configurations")
    def test_wide_matmul_fold(self):
        if DeviceProperties.create(torch.device(DEVICE)).major != 10:
            self.skipTest("requires Blackwell matrix reduction scheduling")

        def fn(a, b):
            return (a @ b).float().sum(-1)

        a = torch.zeros(4096, 512, dtype=torch.bfloat16, device=DEVICE)
        b = torch.zeros(512, 32768, dtype=a.dtype, device=DEVICE)
        a[:, 0] = 1
        # Exact powers of two whose FP32 sum is the rounded value of
        # 0.1 in every group of 128 columns.
        exponents = (-4, -5, -8, -9, -12, -13, -16, -17, -20, -21, -24, -25, -27)
        b[0].view(-1, 128)[:, : len(exponents)] = b.new_tensor(
            [2.0**e for e in exponents]
        )
        dot, fold = self.compile(fn, a, b, backend="cute", tol=1.0e-5)
        self.assertIn("return ws", dot)
        kernel = PyCodeCache.load(dot).kernel
        ws = kernel.bind((a, b)).compile_config(
            helion.Config(block_sizes=[128, 128, 64])
        )(a, b)
        self.assertEqual(ws.shape, (4096, 256))
        self.assertEqual(ws, torch.full_like(ws, 0.1), atol=0, rtol=0)
        out = torch.empty(4096, device=DEVICE)
        args = ws, out
        cfg = helion.Config(
            block_sizes=[1],
            num_threads=[1, 32],
            cute_vector_widths=[1, 1],
            reduction_loops=[None],
        )
        PyCodeCache.load(fold).kernel.bind(args).compile_config(cfg)(*args)
        self.assertEqual(out, torch.full_like(out, 25.6), atol=0, rtol=0)

    @needs_native_matmul
    @skipIfRefEager("ref mode does not trace Helion template kernels")
    def test_matmul_epilogue_feeds_template(self):
        # The next SchedulerNode wraps a template, not a native matmul.
        # Asking it for its reduction type raises on HelionTemplateBuffer.
        def fn(a, b):
            return scale_kernel(torch.relu(a @ b))

        a = torch.ones((64, 4096), dtype=torch.bfloat16, device=DEVICE)
        b = torch.ones((4096, 128), dtype=torch.bfloat16, device=DEVICE)
        self.compile(fn, a, b, expected=fn(a, b), expect_helion=False, backend="cute")

    @needs_native_matmul
    def test_epilogue_output_views(self):
        def transpose(a, b, c):
            h = (a @ b).mT + c.mT
            return h.mT, h.float().square().mean(-2)

        def squeeze(a, b, bias, r):
            h = torch.baddbmm(bias, a.unsqueeze(0), b.unsqueeze(0)) + r
            var, mean = torch.var_mean(h.float(), -1, correction=0, keepdim=True)
            return h.squeeze(0), var.squeeze(0), mean.squeeze(0)

        # Small integers make every dot and add exact in BF16. A view
        # addressing the wrong buffer is visible in either returned value.
        def values(*shape):
            return torch.randint(-1, 2, shape, device=DEVICE, dtype=torch.bfloat16)

        for batch in ((), (3,)):
            with self.subTest(batch=batch):
                args = (
                    values(*batch, 1000, 64),
                    values(*batch, 64, 256),
                    values(*batch, 1000, 256),
                )
                self.compile(
                    transpose, *args, expected=transpose(*args), backend="cute", tol=0
                )
        args = (values(256, 64), values(256, 64).mT, values(256), values(256, 256))
        self.compile(squeeze, *args, expected=squeeze(*args), backend="cute", tol=1e-4)

    @needs_native_matmul
    def test_product_feeds_its_epilogue_as_computed(self):
        # The product base + 1 rounds to base in the dtype of a and b.
        for dtype, base in ((torch.bfloat16, 256), (torch.float16, 2048)):
            a = torch.zeros((64, 128), device=DEVICE, dtype=dtype)
            b = torch.zeros((128, 64), device=DEVICE, dtype=dtype)
            c = torch.zeros((64, 64), device=DEVICE, dtype=dtype)
            a[:, 0], a[:, 1] = base, 1
            b[:2, 0] = 1
            c[0, :] = 1

            def fn(a, b, c, base=base):
                return ((a @ b).float() - base).to(a.dtype) @ c

            with self.subTest(dtype=dtype):
                expected = torch.ones_like(c)
                self.compile(fn, a, b, c, expected=expected, tol=0, backend="cute")

    @needs_native_matmul
    def test_projections_split_into_heads(self):
        def heads(seq, head):
            def split(y):
                return y.view(-1, seq, y.size(1) // head, head).transpose(1, 2)

            def one(x, w):
                return split(x @ w).contiguous()

            def two(x, w, v, b):
                y = torch.addmm(b, x, v)
                return split(x @ w).contiguous(), split(y).contiguous()

            return one, two

        def integers(*shape):
            # Sums of 768 products stay below 256, where bf16 is exact.
            return torch.randint(-1, 2, shape, device=DEVICE).to(torch.bfloat16)

        # Runs of 512 or 384 rows by 64 columns hold the boxes of a TMA store.
        # For 77 tokens or 16 columns the ordinary lowering stores the heads.
        w, v, b = integers(768, 768), integers(768, 768), integers(768)
        for batch, seq, head in ((1, 512, 64), (2, 384, 64), (8, 77, 64), (1, 512, 16)):
            x = integers(batch * seq, 768)
            one, two = heads(seq, head)
            with self.subTest(seq=seq, head=head):
                self.compile(one, x, w, tol=0, backend="cute")
                self.compile(two, x, w, v, b, tol=0, backend="cute")

    @needs_native_matmul
    def test_singleton_returned_operand(self):
        def fn(a, b):
            y = a.relu()
            return y @ b, y

        self.compile(fn, randn(64, 128), randn(128, 1), backend="cute")

    @needs_native_matmul
    def test_singleton_mm(self):
        self.compile(torch.mm, randn(1, 1024), randn(128, 1024).t(), backend="cute")
        self.compile(
            lambda a, b: (a @ b).relu(), randn(128, 256), randn(256, 1), backend="cute"
        )
        self.compile(torch.matmul, randn(1, 1), randn(1, 128), backend="cute")

    @needs_native_matmul
    def test_outer_product_overflow(self):
        def isinf_of_product(a, b):
            return torch.isinf(a @ b)

        def overflow(a, b, inf):
            return (
                torch.isinf(a @ b),
                a @ b == inf,
                torch.isinf(torch.mm(a, b, out_dtype=torch.float16)),
                torch.isinf(torch.mm(a, b, out_dtype=torch.float32)),
            )

        a = torch.full((1, 1), 400.0, dtype=torch.float16, device=DEVICE)
        b = a.expand(1, 128).contiguous()
        args = a, b, b * torch.inf
        self.compile(overflow, *args, expected=overflow(*args), backend="cute")
        # 3.402e38, which FP32 holds and BF16 does not.
        a = torch.full((64, 1), 181 * 2.0**57, dtype=torch.bfloat16, device=DEVICE)
        b = torch.full((1, 64), 181 * 2.0**56, dtype=torch.bfloat16, device=DEVICE)
        self.assertTrue(bool(torch.isinf(a @ b).all()))
        self.compile(
            isinf_of_product, a, b, expected=torch.isinf(a @ b), backend="cute"
        )

    @needs_native_matmul
    def test_overflow_of_a_product(self):
        # The infinities of the FP16 product, which the kernel holds in FP32.
        def fn(x, w):
            y = x @ w
            finite = torch.where(torch.isfinite(y), y, 0)
            return torch.nan_to_num(y), finite, y.masked_fill(y == torch.inf, 1)

        x, w = (randn(64, 64, dtype=torch.float16) * 100 for _ in range(2))
        self.assertGreater(int((x @ w).isinf().sum()), 100)
        expected = fn(x, w)
        self.compile(fn, x, w, expected=expected, rtol=1e-2, atol=1, backend="cute")

    def test_overflow_in_training(self):
        # The derivative of nan_to_num is 0 where the FP16 value is infinite.
        def step(fn, x):
            x = x.clone().requires_grad_()
            y = fn(x)
            y.sum().backward()
            return y.detach(), x.grad

        def fn(x):
            return torch.nan_to_num(x * 40)

        x = randn(4096, dtype=torch.float16) * 2000
        with helion_config.patch(backend="cute"):
            got = step(self.torch_compile(fn, fullgraph=True), x)
        value, grad = step(fn, x)
        self.assertGreater(int((grad == 0).sum()), 1000)
        self.assertEqual(got, (value, grad))

    @needs_native_matmul
    def test_singleton_bmm(self):
        self.compile(torch.bmm, randn(3, 1, 256), randn(3, 256, 128), backend="cute")
        self.compile(
            lambda a, b: torch.bmm(a, b).relu(),
            randn(3, 128, 256),
            randn(3, 256, 1),
            backend="cute",
        )
        self.compile(
            lambda a, b: torch.bmm(a, b),
            randn(1, 1, 256),
            randn(1, 256, 128),
            backend="cute",
        )

    @needs_native_matmul
    def test_bmm_epilogue(self):
        self.check_bmm_epilogue("cute")

    def test_mix_order_reduction(self):
        self.check_mix_order_reduction("cute")

    def test_fusion_orders(self):
        self.check_fusion_orders("cute")

    def test_sums_in_loop(self):
        # CuTe refuses the default blocks of such a loop and most random configs.
        staged = {"num_threads": [1, 1, 192], "cute_reduction_schedule": "pipelined"}
        with pin_blocks(1, **staged):
            self.check_sums_in_loop("cute", (24576, 384), (42875, 384), (24593, 384))

    def test_sums_in_loop_without_a_search(self):
        # CuTe refuses the default blocks of this loop, which also stores what needs no
        # row's sum. The config that it runs in their place is a seed for rows of 96
        # values. Those of 97 have none beside an add. Whole numbers, whose sums are exact.
        def fn(x, t, i):
            s = x.sum(-1, keepdim=True)
            return x * 2, s, x.sum(0), t.index_put((i,), x - s, accumulate=True)

        # Some builds of PyTorch make no such loop by default.
        options = {
            "triton.mix_order_reduction": True,
            "assert_indirect_indexing": False,
        }
        self.enterContext(config.patch(options))
        for r in (96, 97):
            with self.subTest(r=r):
                x = torch.randint(-1, 2, (64000, r), device=DEVICE).float()
                t = torch.randint(-2, 3, (32000, r), device=DEVICE).float()
                i = torch.randint(0, 32000, (64000,), device=DEVICE)
                sources = self.compile(fn, x, t, i, tol=0, backend="cute")
                (loop,) = (s for s in sources if "ws[0, tile_y, :] = part0" in s)
                self.assertIn("hl.atomic_add(", loop)

    def test_mix_order_result_order(self):
        self.check_mix_order_result_order("cute")

    def test_mix_order_extension_with_prologue(self):
        # The wrapper used to pass y to the pair before allocating it.
        def fn(x):
            y = x * x
            return x.sum(1), x.sum(0), y, y.sum(0)

        x = torch.randint(-2, 3, (8192, 640), device=DEVICE, dtype=torch.float32)
        with config.patch({"triton.mix_order_reduction": True}):
            self.compile(fn, x, backend="cute", tol=0)

    def test_mix_order_pointwise_reuse(self):
        # Reusing the cumsum would clobber an input of the last pass.
        def fn(x, a):
            y = x + a.cumsum(-1)
            return x.sum(0), y + y.sum(1, keepdim=True)

        x, a = (
            torch.randint(-2, 3, (8192, 640), device=DEVICE, dtype=torch.float32)
            for _ in range(2)
        )
        with config.patch(
            {"triton.mix_order_reduction": True, "inplace_buffers": True}
        ):
            self.compile(fn, x, a, backend="cute", tol=0)

    def test_mix_order_pointwise_output(self):
        # Interchange needs to drop the first copy of the store of y.
        def fn(x, a):
            y = x + a
            return x.sum(0), y, y.sum(1)

        x, a = (
            torch.randint(-2, 3, (8192, 640), device=DEVICE, dtype=torch.float32)
            for _ in range(2)
        )
        with config.patch({"triton.mix_order_reduction": True}):
            self.compile(fn, x, a, backend="cute", tol=0)

    @needs_native_matmul
    def test_dot_keeps_k_loop(self):
        # A K of 64 is one block, but on an SM100-family GPU a 16-bit dot keeps its K
        # loop (MatmulPlan.keep_k_loop); elsewhere the persistent form stays.
        (source,) = self.compile(
            torch.bmm, randn(4, 128, 64), randn(4, 64, 128), backend="cute"
        )
        if torch.cuda.get_device_capability()[0] != 10:
            self.assertIn("tmp2 = torch.bmm(tmp0, tmp1)", source)
            return
        self.assertExpectedInline(
            source,
            """\
import torch
import helion
import helion.language as hl

@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none", split_k_reduction="output")
def kernel(in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor) -> None:
    for tile_z, tile_y, tile_x in hl.tile([4, 128, 128]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(64):
            tmp0 = in0[tile_z, tile_y, tile_r]
            tmp1 = in1[tile_z, tile_r, tile_x]
            acc = torch.baddbmm(acc, tmp0, tmp1)
        out0[tile_z, tile_y, tile_x] = acc.to(torch.bfloat16)
""",
        )
        (source,) = self.compile(
            torch.mm, randn(128, 64), randn(256, 64).t(), backend="cute"
        )
        self.assertIn("acc = torch.addmm(acc, tmp0, tmp1)", source)

    @needs_native_matmul
    def test_persistent_dot(self):
        # A small matmul the tcgen05 planner rejects keeps K in one block: a stored
        # torch.mm.
        (source,) = self.compile(torch.mm, randn(40, 64), randn(64, 96), backend="cute")
        self.assertIn("tmp2 = torch.mm(tmp0, tmp1)", source)
        self.assertNotIn("acc", source)
        # So does a batch of small matrices.
        (source,) = self.compile(
            torch.bmm, randn(256, 56, 32), randn(256, 32, 56), backend="cute"
        )
        self.assertIn("tmp2 = torch.bmm(tmp0, tmp1)", source)
        self.assertNotIn("acc", source)
        # On an SM100-family GPU it reads a K of up to 128 whole (MatmulPlan.whole_k); a
        # K that is no power of two, or a longer one, keeps the loop.
        whole_k = torch.cuda.get_device_capability()[0] == 10
        for k, stored in ((128, whole_k), (96, False), (256, False)):
            (source,) = self.compile(
                torch.bmm, randn(256, 56, k), randn(256, k, 56), backend="cute"
            )
            if stored:
                self.assertIn("tmp2 = torch.bmm(tmp0, tmp1)", source)
                self.assertNotIn("acc", source)
            else:
                self.assertIn("acc = torch.baddbmm(acc, tmp0, tmp1)", source)
        # Inductor's switch for persistent reductions still turns it off.
        with config.patch({"triton.persistent_reductions": False}):
            (source,) = self.compile(
                torch.bmm, randn(256, 56, 128), randn(256, 128, 56), backend="cute"
            )
        self.assertIn("acc = torch.baddbmm(acc, tmp0, tmp1)", source)

    @needs_native_matmul
    def test_k_major_copy_of_b(self):
        # A tall product over a row-major b runs as written over a K-major copy of b
        # (tcgen05_copies_n_major_b()).
        sources = self.compile(
            torch.mm, randn(65536, 144), randn(144, 288), tol=1e-2, backend="cute"
        )
        if not copies_b(65536, 288, 144):
            (source,) = sources
            self.assertIn("for tile_y, tile_x in hl.tile([65536, 288]):", source)
            return
        copy, source = sources
        self.assertIn("for tile_y, tile_x in hl.tile([144, 288]):", copy)
        self.assertNotRegex(copy, DOT_RE)
        self.assertIn("for tile_y, tile_x in hl.tile([65536, 288]):", source)
        self.assertIn("tmp1 = in1[tile_r, tile_x]", source)
        self.assertIn(
            "empty_strided_cuda((144, 288), (1, 144), torch.bfloat16)", self.code
        )
        # A K-major b needs no copy.
        (source,) = self.compile(
            torch.mm, randn(65536, 144), randn(288, 144).t(), tol=1e-2, backend="cute"
        )
        self.assertIn("for tile_y, tile_x in hl.tile([65536, 288]):", source)
        # A user's aten.mm lowering registered first that declines still leaves the
        # product the copy.
        declined = []

        def declining(mat1, mat2):
            declined.append(mat2)

        mm = torch.ops.aten.mm.default
        saved = user_lowerings[mm]
        try:
            user_lowerings[mm] = declining
            register_mm()
            torch._dynamo.reset()
            # (a fresh cache, so that the graph is lowered again)
            with fresh_cache():
                copy, source = self.compile(
                    torch.mm,
                    randn(65536, 144),
                    randn(144, 288),
                    tol=1e-2,
                    backend="cute",
                )
        finally:
            user_lowerings[mm] = saved
        self.assertTrue(declined)
        self.assertIn("tmp1 = in1[tile_r, tile_x]", source)
        self.assertIn(
            "empty_strided_cuda((144, 288), (1, 144), torch.bfloat16)", self.code
        )

    @needs_native_matmul
    def test_transposed_product(self):
        # A tall product over a column-major b lowers as (b.T @ a.T).T where the
        # pair-tile model says so (transposes()): the kernel reads views of the inputs
        # and writes an N-contiguous buffer whose transpose is the result. (A K of 4096
        # sums in another order than eager's.)
        (source,) = self.compile(
            torch.mm,
            randn(8192, 4096),
            randn(1024, 4096).t(),
            tol=1e-2,
            backend="cute",
        )
        # (each case checks its own rule's answer for the GPU at hand)
        if not transposes(8192, 1024, 4096):
            self.assertIn("for tile_y, tile_x in hl.tile([8192, 1024]):", source)
        else:
            # The dot's rows (tile_y, b's 1024 columns) are tiled first.
            self.assertIn("for tile_y, tile_x in hl.tile([1024, 8192]):", source)
            self.assertIn("tmp0 = in0[tile_y, tile_r]", source)
            self.assertIn("tmp1 = in1[tile_r, tile_x]", source)
            self.assertIn("out0[tile_y, tile_x] = acc.to(torch.bfloat16)", source)
            self.assertIn(
                "empty_strided_cuda((1024, 8192), (1, 1024), torch.bfloat16)",
                self.code,
            )
            self.assertIn(
                "helion_fused_mm_0(reinterpret_tensor(arg1_1, (1024, 4096), (4096, 1), 0), "
                "reinterpret_tensor(arg0_1, (4096, 8192), (1, 4096), 0), buf0)",
                self.code,
            )
            self.assertIn(
                "return (reinterpret_tensor(buf0, (8192, 1024), (1024, 1), 0), )",
                self.code,
            )
        # A one-wave product whose N no CTA pair tiles as written runs transposed.
        (source,) = self.compile(
            torch.mm, randn(512, 1280), randn(1000, 1280).t(), tol=1e-2, backend="cute"
        )
        if transposes(512, 1000, 1280):
            self.assertIn("for tile_y, tile_x in hl.tile([1000, 512]):", source)
        else:
            self.assertIn("for tile_y, tile_x in hl.tile([512, 1000]):", source)
        # So does one whose N an aligned 128-row pair tiles finer transposed.
        (source,) = self.compile(
            torch.mm, randn(1000, 2048), randn(1024, 2048).t(), tol=1e-2, backend="cute"
        )
        if transposes(1000, 1024, 2048):
            self.assertIn("for tile_y, tile_x in hl.tile([1024, 1000]):", source)
        else:
            self.assertIn("for tile_y, tile_x in hl.tile([1000, 1024]):", source)
        # So does a square-ish product of a row-major b, though not of a column-major
        # one.
        (source,) = self.compile(
            torch.mm, randn(2048, 2560), randn(2560, 2560), tol=1e-2, backend="cute"
        )
        if transposes(2048, 2560, 2560, b_n_major=True):
            self.assertIn("for tile_y, tile_x in hl.tile([2560, 2048]):", source)
            self.assertIn("tmp0 = in0[tile_y, tile_r]", source)
            self.assertIn(
                "reinterpret_tensor(arg1_1, (2560, 2560), (1, 2560), 0)", self.code
            )
        else:
            self.assertIn("for tile_y, tile_x in hl.tile([2048, 2560]):", source)
        self.assertFalse(transposes(2048, 2560, 2560))
        # A wide product tiles finer as written, and the Triton backend keeps every
        # product as written.
        for backend, m, n in (("cute", 1000, 4096), ("triton", 8192, 1024)):
            (source,) = self.compile(
                torch.mm,
                randn(m, 4096),
                randn(n, 4096).t(),
                tol=1e-2,
                backend=backend,
            )
            self.assertIn(f"for tile_y, tile_x in hl.tile([{m}, {n}]):", source)

    @needs_native_matmul
    def test_transposed_product_by_rule(self):
        # A skinny product over a row-major b runs transposed
        # (tcgen05_transposes_skinny_product()), reading b.T as the dot's first operand.
        (source,) = self.compile(
            torch.mm, randn(128, 1000), randn(1000, 768), tol=1e-2, backend="cute"
        )
        if skinny_transposes(128, 768, 1000, b_n_major=True):
            self.assertIn("for tile_y, tile_x in hl.tile([768, 128]):", source)
            self.assertIn("tmp0 = in0[tile_y, tile_r]", source)
            self.assertIn(
                "reinterpret_tensor(arg1_1, (768, 1000), (1, 768), 0)", self.code
            )
        else:
            self.assertIn("for tile_y, tile_x in hl.tile([128, 768]):", source)
        # A row-major b whose rows straddle L2 sectors runs transposed
        # (tcgen05_transposes_misaligned_b_rows()).
        (source,) = self.compile(
            torch.mm, randn(2048, 768), randn(768, 20008), tol=1e-2, backend="cute"
        )
        if misaligned_transposes(2048, 20008, 768):
            self.assertIn("for tile_y, tile_x in hl.tile([20008, 2048]):", source)
            self.assertIn(
                "reinterpret_tensor(arg1_1, (20008, 768), (1, 20008), 0)", self.code
            )
        else:
            self.assertIn("for tile_y, tile_x in hl.tile([2048, 20008]):", source)
        # A wide, epilogue-bound product over a column-major b runs transposed
        # (tcgen05_transposes_epilogue_bound_product()).
        (source,) = self.compile(
            torch.mm,
            randn(2048, 512),
            randn(19712, 512).t(),
            tol=1e-2,
            backend="cute",
        )
        if epilogue_bound_transposes(2048, 19712, 512):
            self.assertIn("for tile_y, tile_x in hl.tile([19712, 2048]):", source)
            self.assertIn(
                "empty_strided_cuda((19712, 2048), (1, 19712), torch.bfloat16)",
                self.code,
            )
        else:
            self.assertIn("for tile_y, tile_x in hl.tile([2048, 19712]):", source)

    @needs_native_matmul
    def test_transposed_rows_and_bmm(self):
        # More transposed products (see test_transposed_product); each case checks its
        # own rule's answer for the GPU at hand.
        # A one-wave product over a row-major a whose rows straddle L2 sectors, with a K
        # tail (tcgen05_transposes_misaligned_a_rows()).
        (source,) = self.compile(
            torch.mm, randn(512, 1000), randn(1000, 1280), tol=1e-2, backend="cute"
        )
        if misaligned_a_transposes(512, 1280, 1000):
            self.assertIn("for tile_y, tile_x in hl.tile([1280, 512]):", source)
            self.assertIn(
                "reinterpret_tensor(arg1_1, (1280, 1000), (1, 1280), 0)", self.code
            )
        else:
            self.assertIn("for tile_y, tile_x in hl.tile([512, 1280]):", source)
        # A row-major b whose N ends in a partial pair tile
        # (tcgen05_transposes_n_edge_b_rows()).
        (source,) = self.compile(
            torch.mm, randn(2048, 512), randn(512, 20000), tol=1e-2, backend="cute"
        )
        if n_edge_transposes(2048, 20000, 512):
            self.assertIn("for tile_y, tile_x in hl.tile([20000, 2048]):", source)
            self.assertIn(
                "reinterpret_tensor(arg1_1, (20000, 512), (1, 20000), 0)", self.code
            )
        else:
            self.assertIn("for tile_y, tile_x in hl.tile([2048, 20000]):", source)
        # A skinny batched product of an M-major a (attention's attn.transpose(1, 2))
        # and a row-major b runs transposed
        # (tcgen05_transposes_skinny_batched_product()), reading b.mT as the dot's first
        # operand.
        (source,) = self.compile(
            lambda a, b: torch.bmm(a.transpose(1, 2), b),
            randn(1024, 128, 64),
            randn(1024, 128, 128),
            tol=1e-2,
            backend="cute",
        )
        if skinny_batched_transposes(1024, 64, 128, 128):
            self.assertIn(
                "for tile_z, tile_y, tile_x in hl.tile([1024, 128, 64]):", source
            )
            self.assertIn("tmp0 = in0[tile_z, tile_y, tile_r]", source)
            self.assertIn(
                "empty_strided_cuda((1024, 128, 64), (8192, 1, 128), torch.bfloat16)",
                self.code,
            )
            self.assertIn(
                "reinterpret_tensor(arg1_1, (1024, 128, 128), (16384, 1, 128), 0)",
                self.code,
            )
            self.assertIn(
                "return (reinterpret_tensor(buf0, (1024, 64, 128), (8192, 128, 1), 0), )",
                self.code,
            )
        else:
            self.assertIn(
                "for tile_z, tile_y, tile_x in hl.tile([1024, 64, 128]):", source
            )

    @needs_native_matmul
    def test_transposed_tf32_product(self):
        # A wide fp32 product computed as tf32 runs transposed on SM100-family GPUs
        # (tcgen05_transposes_wide_tf32_product()); a tall one, and every product under
        # "ieee" precision, stays as written.
        previous = torch.backends.cuda.matmul.fp32_precision
        try:
            torch.backends.cuda.matmul.fp32_precision = "tf32"
            a = randn(8192, 256, dtype=torch.float32)
            b = randn(9216, 256, dtype=torch.float32).t()
            # Compare against an fp64 reference with atol=5e-2, rtol=1e-2:
            # on SM90, CuTe's full-fp32 fallback is within 1e-4 of fp64 while
            # eager cuBLAS TF32 differs from fp64 by ~0.028 over 75M elements;
            # 5e-2 also bounds TF32's own rounding error at K=256 on SM100.
            (source,) = self.compile(
                torch.mm,
                a,
                b,
                expected=torch.mm(a.double(), b.double()).float(),
                atol=5e-2,
                rtol=1e-2,
                backend="cute",
            )
            self.assertIn('dot_precision="tf32"', source)
            if wide_tf32_transposes(8192, 9216, 256):
                self.assertIn("for tile_y, tile_x in hl.tile([9216, 8192]):", source)
                self.assertIn(
                    "empty_strided_cuda((9216, 8192), (1, 9216), torch.float32)",
                    self.code,
                )
            else:
                self.assertIn("for tile_y, tile_x in hl.tile([8192, 9216]):", source)
            a_tall = randn(8192, 256, dtype=torch.float32)
            b_tall = randn(1024, 256, dtype=torch.float32).t()
            (source,) = self.compile(
                torch.mm,
                a_tall,
                b_tall,
                expected=torch.mm(a_tall.double(), b_tall.double()).float(),
                atol=5e-2,
                rtol=1e-2,
                backend="cute",
            )
            self.assertIn("for tile_y, tile_x in hl.tile([8192, 1024]):", source)
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            (source,) = self.compile(
                torch.mm,
                randn(8192, 256, dtype=torch.float32),
                randn(9216, 256, dtype=torch.float32).t(),
                tol=1e-3,
                backend="cute",
            )
            self.assertIn('dot_precision="ieee"', source)
            self.assertIn("for tile_y, tile_x in hl.tile([8192, 9216]):", source)
        finally:
            torch.backends.cuda.matmul.fp32_precision = previous

    @needs_native_matmul
    def test_transposed_bmm(self):
        # A batched product over a column-major b whose output rows straddle L2 lines
        # lowers as (b.mT @ a.mT).mT where its rule says so
        # (misaligned_bmm_transposes()).
        (source,) = self.compile(
            torch.bmm,
            randn(64, 1000, 64),
            randn(64, 1000, 64).transpose(1, 2),
            tol=1e-2,
            backend="cute",
        )
        self.assertIn(
            "for tile_z, tile_y, tile_x in hl.tile([64, 1000, 1000]):", source
        )
        if misaligned_bmm_transposes(64, 1000, 1000, 64):
            self.assertIn("tmp0 = in0[tile_z, tile_y, tile_r]", source)
            self.assertIn("tmp1 = in1[tile_z, tile_r, tile_x]", source)
            self.assertIn(
                "out0[tile_z, tile_y, tile_x] = acc.to(torch.bfloat16)", source
            )
            self.assertIn(
                "empty_strided_cuda((64, 1000, 1000), (1000000, 1, 1000), "
                "torch.bfloat16)",
                self.code,
            )
            self.assertIn(
                "helion_fused_bmm_0(reinterpret_tensor(arg1_1, (64, 1000, 64), "
                "(64000, 64, 1), 0), reinterpret_tensor(arg0_1, (64, 64, 1000), "
                "(64000, 1, 64), 0), buf0)",
                self.code,
            )
            self.assertIn(
                "return (reinterpret_tensor(buf0, (64, 1000, 1000), "
                "(1000000, 1000, 1), 0), )",
                self.code,
            )
        # Rows of whole lines ([64, 1024, 64] @ [64, 64, 1024]) and a
        # row-major b stay as written.
        for b in (
            randn(64, 1024, 64).transpose(1, 2),
            randn(64, 64, 1000),
        ):
            n = b.size(2)
            (source,) = self.compile(
                torch.bmm, randn(64, n, 64), b, tol=1e-2, backend="cute"
            )
            self.assertIn(
                f"for tile_z, tile_y, tile_x in hl.tile([64, {n}, {n}]):", source
            )

    @needs_native_matmul
    def test_a_view_that_the_tiles_of_a_product_do_not_fit(self):
        def view(x, b, c):
            return (x @ b).view(129, 256) * c.t()

        def shared(x, b, c):
            y = x * 0.5
            p, q = y @ b, y @ (b + 1)
            return p + q, p.view(129, 256) * c.t()

        def equal_rows(x, b, c):
            p = x[:1, :1].expand(2, 129, -1) @ b[:1, :, :1].expand(2, -1, 128)
            return p.view(129, 256) * c.t()

        def one_matrix(x, b, c):
            return torch.bmm(x, b[:1].expand(2, -1, -1)).view(129, 256) * c.t()

        # Even integers, so that the products of x * 0.5 are exact.
        x, b, c = (
            2 * torch.randint(-4, 5, size, device=DEVICE).float()
            for size in ((2, 129, 76), (2, 76, 128), (256, 129))
        )
        for backend in ("cute", "triton"):
            for fn in (view, shared, equal_rows, one_matrix):
                with self.subTest(backend=backend, fn=fn.__name__):
                    self.compile(fn, x, b, c, backend=backend, tol=0)

    @needs_native_matmul
    def test_one_row_beside_a_reduction(self):
        def centered(x, v):
            return x @ (v - v.mean(-1, keepdim=True)).mT

        def attention(q, v):
            return F.scaled_dot_product_attention(q, v + 1, v + 1)

        for fn, *sizes in (
            (centered, (2, 3, 1, 408), (2, 3, 64, 408)),
            (attention, (2, 300, 1), (2, 300, 1)),
        ):
            with self.subTest(fn=fn.__name__):
                args = [randn(*size, dtype=torch.float32) for size in sizes]
                self.compile(fn, *args, tol=1e-4, backend="cute")

    @needs_native_matmul
    def test_a_shared_matrix_beside_a_batch_of_them(self):
        def fn(x, w, b):
            y = x * 0.5
            return y @ w.t(), y @ b

        for dtype in (torch.float32, torch.bfloat16):
            # Integers, so that each sum of the products is exact.
            x, w, b = (
                torch.randint(-4, 5, size, device=DEVICE).to(dtype)
                for size in ((2, 76, 129), (128, 76), (2, 76, 128))
            )
            for backend in ("cute", "triton"):
                with self.subTest(backend=backend, dtype=dtype):
                    self.compile(fn, x.mT, w, b, tol=0, backend=backend)

    @needs_native_matmul
    def test_products_of_a_batch_whose_rows_have_gaps(self):
        # Inductor merges the loops of x @ w to [24, 5], as all matrices of this x read
        # w. With a v for each matrix, also one that is computed from its number, the
        # kernel of both products keeps the loop over the matrices.
        def fn(x, w, v):
            x = x[..., :4]
            return x @ w, x @ v

        def pairs(x, w, v):
            return fn(x, w, v.repeat_interleave(2, 0))

        def numbered(x, w, v):
            number = torch.arange(6, dtype=v.dtype, device=v.device)[:, None, None]
            return fn(x, w, number.expand(6, 4, 5))

        # All products are exact in BF16.
        x, w, v, half, shared = (
            randn(*size).sign()
            for size in ((6, 4, 6), (4, 5), (6, 4, 5), (3, 4, 5), (4, 5))
        )
        for program, other, tiles in (
            (fn, v, "[6, 4, 5]"),
            (pairs, half, "[6, 4, 5]"),
            (numbered, v, "[6, 4, 5]"),
            (fn, shared, "[24, 5]"),
        ):
            for backend in ("cute", "triton"):
                with self.subTest(program=program, v=other.shape, backend=backend):
                    sources = self.compile(program, x, w, other, tol=0, backend=backend)
                    # (CuTe stores the numbers first.)
                    (products,) = (s for s in sources if "mm(" in s)
                    self.assertIn(f"hl.tile({tiles})", products)
                    self.assertEqual(products.count("mm("), 2)

    @needs_native_matmul
    def test_dot_axes_follow_the_output(self):
        # The dot's rows are the axis the output's store scales by its row stride,
        # whatever the operands load: ones_like(a) @ b keeps its rows on tile_y.
        a, b = randn(256, 512), randn(384, 512).t()
        (source,) = self.compile(
            lambda a, b: torch.ones_like(a) @ b, a, b, tol=1e-2, backend="cute"
        )
        self.assertIn("for tile_y, tile_x in hl.tile([256, 384]):", source)
        # The transposed product with a fused epilogue (an MLP's
        # relu(x @ w.t())) keeps its rows on tile_y and the epilogue in it.
        a, b = randn(4096, 1024), randn(1024, 1024).t()
        transposed = transposes(4096, 1024, 1024)
        (source,) = self.compile(
            lambda a, b: torch.relu(a @ b), a, b, tol=1e-2, backend="cute"
        )
        if transposed:
            self.assertIn("for tile_y, tile_x in hl.tile([1024, 4096]):", source)
        # a @ b + a @ c with c row-major transposes a @ b only, so the two dots stay in
        # kernels of their own (HelionScheduling.can_fuse()).
        # (small integers keep each bf16 product, and their sum, exact)
        a, b, c = (
            torch.randint(-1, 2, shape, device=DEVICE).to(torch.bfloat16)
            for shape in ((4096, 1024), (1024, 1024), (1024, 1024))
        )
        b = b.t()
        sources = self.compile(
            lambda a, b, c: a @ b + a @ c, a, b, c, tol=1e-2, backend="cute"
        )
        if transposed:
            self.assertEqual(len(sources), 2)
            self.assertTrue(
                any(
                    "for tile_y, tile_x in hl.tile([1024, 4096]):" in s for s in sources
                )
            )
            self.assertTrue(
                any(
                    "for tile_y, tile_x in hl.tile([4096, 1024]):" in s for s in sources
                )
            )
        # An operand that is still a prologue has no layout to prove K-major,
        # so its product stays as written.
        s = randn(1024, 1)
        # (the dot reads s + b rounded to bf16, as eager's bf16 sum is)
        expected = (a.float() @ (s + b).float()).to(torch.bfloat16)
        sources = self.compile(
            lambda a, b, s: a @ (s + b),
            a,
            b,
            s,
            expected=expected,
            tol=1e-2,
            backend="cute",
        )
        self.assertIn("for tile_y, tile_x in hl.tile([4096, 1024]):", sources[-1])

    @needs_native_matmul
    def test_reduction_before_dot_operand(self):
        def fn(a):
            return (a * a.square().sum(-1, keepdim=True)) @ a.mT

        a = torch.ones((1, 256), device=DEVICE, dtype=torch.bfloat16)
        self.compile(fn, a, expected=fn(a), tol=0, backend="cute")

    @needs_native_matmul
    def test_tanh_on_dot_inputs(self):
        def fn(a, b):
            return a.tanh() @ b.tanh()

        a = randn(128, 256, dtype=torch.bfloat16)
        b = randn(256, 128, dtype=torch.bfloat16)
        # Each torch.tanh(tmp).to(torch.bfloat16) rounds before the dot.
        # FP32 eager skips both casts and differs near cancellation.
        (source,) = self.compile(fn, a, b, expected=fn(a, b), backend="cute")
        self.assertEqual(source.count("torch.tanh("), 2)

    @needs_native_matmul
    def test_matmul_prologues_and_epilogue(self):
        def fn(a, b, c):
            return (a.relu() @ b.neg()).relu() @ c

        # With signs as inputs the first product is exact in bf16.
        a = randn(128, 256).sign()
        b = randn(256, 512).sign()
        c = randn(512, 384).sign()
        first, second = self.compile(fn, a, b, c, backend="cute")
        self.assertEqual(first.count("torch.relu("), 2)
        self.assertNotIn("torch.relu(", second)

    @needs_native_matmul
    def test_stacked_matmul_outputs(self):
        def fn(a, b, w):
            return torch.stack([a @ w, b @ w], -1)

        # Both products are exact in BF16 and store to alternating elements.
        a = randn(512, 256).sign()
        b = randn(512, 256).sign()
        w = randn(256, 384).sign()
        (source,) = self.compile(
            fn, a, b, w, backend="cute", expected=fn(a, b, w), tol=0
        )
        self.assertEqual(source.count("torch.addmm("), 2)

        # With a shared left operand tcgen05 stacks both products in
        # one accumulator. Each SIMT store advances by one member tile.
        def shared_left(x, w0, w1):
            return torch.stack([x @ w0, x @ w1], -1)

        w1 = -w
        (source,) = self.compile(
            shared_left, a, w, w1, backend="cute", expected=shared_left(a, w, w1), tol=0
        )
        self.assertEqual(source.count("torch.addmm("), 2)

    @needs_native_matmul
    def test_bmm_sliced_operands(self):
        def fn(a, b):
            return torch.bmm(a[:, :, 1:].relu(), b[:, :, 1:].neg().mT)

        a = randn(3, 37, 66, dtype=torch.float16)
        b = randn(3, 61, 66, dtype=torch.float16)
        self.compile(fn, a, b, backend="cute")

    @needs_native_matmul
    @config.patch(force_shape_pad=True)
    def test_padded_operand(self):
        # pad_mm pads N from 1001 to 1008; over an N-major b the pad is a kernel of its
        # own, whose output the dot reads as tiles.
        a, b = randn(64, 128), randn(128, 1001)
        sources = self.compile(torch.matmul, a, b, tol=1e-2, backend="cute")
        self.assertEqual([bool(DOT_RE.search(s)) for s in sources], [False, True])
        self.assertNotIn("hl.load(", sources[1])
        # Over a K-major b the product writes the first 1001 columns of the padded
        # output (HelionChoices.pad_matmul_output()). The graph returns the slice, so
        # the pad columns hold eager's sum(|a| * 0, 1) (_pad_of_product()).
        a, b = randn(64, 128), randn(1001, 128).t()
        sources = self.compile(torch.matmul, a, b, backend="cute")
        if DeviceProperties.create(torch.device(DEVICE)).major != 10:
            self.assertEqual([bool(DOT_RE.search(s)) for s in sources], [False, True])
            self.assertIn("tmp1 = in1[tile_r, tile_x]", sources[1])
            self.assertNotIn("hl.load(", sources[1])
            return
        (dot,) = [s for s in sources if DOT_RE.search(s)]
        self.assertIn("for tile_y, tile_x in hl.tile([64, 1001]):", dot)
        self.assertIn("tmp1 = in1[tile_r, tile_x]", dot)
        self.assertNotIn("hl.load(", dot)
        self.assertTrue(any("torch.abs(" in s and "torch.sum(" in s for s in sources))
        self.assertIn(
            "empty_strided_cuda((64, 1008), (1008, 1), torch.bfloat16)", self.code
        )
        # Where every reader reads within the slice, a small kernel zeroes the pad.
        relu = lambda a, b: torch.matmul(a, b).relu()  # noqa: E731
        sources = self.compile(relu, a, b, backend="cute")
        self.assertTrue(
            any(
                "tmp0 = 0.0" in s and "hl.full([], tmp0, dtype=torch.float32)" in s
                for s in sources
            )
        )
        self.assertFalse(any("torch.abs(" in s for s in sources))
        # An M pad over a K-major a likewise: the pad rows hold sum(|b| * 0, 0).
        a, b = randn(1001, 128), randn(64, 128).t()
        sources = self.compile(torch.mm, a, b, backend="cute")
        (dot,) = [s for s in sources if DOT_RE.search(s)]
        self.assertIn("for tile_y, tile_x in hl.tile([1001, 64]):", dot)
        self.assertTrue(any("torch.abs(" in s and "torch.sum(" in s for s in sources))
        self.assertIn(
            "empty_strided_cuda((1008, 64), (64, 1), torch.bfloat16)", self.code
        )
        # A pad whose columns the program reads keeps its pad kernel: a @ 0 is NaN in a
        # row of a that holds inf.
        a, b = randn(64, 128), randn(1001, 128).t()
        a[3, 5] = float("inf")
        fn = lambda a, b: a @ F.pad(b, (0, 7))  # noqa: E731
        sources = self.compile(fn, a, b, backend="cute")
        self.assertEqual([bool(DOT_RE.search(s)) for s in sources], [False, True])

        def strided(a, b):
            return (a @ F.pad(b, (0, 7)))[:, :1001].as_strided((64, 1008), (1008, 1))

        # An as_strided that reads past the slice (_read_past()) reads eager's pad
        # values; no kernel copies b.
        sources = self.compile(strided, a, b, backend="cute")
        (dot,) = [s for s in sources if DOT_RE.search(s)]
        self.assertIn("for tile_y, tile_x in hl.tile([64, 1001]):", dot)
        self.assertTrue(any("torch.abs(" in s and "torch.sum(" in s for s in sources))
        self.assertNotIn("empty_strided_cuda((128, 1008)", self.code)

    @needs_native_matmul
    @config.patch(shape_padding=False)
    def test_unaligned_k_major_operands(self):
        # K-major rows TMA cannot load: on an SM100-family GPU, kernels copy each
        # operand into aligned rows ahead of the product
        # (HelionChoices.stage_matmul_operand()).
        a, b = randn(64, 4097), randn(128, 4097).t()
        sources = self.compile(torch.mm, a, b, tol=1e-2, backend="cute")
        if DeviceProperties.create(torch.device(DEVICE)).major != 10:
            self.assertEqual(len(sources), 1)
            return
        *copies, dot = sources
        self.assertEqual(len(copies), 2)
        for copy in copies:
            self.assertNotRegex(copy, DOT_RE)
        self.assertIn("for tile_y, tile_x in hl.tile([64, 128]):", dot)
        self.assertIn("tmp0 = in0[tile_y, tile_r]", dot)
        self.assertIn("tmp1 = in1[tile_r, tile_x]", dot)
        self.assertIn(
            "empty_strided_cuda((64, 4097), (4160, 1), torch.bfloat16)", self.code
        )
        self.assertIn(
            "empty_strided_cuda((4097, 128), (1, 4160), torch.bfloat16)", self.code
        )
        # An operand under the staging threshold is read as it is. (A function of its
        # own: a second shape would make torch.mm's dims dynamic.)
        sources = self.compile(
            torch.matmul, randn(32, 4097), b, tol=1e-2, backend="cute"
        )
        self.assertEqual(len(sources), 2)
        self.assertNotIn("empty_strided_cuda((32, 4097), (4160, 1)", self.code)
        # A view whose rows line up from an odd offset gets a fresh copy at an aligned
        # base.
        fn = lambda x, b: x[1:].view(64, 4096) @ b  # noqa: E731
        x, b = randn(64 * 4096 + 1), randn(128, 4096).t()
        copy, dot = self.compile(fn, x, b, tol=1e-2, backend="cute")
        self.assertNotRegex(copy, DOT_RE)
        self.assertIn("tmp0 = in0[tile_y, tile_r]", dot)
        self.assertIn(
            "empty_strided_cuda((64, 4096), (4096, 1), torch.bfloat16)", self.code
        )

    @needs_native_matmul
    def test_pad_prologue(self):
        # F.pad of a is a kernel of its own too (on Triton it stays in the dot:
        # TestInductorMatmul.test_operand).
        fn = lambda a, b: torch.nn.functional.pad(a, (0, 8, 0, 4)) @ b  # noqa: E731
        sources = self.compile(fn, randn(36, 64), randn(72, 136), backend="cute")
        self.assertEqual([bool(DOT_RE.search(s)) for s in sources], [False, True])
        self.assertIn("tmp0 = in0[tile_y, tile_r]", sources[1])

    def test_split_reduction_takes_its_producer(self):
        # The SiLU backward that a split's first kernel takes
        # (reindex_onto_reduction()), compiled and run by the CuTe backend:
        # channels-last bf16 with its channel sums.
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))

        def silu_backward(g, x):
            s = torch.sigmoid(x.float())
            y = (g.float() * s * (1 + x.float() * (1 - s))).to(g.dtype)
            return y, y.sum([0, 2, 3]).float()

        cl = torch.channels_last
        args = [randn(8, 32, 28, 28).to(memory_format=cl) for _ in range(2)]
        # The reference in bf16: with fp32 inputs .to(g.dtype) would not round.
        first, *rest = self.compile(
            silu_backward,
            *args,
            expected=silu_backward(*args),
            tol=2e-2,
            backend="cute",
        )
        self.assertTrue(rest)
        self.assertRegex(first, r"out0\[[^\]]*tile_r[^\]]*\] = ")
        self.assertIn("acc = acc + torch.sum(", first)

    def test_reduction_runs(self):
        # A sum over N and W whose runs are a tile (HelionKernel.rdim_runs()),
        # compiled and run by the CuTe backend: the masked bf16 copy of a
        # [4, 48, 100] slice of a [4, 48, 128] tensor and its channel sums, read in
        # vectors of the views in0[tile_x, tile_q, tile_r].
        x = torch.randn(4, 48, 128, device=DEVICE, dtype=torch.bfloat16)[..., :100]
        mask = torch.rand(4, 48, 100, device=DEVICE) < 0.3
        s = torch.tensor(0.5, device=DEVICE, dtype=torch.bfloat16)

        def fn(x, mask, s):
            where = torch.where(mask, s, x)
            return where, where.sum([0, 2]).float()

        (source,) = self.compile(fn, x, mask, s, tol=1e-2, backend="cute")
        self.assertIn("for tile_x, tile_q in hl.tile([48, 4], block_size=", source)
        self.assertRegex(source, r"out0\[tile_x, tile_q, :\] = ")
        # Runs of 364, whose default config reduces each run in a lane loop
        # over thread_idx[0] and the 4 runs over thread_idx[1], then stores the
        # total from one thread.
        x = torch.randn(4, 48, 364, device=DEVICE, dtype=torch.bfloat16)
        mask = torch.rand(4, 48, 364, device=DEVICE) < 0.3
        (source,) = self.compile(fn, x, mask, s, tol=1e-2, backend="cute")
        self.assertIn("for tile_x, tile_q in hl.tile([48, 4], block_size=", source)

    def test_reduction_runs_masked_block_and_epilogue(self):
        # Five runs, a block of 8 whose three masked lanes must not join the
        # reduction: an int32 amax of negative values (a masked 0 would beat
        # them), an fp32 amin of values of 1 or more and a prod of values near
        # 1 (a masked 0 would spoil both).
        cases = (
            (lambda x: x.amax([0, 2]), torch.randint(-1000, -1, (5, 24, 37)).int(), 0),
            (lambda x: x.amin([0, 2]), 1 + torch.rand(5, 24, 37), 0),
            (
                lambda x: x.permute(1, 0, 2).reshape(24, -1).prod(1),
                1 + 0.01 * torch.rand(5, 24, 37),
                1e-4,
            ),
        )
        for reduce, x, tol in cases:
            (source,) = self.compile(reduce, x.to(DEVICE), tol=tol, backend="cute")
            self.assertIn("hl.tile([24, 5], block_size=[None, 8])", source)
        # An epilogue that reads the runs' result per element: x less the
        # mean over N and W of 3 runs of 700.
        fn = lambda x: x - x.mean([0, 2], keepdim=True)  # noqa: E731
        x = torch.randn(3, 16, 700, device=DEVICE)
        (source,) = self.compile(fn, x, tol=1e-5, backend="cute")
        self.assertIn("hl.tile([16, 3], block_size=[None, 4])", source)

    def test_reduction_runs_declines_for_cute(self):
        # Kernels the CuTe lane split cannot take over the runs read the flat
        # rdim (HelionKernel.rdim_runs()): a reduction that reads another one
        # (the sum of (x - mean) ** 2 over 4 runs of 364), and a loop over
        # runs of 12 whose epilogue adds into an input in place.
        x = torch.randn(4, 64, 364, device=DEVICE)

        def centered_square_sum(x):
            return ((x - x.mean([0, 2], keepdim=True)) ** 2).sum([0, 2])

        (source,) = self.compile(centered_square_sum, x, tol=1e-3, backend="cute")
        self.assertNotIn("tile_q", source)
        x = torch.randn(4, 24, 12, device=DEVICE)
        o = torch.randn(24, device=DEVICE)

        def add_sums(o, x):
            o.add_(x.sum([0, 2]))
            return o

        expected = add_sums(o.clone(), x)
        (source,) = self.compile(
            add_sums, o, x, expected=expected, tol=1e-4, backend="cute"
        )
        self.assertNotIn("tile_q", source)
        # Runs of 100, which a kernel can read as one block, in a kernel that
        # loops anyway (persistent reductions off): the same.
        x = torch.randn(4, 24, 100, device=DEVICE)
        with config.patch({"triton.persistent_reductions": False}):
            expected = add_sums(o.clone(), x)
            (source,) = self.compile(
                add_sums, o, x, expected=expected, tol=1e-4, backend="cute"
            )
        self.assertNotIn("tile_q", source)
        # A value broadcast along the runs (x[0] for each of 3 runs of 128),
        # alone or through a producer stored in the same kernel: no tile of
        # the runs reduces it (HelionKernel.rdim_runs(), broadcast_runs()).
        x = torch.randn(3, 16, 128, device=DEVICE)

        def broadcast_product(x):
            y = x[0].expand_as(x) * 2
            return y, y.sum([0, 2])

        for fn in (lambda x: x[0].expand_as(x).sum([0, 2]), broadcast_product):
            sources = self.compile(fn, x, tol=1e-3, backend="cute")
            self.assertFalse(any("tile_q" in source for source in sources))
        # A gather broadcast along the runs, table[idx] for each of 4 runs of
        # 128: read with idx's value held fixed it reads one element along the
        # runs, as idx does, and no tile of the runs reduces it either.
        table = torch.randn(1000, device=DEVICE)
        idx = torch.randint(0, 1000, (64, 128), device=DEVICE)

        def gathered_sum(table, idx):
            return table[idx][None].expand(4, 64, 128).sum([0, 2])

        with config.patch(assert_indirect_indexing=False):
            sources = self.compile(gathered_sum, table, idx, tol=1e-3, backend="cute")
        self.assertFalse(any("tile_q" in source for source in sources))
        # A variance over runs of 640, 2**21 values or more (layout_split_pays()),
        # whose reductions one kernel would leave to the flat rdim: the layout
        # split reads the runs as views (reads_runs()), with no // of the flat
        # rdim.
        x = torch.randn(8, 512, 640, device=DEVICE)
        sources = self.compile(centered_square_sum, x, tol=1e-3, backend="cute")
        self.assertFalse(any("//" in source for source in sources))

    def test_transposed_pads(self):
        # The CE backward of a padded vocabulary computed into its pad, and
        # the pad's transposed copy, compiled and run by the CuTe backend.
        self.check_transposed_pads("bf16", "cute")

    def test_padded_softmax(self):
        # Swin's padded softmax as one kernel, compiled and run by the CuTe
        # backend.
        self.check_padded_softmax("cute")

    def test_explicit_casts(self):
        self.check_explicit_casts("cute")

    @needs_native_matmul
    def test_explicit_cast_in_attention(self):
        self.check_explicit_cast_in_attention("cute")

    def test_emulated_pointwise(self):
        self.check_emulated_pointwise("cute")

    def test_emulated_batch_invariance(self):
        self.check_emulated_batch_invariance("cute")

    def test_emulated_dequantize_sum(self):
        self.check_emulated_dequantize_sum("cute")

    def test_emulated_reductions(self):
        self.check_emulated_reductions("cute")

    def test_emulated_unary_ops(self):
        self.check_emulated_unary_ops("cute")

    def test_emulated_erf_keeps_a_float_result(self):
        # A half input alone does not make this a half operation. Keep
        # the unrounded result when computing both outputs from one erf.
        def fn(x):
            y = x.float().erf()
            return y, y.half()

        x = torch.tensor(
            [0.0014820098876953125, 0.5], dtype=torch.float16, device=DEVICE
        )
        (wide, narrow), _ = self.under_emulation(fn, x, backend="cute")
        torch.testing.assert_close(wide, x.float().erf(), rtol=1e-6, atol=0)
        self.assertEqual(narrow, wide.half(), atol=0, rtol=0)

    def test_implicit_values(self):
        self.check_implicit_values("cute")

    @skipIfRefEager("compile_config not supported in ref eager mode")
    def test_partials_sum(self):
        self.check_partials_sum("cute")

    @unittest.skipUnless(
        MIX_ORDER_FINISHES,
        "this PyTorch's mix-order codegen asks no kernel for its finishes",
    )
    def test_ends_of_sums(self):
        with pin_blocks(1):
            self.check_ends_of_sums("cute", 65536, 384)

    @unittest.skipUnless(
        MIX_ORDER_FINISHES,
        "this PyTorch's mix-order codegen asks no kernel for its finishes",
    )
    def test_split_partials(self):
        self.check_split_partials("cute")

    def test_rounded_product(self):
        self.check_rounded_product("cute")

    def test_rounded_division(self):
        self.check_rounded_division("cute")

    def test_float_trunc_division(self):
        self.check_float_trunc_division("cute")

    def test_float_floor_division(self):
        self.check_float_floor_division("cute")

    def test_rounded_quotients(self):
        self.check_rounded_quotients("cute")

    def test_softmax_reciprocal(self):
        # A softmax normalized by its sum's reciprocal, compiled and run by
        # the CuTe backend.
        self.check_softmax_reciprocal("cute")

    def test_two_step_variance(self):
        self.check_two_step_variance("cute")

    def test_pow(self):
        self.check_pow("cute")

    def test_unsupported_op(self):
        # Helion's CuTe backend compiles no lgamma.
        x = torch.rand(64, 100, device=DEVICE) + 0.5
        self.assertUnsupported("lgamma", torch.lgamma, x, backend="cute")
        (source,) = self.compile(torch.exp, x, tol=1e-4, backend="cute")
        self.assertIn('backend="cute"', source)

    @looped
    def test_arg_reduction(self):
        # arg_reduce()'s combine emits isnan, logical_and/or/not and an int64
        # where, which backend_ops() does not see in the node's body.
        x = torch.randn(64, 100, device=DEVICE)
        x[3, 10] = float("nan")
        fn = lambda x: (torch.argmax(x, -1), torch.any(x > 2.0, -1))  # noqa: E731
        (source,) = self.compile(fn, x, backend="cute")
        self.assertIn("torch.any(", source)

    @looped
    def test_online_softmax(self):
        # online_softmax_reduce()'s combine emits exp, abs, neg, maximum and
        # where, which backend_ops() does not see in the node's body.
        x = torch.randn(64, 100, device=DEVICE)
        fn = lambda x: torch.softmax(x, -1)  # noqa: E731
        (source,) = self.compile(fn, x, tol=1e-4, backend="cute")
        self.assertIn("torch.maximum(acc, ", source)

    def test_long_rdim_named_by_input(self):
        # TestInductorBackend.test_long_rdim_named_by_input's rdim of 4096,
        # named by the input's full rdim, whose load Helion drops.
        fn = lambda x: (x * torch.arange(4096, device=x.device)).sum(-1)  # noqa: E731
        x = torch.randn(64, 4096, device=DEVICE)
        (source,) = self.compile(fn, x, tol=1e-3, backend="cute")
        self.assertIn("rdim = in0[tile_x, :].size(1)", source)

    def test_expanded_input(self):
        # TestInductorBackend.test_expanded_input's stores of a value expanded
        # over the tiles its stride-0 input lacks, over 2-D and 3-D tiles.
        x = torch.randn(1, 7, 31, device=DEVICE).expand(64, 7, 31)
        (source,) = self.compile(lambda x: x * 2, x, backend="cute")
        self.assertIn("out0[tile_y, tile_x] = tmp2.expand(tile_y, tile_x)", source)
        i = torch.randint(0, 17, (1, 7), device=DEVICE).expand(64, 7)
        w = torch.randn(17, 31, device=DEVICE)
        with config.patch(assert_indirect_indexing=False):
            (source,) = self.compile(
                lambda i, w: F.embedding(i, w) * 2, i, w, backend="cute"
            )
        self.assertIn(".expand(tile_z, tile_y, tile_x)", source)

    def test_long_softmax_rdim(self):
        # Softmax over rdims of 4096 reads each rdim as one block, up to
        # PERSISTENT_SOFTMAX_RDIM: its max, its sum of exps and the output pass
        # over an rdim the autotuner can keep in registers, where Triton's loop
        # reads it twice (TestInductorBackend.test_long_softmax_rdim). A kernel
        # that only reduces the rdim, as cross-entropy's max and sum of exps,
        # keeps the loop, which reads it once (rereads_rdim()).
        x = torch.randn(64, 4096, device=DEVICE)
        fn = lambda x: torch.softmax(x, -1)  # noqa: E731
        (source,) = self.compile(fn, x, tol=1e-4, backend="cute")
        self.assertIn("tmp0 = in0[tile_x, :]", source)
        self.assertNotIn("for tile_r", source)
        t = torch.randint(0, 4096, (64,), device=DEVICE)
        fn = lambda x, t: F.cross_entropy(x, t, reduction="none")  # noqa: E731
        with config.patch(assert_indirect_indexing=False):
            sources = self.compile(fn, x, t, tol=1e-4, backend="cute")
        self.assertTrue(any("for tile_r in hl.tile(4096):" in s for s in sources))
        # So does one that also writes y = x * 2, which the softmax's results
        # do not reach: the loop writes it in the pass that reduces the rdim.
        (source,) = self.compile(
            self.logsumexp_beside_logits, x, tol=1e-4, backend="cute"
        )
        self.assertIn("for tile_r in hl.tile(4096):", source)

    @patch.dict(os.environ, HELION_FAST_MATH="0")
    def test_argmax_beside_a_long_softmax(self):
        # An argmax leaves the softmax's rdim in one block, which computes x * t and its
        # exp once: a sampling step took three loops over tile_r, and computed them in
        # two.
        x = torch.randn(64, 4096, device=DEVICE)
        x[1] = float("-inf")
        x[2, 7] = float("nan")
        # (With an infinity, the softmax reads x * t - max and not (x - max) * t.)
        x[3, [100, 3000]] = 9.0
        x[3, 50] = float("-inf")
        x[4, [100, 3000]] = -9.0
        t = torch.tensor(0.7, device=DEVICE)

        # (Nothing reads x.amin(-1) again: one reduction whose result is read is enough.)
        def sample(x, t, scale=torch.mul):
            p = torch.softmax(scale(x, t), -1)
            return p, torch.argmax(p, -1), torch.argmin(x, -1), x.amin(-1)

        # Each pass rounds the product: fused into t - t.amax(-1, True) in some passes and not
        # in others, one of two equal elements got the larger probability.
        for fn, op in (
            (sample, "hl._mul_rn("),
            (functools.partial(sample, scale=torch.div), "hl._div_rn("),
        ):
            (source,) = self.compile(fn, x, t, tol=1e-4, backend="cute")
            self.assertNotIn("for tile_r", source)
            self.assertEqual(source.count("torch.exp("), 1)
            self.assertIn(op, source)

        def above_least(x):
            z = x * 0.7
            return z - z.amin(-1, True), x.argmax(-1)

        (source,) = self.compile(above_least, x, tol=1e-4, backend="cute")
        self.assertIn("hl._mul_rn(", source)
        # (a softmax of x itself is one reduction, online_softmax_reduce)
        fn = lambda x: (torch.softmax(x, -1), torch.argmax(x, -1))  # noqa: E731
        (source,) = self.compile(fn, x, tol=1e-4, backend="cute")
        self.assertNotIn("for tile_r", source)
        # The loop stays for a strided rdim, and beside a LayerNorm, whose loop scales
        # what it sums: a plain sum of 4096 values of 2**117 is infinite.
        y = torch.randn(64, 4096, device=DEVICE)
        y[0] = 2.0**117

        def normalized(y):
            return torch.argmax(y, -1), F.layer_norm(y, [4096]), y - y.amin(-1, True)

        (source,) = self.compile(normalized, y, tol=1e-4, backend="cute")
        self.assertIn("for tile_r in hl.tile(4096):", source)
        y = torch.randn(512, 4096, device=DEVICE)
        fn = lambda y: (torch.softmax(y, 0), torch.argmax(y, 0))  # noqa: E731
        # (whether Inductor splits this reduction depends on the GPU)
        with config.patch(split_reductions=False):
            (source,) = self.compile(fn, y, tol=1e-4, backend="cute")
        self.assertIn("for tile_r in hl.tile(512):", source)

    def test_long_welford_rdim(self):
        # A LayerNorm over rdims of 1536 reads each rdim as one block, up to
        # PERSISTENT_WELFORD_RDIM: its mean, the squared deviations from it
        # and the normalized values pass over an rdim the autotuner can keep in
        # registers, where the Welford loop reads it twice. A var_mean that
        # only reduces the rdim keeps the loop, which reads it once. A bf16
        # input over an rdim of 1100 (no multiple of a block) is one block
        # too.
        x = torch.randn(64, 1536, device=DEVICE)
        w, b = torch.randn(1536, device=DEVICE), torch.randn(1536, device=DEVICE)
        fn = lambda x, w, b: F.layer_norm(x, [1536], w, b)  # noqa: E731
        (source,) = self.compile(fn, x, w, b, tol=1e-4, backend="cute")
        self.assertIn("tmp0 = in0[tile_x, :]", source)
        self.assertNotIn("for tile_r", source)
        fn = lambda x: torch.var_mean(x, -1)  # noqa: E731
        (source,) = self.compile(fn, x, tol=1e-4, backend="cute")
        self.assertIn("for tile_r in hl.tile(1536):", source)
        x = torch.randn(512, 1100, device=DEVICE, dtype=torch.bfloat16)
        fn = lambda x: F.layer_norm(x, [1100])  # noqa: E731
        (source,) = self.compile(fn, x, tol=2e-2, backend="cute")
        self.assertNotIn("for tile_r", source)
        # Up to the bound where stock Inductor compiles a persistent kernel as
        # well (stock_persistent_variant(): inner rdims of up to 16384), the
        # block takes that kernel's two-pass, the mean then m2: an rdim of
        # 3072 values of 0.7 normalizes no further from 0 than stock's
        # persistent kernel, whose sum over r rounds to a mean a spacing
        # off (outputs of +-1.9e-5); CuTe's order at the default config sums
        # it exactly. 1024 values of 100000000 then 1024 of 100000008, whose
        # mean rounds to 100000000, get eager's variance, 32 (the exact one
        # is 16).
        fn = lambda x: F.layer_norm(x, [x.shape[-1]])  # noqa: E731
        x = torch.full((64, 3072), 0.7, device=DEVICE)
        stock = self.stock_persistent(fn, x).abs().max().item()
        (source,) = self.compile(
            fn, x, expected=torch.zeros_like(x), tol=2 * stock, backend="cute"
        )
        self.assertEqual(source.count("torch.sum("), 2)
        self.assertLessEqual(self.result.abs().max().item(), stock)

        def var_and_normalized(x):
            var, mean = torch.var_mean(x, -1, correction=0, keepdim=True)
            return var, (x - mean) * torch.rsqrt(var + 1e-5)

        x = torch.full((64, 2048), 1e8, device=DEVICE)
        x[:, 1024:] = 100000008.0
        self.compile(var_and_normalized, x, tol=1e-6, backend="cute")
        # Past it stock only loops, with Welford's updates, and the block
        # keeps the loop's numerics (HelionKernel.welford()): 24576 values of
        # 0.7 normalize to 0, as in eager; 24576 values near 1e37, whose sum
        # overflows, get a finite mean: outputs of 0 (a variance of inf), not
        # nan.
        # Inductor's split depends on the GPU (an H100 splits these rdims): off.
        self.enterContext(config.patch(split_reductions=False))
        x = torch.full((16, 24576), 0.7, device=DEVICE)
        (source,) = self.compile(fn, x, tol=0, backend="cute")
        # The mean and mean square of x * s, the deviations' sum, m2.
        self.assertEqual(source.count("torch.sum("), 4)
        self.assertEqual(self.result.count_nonzero().item(), 0)
        x = torch.randn(16, 24576, device=DEVICE) * 1e37
        (source,) = self.compile(fn, x, tol=0, backend="cute")
        self.assertNotIn("for tile_r", source)
        self.assertTrue(self.result.isfinite().all())
        # Constant rdims whose means round: 0.7 * 2**78, whose deviations' sum
        # squared overflows; 0.55 * 2**78, which an fp32 division of their
        # sum left a variance of 2.9e17; 0.55 * 2**100, whose squared
        # deviations overflow (inf from sum(d * d) - sum(d) ** 2 / R); 0.55 *
        # 2**74, whose sum of squares overflows where 2 * mean(x * s) ** 2
        # does not (the squares' test at the means' scale took it the plain
        # mean, a spacing off: a variance of 1.3e30 and outputs of +-1): the
        # deviations from the corrected mean are 0 each, and so is the
        # variance.
        for value in (0.7 * 2**78, 0.55 * 2**78, 0.55 * 2**100, 0.55 * 2**74):
            x = torch.full((16, 24576), value, device=DEVICE)
            self.compile(var_and_normalized, x, tol=0, backend="cute")
            self.assertEqual(self.result[0].count_nonzero().item(), 0)

    def test_mix_order_welford_keeps_two_pass(self):
        # A var_mean over r beside sums over x is one mix-order kernel, which
        # Inductor makes persistent itself (override_persistent_reduction): it
        # keeps Triton's persistent two-pass (HelionKernel.welford()), as an
        # rdim of 2048 under Triton's rule would, and no corrected mean.
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))
        x = torch.randn(8192, 2048, device=DEVICE)
        w = torch.randn(2048, device=DEVICE)

        def fn(x, w):
            var, mean = torch.var_mean(x, -1, correction=0)
            return var, mean, x.sum(0), (x * w).sum(0)

        (source,) = self.compile(fn, x, w, tol=1e-2, backend="cute")
        self.assertRegex(source, r"for tile_y in hl.tile\(\d+\):")
        self.assertNotIn("torch.isinf(", source)

    @staticmethod
    def logsumexp_beside_logits(x):
        y = x * 2
        m = y.amax(-1, keepdim=True)
        return y, m + (y - m).exp().sum(-1, keepdim=True).log()

    def test_gathered_slices(self):
        # TestInductorBackend.test_gather_cases' embedding lookups: CuTe reads
        # w's rdim at each value as a view of w subscripted by the value
        # (gather_subscript()), in a reduction over the rdim and in a softmax
        # that reads it whole.
        w = torch.randn(1000, 64, device=DEVICE)
        i = torch.randint(0, 1000, (16384,), device=DEVICE)
        for fn in (
            lambda i, w: F.embedding(i, w).pow(2).sum(-1),
            lambda i, w: torch.softmax(F.embedding(i, w), -1),
        ):
            with config.patch(assert_indirect_indexing=False):
                (source,) = self.compile(fn, i, w, tol=1e-4, backend="cute")
            self.assertRegex(source, r"in1\[tmp\d+, :\]")

    def test_inplace_param(self):
        # TestInductorBackend.test_inplace_param under CuTe, whose one parameter
        # lets it reduce each rdim of 128 over 32 threads, four elements a
        # thread (num_threads=[1, 32]). With an input and an output passed buf1
        # each, that config fails with "synthetic-lane reduction would reorder
        # a potentially aliasing write".
        x = torch.randn(1, 1, 64, 128, device=DEVICE)
        w = torch.randn(1, 1, 3, 3, device=DEVICE)
        (source,) = self.compile(conv_inplace, x, w, tol=1e-4, backend="cute")
        self.assertIn("def kernel(in_out0: torch.Tensor, out0: torch.Tensor)", source)
        kernel = PyCodeCache.load(source).kernel
        conv = F.conv2d(x, w, padding=1).view(64, 128)
        y, mean = conv.clone(), torch.empty(64, device=DEVICE)
        warp_per_rdim = helion.Config(block_sizes=[1], num_threads=[1, 32])
        kernel.bind((y, mean)).compile_config(warp_per_rdim)(y, mean)
        torch.testing.assert_close(y, conv + 1)
        expected = (conv + 1).pow(2).mean(-1)
        torch.testing.assert_close(mean, expected, rtol=1e-4, atol=1e-4)

    def test_masked_load_of_an_in_place_buffer(self):
        # The kernel of TestPersistentLoad.test_masked_load_of_an_in_place_buffer_reads_its_parameter
        # (a CPU render: a GPU's conv layout keeps y from being reused in
        # place there) on a GPU: reading the in-place buffer under the mask
        # through its one parameter, it runs the config whose lanes loop over
        # the rdim (256 threads over 513), which CuTe refused with two
        # parameters of the buffer, and matches eager.
        if not _has_cute_dsl():
            self.skipTest("requires CuTeDSL")
        kernel = PyCodeCache.load(IN_PLACE_MASKED_UPDATE_KERNEL).kernel
        # Stands in for the conv's output; the kernel updates its clone z in
        # place.
        y = torch.randn(8, 16, 32, 513, device=DEVICE, dtype=torch.bfloat16)
        z, amax = y.clone(), torch.empty(8, 16, 32, device=DEVICE)
        args = (z.view(128, 32, 513), amax.view(128, 32))
        bound = kernel.bind(args)
        lanes = {
            **bound.config_spec.default_config(),
            "num_threads": [0, 0, 256],
            "cute_vector_widths": [1, 1, 1],
            "cute_reduction_reloads": ["register"],
        }
        bound.compile_config(helion.Config(**lanes))(*args)
        expected = y.clone()
        expected[:, :, :8] = y[:, :, :8] * 2
        torch.testing.assert_close(z, expected)
        torch.testing.assert_close(amax, expected.float().amax(-1))

    def test_short_rdim_softmax(self):
        # TestPersistentLoad.test_short_rdim_is_named_by_an_input on a GPU: the
        # softmax over rdims of 9, its bias read at (r + 9*x) % 54, is one
        # persistent kernel named by the input's full rdim, and matches eager.
        def softmax(x, b):
            y = (x + b.to(torch.bfloat16)).view(-1, 9).float()
            return torch.softmax(y, -1).to(torch.bfloat16)

        x = torch.randn(512, 54, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(54, device=DEVICE)
        (source,) = self.compile(softmax, x, b, tol=1e-2, backend="cute")
        self.assertIn("rdim = in0[tile_x, :].size(1)", source)
        self.assertNotIn("tile_r", source)

    def test_masked_view(self):
        # TestInductorBackend.test_masked_view's pad: CuTe reads x through its
        # [64, 250] view too, masked past 250 along an x of 256.
        x = torch.randn(64, 250, device=DEVICE)
        (source,) = self.compile(lambda x: F.pad(x, (0, 6)) * 2, x, backend="cute")
        self.assertRegex(source, MASKED_VIEW_LOAD)

    def test_repeat_kv_reads_the_quotient_as_a_view_dim(self):
        # repeat_kv: k, stored token-major [S, Hk, D], expanded to Hk * 2
        # heads of [S, D]. The output's three dims leave no tile for the
        # repeat, so each head reads the [Hk, S, D] view at its head // 2, a
        # run of D consecutive elements along x, rather than the flat storage at
        # x + 64*(z // 2) + 256*y.
        fn, args = repeat_kv_case()
        (source,) = self.compile(fn, *args, backend="cute")
        self.assertIn("in0[tile_z.index // 2, tile_y, tile_x]", source)

    def test_rotate_half_rdim_segments(self):
        # TestInductorBackend.test_rotate_half_rdim_segments under the CuTe
        # backend, which packs the halves' slices of the rdims into vector loads
        # and stores (one output parameter, segment_subscript()).
        fn, args = rotate_half_case()
        (source,) = self.compile(fn, *args, tol=1e-4, backend="cute")
        self.assertIn("out0[tile_y, tile_x, 0:128] = ", source)
        self.assertIn("out0[tile_y, tile_x, 128:256] = ", source)

    def test_rdim_parts(self):
        check_rdim_parts(self, "cute")

    def test_a_very_long_variance_over_parts(self):
        # w names the rdim of 24576, so the parts are one block, past the length
        # that stock keeps one: its sums take both parts, for a scaled mean and a
        # corrected two-pass. A constant rdim normalizes to 0, as in eager.
        def norm(a, b, w):
            return F.layer_norm(torch.cat((a, b), -1), w.shape, w, eps=1e-12)

        part = (1 + torch.rand(37, 1, device=DEVICE)).expand(-1, 12288).contiguous()
        w = torch.ones(24576, device=DEVICE)
        with config.patch(split_reductions=False):
            (source,) = self.compile(norm, part, part.clone(), w, backend="cute", tol=0)
        self.assertNotIn("extra_mask=", source)
        self.assertEqual(source.count("torch.sum("), 4)

    def test_channel_cat_segments(self):
        check_channel_cat_segments(self, "cute")

    def test_norm_over_a_cat(self):
        check_norm_over_a_cat(self, "cute")

    def test_unequal_cat_segment_loops(self):
        check_unequal_cat_segment_loops(self, "cute")

    def test_max_pool_gradient(self):
        check_max_pool_gradient(self, "cute")

    def test_max_pool_gradient_declines(self):
        check_max_pool_gradient(self, "cute", MAX_POOL_SCATTERS)

    def test_max_pool_gradient_written_indices(self):
        check_max_pool_gradient_written_indices(self, "cute")

    def test_max_pool_gradient_computed_offsets(self):
        check_max_pool_gradient_computed_offsets(self, "cute")

    def test_batch_norm_unrolls_runs(self):
        # A training BatchNorm over an NCHW [4, 32, 14, 14] bf16, its running
        # statistics updated in place: one persistent kernel over the 32
        # channels that reads each image's run of 196 as a load of its own
        # (HelionKernel.rdim_runs(), unroll_runs()) and sums the runs' values
        # elementwise before each reduction, where the flat rdim of 784 read
        # each element at r // 196 and r % 196.
        x = torch.randn(4, 32, 14, 14, device=DEVICE, dtype=torch.bfloat16)
        mean, var = torch.zeros(32, device=DEVICE), torch.ones(32, device=DEVICE)
        weight, bias = torch.randn(32, device=DEVICE), torch.randn(32, device=DEVICE)
        expected = batch_norm_relu(x.float(), mean.clone(), var.clone(), weight, bias)
        expected = (expected[0].to(x.dtype), *expected[1:])
        sources = self.compile(
            batch_norm_relu,
            x,
            mean,
            var,
            weight,
            bias,
            expected=expected,
            tol=2e-2,
            backend="cute",
        )
        (source,) = [s for s in sources if "hl.tile(32)" in s]
        self.assertRegex(source, r"in\d+\[tile_x, 3, :\]")
        self.assertNotIn("tile_q", source)

    def test_batch_norm_unrolls_runs_over_the_layout_split(self):
        # 1.4M values over rdims of 14400, which the layout split would take
        # (HelionChoices.layout_split_pays()): one kernel all the same, its 16
        # runs of 900 unrolled (HelionChoices.reads_runs()), where the
        # statistics alone keep the split's kernels. Runs of 784, whole
        # packets, read flat: test_batch_norm_reads_whole_packet_runs_flat.
        x = torch.randn(16, 96, 30, 30, device=DEVICE, dtype=torch.bfloat16)
        w, b = torch.randn(96, device=DEVICE), torch.randn(96, device=DEVICE)
        # Inductor's split depends on the GPU (split_as_on_gb300()).
        self.enterContext(split_as_on_gb300())
        (source,) = self.compile(bn_affine, x, w, b, tol=2e-2, backend="cute")
        self.assertRegex(source, r"in\d+\[tile_x, 15, :\]")
        stats = lambda x: torch.var_mean(x, [0, 2, 3], correction=0)  # noqa: E731
        self.assertGreater(len(self.compile(stats, x, tol=1e-2, backend="cute")), 1)

    def test_batch_norm_over_many_runs_stays_whole(self):
        # 2M values over rdims of 32768 in 32 runs of 1024, which the layout
        # split would take (HelionChoices.layout_split_pays()) and whose runs
        # are too many to unroll (reads_runs()): a BatchNorm in training keeps
        # its one kernel all the same (batch_norm_stays_whole()), the loop over
        # the rdim. So does one over 64 of the 96 channels of a tensor (a
        # view whose images are 96 channels apart), an fp32 one over odd sizes
        # (rdims of 18000 in 20 runs of 900 over 60 channels) whose running
        # statistics it updates in place, and one over a [32, 64, 1000] tensor
        # (rdims of 32000). Each took the split before. Inductor's split
        # depends on the GPU (split_as_on_gb300()).
        self.enterContext(split_as_on_gb300())
        x = torch.randn(32, 96, 32, 32, device=DEVICE, dtype=torch.bfloat16)
        w, b = torch.randn(64, device=DEVICE), torch.randn(64, device=DEVICE)
        for view in (x[:, :64].contiguous(), x[:, 16:80]):
            self.assertEqual(
                len(self.compile(bn_affine, view, w, b, tol=2e-2, backend="cute")), 1
            )
        # Its loop's Welford merges carry their rounding (welford()): the
        # running variance is at eager's error.
        x = torch.randn(20, 60, 30, 30, device=DEVICE)
        stats = [torch.randn(60, device=DEVICE) for _ in range(4)]
        stats[1] = stats[1].abs() + 0.5
        expected = batch_norm_relu(x.double(), *(t.double() for t in stats))
        eager = batch_norm_relu(x, *(t.clone() for t in stats))
        sources = self.compile(
            batch_norm_relu,
            x,
            *stats,
            expected=tuple(e.float() for e in expected),
            tol=1e-4,
            backend="cute",
        )
        self.assertEqual(len(sources), 1)
        self.assertLess(
            mean_ulp(self.result[2], expected[2]), mean_ulp(eager[2], expected[2]) + 1
        )
        x = torch.randn(32, 64, 1000, device=DEVICE, dtype=torch.bfloat16)
        self.assertEqual(
            len(self.compile(bn_affine, x, w, b, tol=2e-2, backend="cute")), 1
        )

    @needs_native_matmul
    def test_matmul_welford_columns(self):
        # The first row differs by one bfloat16 step. Computing the
        # variance as E[y*y] - E[y]**2 in fp32 would lose it entirely.
        def columns(a, b):
            y = a @ b
            return y, *torch.var_mean(y.float(), dim=0, correction=0)

        a = torch.zeros(65536, 64, device=DEVICE, dtype=torch.bfloat16)
        b = torch.zeros(64, 256, device=DEVICE, dtype=torch.bfloat16)
        a[:, 0] = 1
        a[0, 1] = 1
        b[0] = 4096
        b[1] = 32
        y = a @ b
        var, mean = torch.var_mean(y.double(), dim=0, correction=0)
        self.enterContext(split_as_on_gb300())
        _, parts, fold = self.compile(
            columns,
            a,
            b,
            expected=(y, var.float(), mean.float()),
            tol=1e-6,
            backend="cute",
        )
        self.assertNotIn("for tile_r", parts + fold)

    def test_wide_or_unnormalized_var_mean_takes_the_split(self):
        # Over 2048 channels (4.2M values), past WHOLE_BATCH_NORM_OUTPUTS, a
        # BatchNorm in training takes the layout split, as does a var_mean
        # that only reduces, also where the graph returns its input beside
        # its statistics (normalized_by()).
        x = torch.randn(32, 2048, 8, 8, device=DEVICE, dtype=torch.bfloat16)
        w, b = torch.randn(2048, device=DEVICE), torch.randn(2048, device=DEVICE)
        self.assertGreater(
            len(self.compile(bn_affine, x, w, b, tol=2e-2, backend="cute")), 1
        )

        def input_and_statistics(x):
            y = x * 2
            return y, *torch.var_mean(y, [0, 2, 3], correction=0)

        x = torch.randn(32, 64, 32, 32, device=DEVICE, dtype=torch.bfloat16)
        sources = self.compile(input_and_statistics, x, tol=2e-2, backend="cute")
        self.assertGreater(len(sources), 1)

    def test_a_complex_output_is_stored_by_its_producer(self):
        # A residual LayerNorm returned as it is and converted to complex64
        # (GoogleFnet's), float32 and bfloat16: one kernel writes both, the
        # complex output through its real view, whose parts are the output
        # and +0.0 as eager's conversion gives them (lowering.complex_outputs).
        def fnet(x, res, w, b):
            y = F.layer_norm(x + res, (x.shape[-1],), w, b, 1e-12)
            return y, y.to(torch.complex64)

        for dtype, shape in ((torch.float32, (64, 768)), (torch.bfloat16, (37, 512))):
            with self.subTest(dtype=dtype):
                x = torch.randn(*shape, device=DEVICE, dtype=dtype)
                res = torch.randn(*shape, device=DEVICE, dtype=dtype)
                w = torch.randn(shape[-1], device=DEVICE, dtype=dtype)
                b = torch.randn(shape[-1], device=DEVICE, dtype=dtype)
                (source,) = self.compile(fnet, x, res, w, b, tol=2e-2, backend="cute")
                self.assertIn(":, 1] = torch.zeros_like(", source)
                y, c = self.result
                self.assertTrue(torch.equal(c.real, y.to(torch.float32)))
                self.assertTrue(torch.equal(c.imag, torch.zeros_like(c.imag)))
                self.assertNotIn(".copy_(", self.code)
        # A permuted float16 value of rank 3, 33 x 96 per image: the complex
        # output takes the conversion's permuted strides, and the kernel
        # writes it through its real view all the same, without a copy.
        x = torch.randn(4, 96, 33, device=DEVICE, dtype=torch.float16)
        self.compile(
            lambda x: (x.permute(0, 2, 1) * 2).to(torch.complex64),
            x,
            tol=1e-3,
            backend="cute",
        )
        c = self.result
        self.assertTrue(torch.equal(c, (x.permute(0, 2, 1) * 2).to(torch.complex64)))
        self.assertEqual(c.stride(), (3168, 1, 33))
        self.assertNotIn(".copy_(", self.code)

    def test_batch_norm_over_a_cat_takes_the_split(self):
        # A BatchNorm in training over a cat reads its masked parts
        # (reads_masked_parts()); past the rdim stock compiles persistent
        # (32 images of 32 x 32, 32768: HelionChoices.parts_stay_persistent())
        # its one kernel would loop over every part behind its mask, so it
        # takes the layout split.
        parts = [
            torch.randn(32, 32, 32, 32, device=DEVICE, dtype=torch.bfloat16)
            for _ in range(2)
        ]
        w, b = torch.randn(64, device=DEVICE), torch.randn(64, device=DEVICE)

        def cat_bn(p, q, w, b):
            return bn_affine(torch.cat([p, q], 1), w, b)

        self.assertGreater(
            len(self.compile(cat_bn, *parts, w, b, tol=2e-2, backend="cute")), 1
        )

    def test_half_float_flat_runs_sum_their_blocks_twice(self):
        # A flat_runs loop whose Welford input is a bf16 load sums each block
        # as Triton's persistent reductions sum the rdim, the mean then m2:
        # channels of 16 runs of 784 bf16 values (8 + 14 bits, within
        # float32's 24: HelionKernel.exact_binade_sums()), whose values of
        # one binade sum exactly. The rdim of 12544 is past the one block
        # CuTe prefers (Backend.prefers_persistent_padded_reduction(), via
        # HelionScheduling.rolls_factory_rdim()), so the kernel loops.
        # Constant channels keep a variance of exactly 0 and normalize to the
        # bias exactly, at the default config and over blocks whose last one
        # holds 256 values (4096, a weight of 1 / 16; 2048, a weight of
        # 1 / 8). Each config compiles a module of its own (the PyCodeCache
        # and Inductor's caches cleared): the kernel's source is the same for
        # all three.
        # Inductor's split depends on the GPU (an H100 splits this rdim): off.
        self.enterContext(config.patch(split_reductions=False))
        shape = (16, 32, 28, 28)
        channel = torch.randn(32, device=DEVICE).sign() * 1.75
        x = channel[None, :, None, None].expand(shape).to(torch.bfloat16)
        x = x.contiguous()
        weight = torch.randn(32, device=DEVICE)
        bias = torch.randn(32, device=DEVICE)
        relu_bias = torch.relu(bias).to(x.dtype)[None, :, None, None]
        expected = (
            relu_bias.expand(shape),
            0.1 * x[0, :, 0, 0].float(),
            torch.full((32,), 0.9, device=DEVICE),
        )
        kernel, configs = helion.kernel, []
        for block in (None, 4096, 2048):

            def pinned(fn=None, block=block, **kwargs):
                if fn is None:  # @helion.kernel(backend=..., ...)
                    return functools.partial(pinned, block=block, **kwargs)
                if block is None or "sum" not in fn.__code__.co_names:
                    return kernel(fn, **kwargs)
                configs.append(helion.Config(block_sizes=[1, block, block]))
                return kernel(fn, config=configs[-1], **kwargs)

            mean = torch.zeros(32, device=DEVICE)
            var = torch.ones(32, device=DEVICE)
            torch._dynamo.reset()
            PyCodeCache.cache_clear()
            with fresh_cache(), patch("helion.kernel", pinned):
                sources = self.compile(
                    batch_norm_relu,
                    x,
                    mean,
                    var,
                    weight,
                    bias,
                    expected=expected,
                    tol=1e-6,
                    backend="cute",
                )
            with self.subTest(block=block):
                (source,) = [s for s in sources if "torch.sum(" in s]
                self.assertIn("for tile_r in hl.tile(12544):", source)
                self.assertEqual(source.count("torch.sum("), 2)
                y, _, running_var = self.result
                self.assertTrue(torch.equal(y, expected[0]))
                self.assertTrue(torch.equal(running_var, expected[2]))
        self.assertEqual(len(configs), 2)

    def test_float32_or_long_flat_runs_keep_the_corrected_two_pass(self):
        # A float32 input, and float16 channels of 16384 values (11 + 14
        # bits, past float32's 24: exact_binade_sums()), keep the corrected
        # two-pass's four block sums in their loops: their rdims of 4 and 16
        # runs of 1024 are powers of two, which Helion cannot roll
        # (HelionScheduling.rolls_factory_rdim()).
        # Inductor's split depends on the GPU (an H100 splits 16384): off.
        self.enterContext(config.patch(split_reductions=False))
        mean, var = torch.zeros(32, device=DEVICE), torch.ones(32, device=DEVICE)
        weight, bias = torch.randn(32, device=DEVICE), torch.randn(32, device=DEVICE)
        x = torch.randn(4, 32, 32, 32, device=DEVICE)
        (source,) = self.compile(
            batch_norm_relu,
            x,
            mean,
            var,
            weight,
            bias,
            expected=batch_norm_relu(x, mean.clone(), var.clone(), weight, bias),
            tol=1e-4,
            backend="cute",
        )
        self.assertIn("for tile_r in hl.tile(4096):", source)
        self.assertEqual(source.count("torch.sum("), 4)
        x = torch.randn(16, 32, 32, 32, device=DEVICE, dtype=torch.float16)
        expected = batch_norm_relu(x.float(), mean.clone(), var.clone(), weight, bias)
        expected = (expected[0].to(x.dtype), *expected[1:])
        (source,) = self.compile(
            batch_norm_relu,
            x,
            mean,
            var,
            weight,
            bias,
            expected=expected,
            tol=2e-2,
            backend="cute",
        )
        self.assertIn("for tile_r in hl.tile(16384):", source)
        self.assertIn("// 1024", source)
        self.assertEqual(source.count("torch.sum("), 4)

    def test_batch_norm_reads_whole_packet_runs_flat(self):
        # Runs that are whole 16-byte packets of every buffer the kernel moves
        # (packet_runs()): one persistent kernel that reads its rdim flat, at
        # r // W and r % W, rather than a load per run. 16 runs of 784 bf16
        # elements (98 packets) over the layout split's bound, as
        # test_batch_norm_unrolls_runs_over_the_layout_split's 900, and, with
        # its running statistics updated in place, 4 runs of 196 float32
        # elements (49 packets), which in bf16 split packets and unroll
        # (test_batch_norm_unrolls_runs). Inductor's split depends on the GPU
        # (split_as_on_gb300()).
        self.enterContext(split_as_on_gb300())
        x = torch.randn(16, 96, 28, 28, device=DEVICE, dtype=torch.bfloat16)
        w, b = torch.randn(96, device=DEVICE), torch.randn(96, device=DEVICE)
        (source,) = self.compile(bn_affine, x, w, b, tol=2e-2, backend="cute")
        self.assertIn("// 784", source)
        self.assertNotRegex(source, r"in\d+\[tile_x, \d+, :\]")
        # An rdim of 16 runs of 1024, a power of two that no input names and
        # that Helion cannot roll (HelionScheduling.rolls_factory_rdim()),
        # loops over chunks (HelionScheduling.create_kernel_choices()), whose
        # float32 blocks keep the corrected two-pass of the persistent runs
        # it replaces and whose merges carry their rounding (welford()), so
        # values of a large mean and a small spread normalize as accurately
        # as the runs did.
        x = 1000 + 0.01 * torch.randn(16, 96, 32, 32, device=DEVICE)
        expected = bn_affine(x.double(), w.double(), b.double()).float()
        (source,) = self.compile(
            bn_affine, x, w, b, expected=expected, tol=OFFSET_TOL, backend="cute"
        )
        self.assertIn("// 1024", source)
        # The merge's steps less the roundings the last merge lost: of the
        # mean (acc3) and of m2 (acc4).
        self.assertIn(" - acc3", source)
        self.assertIn(" - acc4", source)
        # Without m2's carry, the running variance that 4 runs of 3136
        # float32 elements updated from zero statistics, after 784 merges at
        # the default config, came out 4-10 spacings of float32 off (eager
        # about 0.6); with it, at eager's error. 4 runs of 4096 (a power of
        # two: the kernel loops) take 1024 merges.
        x = torch.randn(4, 128, 64, 64, device=DEVICE)
        weight, bias = torch.randn(128, device=DEVICE), torch.randn(128, device=DEVICE)
        zeros = torch.zeros(128, device=DEVICE)
        expected = batch_norm_relu(
            x.double(),
            zeros.double(),
            zeros.double(),
            weight.double(),
            bias.double(),
        )
        sources = self.compile(
            batch_norm_relu,
            x,
            zeros.clone(),
            zeros.clone(),
            weight,
            bias,
            expected=tuple(e.float() for e in expected),
            tol=1e-4,
            backend="cute",
        )
        (source,) = [s for s in sources if "hl.tile(128)" in s]
        self.assertIn("// 4096", source)
        self.assertIn("for tile_r in hl.tile(16384):", source)
        eager = batch_norm_relu(x, zeros.clone(), zeros.clone(), weight, bias)
        self.assertLess(
            mean_ulp(self.result[2], expected[2]), mean_ulp(eager[2], expected[2]) + 1
        )

        x = torch.randn(4, 32, 14, 14, device=DEVICE)
        mean, var = torch.zeros(32, device=DEVICE), torch.ones(32, device=DEVICE)
        weight, bias = torch.randn(32, device=DEVICE), torch.randn(32, device=DEVICE)
        expected = batch_norm_relu(x, mean.clone(), var.clone(), weight, bias)
        sources = self.compile(
            batch_norm_relu,
            x,
            mean,
            var,
            weight,
            bias,
            expected=expected,
            tol=1e-4,
            backend="cute",
        )
        (source,) = [s for s in sources if "hl.tile(32)" in s]
        self.assertIn("// 196", source)
        self.assertNotRegex(source, r"in\d+\[tile_x, \d+, :\]")

    def test_batch_norm_rolls_a_padded_rdim(self):
        # An NCHW BatchNorm's rdim of 32 runs of 49 (1568), which no input
        # names and whose runs are no whole packets, is one block
        # (HelionScheduling.rolls_factory_rdim()): its factory's dim is no
        # power of two, which Helion rolls, and stock Inductor compiles the
        # kernel persistent too. So is one over a channel slice of a wider
        # float16 tensor (32 of 48 channels), and one over 32 runs of 64
        # (2048), a power of two that Helion cannot roll, which one block holds
        # whole (Backend.prefers_persistent_padded_reduction()), as stock's
        # persistent kernel does.
        x = torch.randn(32, 64, 7, 7, device=DEVICE, dtype=torch.bfloat16)
        w, b = torch.randn(64, device=DEVICE), torch.randn(64, device=DEVICE)
        (source,) = self.compile(bn_affine, x, w, b, tol=2e-2, backend="cute")
        self.assertIn("rdim = hl.zeros([tile_x, 1568]).size(1)", source)
        self.assertNotIn("for tile_r", source)
        x = torch.randn(32, 48, 7, 7, device=DEVICE, dtype=torch.float16)[:, 8:40]
        (source,) = self.compile(bn_affine, x, w[:32], b[:32], tol=2e-2, backend="cute")
        self.assertNotIn("for tile_r", source)
        x = torch.randn(32, 64, 8, 8, device=DEVICE, dtype=torch.bfloat16)
        (source,) = self.compile(bn_affine, x, w, b, tol=2e-2, backend="cute")
        self.assertIn("rdim = hl.zeros([tile_x, 2048]).size(1)", source)
        self.assertNotIn("for tile_r", source)
        # Past a padded block of 2048 too, up to stock's persistent bound: 96
        # runs of 49 (4704) and 4 runs of 784 (3136, whole 16-byte packets of
        # bf16) are one block each; 16 runs of 784 (12544), past the one
        # block CuTe prefers (Backend.prefers_persistent_padded_reduction()),
        # loop.
        for shape, rdim in (((96, 64, 7, 7), 4704), ((4, 64, 28, 28), 3136)):
            x = torch.randn(*shape, device=DEVICE, dtype=torch.bfloat16)
            (source,) = self.compile(bn_affine, x, w, b, tol=2e-2, backend="cute")
            self.assertIn(f"rdim = hl.zeros([tile_x, {rdim}]).size(1)", source)
            self.assertNotIn("for tile_r", source)
        # Inductor's split depends on the GPU (two kernels on an H100, which
        # splits rdims past 8192 below sm_100); without the split the rule
        # alone decides, on any GPU.
        x = torch.randn(16, 64, 28, 28, device=DEVICE, dtype=torch.bfloat16)
        with config.patch(split_reductions=False):
            (source,) = self.compile(bn_affine, x, w, b, tol=2e-2, backend="cute")
        self.assertIn("for tile_r in hl.tile(12544):", source)

    def test_late_read_loops_a_padded_rdim_over_even_runs(self):
        # A residual the normalized output adds, which the kernel reads along
        # r only after its reductions (HelionScheduling.late_reads()), in
        # runs of an even length: one block loads it after the reductions,
        # where a loop's first trip reads it in packets, so past the
        # default's padded block of 2048 the kernel keeps the loop on CuTe
        # (Backend.prefers_persistent_padded_reduction()). Over 96 runs of 64
        # (6144) each pass loops. Over runs of an odd length, 96 runs of 49
        # (4704), which the loop reads an element at a time, the kernel is one
        # block, as the same BatchNorm without the residual is
        # (test_batch_norm_rolls_a_padded_rdim); over 32 runs of 49 (1568) it
        # keeps the one block the default holds.
        w, b = torch.randn(64, device=DEVICE), torch.randn(64, device=DEVICE)
        x = torch.randn(96, 64, 8, 8, device=DEVICE, dtype=torch.bfloat16)
        res = torch.randn_like(x)
        (source,) = self.compile(
            bn_residual_relu, x, res, w, b, tol=2e-2, backend="cute"
        )
        self.assertEqual(source.count("for tile_r in hl.tile(6144):"), 2)
        for n in (96, 32):
            x = torch.randn(n, 64, 7, 7, device=DEVICE, dtype=torch.bfloat16)
            res = torch.randn_like(x)
            (source,) = self.compile(
                bn_residual_relu, x, res, w, b, tol=2e-2, backend="cute"
            )
            self.assertIn(f"rdim = hl.zeros([tile_x, {49 * n}]).size(1)", source)
            self.assertNotIn("for tile_r", source)
        # Not only a BatchNorm's: a flipped rdim of 3000 plus a tensor read
        # after the reduction loops, and is one block where that tensor moves
        # with x alone (a per-x value); a contiguous rdim of 3001, one odd run,
        # is one block with the late read.
        x = torch.randn(64, 3000, device=DEVICE)
        for z, one_block in ((torch.randn_like(x), False), (x[:, :1].clone(), True)):
            with config.patch(split_reductions=False):
                (source,) = self.compile(flip_centered, x, z, tol=1e-2, backend="cute")
            if one_block:
                self.assertIn("rdim = hl.zeros([tile_x, 3000]).size(1)", source)
            else:
                self.assertEqual(source.count("for tile_r in hl.tile(3000):"), 2)
        x = torch.randn(64, 3001, device=DEVICE)
        with config.patch(split_reductions=False):
            (source,) = self.compile(
                flip_centered, x, torch.randn_like(x), tol=1e-2, backend="cute"
            )
        self.assertIn("rdim = hl.zeros([tile_x, 3001]).size(1)", source)

    def test_batch_norm_unrolls_runs_a_buffer_splits(self):
        # packet_runs() asks every buffer the kernel moves: runs of 196
        # float32 elements are whole packets of the input, but the bf16
        # output's split them; runs of 24 bf16 elements are whole packets,
        # but a bool output's (a ReLU's mask) split them. Both kernels keep a
        # load per run, which they read flat without the narrow output, as
        # test_batch_norm_reads_whole_packet_runs_flat does.
        x = torch.randn(4, 32, 14, 14, device=DEVICE)
        mean, var = torch.zeros(32, device=DEVICE), torch.ones(32, device=DEVICE)
        weight, bias = torch.randn(32, device=DEVICE), torch.randn(32, device=DEVICE)

        def bn_bf16_out(x, mean, var, weight, bias):
            y, mean, var = batch_norm_relu(x, mean, var, weight, bias)
            return y.to(torch.bfloat16), mean, var

        expected = bn_bf16_out(x, mean.clone(), var.clone(), weight, bias)
        sources = self.compile(
            bn_bf16_out,
            x,
            mean,
            var,
            weight,
            bias,
            expected=expected,
            tol=2e-2,
            backend="cute",
        )
        (source,) = [s for s in sources if "hl.tile(32)" in s]
        self.assertRegex(source, r"in\d+\[tile_x, 3, :\]")

        def bn_mask(x, w, b):
            y = bn_affine(x, w, b)
            return y, y > 0

        x = torch.randn(4, 32, 6, 4, device=DEVICE, dtype=torch.bfloat16)
        w, b = torch.randn(32, device=DEVICE), torch.randn(32, device=DEVICE)
        (source,) = self.compile(bn_mask, x, w, b, tol=2e-2, backend="cute")
        self.assertRegex(source, r"in\d+\[tile_x, 3, :\]")
        (source,) = self.compile(bn_affine, x, w, b, tol=2e-2, backend="cute")
        self.assertIn("// 24", source)

    def test_batch_norm_unrolls_runs_past_one_trip(self):
        # Runs of whole packets whose flat rdim one trip cannot keep in
        # registers (one_trip_runs()): 8 runs of 3136 bf16 elements beside a
        # bf16 residual hold 32768 * (2 + 2) bytes, twice ONE_TRIP_PACKET_BYTES,
        # so the kernel keeps a load per run; 4 runs (16384 * 4 bytes) read
        # flat. 16 channels, so that a mix-up of channels and images shows.
        def bn_residual(x, r, w, b):
            return torch.relu(bn_affine(x, w, b) + r)

        # Inductor's split depends on the GPU (an H100 splits these rdims): off.
        self.enterContext(config.patch(split_reductions=False))
        w, b = torch.randn(16, device=DEVICE), torch.randn(16, device=DEVICE)
        for images, flat in ((8, False), (4, True)):
            x, r = (
                torch.randn(images, 16, 56, 56, device=DEVICE, dtype=torch.bfloat16)
                for _ in range(2)
            )
            (source,) = self.compile(bn_residual, x, r, w, b, tol=2e-2, backend="cute")
            if flat:
                self.assertIn("// 3136", source)
            else:
                self.assertRegex(source, r"in\d+\[tile_x, 7, :\]")

        # Reads whose index moves along the rdim count however the buffer is
        # stored (rdim_vars()): through slices of larger buffers, and from a
        # residual stored channel-major and permuted to NCHW.
        def bn_residual_sliced(x, r, w, b):
            return bn_residual(x[:, :16], r[:, :16], w, b)

        def bn_residual_channel_major(x, r, w, b):
            return bn_residual(x, r.permute(1, 0, 2, 3), w, b)

        for fn, x_shape, r_shape in (
            (bn_residual_sliced, (8, 32, 56, 56), (8, 32, 56, 56)),
            (bn_residual_channel_major, (8, 16, 56, 56), (16, 8, 56, 56)),
        ):
            x = torch.randn(*x_shape, device=DEVICE, dtype=torch.bfloat16)
            r = torch.randn(*r_shape, device=DEVICE, dtype=torch.bfloat16)
            (source,) = self.compile(fn, x, r, w, b, tol=2e-2, backend="cute")
            self.assertRegex(source, r"in\d+\[tile_x, 7, :\]")

    def test_batch_norm_reads_flat_where_runs_do_not_unroll(self):
        # Over a cat of 16 + 8 channels (DenseNet's), whose parts the kernel
        # loads behind masks (HelionKernel.rdim_runs(), masked_parts()), over
        # an input plus a value of each run's elements alone, the same in
        # every run (broadcast_run_loads(), HelionKernel.runs_unroll()), and
        # beside an amax over its runs, which unroll_runs() leaves alone
        # (HelionScheduling.create_kernel_choices()): the kernel reads its
        # rdim flat, where the tile of the runs would not compile.
        parts = [
            torch.randn(4, 16, 14, 14, device=DEVICE, dtype=torch.bfloat16),
            torch.randn(4, 8, 14, 14, device=DEVICE, dtype=torch.bfloat16),
        ]
        mean, var = torch.zeros(24, device=DEVICE), torch.ones(24, device=DEVICE)
        weight, bias = torch.randn(24, device=DEVICE), torch.randn(24, device=DEVICE)

        def densenet(a, b, mean, var, weight, bias):
            return batch_norm_relu(torch.cat([a, b], 1), mean, var, weight, bias)

        floats = [part.float() for part in parts]
        expected = densenet(*floats, mean.clone(), var.clone(), weight, bias)
        expected = (expected[0].to(torch.bfloat16), *expected[1:])
        sources = self.compile(
            densenet,
            *parts,
            mean,
            var,
            weight,
            bias,
            expected=expected,
            tol=2e-2,
            backend="cute",
        )
        # bf16 inputs: runs of 196 split their packets (packet_runs()), so the
        # kernels reach the tests named above rather than the flat read of
        # whole-packet runs.
        x = torch.randn(4, 32, 14, 14, device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn(32, device=DEVICE)
        heights = torch.randn(1, 1, 14, 1, device=DEVICE)

        # An index of each run's 196 elements, a height index (r // 14) % 14,
        # which is the same at a run's first two elements and the next run's
        # first, and a load of the heights' values at that index: each the
        # same in every run (HelionKernel.runs_unroll()).
        for positions in (
            lambda x, h: torch.arange(196, device=x.device).view(1, 1, 14, 14),
            lambda x, h: torch.arange(14, device=x.device).view(1, 1, 14, 1),
            lambda x, h: h,
        ):

            def bn_positions(x, w, h, mean, var, weight, bias, positions=positions):
                y = x + w.view(1, 32, 1, 1) * positions(x, h)
                return batch_norm_relu(y, mean, var, weight, bias)

            mean, var = torch.zeros(32, device=DEVICE), torch.ones(32, device=DEVICE)
            weight, bias = (
                torch.randn(32, device=DEVICE),
                torch.randn(32, device=DEVICE),
            )
            args = (x, w, heights)
            expected = bn_positions(*args, mean.clone(), var.clone(), weight, bias)
            sources += self.compile(
                bn_positions,
                *args,
                mean,
                var,
                weight,
                bias,
                expected=expected,
                tol=1e-3,
                backend="cute",
            )
        x = torch.randn(4, 64, 14, 14, device=DEVICE, dtype=torch.bfloat16)

        def bn_amax(x):
            var, mean = torch.var_mean(x, [0, 2, 3], correction=0, keepdim=True)
            return (x - mean) * torch.rsqrt(var + 1e-5), x.amax([0, 2, 3])

        sources += self.compile(bn_amax, x, tol=2e-2, backend="cute")
        code = "\n".join(sources)
        self.assertNotIn("tile_q", code)
        self.assertNotRegex(code, r"in\d+\[tile_x, \d+, :\]")

    def test_short_rdims_stay_unsplit(self):
        # 1.6M values over rdims of 1568, which the CuTe backend's unsplit
        # kernel reduces each in one CTA faster than the layout split's two
        # kernels (HelionChoices.layout_split_pays()): one kernel.
        x = torch.randn(8, 1024, 14, 14, device=DEVICE)
        var_mean = lambda x: torch.var_mean(x, [0, 2, 3], correction=0)  # noqa: E731
        self.assertEqual(len(self.compile(var_mean, x, tol=1e-3, backend="cute")), 1)

    def test_unsplit_layouts_carry_their_merges(self):
        # A BatchNorm's normalize over N, H and W of a float32 [24, 64, 32, 32],
        # 1.6M values over rdims of 24576 that batch_norm_stays_whole() leaves
        # whole: one kernel that loops over the rdim (past stock's persistent
        # bound), whose merges carry their rounding (acc3, acc4; welford()):
        # 1000 + 0.01 * randn() normalizes within eager's error. So do a
        # var_mean's over a contiguous rdim, which never took the layout split.
        def normalize(x):
            var, mean = torch.var_mean(x, [0, 2, 3], correction=0, keepdim=True)
            return (x - mean) * torch.rsqrt(var + 1e-5)

        def spacings(result: torch.Tensor, ref: torch.Tensor) -> float:
            # The mean error in spacings of float32 at the float64 reference.
            r = ref.float().abs()
            spacing = torch.nextafter(r, torch.full_like(r, float("inf"))) - r
            return ((result.double() - ref).abs() / spacing.double()).mean().item()

        x = 1000 + 0.01 * torch.randn(24, 64, 32, 32, device=DEVICE)
        expected = normalize(x.double())
        # Inductor's split depends on the GPU (split_as_on_gb300()).
        self.enterContext(split_as_on_gb300())
        (source,) = self.compile(
            normalize, x, expected=expected.float(), tol=2e-1, backend="cute"
        )
        self.assertIn("for tile_r in hl.tile(24576)", source)
        self.assertIn(" - acc3", source)
        self.assertIn(" - acc4", source)
        eager = spacings(normalize(x), expected)
        self.assertLess(spacings(self.result, expected), eager + 1)
        y = torch.randn(64, 12544, device=DEVICE)
        var_mean = lambda y: torch.var_mean(y, -1, correction=0)  # noqa: E731
        with config.patch({"triton.persistent_reductions": False}):
            (source,) = self.compile(var_mean, y, tol=1e-3, backend="cute")
        self.assertIn("for tile_r in hl.tile(12544)", source)
        self.assertIn(" - acc3", source)
        self.assertIn(" - acc4", source)

    def test_window_spans(self):
        check_window_spans(self, "cute")

    def test_group_rdims(self):
        check_group_rdims(self, "cute")

    @skipIfRefEager(
        "ref mode runs each hl.tile as one block over its whole range, where a "
        "group with an infinity has the mean inf"
    )
    def test_group_variances(self):
        check_group_variances(self, "cute")

    def test_arg_reduction_keys(self):
        check_arg_reduction_keys(self, "cute")

    def test_long_arg_reductions_beside_a_product(self):
        """Sums of 4096 elements that an argmax ranks and a mask compares, where the kernel
        reads x * 0.7 once more (block_products()). In one block, 510 of the 512 rdims of
        the first program had another index, and 66 of the second one no max."""

        def of_softmax(x, y):
            z = x * 0.7
            t = z + y
            return z, torch.softmax(t, -1), t.argmax(-1)

        def peaks(x, y):
            z = x * 0.7
            t = z + y
            return t, (t == t.amax(-1, True)) & (z > -9.0), t.argmax(-1)

        x, y = (torch.randn(512, 4096, device=DEVICE) for _ in range(2))
        # z + y is 0 at a tenth of the elements and -1 at the others.
        zeros = torch.rand_like(x) < 0.1
        tied = -(x * 0.7) - (~zeros).float()
        for fn, other in ((of_softmax, tied), (peaks, y)):
            self.compile(fn, x, other, tol=1e-5, backend="cute")

    def test_rdims_of_one_value(self):
        check_rdims_of_one_value(self, "cute")

    def test_index_comparisons(self):
        check_index_comparisons(self, "cute")

    def test_split_axis(self):
        check_split_axis(self, "cute")

    def test_split_axes(self):
        check_split_axes(self, "cute")

    def test_sliding_window_unfold(self):
        check_sliding_window_unfold(self, "cute")

    @looped
    def test_welford(self):
        # welford()'s combine emits eq, where and truediv, and the block's weight
        # is the scalar tmp2 * (tile_r.end - tile_r.begin).
        x = torch.randn(64, 1000, device=DEVICE)
        (source,) = self.compile(lambda x: torch.var_mean(x, -1), x, backend="cute")
        self.assertIn("(tile_r.end - tile_r.begin)", source)

    def test_welford_combine(self):
        # A split var_mean over N, H and W of an NCHW [8, 64, 64, 64]
        # (HelionChoices.layout_split()): the second kernel's welford_combine
        # weighs the partials' means and keeps the weighted mean where its
        # correction is not finite, isinf(m) | isnan(m), which CuTe compiles.
        x = torch.randn(8, 64, 64, 64, device=DEVICE)
        fn = lambda x: torch.var_mean(x, [0, 2, 3], correction=0)  # noqa: E731
        _, second = self.compile(fn, x, tol=1e-3, backend="cute")
        for op in ("torch.isinf(", "torch.isnan(", "torch.logical_or("):
            self.assertIn(op, second)

    def test_persistent_reduction(self):
        # Rows of 300 in one block: softmax, argmax over hl.arange(rdim) and
        # var_mean.
        x = torch.randn(64, 300, device=DEVICE)

        def fn(x):
            return torch.softmax(x, -1), torch.argmax(x, -1), torch.var_mean(x, -1)

        sources = self.compile(fn, x, tol=1e-4, backend="cute")
        self.assertNotIn("for tile_r", "\n".join(sources))
        self.assertIn("hl.arange(rdim)", "\n".join(sources))

    def test_rand(self):
        # Stock Inductor's numbers, bit for bit: CuTe's default Philox4 stream
        # draws others.
        x = torch.randn(64, 1000, device=DEVICE)
        expected = self.stock_inductor(torch.rand_like, x)
        (source,) = self.compile(
            torch.rand_like, x, expected=expected, tol=0, backend="cute"
        )
        self.assertIn('cute_rng_stream="word0"', source)

    def test_randn(self):
        self.check_randn("cute")

    def test_randint(self):
        self.check_randint("cute")

    def test_gather(self):
        x = torch.randn(64, 100, device=DEVICE)
        i = torch.randint(0, 100, (64, 10), device=DEVICE)
        with config.patch(assert_indirect_indexing=False):
            (source,) = self.compile(
                lambda x, i: x.gather(1, i) * 2, x, i, backend="cute"
            )
        self.assertIn("in1[tmp1 + ", source)

    def test_gather_atomic_add(self):
        def scatter(idx, grad):
            out = torch.zeros(32, grad.size(1), device=DEVICE, dtype=torch.float32)
            return out.index_put((idx,), grad, accumulate=True)

        for n, width in ((128, 64), (129, 65)):
            idx = torch.randint(0, 32, (n,), device=DEVICE, dtype=torch.int64)
            grad = torch.randn(n, width, device=DEVICE, dtype=torch.float32)
            with config.patch(assert_indirect_indexing=False):
                self.compile(scatter, idx, grad, backend="cute", tol=1e-4)
            self.assertRegex(self.code, r"hl\.atomic_add\(out0, \[tmp\d+, tile_x\],")


def repeat_kv_case():
    """repeat_kv, k stored token-major [S, Hk, D] expanded to Hk * 2 heads of
    [S, D], and its input."""

    def fn(k):
        s, hk, d = k.shape
        heads = k.permute(1, 0, 2)[:, None].expand(hk, 2, s, d)
        return heads.reshape(hk * 2, s, d) * 2

    return fn, (torch.randn(100, 4, 64, device=DEVICE),)


@skipIfNotCUDA()
@onlyBackends(["triton", "cute"])
class TestIndexPutAdds(InductorBackendTestCase):
    """An index_put that adds to the only row there is is an add with a search
    (fx_passes/index_puts.py), here one that takes each kernel's default config."""

    def setUp(self):
        super().setUp()

        def search(bound_kernel, args, **kwargs):
            config = bound_kernel.config_spec.default_config()
            return SimpleNamespace(autotune=lambda skip_cache=False: config)

        self.enterContext(patch.object(tuner, "autotuner_fn", search))
        settings = {"autotune_effort": "quick", "tune_in_subprocess": True}
        self.enterContext(helion_config.patch(settings))

    def test_in_the_kernel_of_its_sums(self):
        def new(x, i, v):
            y = x.index_put((i,), v, accumulate=True)
            return y, y[0].float().sum(0)

        def computed(x, i, v):
            y = (x - 1).index_put_((i,), v, accumulate=True)
            return y, y[0].float().sum(0)

        i = torch.tensor([-1], device=DEVICE)
        values = torch.arange(33 * 64, device=DEVICE).view(1, 33, 64) % 5
        cases = [(computed, torch.float16)]
        # (before sm_90 Inductor leaves bf16 to aten.index_put_)
        if not needs_fallback_due_to_atomic_add_limitations(torch.bfloat16):
            cases.append((new, torch.bfloat16))
        for fn, dtype in cases:
            v = values.to(dtype)
            x = v + 1
            before, expected = x.clone(), fn(x, i, v)
            with (
                self.subTest(fn=fn.__name__, dtype=dtype),
                config.patch(assert_indirect_indexing=False),
            ):
                (source,) = self.compile(
                    fn, x, i, v, backend=_get_backend(), expected=expected, tol=0
                )
                self.assertNotIn("hl.atomic_add(", source)
                self.assertEqual(x, before)

        # With CuTe, the kernel of a column sum updates an input in place.
        def in_place(x, i, v):
            y = x.index_put_((i,), v, accumulate=True)
            return y, y.view(33, -1).float().sum(0)

        def add_in_place(x, i, v):
            x.add_(v)
            return x, x.view(33, -1).float().sum(0)

        def another_factor(x, i, v):
            total = (x * 2).view(33, -1).float().sum(0)
            return x.mul_(3), total

        values = torch.arange(33 * 9728, device=DEVICE).view(1, 33, 76, 128) % 5
        for fn in (in_place, add_in_place, another_factor):
            v = values.half()
            x = v + 1
            if fn is in_place:
                # Its sum reads x + v rounded to the type of x. In fp32 4096 + 2**-12 is
                # 4096, but -4094 - 2**-12 is not -4094, and the sum not 2.
                x[..., 0, 0], v[..., 0, 0] = 0, 0
                x[0, :2, 0, 0] = torch.tensor([4096, -4094])
                v[0, :2, 0, 0] = torch.tensor([2**-12, -(2**-12)])
            expected = fn(x.clone(), i, v)
            if fn is in_place:
                self.assertEqual(expected[1][0].item(), 2)
            with (
                self.subTest(fn=fn.__name__),
                config.patch(assert_indirect_indexing=False),
                split_as_on_gb300(),
            ):
                sources = self.compile(
                    fn, x, i, v, backend=_get_backend(), expected=expected, tol=0
                )
                self.assertEqual(x, expected[0])
                cute = _get_backend() == "cute"
                self.assertEqual(len(sources), 1 if cute else 2)
        # 2048 + 1 is 2048 in fp16. As behind any add, a sum in its kernel takes the
        # 2049, unless Inductor is asked to round.
        x = torch.full((1, 33, 64), 2048.0, device=DEVICE, dtype=torch.float16)
        for emulate, element in ((False, 2049.0), (True, 2048.0)):
            total = torch.full((64,), 33 * element, device=DEVICE)
            with (
                self.subTest(emulate_precision_casts=emulate),
                restored_triton_libdevice(),
                config.patch(
                    assert_indirect_indexing=False, emulate_precision_casts=emulate
                ),
            ):
                one = torch.ones_like(x)
                self.compile(
                    new, x, i, one, backend=_get_backend(), expected=(x, total), tol=0
                )


@skipIfNotCUDA()
@onlyBackends(["triton"])
@instantiate_parametrized_tests
class TestInductorBackend(InductorBackendTestCase):
    def test_randn(self):
        self.check_randn("triton")

    def test_randint(self):
        self.check_randint("triton")

    def test_needs_torch_2_16(self):
        # importlib.reload() stops at the check, so the module keeps its state but
        # the requires_torch_version it rebinds before the check.
        real = helion.inductor.requires_torch_version
        self.addCleanup(setattr, helion.inductor, "requires_torch_version", real)
        with (
            patch("helion._compat.requires_torch_version", return_value=False),
            self.assertRaisesRegex(ImportError, "needs torch 2.16 or later"),
        ):
            importlib.reload(helion.inductor)

    def test_cuda_backend(self):
        # import helion.inductor makes "helion" a cuda_backend, and keeps the others.
        scheduling = common.get_scheduling_for_device("cuda")
        with config.patch(cuda_backend="helion"):
            self.assertIsInstance(scheduling(None), helion.inductor.HelionScheduling)
        for backend in ("triton", "halide"):
            with config.patch(cuda_backend=backend):
                self.assertNotIsInstance(
                    scheduling(None), helion.inductor.HelionScheduling
                )
        self.assertIn("helion", dict(registered_inductor_choices()))

    @parametrize(
        "case",
        ["distinct", "repeated", "rows", "one_element", "constant"],
    )
    def test_atomic_store(self, case):
        # index_put(accumulate=True) at an arange-based index is an atomic_add
        # store with a direct index, where repeated indices add up.
        def fn(x):
            n = torch.arange(x.size(0), device=x.device)
            index = {
                "distinct": n * 2,
                "repeated": n // 2,
                "rows": n // 2,
                "one_element": n * 0,
                "constant": n * 0,
            }[case]
            out = torch.zeros(2 * x.size(0), *x.shape[1:], device=x.device)
            # constant: a 0-d value at an index with no tile, which each of
            # the 64 elements still adds once (HelionKernel.store()).
            value = torch.ones_like(x) if case == "constant" else x
            return out.index_put((index,), value, True)

        x = torch.randn(64, *([8] if case == "rows" else []), device=DEVICE)
        with config.patch(assert_indirect_indexing=False):
            sources = self.compile(fn, x, tol=1e-4)
        self.assertEqual(len([s for s in sources if "hl.atomic_add(" in s]), 1)
        if case == "constant":
            self.assertRegex(self.code, r"hl\.atomic_add\(\w+, \[tile_x\], tmp\d+\)")
        if case == "one_element":
            # Every x[i] adds at out[0], through a stride-0 view.
            self.assertRegex(
                self.code, r"reinterpret_tensor\(buf\d+, \(64, \), \(0, \), 0\)"
            )

    def test_keeps_cuda_custom_pass(self):
        # HelionPostGradPass runs the CUDA pass registered before it first.
        # _register() also sets the choices handler again, from every
        # registration and config.inductor_choices_class: under fbtriton that
        # composes its TLXInductorChoices ahead of HelionChoices, and the tests
        # after this one would read their rdims of 4096 in a loop,
        #     for tile_r in hl.tile(4096):
        #         tmp0 = in0[tile_x, tile_r]
        # where Helion's choice reads them whole (tmp0 = in0[tile_x, :]), so
        # the handler is restored.
        custom_pass = object()
        with (
            patch.dict(common.device_codegens),
            patch.dict(common.custom_backend_passes, {"cuda": custom_pass}),
            V.set_choices_handler(V.choices),
        ):
            helion.inductor._register()
            registered = common.custom_backend_passes["cuda"]
            self.assertIsInstance(registered, helion.inductor.HelionPostGradPass)
            self.assertIs(registered.inner, custom_pass)

    def test_options(self):
        # The settings are torch.compile options with a "helion." prefix, also
        # with Inductor's own backend under cuda_backend "helion".
        x = torch.randn(64, 100, device=DEVICE)
        options = {"cuda_backend": "helion", "helion.fast_math": True}
        with config.patch(cuda_backend="triton"):
            _, (code,) = run_and_get_code(torch.compile(torch.exp, options=options), x)
            self.assertIn("fast_math=True", code)
            with self.assertRaisesRegex(RuntimeError, "helion.fast_mathh"):
                torch.compile(torch.exp, options={"helion.fast_mathh": True})(x)

    def test_dynamo_backend(self):
        # backend="helion" alone makes every kernel Helion's: x[i] needs no
        # option (DEFAULT_OPTIONS turns assert_indirect_indexing off), and its
        # options take the "helion." settings. An unknown option raises.
        x = torch.randn(64, 100, device=DEVICE)
        i = torch.randint(0, 64, (32,), device=DEVICE)
        fn = lambda x, i: x[i] * 2  # noqa: E731
        options = {"helion.fast_math": True}
        result, (code,) = run_and_get_code(
            torch.compile(fn, backend="helion", options=options), x, i
        )
        self.assertEqual(result, fn(x, i))
        self.assertIn("fast_math=True", code)
        self.assertNotIn("async_compile.triton(", code)
        with self.assertRaisesRegex(RuntimeError, "helion.fast_mathh"):
            options = {"helion.fast_mathh": True}
            torch.compile(torch.exp, backend="helion", options=options)(x)

    def test_dynamo_backend_without_cute(self):
        # Where CuTe cannot run, backend="helion" says so before Inductor
        # compiles CUDA tensors into CuTe kernels, with the settings that give
        # Triton kernels instead; it compiles Triton kernels, and CPU graphs
        # into C++ kernels, as before.
        x = torch.randn(64, device=DEVICE)
        reason = "the CuTe DSL is not installed"
        cute = {"helion.backend": "cute"}
        with patch.object(
            helion_dynamo, "_cute_backend_requirement_error", return_value=reason
        ):
            with self.assertRaisesRegex(RuntimeError, "HELION_BACKEND=triton or"):
                torch.compile(torch.exp, backend="helion", options=cute)(x)
            for options, arg in (
                ({"helion.backend": "triton"}, x),
                ({**cute, "cuda_backend": "triton"}, x),
                ({**cute, "cuda-backend": "triton"}, x),
                (cute, x.cpu()),
            ):
                torch._dynamo.reset()
                result = torch.compile(torch.exp, backend="helion", options=options)(
                    arg
                )
                self.assertEqual(result, arg.exp())

    @skipIfRefEager(
        "ref mode binds add_kernel without the host function Helion's Dynamo "
        "variable traces: kernel binding succeeded but host_function is None"
    )
    @parametrize("backend", ["triton", "cute"])
    def test_helion_kernel_in_graph(self, backend):
        # A @helion.kernel called in the compiled function is Helion's own
        # template, here with relu and * 2 fused into it (torch_compile_fusion).
        # The scheduler asks about products before it fuses, also with CuTe.
        x, y = torch.randn(64, 128, device=DEVICE), torch.randn(64, 128, device=DEVICE)
        fn = lambda x, y: add_kernel(x, y).relu() * 2  # noqa: E731
        expected = fn(x, y)
        self.compile(fn, x, y, expected=expected, expect_helion=False, backend=backend)
        self.assertRegex(self.code, r"def _helion_add_\w*_fused_mul_relu_0\(")

    @skipIfRefEager(
        "ref mode binds add_kernel without the host function Helion's Dynamo "
        "variable traces: kernel binding succeeded but host_function is None"
    )
    def test_fusion_orders_beside_a_helion_kernel(self):
        # y joins add_kernel's kernel in Inductor's plan, as the split cannot take what
        # waits for m. If the split takes y, the result of add_kernel is stored and
        # loaded: an array more. The slice counts as such in both kernels.
        def fn(x, a, longer, w):
            m = w + a.sum(0)
            y = add_kernel(x, x) + longer[:16384] - m
            return m, y, (y * a).sum(0)

        x, a, longer = (
            torch.randint(-1, 2, (rows, 384), device=DEVICE, dtype=torch.float32)
            for rows in (16384, 16384, 65536)
        )
        own, chosen = self.compile_as_searched(
            fn, x, a, longer, x[0], expected=fn(x, a, longer, x[0])
        )
        self.assertEqual(own, chosen)

        # Beside two reductions in two loop orders, whose plan asks what each node
        # computes (fusion_plan._can_miss_own_max()).
        def reordered(x, a, b, w, r):
            m = w + a.sum(0)
            y = add_kernel(x, x) + a + b - m
            z = r - r.sum(-1, keepdim=True)
            return m, y, (y * a * b).sum(0), z, z.transpose(0, 1).sum(-1)

        r = torch.randint(-1, 2, (300, 7, 128), device=DEVICE, dtype=torch.float32)
        args = x, a, longer[:16384].clone(), x[0], r
        own, chosen = self.compile_as_searched(
            reordered, *args, expected=reordered(*args)
        )
        self.assertLess(len(chosen), len(own))

        # The assertion reads the kernel's own buffer, which has no dtype.
        def checked(ids, x):
            y = x.relu()
            return _checked_ids(ids, 64), y, y.sum(-1), (y * x).sum(0)

        ids = torch.arange(64, device=DEVICE)
        # Pinned for the reason test_mix_order_reduction gives.
        with pin_blocks(8):
            own, chosen = self.compile_as_searched(
                checked, ids, x, expected=checked(ids, x)
            )
        self.assertNotEqual(own, chosen)

    @skipIfRefEager(
        "ref mode runs scale_kernel in PyTorch: code_and_output returns its "
        "Python source, not Triton code"
    )
    def test_helion_kernel_numerics(self):
        # Helion lowers a @helion.kernel through Inductor as for cuda_backend
        # "triton", also under cuda_backend "helion", with the fp32 constant of
        # x * 0.1 for a bf16 x.
        with config.patch(cuda_backend="helion"):
            code, _ = code_and_output(scale_kernel, (randn(64, 128),))
        self.assertIn("tl.full([], 0.1, tl.float32)", code)

    @parametrize("case", ["online_softmax_off", "pattern_matcher_off", "integer"])
    @looped
    def test_softmax(self, case):
        # Without online softmax (turned off, or with Inductor's pattern
        # rewrites turned off, or for an integer x, whose exps
        # prepare_softmax_online would sum in an int64 accumulator), the max and
        # the sum are two reductions.
        # The sum's value derives from the max: exp(x - max), whose dtype and
        # shape CSEProxy propagates (HelionCSEProxy before PyTorch 2.17).
        x = torch.randn(64, 1000, device=DEVICE)
        fn = lambda x: torch.softmax(x, -1)  # noqa: E731
        if case == "integer":
            x = torch.randint(-5, 5, (64, 1000), device=DEVICE)
            fn = lambda x: (  # noqa: E731
                (x - x.amax(-1, keepdim=True)).exp().sum(-1, keepdim=True)
            )
        settings = {
            "online_softmax_off": {"online_softmax": False},
            "pattern_matcher_off": {"pattern_matcher": False},
            "integer": {},
        }[case]
        with config.patch(settings):
            (source,) = self.compile(fn, x, tol=1e-4)
        self.assertIn("acc1 = acc1 + torch.sum(", source)

    @skipIfRefEager(
        "ref eager mode keeps the softmax's division (softmax_division."
        "ieee_division()), where this source multiplies by the reciprocal; "
        "check_softmax_reciprocal covers that mode"
    )
    @looped
    def test_online_softmax(self):
        # Softmax is rewritten to prepare_softmax_online, by Inductor's pattern
        # pass from PyTorch 2.17 on (HelionScheduling declares ONLINE_SOFTMAX),
        # before that by helion.inductor's post-grad pass: one pass over each
        # row for its max and its sum of exps, then one for the output.
        (source,) = self.compile(
            lambda x: torch.softmax(x, -1), torch.randn(64, 100, device=DEVICE)
        )
        self.assertExpectedInline(
            source,
            """\
import torch
import helion
import helion.language as hl

@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def kernel(in0: torch.Tensor, out0: torch.Tensor) -> None:
    for tile_x in hl.tile(64):
        acc = hl.full([tile_x], float("-inf"), dtype=torch.float32)
        acc1 = hl.zeros([tile_x], dtype=torch.float32)
        for tile_r in hl.tile(100):
            tmp0 = in0[tile_x, tile_r]
            tmp1 = float("-inf")
            tmp2 = 0.0
            tmp3 = torch.amax(tmp0, -1)
            tmp4 = tmp3.reshape([tile_x, 1])
            tmp5 = tmp0 - tmp4
            tmp6 = torch.exp(tmp5)
            tmp7 = tmp3 == tmp1
            tmp8 = tmp7.reshape([tile_x, 1])
            tmp9 = torch.where(tmp8, tmp2, tmp6)
            tmp10 = torch.sum(tmp9, -1)
            tmp11 = torch.maximum(acc, tmp3)
            tmp12 = acc - tmp3
            tmp13 = torch.abs(tmp12)
            tmp14 = -tmp13
            tmp15 = torch.exp(tmp14)
            tmp16 = 1.0
            tmp17 = acc == tmp1
            tmp18 = acc == tmp11
            tmp19 = torch.where(tmp18, tmp16, tmp15)
            tmp20 = acc1 * tmp19
            tmp21 = torch.where(tmp17, tmp2, tmp20)
            tmp22 = tmp3 == tmp11
            tmp23 = torch.where(tmp22, tmp16, tmp15)
            tmp24 = tmp10 * tmp23
            tmp25 = tmp11 == tmp1
            tmp26 = float("nan")
            tmp27 = tmp21 + tmp24
            tmp28 = torch.where(tmp25, tmp26, tmp27)
            acc1 = tmp28
            acc = tmp11
        for tile_r in hl.tile(100):
            tmp29 = in0[tile_x, tile_r]
            tmp30 = acc.reshape([tile_x, 1])
            tmp31 = tmp29 - tmp30
            tmp32 = torch.exp(tmp31)
            tmp33 = torch.reciprocal(acc1)
            tmp34 = tmp33.reshape([tile_x, 1])
            tmp35 = tmp32 * tmp34
            out0[tile_x, tile_r] = tmp35
""",
        )

    @looped
    def test_online_softmax_sum(self):
        # The bare sum of a row of only -inf is nan, as in eager:
        # exp(-inf - -inf). Its -inf terms are 0, and the sum is nan where the
        # max is -inf.
        x = torch.randn(4, 300, device=DEVICE)
        x[1] = float("-inf")
        fn = lambda x: (  # noqa: E731
            (x - x.amax(-1, keepdim=True)).exp().sum(-1, keepdim=True)
        )
        (source,) = self.compile(fn, x, tol=1e-4)
        self.assertRegex(source, r"acc1 = tmp\d+\n")

    def test_online_softmax_looped(self):
        # Blocks of 64 over rows whose first half is -inf: the accumulators hold
        # (-inf, nan) when the first finite block arrives, whose nan sum the
        # combine leaves out (nan * 0 would keep it).
        x = torch.randn(4, 4096, device=DEVICE)
        x[:, :2048] = float("-inf")
        pinned = helion.Config(block_sizes=[1, 64, 64])
        with patch("helion.kernel", functools.partial(helion.kernel, config=pinned)):
            self.compile(lambda x: torch.softmax(x, -1), x, tol=1e-4)

    @parametrize("case", ["split", "neg_inf_row", "log_softmax"])
    @looped
    def test_online_softmax_cases(self, case):
        # split: the second kernel of a split reduction reduces the first's
        # (max, sum) pairs, and the first reduces blocks of the -inf half, and
        # (-inf, 0) past the end of R (65537 elements, a prime: no split divides
        # it);
        # neg_inf_row: softmax of an rdim of -inf is nan, as in eager;
        # log_softmax: the same rewrite, x - max - log(sum).
        if case == "split":
            x = torch.randn(8, 65537, device=DEVICE)
            x[:, :32768] = float("-inf")
        else:
            x = torch.randn(4, 300, device=DEVICE)
            x[1] = float("-inf")
        fn = torch.log_softmax if case == "log_softmax" else torch.softmax
        sources = self.compile(lambda x: fn(x, -1), x, tol=1e-4)
        self.assertEqual(len(sources), 3 if case == "split" else 1)
        # The sum's accumulator takes the combine, not acc1 + torch.sum(...).
        self.assertRegex("\n".join(sources), r"acc1 = tmp\d+\n")

    @parametrize("op", ["cumsum", "sort"])
    def test_aten_fallback(self, op):
        # No BackendFeature.SCAN or SORT: Inductor lowers them to aten kernels.
        fn = {
            "cumsum": lambda x: torch.cumsum(x, -1) * 2,
            "sort": lambda x: torch.sort(x, -1).values * 2,
        }[op]
        (source,) = self.compile(fn, torch.randn(64, 100, device=DEVICE))
        self.assertRegex(self.code, rf"aten\.{op}\.\w+\(")

    @looped
    def test_reduction_source(self):
        (source,) = self.compile(
            lambda x, b: (x * 2).sum(-1) + b,
            torch.randn(64, 100, device=DEVICE),
            torch.randn(64, device=DEVICE),
            tol=1e-4,
        )
        self.assertExpectedInline(
            source,
            """\
import torch
import helion
import helion.language as hl

@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def kernel(in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor) -> None:
    for tile_x in hl.tile(64):
        acc = hl.zeros([tile_x], dtype=torch.float32)
        for tile_r in hl.tile(100):
            tmp0 = in0[tile_x, tile_r]
            tmp1 = 2.0
            tmp2 = tmp0 * tmp1
            acc = acc + torch.sum(tmp2, -1)
        tmp3 = in1[tile_x]
        tmp4 = acc + tmp3
        out0[tile_x] = tmp4
""",
        )

    def test_persistent_reduction_source(self):
        # An amax and a sum are one block, a persistent reduction, at any
        # length (HelionChoices.should_use_persistent_reduction()): x is read
        # once, and exp(x - max) computed once for both the sum and the output.
        # In a loop over tile_r, three loops read x and the last two compute
        # the exp.
        def fn(x):
            e = torch.exp(x - x.amax(-1, keepdim=True)) * 2
            return e / e.sum(-1, keepdim=True)

        (source,) = self.compile(fn, torch.randn(64, 300, device=DEVICE))
        self.assertExpectedInline(
            source,
            """\
import torch
import helion
import helion.language as hl

@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def kernel(in0: torch.Tensor, out0: torch.Tensor) -> None:
    for tile_x in hl.tile(64):
        tmp0 = in0[tile_x, :]
        tmp1 = torch.amax(tmp0, -1)
        tmp2 = tmp1.reshape([tile_x, 1])
        tmp3 = tmp0 - tmp2
        tmp4 = torch.exp(tmp3)
        tmp5 = 2.0
        tmp6 = tmp4 * tmp5
        tmp7 = torch.sum(tmp6, -1)
        tmp8 = tmp7.reshape([tile_x, 1])
        tmp9 = tmp6 / tmp8
        out0[tile_x, :] = tmp9
""",
        )

    @parametrize(
        "case",
        ["argmax", "pow2", "few", "welford", "neg_inf_row", "broadcast", "pad"],
    )
    def test_persistent_reduction(self, case):
        # argmax: the row's indices are hl.arange(rdim), with rdim the dim of
        # a factory's dim, hl.zeros([tile_x, 300]), as an rdim of up to 1024
        # stays one block (HelionKernel.codegen_rdim()); a NaN, ties and an rdim
        # of -inf as in test_arg_reduction. pow2: an rdim of 128 is named rdim
        # too, not 128. few: an rdim of 12, not a power of two, which no
        # factory's dim names, is one block named by the input's full rdim,
        # in0[tile_x, :].size(1), under choices that make every reduction
        # persistent (HelionKernel.codegen_rdim()). welford: rdims in one
        # block each, whose weight is R:
        # test_welford_extremes' rdims of inf and its rdim of 1e38 and 0 in turn,
        # whose sum overflows, so that its mean is inf, as from Inductor's
        # persistent reductions (sum(x) / weight), where eager's Welford keeps
        # it finite, and rdims of equal values (3.0 and 1000.0) whose sums are
        # exact in a block of 963, whose variance is 0.
        # neg_inf_row: softmax of an rdim of -inf is nan, as in eager. broadcast:
        # the max over a broadcast dim of z, all -0.0, is z itself. pad: rows of
        # 304 whose last 4 the mask (hl.arange(rdim) < 300) takes from the pad.
        x = torch.randn(64, 300, device=DEVICE)
        fn = lambda x: (torch.argmax(x, -1), torch.argmin(x, -1))  # noqa: E731
        expected = None
        if case == "argmax":
            x[3, 10] = x[3, 250] = x[5, 200] = float("nan")
            x[2] = float("-inf")
            x[7, 50:] = 1.0
        elif case == "pow2":
            x = torch.randn(64, 128, device=DEVICE)
        elif case == "few":
            x = torch.randn(64, 12, device=DEVICE)
            self.enterContext(V.set_choices_handler(PersistentChoices()))
        elif case == "welford":
            x = torch.randn(6, 963, device=DEVICE)
            x[1], x[2, 480:] = float("inf"), float("inf")
            x[3], x[4], x[5] = 3.0, 1000.0, 0.0
            x[5, ::2] = 1e38
            fn = lambda x: torch.var_mean(x, -1)  # noqa: E731
            var, mean = torch.var_mean(x, -1)
            mean[1:3] = mean[5] = float("inf")
            expected = (var, mean)
        elif case == "neg_inf_row":
            x[1] = float("-inf")
            fn = lambda x: torch.softmax(x, -1)  # noqa: E731
        elif case == "broadcast":
            x = torch.full((64, 1), -0.0, device=DEVICE)
            fn = lambda z: torch.signbit(torch.amax(z.expand(64, 300), -1))  # noqa: E731
        elif case == "pad":
            fn = lambda x: torch.softmax(F.pad(x, (0, 4), value=-1.0), -1)  # noqa: E731
        (source,) = self.compile(fn, x, expected=expected, tol=1e-4)
        # One block per row: no loop, and no accumulators across blocks.
        self.assertNotIn("for tile_r", source)
        self.assertNotIn("acc", source)
        line = {
            "argmax": "rdim = hl.zeros([tile_x, 300]).size(1)",
            "pow2": "hl.arange(rdim)",
            "few": "rdim = in0[tile_x, :].size(1)",
            "welford": " = 963.0\n",
            "neg_inf_row": "tmp0 = in0[tile_x, :]",
            "broadcast": "torch.signbit(tmp0)",
            "pad": "[hl.arange(rdim) + 300*tile_x.index.reshape([tile_x, 1])]",
        }[case]
        self.assertIn(line, source)
        self.assertEqual("rdim" in source, case in ("argmax", "pow2", "few", "pad"))

    def test_long_rdim_reduction(self):
        # A sum over an rdim of 4096, past Triton's 1024 for a persistent rdim,
        # reads the rdim as one block, which Helion can roll into a loop
        # (Config.reduction_loops); var_mean keeps its loop, which combines
        # each block into the Welford accumulators as it reads it.
        x = torch.randn(64, 4096, device=DEVICE)
        (source,) = self.compile(lambda x: x.sum(-1), x, tol=1e-3)
        self.assertIn("tmp0 = in0[tile_x, :]", source)
        self.assertNotIn("for tile_r", source)
        (source,) = self.compile(lambda x: torch.var_mean(x, -1), x, tol=1e-4)
        self.assertIn("for tile_r in hl.tile(4096):", source)
        # So does the argmax of an fp64 x, whose one block reduces the rdim twice (its
        # max, then the first index of it), where the loop folds both in one pass.
        # That of an fp32 x is one reduction of integers.
        (source,) = self.compile(lambda x: torch.argmax(x, -1), x.double())
        self.assertIn("for tile_r in hl.tile(4096):", source)
        (source,) = self.compile(lambda x: torch.argmax(x, -1), x)
        self.assertNotIn("for tile_r", source)

    def test_long_softmax_rdim(self):
        # Softmax over rdims of 4096 keeps the online-softmax loop, which reads
        # each rdim twice, where CuTe reads each rdim as one block
        # (TestInductorCute.test_long_softmax_rdim).
        x = torch.randn(64, 4096, device=DEVICE)
        (source,) = self.compile(lambda x: torch.softmax(x, -1), x, tol=1e-4)
        self.assertIn("for tile_r in hl.tile(4096):", source)

    def test_long_unnamed_rdim(self):
        # An rdim of 2**21, unsplit, that only a flipped (flat) load reads: no
        # full rdim of an operand names its dim, and a factory of 2**21 does not
        # compile, so it keeps a loop over tile_r
        # (HelionScheduling.create_kernel_choices()).
        x = torch.randn(2, 2**21, device=DEVICE)
        with config.patch(split_reductions=False):
            (source,) = self.compile(lambda x: x.flip(-1).sum(-1), x, tol=1e-2)
        self.assertIn("for tile_r in hl.tile(2097152):", source)
        # A flipped rdim of 100000, past UNROLLED_RDIM_MAX: no input's full rdim
        # names it, and a factory's dim would make each rdim one block of
        # 131072 lanes, so it loops over tile_r too.
        x = torch.randn(4, 100000, device=DEVICE)
        with config.patch(split_reductions=False):
            (source,) = self.compile(lambda x: x.flip(-1).sum(-1), x, tol=1e-2)
        self.assertIn("for tile_r in hl.tile(100000):", source)
        # Within stock's persistent bound, Triton takes the default of
        # Backend.prefers_persistent_padded_reduction(), a padded block of at
        # most 2048: 1500 (2048) is one block, 3000 (4096) loops, with a
        # tensor read only after the reduction too
        # (HelionScheduling.late_reads()), which the default ignores.
        for rdim, one_block in ((1500, True), (3000, False)):
            x = torch.randn(64, rdim, device=DEVICE)
            with config.patch(split_reductions=False):
                (source,) = self.compile(lambda x: x.flip(-1).sum(-1), x, tol=1e-2)
                (late,) = self.compile(flip_centered, x, torch.randn_like(x), tol=1e-2)
            for code in (source, late):
                if one_block:
                    self.assertIn(f"rdim = hl.zeros([tile_x, {rdim}]).size(1)", code)
                else:
                    self.assertIn(f"for tile_r in hl.tile({rdim}):", code)

    def test_split_reduction_loops(self):
        # The first kernel of a split reduction keeps Triton's rule
        # (HelionChoices.should_use_persistent_reduction(), which reads
        # Inductor's _split_size): the chunks of x.sum(0) over [100000, 96],
        # outer reductions of more than 64 values each, loop over tile_r.
        # Inductor marks the split only with mix_order_reduction on.
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))
        x = torch.randn(100000, 96, device=DEVICE)
        first, _ = self.compile(lambda x: x.sum(0), x, tol=1e-3)
        self.assertIn("for tile_r in hl.tile(", first)

    def test_column_sums_of_a_transposed_operand(self):
        # x + z.t() over rows that Inductor splits unevenly, 1025 into 5 x 205
        # and 205 into 103 + 102 for the loop, and 4097 into 17 x 241. Written
        # as tile_r.index.reshape([tile_r, 1]), the loop's index was placed on
        # another axis, and Triton refused the kernel at every config tried:
        # "Loop-carried variable acc has initial type <1, 1, 1> but is
        # re-assigned to <1, 128, 1>". The column sums are exact.
        self.enterContext(split_as_on_gb300())
        for rows, columns in ((1025, 128), (4097, 31)):
            with self.subTest(rows=rows):
                x = torch.randint(-4, 5, (rows, columns), device=DEVICE).float()
                z = torch.randint(-4, 5, (columns, rows), device=DEVICE).float()
                first, *_ = self.compile(lambda x, z: (x + z.t()).sum(0), x, z, tol=0)
                self.assertIn("tile_r.index.reshape([1, 1, tile_r, 1])", first)

    def test_a_sum_over_rows_read_from_a_tensor(self):
        # The index of w sums the terms of z, i's value, y and x in this order:
        #     in2[tile_z.index.reshape([tile_z, 1, 1, 1])
        #         + 6*tmp6.reshape([1, 1, rdim, 1])
        #         + 42*tile_y.index.reshape([1, tile_y, 1, 1]) + 210*tile_x.index]
        # tmp6.reshape([rdim, 1]) lay at tile_y's dim, and Triton refused the
        # kernel: "Expected pointer argument to have shape [1, 64, 1] but got
        # [1, 1, 1]".
        def rows(x, w, i):
            return (x + w[:, :, i].permute(3, 1, 2, 0)).sum(2)

        x = torch.randint(-9, 10, (6, 5, 40, 16), device=DEVICE).float()
        w = torch.randint(-9, 10, (16, 5, 7, 6), device=DEVICE).float()
        i = torch.randint(0, 7, (40,), device=DEVICE)
        for blocks in ([1, 1, 16], [4, 4, 4]):
            with (
                self.subTest(blocks=blocks),
                fresh_cache(),
                pin_config(block_sizes=blocks) as pinned,
                config.patch(assert_indirect_indexing=False),
            ):
                (source,) = self.compile(rows, x, w, i, tol=0)
                self.assertEqual(len(pinned), 1)
                self.assertRegex(source, r"6\*tmp\d+\.reshape\(\[1, 1, rdim, 1\]\)")

    def test_long_rdim_named_by_input(self):
        # A persistent rdim past UNROLLED_RDIM_MAX that the kernel names, for the
        # arange it broadcasts over the rdim, takes the dim of an input's full
        # rdim (HelionKernel.codegen_rdim()), which the autotuner can roll:
        #     rdim = in0[tile_x, :].size(1)
        #     tmp1 = (hl.arange(rdim)).to(torch.float32)
        # The sum agrees with eager in one block, and rolled into blocks of 512
        # (on an x of 32: a new kernel source, which Helion compiles again).
        fn = lambda x: (x * torch.arange(4096, device=x.device)).sum(-1)  # noqa: E731
        (source,) = self.compile(fn, torch.randn(64, 4096, device=DEVICE), tol=1e-3)
        self.assertIn("rdim = in0[tile_x, :].size(1)", source)
        with pin_config(block_sizes=[1], reduction_loops=[512]) as pinned:
            self.compile(fn, torch.randn(32, 4096, device=DEVICE), tol=1e-3)
        self.assertEqual(len(pinned), 1)

    def test_inspected_kernel_counts_once(self):
        # A persistent rdim past UNROLLED_RDIM_MAX is emitted once to tell what
        # it needs of its rdim (HelionScheduling.create_kernel_choices()), then
        # again: metrics.generated_kernel_count, which tests compare with the
        # kernels a graph launches, counts it as it counts an rdim of 512, which
        # is emitted once.
        counts = []
        for n in (512, 4096):
            metrics.reset()
            with config.patch(fx_graph_cache=False):
                self.compile(
                    lambda x: x.sum(-1), torch.randn(16, n, device=DEVICE), tol=1e-4
                )
            counts.append(metrics.generated_kernel_count)
        self.assertEqual(counts[1], counts[0])

    def test_permuted_copy_and_epilogue(self):
        # y = x.permute(0, 2, 3, 1).contiguous() and y * 2: one kernel, whose
        # tiling is natural_tiling()'s for each node and for the pair alike
        # (HelionScheduling.can_fuse()), writes both.
        x = torch.randn(8, 64, 32, 32, device=DEVICE)

        def fn(x):
            y = x.permute(0, 2, 3, 1).contiguous()
            return y, y * 2

        self.assertEqual(len(self.compile(fn, x)), 1)

    @parametrize("case", ["mean", "broadcast", "mask"])
    def test_natural_tiling(self, case):
        # Tiles over the dims the indexes divide the flat ranges by, with no
        # // or % (natural_tiling()). mean: the mean over H and W of a
        # channels-last x, read at 64*r + 2304*(x // 64) + x % 64 by the
        # 1-D tiling, an outer reduction, whose contiguous C is the last dim of
        # the tile. broadcast: w[c] beside x[n, c], read at x % 384.
        # mask: the x and y, x % 100 and x // 100, of a causal mask.
        if case == "mean":
            x = torch.randn(8, 64, 6, 6, device=DEVICE)
            x = x.to(memory_format=torch.channels_last)
            (source,) = self.compile(lambda x: x.mean([2, 3]), x, tol=1e-4)
            self.assertIn("for tile_y, tile_x in hl.tile([8, 64]):", source)
            self.assertIn("in0[tile_y, :, tile_x]", source)
            self.assertIn("torch.sum(tmp0, -2)", source)
        elif case == "broadcast":
            x = torch.randn(32, 384, device=DEVICE)
            w = torch.randn(384, device=DEVICE)
            (source,) = self.compile(lambda x, w: x * w + 1, x, w)
            self.assertIn("for tile_y, tile_x in hl.tile([32, 384]):", source)
            self.assertIn("in1[tile_x]", source)
        else:
            x = torch.randn(100, 100, device=DEVICE)

            def fn(x):
                i = torch.arange(100, device=x.device)
                return torch.where(i[None, :] <= i[:, None], x, 0.0)

            (source,) = self.compile(fn, x)
            self.assertIn("for tile_y, tile_x in hl.tile([100, 100]):", source)
        self.assertNotRegex(source, r"tile_\w\.index[^\n]*(//|%)")

    def test_mix_order_reduction(self):
        # Pin blocks [1, 8]. The default [32, 16] (A10G, A100) loads [32, 16, 1024]
        # tiles that take Triton and ptxas over 14 minutes, past CI's 180 s timeout.
        with pin_blocks(8):
            self.check_mix_order_reduction("triton")

    def test_fusion_orders(self):
        with pin_blocks(8):
            self.check_fusion_orders("triton")

    def test_sums_in_loop(self):
        # No long rows: Triton needs minutes for this loop over blocks of rows of 512
        # values.
        with pin_blocks(1):
            shapes = (2**18, 32), (7 * 35**3, 32), (2**18 + 3, 32)
            self.check_sums_in_loop("triton", *shapes)

    def test_mix_order_result_order(self):
        with pin_blocks(8):
            self.check_mix_order_result_order("triton")

    def test_mix_order_reduction_off(self):
        # config.triton.mix_order_reduction off: the sum over x is a kernel of
        # its own, as for Triton.
        x, g = (
            torch.randn(8192, 640, device=DEVICE),
            torch.randn(8192, 640, device=DEVICE),
        )
        with config.patch({"triton.mix_order_reduction": False}):
            sources = self.compile(
                lambda x, g: ((g * x).sum(-1), (g * x).sum(0)), x, g, tol=1e-3
            )
        self.assertNotIn("ws[", "".join(sources))

    @parametrize("op", ["sum", "prod"])
    @looped
    def test_integer_reduction(self, op):
        # -1 and 1, so that the product is rarely 0 and does not overflow.
        x = torch.randint(0, 2, (64, 100), device=DEVICE, dtype=torch.int32) * 2 - 1
        fn = lambda x: getattr(x, op)(-1, dtype=torch.int32)  # noqa: E731
        (source,) = self.compile(fn, x)
        self.assertRegex(source, rf"torch\.{op}\(tmp\d+, -1, dtype=torch\.int32\)")

    @config.patch({"fx_graph_cache": True, "force_disable_caches": False})
    def test_cache_key_has_the_fast_math_of_the_environment(self):
        # The decorator writes it down, and on CuTe the softmax of a product then takes
        # loops instead of one block (rounds_products()).
        x = torch.randn(64, 2000, device=DEVICE)
        counters.clear()
        with fresh_cache():
            for fast in ("0", "0", "1"):
                torch._dynamo.reset()
                with patch.dict(os.environ, HELION_FAST_MATH=fast):
                    fn = lambda x: torch.softmax(x * 0.7, -1).argmax(-1)  # noqa: E731
                    self.torch_compile(fn)(x)
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

    @config.patch({"fx_graph_cache": True, "force_disable_caches": False})
    def test_cache_key_has_source(self):
        # helion.inductor registers helion_config with Inductor, whose FX graph
        # cache key includes its private _source_hash: another helion.inductor
        # misses.
        x = torch.randn(64, 100, device=DEVICE)
        counters.clear()
        with fresh_cache():
            for source_hash in ("a", "a", "b"):
                torch._dynamo.reset()
                with helion_config.patch(_source_hash=source_hash):
                    self.torch_compile(lambda x: x.sum(-1))(x)
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

    @parametrize(
        "case",
        ["argmax", "min_dim", "max_dim", "nan", "ties", "int", "neg_inf", "flat"],
    )
    @looped
    def test_arg_reduction(self, case):
        # min_dim: torch.min(x, -1) with a NaN, an amin and an argmin; nan:
        # torch.argmax picks the first NaN; ties: argmin's first index; int: no
        # NaN checks; neg_inf: a row of -inf, where no block is larger than the
        # accumulator's -inf and the first index wins the tie; flat: a reduction
        # over both dims of a transposed x, Unsupported (unsupported()).
        x = torch.randn(64, 300, device=DEVICE)
        fn = lambda x: torch.argmax(x, -1)  # noqa: E731
        if case == "min_dim":
            x[4, 100] = float("nan")
            fn = lambda x: torch.min(x, -1)  # noqa: E731
        elif case == "max_dim":
            fn = lambda x: torch.max(x, -1)  # noqa: E731
        elif case == "nan":
            x[3, 10] = x[3, 250] = x[5, 200] = float("nan")
        elif case == "ties":
            x = torch.randint(0, 3, (64, 300), device=DEVICE).float()
            fn = lambda x: torch.argmin(x, -1)  # noqa: E731
        elif case == "int":
            x = torch.randint(-50, 50, (64, 300), device=DEVICE, dtype=torch.int32)
        elif case == "neg_inf":
            x[2] = float("-inf")
        elif case == "flat":
            x = torch.randn(300, 64, device=DEVICE).t()
            self.assertUnsupported("arg_reduction_over_dims", torch.argmax, x)
            return
        (source,) = self.compile(fn, x)
        self.assertIn("torch.amin(", source)

    @looped
    def test_welford(self):
        (source,) = self.compile(
            lambda x: torch.var_mean(x, -1), torch.randn(64, 100, device=DEVICE)
        )
        self.assertExpectedInline(
            source,
            """\
import torch
import helion
import helion.language as hl

@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def kernel(in0: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor) -> None:
    for tile_x in hl.tile(64):
        acc = hl.zeros([tile_x], dtype=torch.float32)
        acc1 = hl.zeros([tile_x], dtype=torch.float32)
        acc2 = hl.zeros([tile_x], dtype=torch.float32)
        acc3 = hl.zeros([tile_x], dtype=torch.float32)
        acc4 = hl.zeros([tile_x], dtype=torch.float32)
        for tile_r in hl.tile(100):
            tmp0 = in0[tile_x, tile_r]
            tmp1 = 0.0
            tmp2 = 1.0
            tmp3 = tmp2 * (tile_r.end - tile_r.begin)
            tmp4 = tmp2 / tile_r.block_size
            tmp5 = tmp0 * tmp4
            tmp6 = torch.sum(tmp5, -1)
            tmp7 = hl.full([], tmp3, dtype=torch.float32)
            tmp8 = tmp7 * tmp4
            tmp9 = tmp6 / tmp8
            tmp10 = tmp9.reshape([tile_x, 1])
            tmp11 = tmp0 - tmp10
            tmp12 = tmp11 * tmp11
            tmp13 = torch.sum(tmp12, -1)
            tmp14 = acc2 + tmp3
            tmp15 = acc == tmp9
            tmp16 = tmp9 - acc
            tmp17 = torch.where(tmp15, tmp1, tmp16)
            tmp18 = tmp14 == tmp1
            tmp19 = tmp7 / tmp14
            tmp20 = torch.where(tmp18, tmp1, tmp19)
            tmp21 = tmp17 + acc3
            tmp22 = tmp21 * tmp20
            tmp23 = tmp22 - acc3
            tmp24 = acc + tmp23
            tmp25 = torch.isinf(tmp24)
            tmp26 = torch.isnan(tmp24)
            tmp27 = torch.logical_or(tmp25, tmp26)
            tmp28 = torch.logical_not(tmp27)
            tmp29 = tmp24 - acc
            tmp30 = tmp29 - tmp23
            tmp31 = torch.where(tmp28, tmp30, tmp1)
            tmp32 = acc2 * tmp20
            tmp33 = tmp21 * tmp32
            tmp34 = tmp33 * tmp21
            tmp35 = tmp13 + tmp34
            tmp36 = tmp35 - acc4
            tmp37 = acc1 + tmp36
            tmp38 = torch.isinf(tmp37)
            tmp39 = torch.isnan(tmp37)
            tmp40 = torch.logical_or(tmp38, tmp39)
            tmp41 = torch.logical_not(tmp40)
            tmp42 = tmp37 - acc1
            tmp43 = tmp42 - tmp36
            tmp44 = torch.where(tmp41, tmp43, tmp1)
            acc = tmp24
            acc1 = tmp37
            acc2 = tmp14
            acc3 = tmp31
            acc4 = tmp44
        out0[tile_x] = acc
        tmp45 = 99.0
        tmp46 = acc1 / tmp45
        out1[tile_x] = tmp46
""",
        )

    @parametrize("case", ["split", "rows"])
    def test_welford_cases(self, case):
        # split: a kernel that reduces chunks of each row to (mean, m2, weight),
        # then a welford_combine kernel over them. R = 65537 (few rows and a
        # long R, which Inductor splits on any GPU) is not a multiple of the
        # chunk, so the first kernel is a welford_combine over (x, 0, 1), with
        # (0, 0, 0) past the end of R. rows, one block each: rows 0-7 with one
        # value of 2000, as in some channels of LLM activations, whose mean is
        # as close to eager's as Triton's; rows 8-15 of 2**123 (1.1e37), whose
        # sum overflows, and whose scaled values add up exactly in any order
        # (of 1e37, they round in the order fbtriton's and ref mode's sums take,
        # and the deviations from that mean square to inf in the variance);
        # rows 16-23 of 100000000 and 100000008 in turn, whose mean
        # rounds to 100000000 or 100000008: the deviations 0 and 8 give the
        # variance 32 * 4096 / 4095 as from Inductor's persistent reductions,
        # where eager gives half of it.
        fn = lambda x: torch.var_mean(x, -1)  # noqa: E731
        if case == "split":
            x = torch.randn(8, 65537, device=DEVICE) + 100
            self.assertEqual(len(self.compile(fn, x)), 2)
            # Halves of 1e37 and -1e37 over the masked split: partial means of
            # 1e37 with weights of thousands, whose product overflows. The mean
            # is finite and the variance overflows, as in eager.
            x[:, :32768], x[:, 32768:] = 1e37, -1e37
            compiled = self.torch_compile(fn, fullgraph=True, dynamic=False)
            var, mean = compiled(x)
            self.assertTrue(torch.isinf(var).all() and torch.isfinite(mean).all())
            # One value of 1e5 among randn(): the combine weighs the partials'
            # means and corrects that, where deviations from the largest mean
            # would each round by its spread (the mean moved by 5e-4).
            y = torch.randn(8, 65537, device=DEVICE)
            y[:, 7] = 1e5
            _, mean = compiled(y)
            expected = y.double().mean(-1).float()
            torch.testing.assert_close(mean, expected, rtol=0, atol=1e-5)
            # Halves of 3e38 and -3e38, in chunks of one sign each (65536 = 2**16
            # values): partial means of 3e38 with weights of thousands, whose
            # product overflows. The mean is finite and the variance overflows, as in
            # eager. (A chunk of both signs would overflow the merge of its
            # blocks' means, delta = -6e38, as Triton's welford_combine does.)
            x = torch.empty(8, 65536, device=DEVICE)
            x[:, :32768], x[:, 32768:] = 3e38, -3e38
            var, mean = self.torch_compile(fn, fullgraph=True, dynamic=False)(x)
            self.assertTrue(torch.isinf(var).all() and torch.isfinite(mean).all())
            return
        x = torch.randn(24, 4096, device=DEVICE)
        x[:8, 100], x[8:16], x[16:] = 2000.0, 2.0**123, 100000000.0
        x[16:, ::2] = 100000008.0
        var, mean = fn(x)
        var[16:] = 32 * 4096 / 4095
        self.assertEqual(len(self.compile(fn, x, expected=(var, mean))), 1)

    def test_welford_constant_rdim(self):
        # Constant rdims whose mean rounds, of one block each: the persistent
        # Welford takes the mean as sum(x) / n, as Inductor's persistent
        # reductions do, and the squared deviations from it, which leave a
        # variance of at most an ulp of the value squared where eager's running
        # mean gives 0 (stock Inductor gives 2.3e23 for the rdim of 2e19 and 9.9
        # for the rdim of 100553424).
        x = torch.empty(2, 963, device=DEVICE)
        x[0], x[1] = 2e19, 100553424.0
        var, mean = self.torch_compile(lambda x: torch.var_mean(x, -1), fullgraph=True)(
            x
        )
        torch.testing.assert_close(mean, x[:, 0], rtol=0, atol=0)
        ulp = torch.tensor([2.0**41, 8.0], device=DEVICE)
        self.assertTrue(((var >= 0) & (var <= ulp * ulp)).all(), var)

    def test_welford_empty_chunks(self):
        # A reduction_split_factor() of 1024 cuts R = 9000 into chunks of 9, so
        # the last 24 chunks hold nothing past the end of R.
        class Choices(InductorChoices):
            def reduction_split_factor(
                self,
                device: torch.device,
                reduction_numel_hint: int,
                numel_hint: int,
                inner_reduction: bool,
            ) -> int:
                return 1024 if reduction_numel_hint == 9000 else 1

        x = torch.randn(8, 9000, device=DEVICE)
        with V.set_choices_handler(Choices()):
            sources = self.compile(lambda x: torch.var_mean(x, -1), x)
        self.assertEqual(len(sources), 2)

    def test_sink_softmax(self):
        # Softmax with attention sinks over rdims of 100 scores and a sink,
        # whose slice is made contiguous, as before the matmul with v (a slice
        # returned as it is keeps the cat: needs_cat_storage()): the
        # reductions over the cat dim are the scores' and the sink's,
        # combined (split_cat_reductions()), so one kernel reads each rdim of
        # scores as a tile and writes it normalized.
        scores = torch.randn(4, 32, 100, device=DEVICE)
        sinks = torch.randn(4, device=DEVICE)

        def fn(scores, sinks):
            x = torch.cat([scores, sinks[:, None, None].expand(-1, 32, 1)], -1)
            x = x - x.amax(-1, keepdim=True)
            return torch.softmax(x, -1)[..., :-1].contiguous()

        (source,) = self.compile(fn, scores, sinks, tol=1e-4)
        self.assertIn("in0[tile_y, tile_x, :]", source)
        self.assertIn("torch.maximum(", source)
        self.assertNotIn("extra_mask", source)

    def test_padded_softmax(self):
        # Swin's padded softmax as one kernel, compiled and run by the
        # Triton backend.
        self.check_padded_softmax("triton")

    def test_explicit_casts(self):
        self.check_explicit_casts("triton")

    @needs_native_matmul
    def test_explicit_cast_in_attention(self):
        self.check_explicit_cast_in_attention("triton")

    def test_emulated_pointwise(self):
        self.check_emulated_pointwise("triton")

    def test_emulated_batch_invariance(self):
        self.check_emulated_batch_invariance("triton")

    def test_emulated_dequantize_sum(self):
        self.check_emulated_dequantize_sum("triton")

    def test_emulated_reductions(self):
        self.check_emulated_reductions("triton")

    def test_emulated_unary_ops(self):
        self.check_emulated_unary_ops("triton")

    def test_implicit_values(self):
        self.check_implicit_values("triton")

    @skipIfRefEager("compile_config not supported in ref eager mode")
    def test_partials_sum(self):
        self.check_partials_sum("triton")

    @unittest.skipUnless(
        MIX_ORDER_FINISHES,
        "this PyTorch's mix-order codegen asks no kernel for its finishes",
    )
    def test_ends_of_sums(self):
        with pin_blocks(1):
            self.check_ends_of_sums("triton", 2**18, 64)

    @unittest.skipUnless(
        MIX_ORDER_FINISHES,
        "this PyTorch's mix-order codegen asks no kernel for its finishes",
    )
    def test_split_partials(self):
        self.check_split_partials("triton")

    def test_rounded_product(self):
        self.check_rounded_product("triton")

    def test_rounded_division(self):
        self.check_rounded_division("triton")

    def test_float_trunc_division(self):
        self.check_float_trunc_division("triton")

    def test_float_floor_division(self):
        self.check_float_floor_division("triton")

    def test_rounded_quotients(self):
        self.check_rounded_quotients("triton")

    def test_softmax_reciprocal(self):
        # A softmax normalized by its sum's reciprocal, compiled and run by
        # the Triton backend.
        self.check_softmax_reciprocal("triton")

    def test_two_step_variance(self):
        self.check_two_step_variance("triton")

    def test_pow(self):
        self.check_pow("triton")

    def test_proven_mask(self):
        # (cat([x, y], -1) * 2)[:, :50] reads only x, inside its part, which
        # split_cat_reductions() leaves to the kernel: the value ranges prove
        # tile_x.index < 100 over its [64, 50] tiles, so x's load has no mask
        # (HelionKernel.masked()) and no torch.where picks between x and y
        # (HelionOverrides.where()).
        x = torch.randn(64, 100, device=DEVICE)
        y = torch.randn(64, 4, device=DEVICE)
        fn = lambda x, y: (torch.cat([x, y], -1) * 2)[:, :50].exp()  # noqa: E731
        (source,) = self.compile(fn, x, y)
        self.assertIn("tmp5 = in0[tile_y, tile_x]", source)
        self.assertNotIn("torch.where", source)
        # A cat along the first dim, whose mask over y reaches
        # torch.where reshaped to [tile_y, 1] (HelionKernel.align_args()).
        fn = lambda x, y: (torch.cat([x, y], 0) * 2)[:32].exp()  # noqa: E731
        (source,) = self.compile(fn, x, torch.randn(4, 100, device=DEVICE))
        self.assertNotIn("torch.where", source)

    def test_pad_rdim(self):
        # Rdims of 2000 and 3000, past UNROLLED_RDIM_MAX, of which an input holds
        # 1900 and 2100: rdim is the whole rdim's, not that input's, which
        # would drop the rest of it.
        x = -torch.ones(8, 1900, device=DEVICE)
        (source,) = self.compile(lambda x: F.pad(x, (0, 100), value=1.0).sum(-1), x)
        self.assertNotIn("rdim = in0[tile_x, :].size(1)", source)
        a, b = torch.ones(8, 2100, device=DEVICE), torch.ones(8, 900, device=DEVICE)
        self.compile(lambda a, b: torch.cat([a, b], -1).sum(-1), a, b)

    def test_nchw_reductions(self):
        # var_mean over N, H and W of an NCHW tensor split into a chunk per run
        # of H * W contiguous values (HelionChoices.layout_split()): the first
        # kernel reads each run as an rdim of a view, with no division or
        # remainder in its index, and the second combines the 8 partials of
        # each channel. 2M values over 8 runs per channel of 64 channels, which
        # Inductor splits for its few outputs on some GPUs and the layout split
        # takes from MIN_LAYOUT_SPLIT_VALUES on the others.
        x = torch.randn(8, 64, 64, 64, device=DEVICE)
        var_mean = lambda x: torch.var_mean(x, [0, 2, 3], correction=0)  # noqa: E731
        first, second = self.compile(var_mean, x, tol=1e-3)
        self.assertRegex(first, r"in0\[tile_x, (tile_r|:)\]")
        self.assertNotIn("//", first)
        self.assertIn("in0[tile_x, :]", second)
        # A batch of 2, whose 2 runs per channel Inductor's 16 chunks cut in 8
        # each: chunks within a run, still a tile of a view.
        x = torch.randn(2, 64, 256, 256, device=DEVICE)
        first, _ = self.compile(lambda x: x.mean((0, 2, 3)), x, tol=1e-3)
        self.assertIn("in0[tile_z, tile_y, tile_x, ", first)
        self.assertNotIn("//", first)
        # 8192 values, which Inductor does not split: one kernel, whose launch
        # a second kernel's would double.
        small = torch.randn(2, 64, 8, 8, device=DEVICE)
        self.assertEqual(len(self.compile(lambda x: x.sum([0, 2, 3]), small)), 1)
        # A sum over 8 runs per channel of 512 channels, which Inductor splits
        # on no GPU (as many outputs as twice its SMs): one kernel reads its
        # runs as a tile (reads_runs()) rather than take the layout split.
        x = torch.randn(8, 512, 16, 16, device=DEVICE)
        (source,) = self.compile(lambda x: x.sum([0, 2, 3]), x, tol=1e-3)
        self.assertIn("in0[tile_x, tile_q, :]", source)
        # A cat into a var_mean over runs of 1100: a Welford's kernel reads the
        # flat rdim, not its runs, and keeps the cat (reads_long_runs()).
        x = torch.randn(2, 128, 1100, device=DEVICE)

        def cat_var_mean(x):
            y = torch.cat([x * 2, x + 1], 1)
            return (y, *torch.var_mean(y, [0, 2], correction=0))

        self.assertEqual(len(self.compile(cat_var_mean, x, tol=1e-3)), 1)

    @needs_80_sms
    def test_layout_split_pieces(self):
        # A run whose divisors skip the window around Inductor's split
        # (HelionChoices.split_runs()): the sum over N and W of a bf16
        # [4, 8, 94828], 4 runs of 94828 = 4 * 151 * 157 per channel at a
        # split of 47 (on GB300, H100 and A10G alike), is cut in 151 pieces of
        # 628 per run, each chunk a contiguous piece of a run read as a tile
        # of a view, in two kernels, where 4 pieces of 23707 per run would
        # leave 128 chunks of 23707: fewer than a GB300 has SMs, and chunks
        # that Inductor splits again, through // and %, before sm100 (the
        # shape of better-benchmark's sum_a200e61c94a5, whose 128 chunks of
        # 92843 it splits again on any GPU).
        x = torch.randn(4, 8, 94828, device=DEVICE, dtype=torch.bfloat16)
        first, second = self.compile(lambda x: x.sum([0, 2]), x, tol=2e-2)
        self.assertIn("for tile_z, tile_y, tile_x in hl.tile([8, 4, 151]):", first)
        self.assertNotIn("//", first)

    @needs_80_sms
    def test_layout_split_in_a_subgraph_scales_its_mean(self):
        # The first kernel of a layout split in a cond's branch takes the
        # scaled mean where a run's sum overflows, as the enclosing graph's
        # does (first_kernel_of_layout_split()), also where the branch reads
        # an unrealized output of the enclosing graph's split of the same
        # shape: the IR nodes of a branch list the cond's origins first, that
        # split's FX node among them, before the branch's own.
        def branch(z, scale):
            return torch.var_mean(
                z * scale[None, :, None, None], [0, 2, 3], correction=0
            )

        def other_branch(z, scale):
            return branch(-z, scale)

        def fn(x, z, pred):
            var, _ = torch.var_mean(x, [0, 2, 3], correction=0)
            return torch.cond(pred, branch, other_branch, (z, var))

        x, z = (
            torch.randn(8, 1024, 14, 14, device=DEVICE, dtype=torch.float64)
            for _ in range(2)
        )
        pred = torch.tensor(True, device=DEVICE)
        sources = self.compile(fn, x, z, pred, tol=1e-9)
        # The enclosing graph's first kernel and each branch's.
        guarded = [s for s in sources if "0.00390625" in s and "torch.isinf(" in s]
        self.assertEqual(len(guarded), 3)

    @parametrize("case", ["persistent", "looped"])
    def test_outer_reductions(self, case):
        # Reductions over the outer dim of [1000, 100] (Inductor's hint OUTER),
        # whose kernels read rdims of x (reads_strided_rdim()) and reduce the rdim
        # before tile_x, in one block or a loop over tile_r, as the sums of
        # test_nchw_reductions: argmax and argmin with a NaN, which keep
        # Triton's rule (LOOPED_REDUCTIONS: an outer rdim past 64 loops), and
        # var_mean, amax and prod, which Inductor splits, whose first kernel
        # reads in0[tile_y, tile_r, tile_x] and whose second combines the
        # partials.
        # Inductor marks the split's first kernel (_split_size), which keeps
        # Triton's rule and loops, only with mix_order_reduction on.
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))
        x = torch.randn(1000, 100, device=DEVICE)
        x[10, 3] = float("nan")
        rdim = ":" if case == "persistent" else "tile_r"
        for fn, coordinate in (
            (lambda x: (torch.argmax(x, 0), torch.argmin(x, 0)), "tile_r"),
            (lambda x: torch.var_mean(x, 0), rdim),
            (lambda x: (x.amax(0), x.prod(0).abs().clamp(max=1.0)), rdim),
        ):
            with config.patch({"triton.persistent_reductions": case == "persistent"}):
                sources = self.compile(fn, x, tol=1e-4)
            for source in sources:
                self.assertRegex(
                    source, rf"in0\[(tile_y, tile_r|{coordinate}), tile_x\]"
                )

    def test_masked_producer_keeps_its_kernel(self):
        # A GLU backward's cat of two [4, 16, 9216] halves and its sum over N
        # and W, which Inductor splits in 5 for its 32 outputs: in its 4 runs
        # of 9216 (reduction_split_factor()), whose first kernel loops over
        # them and would take the cat by Inductor's own fusion, the loops
        # being the cat's, to evaluate both halves' masked loads per element.
        # The cat keeps its kernel, which emits its halves as segments (a
        # tile of 16 of the 32 channels), and the split's first kernel reads
        # its output (masked_into_looped_split()).
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))
        # Below sm_100 Inductor splits the split's first kernel (128 rdims of
        # 9216) again, into four kernels: a GB300's split (split_as_on_gb300()).
        self.enterContext(split_as_on_gb300())
        a0, a1, a2 = (
            torch.randn(4, c, 9216, device=DEVICE, dtype=torch.bfloat16)
            for c in (16, 16, 32)
        )
        sources = self.compile(glu_backward_cat, a0, a1, a2, tol=2e-2)
        self.assertEqual(len(sources), 3)
        self.assertIn("hl.tile([4, 16, 9216])", sources[0])
        (reduction,) = [source for source in sources if "acc" in source]
        self.assertNotIn("extra_mask", reduction)
        self.assertNotIn("in2", reduction)
        # A pad's source, a cat of unequal parts, and a cat of equal parts
        # whose kernel compares another index too (a where over W, which
        # cuts a second axis: no segments), keep their masked loads in a
        # kernel of their own too: they fuse into the split's first kernel,
        # which then reads no output of theirs back.

        def pad_sum(x, g):
            y = g * F.pad(x, (0, 1))
            return y, y.sum([0, 2]).float()

        def unequal_cat_sum(a, b):
            y = torch.cat([a * 2, b * 3], 1)
            return y, y.sum([0, 2]).float()

        def cat_where_sum(a, b):
            y = torch.cat([a * 2, b * 3], 1)
            w = torch.arange(y.size(2), device=y.device)
            z = torch.where(w < 4608, y, 0.0)
            return z, z.sum([0, 2]).float()

        def cat_beside_where_sum(a, b):
            # The cat returned too, so a node of its own beside the where's.
            y = torch.cat([a * 2, b * 3], 1)
            w = torch.arange(y.size(2), device=y.device)
            z = torch.where(w < 4608, y, 0.0)
            return y, z, z.sum([0, 2]).float()

        for fn, shapes in (
            (pad_sum, ((4, 16, 9215), (4, 16, 9216))),
            (unequal_cat_sum, ((4, 20, 9216), (4, 12, 9216))),
            (cat_where_sum, ((4, 16, 9216), (4, 16, 9216))),
            (cat_beside_where_sum, ((4, 16, 9216), (4, 16, 9216))),
        ):
            args = [torch.randn(*shape, device=DEVICE) for shape in shapes]
            first, *_ = self.compile(fn, *args, tol=1e-3)
            self.assertIn("extra_mask", first, fn.__name__)
            self.assertIn("acc = acc + torch.sum(", first, fn.__name__)
        # Halves of [4, 256, 768], 2**20 values or more, which the layout
        # split cuts in their runs of 768 on every GPU: a persistent first
        # kernel, which keeps the cat with the sum that reads the GLU's
        # inputs (an fp32 y: the fused sum reads y unrounded, where eager
        # would sum a bf16 y rounded).
        a0, a1, a2 = (torch.randn(4, c, 768, device=DEVICE) for c in (256, 256, 512))
        fp32_cat = functools.partial(glu_backward_cat, dtype=torch.float32)
        sources = self.compile(fp32_cat, a0, a1, a2, tol=1e-3)
        self.assertEqual(
            len(
                [
                    source
                    for source in sources
                    if "torch.sum" in source and "in2" in source
                ]
            ),
            1,
        )

    @needs_80_sms
    def test_masked_producer_veto_keeps_stock_fusion(self):
        # HelionChoices handles every compile once helion.inductor is
        # imported: with cuda_backend "triton", the cat of two [16, 65536]
        # halves (parts the veto takes: segments_masked_parts()) fuses into
        # the first kernel of its split sum, chunks longer than
        # UNROLLED_RDIM_MAX, as stock Inductor's does with HelionChoices
        # unregistered: two kernels, where the veto without its backend
        # check makes three. Both compiles return eager's values.
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))
        a, b = (torch.randn(16, 65536, device=DEVICE) for _ in range(2))

        def fn(a, b):
            y = torch.cat([a * 2, b * 3], 0)
            return y, y.sum(1)

        expected = fn(a, b)

        def triton_kernels():
            torch._dynamo.reset()
            with config.patch({"cuda_backend": "triton", "force_disable_caches": True}):
                result, codes = run_and_get_code(torch.compile(fn), a, b)
            self.assertEqual(result, expected, atol=1e-3, rtol=1e-3)
            return re.findall(r"def (triton_\w+)\(", "\n".join(codes))

        registered = triton_kernels()
        # Registering composes HelionChoices with
        # config.inductor_choices_class, which fbtriton sets to its
        # TLXInductorChoices: the handler this process had comes back when the
        # test ends, or later tests compile under
        # _ComposedInductorChoices([TLXInductorChoices, HelionChoices]), which
        # loops reductions that HelionChoices reads whole (for tile_r in
        # hl.tile(256): in0[tile_x, tile_q, tile_r] in place of
        # in0[tile_x, tile_q, :]).
        self.enterContext(V.set_choices_handler(V.choices))
        unregister_inductor_choices("helion")
        try:
            stock = triton_kernels()
        finally:
            register_inductor_choices("helion", HelionChoices)
        self.assertEqual(registered, stock)
        self.assertEqual(len(stock), 2)
        self.assertIn("cat", stock[0])

    @parametrize(
        "case",
        # The CE backward of a padded vocabulary, whose bf16 gradient Inductor
        # stores for its pad and transposed pad (it reads more buffers than
        # realize_reads_threshold): a vocabulary of 37 padded to 40, from
        # logits sliced out of an rdim of 40; the fp32 gradient computed as
        # [2, 6, 37] and viewed as [12, 37] before its pads; and a gradient
        # the graph returns too, which stays stored.
        ["bf16", "fp32_view", "returned"],
    )
    def test_transposed_pads(self, case):
        self.check_transposed_pads(case, "triton")

    def test_transposed_pads_decline_and_copy(self):
        # A pad and its transpose of a value six inputs make, which Inductor
        # stores for them (helion.inductor.lowering.transposed_pads):
        x = [torch.randn(16, 37, device=DEVICE) for _ in range(6)]

        def value(x):
            return x[0] + x[1] * x[2] - x[3] / (1 + x[4].abs()) + x[5]

        # a left and right pad comes back from Inductor's lowering
        # unrealized: it is stored, and the transpose copies it (a copy
        # Inductor fuses into the pad's kernel), so each input is loaded
        # once, under the pad's mask, by the kernel that computes the pad,
        # where a declined lowering loads them unmasked to store the value;
        def left(*x):
            z = value(x)
            return F.pad(z.t(), (0, 0, 1, 2)), F.pad(z, (1, 2))

        sources = self.compile(left, *x, tol=1e-5)
        self.assertEqual(sum(source.count("hl.load(in0,") for source in sources), 1)
        self.assertTrue(
            any(re.search(r"hl\.load\(in5, [^\n]*extra_mask=", s) for s in sources)
        )

        # the plain pad first in the graph, which Inductor then lowers
        # first, a right pad (a cat whose part the value is computed into):
        # the transpose copies the whole stored pad, fill included, where a
        # declined lowering copies the stored value into each pad's part;
        def plain_first(*x):
            z = value(x)
            pad = F.pad(z, (0, 3))
            return F.pad(z.t(), (0, 0, 0, 3)), pad

        sources = self.compile(plain_first, *x, tol=1e-5)
        self.assertTrue(
            any("hl.tile([40, 16])" in s and TRANSPOSED_COPY.search(s) for s in sources)
        )

        # fills of either sign: the pads keep their own;
        def signed(*x):
            z = value(x)
            return F.pad(z.t(), (0, 0, 0, 3), value=-0.0), F.pad(z, (0, 3), value=0.0)

        self.compile(signed, *x, tol=1e-5)
        for r, e in zip(self.result, signed(*x), strict=True):
            self.assertTrue(torch.equal(torch.signbit(r), torch.signbit(e)))

        # a value Inductor did not store (two reads): the group declines at
        # whichever pad Inductor lowers first and keeps that answer, so no
        # pad of it is copied (Inductor computes the cheap value in both);
        def unstored(*x):
            z = x[0] + x[1]
            pad = F.pad(z, (0, 3))
            return F.pad(z.t(), (0, 0, 0, 3)), pad

        sources = self.compile(unstored, *x, tol=1e-5)
        self.assertFalse(any(TRANSPOSED_COPY.search(source) for source in sources))

        # pads that only matmuls read, which Inductor would pad in place
        # (config.inplace_padding): the pad is lowered as a cat, so its fill
        # is no write into the stored value, and the value is computed once;
        def matmul_pads(*args):
            *x, w, h = args
            z = value(x)
            return F.pad(z, (0, 3, 0, 0)) @ w, F.pad(z.t(), (0, 0, 0, 3)) @ h

        # the pads Inductor's pad_mm adds for matmuls over a K of 2053.
        y = [torch.randn(16, 2053, device=DEVICE) for _ in range(6)]
        w, h = torch.randn(2056, 32, device=DEVICE), torch.randn(16, 32, device=DEVICE)
        counters.clear()
        sources = self.compile(matmul_pads, *y, w, h, tol=1e-2)
        self.assertEqual(counters["inductor"]["inplace_padding"], 0)
        self.assertEqual(sum("torch.abs" in source for source in sources), 1)

        # a value written in place after a reader (an index_put_ that
        # reinplacing makes) keeps its write: the pads read the stored value
        # (an index made in the graph: Helion kernels check no bounds);
        replacement = torch.full((37,), 100.0, device=DEVICE)

        def written(*args):
            *x, replacement = args
            z = value(x)
            earlier = z * 2
            index = torch.ones(1, dtype=torch.long, device=replacement.device)
            z = z.index_put((index,), replacement)
            return earlier, F.pad(z.t(), (0, 0, 0, 3)), F.pad(z, (0, 3))

        self.compile(written, *x, replacement, tol=1e-5)

        # and a functional scatter (z is read after it, so not in place),
        # whose lowering stores a copy of its input and writes into it,
        # keeps its writes too.
        def scattered(*x):
            z = value(x)
            index = torch.zeros(16, 1, dtype=torch.long, device=z.device)
            scattered = z.scatter(1, index, 100.0)
            later = z * 2
            return later, F.pad(scattered.t(), (0, 0, 0, 3)), F.pad(scattered, (0, 3))

        self.compile(scattered, *x, tol=1e-5)

    def test_outer_sum(self):
        # A sum over y with an x too large to split, which Inductor hints
        # DEFAULT: its loads read more bytes with a unit stride along x than
        # along r0_ (tiling.contiguous_reads()), so the rdim is the first dim
        # of the tile and x, of stride 1, the last (reads_strided_rdim()), not
        # in0[tile_x, :].
        x = torch.randn(64, 32768, device=DEVICE)
        (source,) = self.compile(lambda x: x.sum(0), x, tol=1e-4)
        self.assertIn("tmp0 = in0[:, tile_x]", source)
        self.assertIn("torch.sum(tmp0, -2)", source)

    @parametrize(
        "case",
        # Each a reduction over dims apart in memory whose runs the kernel
        # reads as a tile (HelionKernel.rdim_runs()): a sum over N and W of a
        # sliced bf16 [4, 48, 100] (of a [4, 48, 128]) beside its masked copy, a
        # channel mean over N, H and W of an fp16 NCHW tensor (runs of H * W),
        # an int32 amax over 5 runs of 37 (sizes that divide no block) of
        # negative values only, which a masked lane's 0 would beat, an fp32
        # amin over 5 runs of values of 1 or more, which it would undercut,
        # and an fp32 prod over the same runs, which it would zero: the
        # reshape of a permuted x, as torch.prod reduces one dim.
        ["where_sum", "mean", "amax", "amin", "prod"],
    )
    def test_reduction_runs(self, case):
        if case == "where_sum":
            x = torch.randn(4, 48, 128, device=DEVICE, dtype=torch.bfloat16)
            x = x[:, :, :100]
            mask = torch.rand(4, 48, 100, device=DEVICE) < 0.3
            s = torch.tensor(0.5, device=DEVICE, dtype=torch.bfloat16)

            def fn(x, mask, s):
                where = torch.where(mask, s, x)
                return where, where.sum([0, 2]).float()

            args, x_numel, runs, run, tol = (x, mask, s), 48, 4, 100, 1e-2
        elif case == "mean":
            args = (torch.randn(3, 40, 9, 11, device=DEVICE, dtype=torch.float16),)
            fn = lambda x: x.mean([0, 2, 3])  # noqa: E731
            x_numel, runs, run, tol = 40, 3, 99, 1e-2
        elif case == "amax":
            args = (torch.randint(-1000, -1, (5, 24, 37), device=DEVICE).int(),)
            fn = lambda x: x.amax([0, 2])  # noqa: E731
            x_numel, runs, run, tol = 24, 5, 37, 0
        elif case == "amin":
            args = (1 + torch.rand(5, 24, 37, device=DEVICE),)
            fn = lambda x: x.amin([0, 2])  # noqa: E731
            x_numel, runs, run, tol = 24, 5, 37, 0
        else:
            args = (1 + 0.01 * torch.rand(5, 24, 37, device=DEVICE),)
            fn = lambda x: x.permute(1, 0, 2).reshape(24, -1).prod(1)  # noqa: E731
            x_numel, runs, run, tol = 24, 5, 37, 1e-4
        (source,) = self.compile(fn, *args, tol=tol)
        # One block of the runs, a power of two (8 for 5 runs).
        block = 1 << (runs - 1).bit_length()
        self.assertIn(
            f"for tile_x, tile_q in hl.tile([{x_numel}, {runs}], "
            f"block_size=[None, {block}]):",
            source,
        )
        # One block of each run, then the runs' partials reduced over tile_q.
        self.assertRegex(source, r"in\d+\[tile_x, tile_q, :\]")
        reductions = re.findall(
            r"torch\.(?:a?(?:sum|max|min)|prod)\(tmp\d+, -1", source
        )
        self.assertEqual(len(reductions), 2, source)
        self.assertNotIn("//", source)
        self.assertNotIn(f"hl.tile({run})", source)

    def test_reduction_runs_with_epilogue(self):
        # x - x.mean([0, 2], keepdim=True) over runs of 700, one block of each,
        # stores each element less the runs' mean; runs of 12, which a block
        # cannot hold as a named rdim (names_rdim()), loop over tile_r in them
        # and reduce the accumulator over tile_q after the loop. Nine runs,
        # past REDUCTION_RUNS_MAX, of a plain sum, and a var_mean, whose
        # Welford partials have no combine over the runs, read the flat rdim.
        fn = lambda x: x - x.mean([0, 2], keepdim=True)  # noqa: E731
        (source,) = self.compile(fn, torch.randn(3, 16, 700, device=DEVICE), tol=1e-5)
        self.assertIn("hl.tile([16, 3], block_size=[None, 4])", source)
        self.assertRegex(source, r"out0\[tile_x, tile_q, :\] = ")
        x = torch.randn(3, 16, 12, device=DEVICE)
        (source,) = self.compile(lambda x: x.sum([0, 2]), x, tol=1e-5)
        self.assertIn("for tile_r in hl.tile(12):", source)
        self.assertIn("torch.sum(acc, -1)", source)
        x = torch.randn(9, 32, 50, device=DEVICE)
        (source,) = self.compile(lambda x: x.sum([0, 2]), x, tol=1e-4)
        self.assertNotIn("tile_q", source)
        x = torch.randn(3, 32, 700, device=DEVICE)
        fn = lambda x: torch.var_mean(x, [0, 2])  # noqa: E731
        (source,) = self.compile(fn, x, tol=1e-4)
        self.assertNotIn("tile_q", source)

    def test_reduction_runs_atomic_epilogue(self):
        # Sums over runs (tile_q) that index_put adds into an output after
        # the reduction, two of them at each place: an atomic store has no
        # tile of the runs, which are reduced dims, so each sum adds once.
        x = torch.randn(3, 16, 100, device=DEVICE)
        out = torch.zeros(8, device=DEVICE)

        def fn(x, out):
            index = torch.arange(16, device=x.device) % 8
            return out.index_put((index,), x.sum([0, 2]), accumulate=True)

        sources = self.compile(fn, x, out, tol=1e-4)
        (source,) = [source for source in sources if "tile_q" in source]
        self.assertIn("hl.atomic_add(", source)

    def test_reduction_runs_of_a_cat(self):
        # A GLU backward's cat of two [4, 32, 100] halves and its sum over N
        # and W, 51200 values that Inductor does not split: the cat's masked
        # parts beside the sum whose runs are a tile, whichever kernel takes
        # them.
        a0, a1, a2 = (
            torch.randn(4, c, 100, device=DEVICE, dtype=torch.bfloat16)
            for c in (32, 32, 64)
        )
        sources = self.compile(glu_backward_cat, a0, a1, a2, tol=2e-2)
        self.assertTrue(any("tile_q" in source for source in sources))
        # Halves of [4, 256, 1100], runs of 1100 past UNROLLED_RDIM_MAX: the
        # cat keeps its kernel, which emits its halves as segments, and the
        # kernel over the runs reads its output with no masked load
        # (masked_into_looped_split()).
        a0, a1, a2 = (
            torch.randn(4, c, 1100, device=DEVICE, dtype=torch.bfloat16)
            for c in (256, 256, 512)
        )
        cat, runs = self.compile(glu_backward_cat, a0, a1, a2, tol=2e-2)
        self.assertNotIn("tile_q", cat)
        self.assertIn("hl.tile([512, 4], block_size=[None, 4])", runs)
        self.assertNotIn("extra_mask", runs)

    def test_reduction_runs_kernels(self):
        # A sum over N and W of [4, 512, 640], 1.3M values, which Inductor
        # does not split (512 channels fill the GPU): its runs a tile, one
        # kernel (HelionChoices.reads_runs()), where layout_split() cut it into
        # a kernel per run and one over the partials. An outer reduction,
        # whose rdim is no run of memory, keeps its flat rdim in the kernels
        # of the split Inductor takes.
        x = torch.randn(4, 512, 640, device=DEVICE)
        (source,) = self.compile(lambda x: x.sum([0, 2]), x, tol=1e-3)
        self.assertIn("hl.tile([512, 4], block_size=[None, 4])", source)
        sources = self.compile(
            lambda x: x.sum([0, 2]), torch.randn(3, 32, 64, 2, device=DEVICE), tol=1e-4
        )
        self.assertFalse(any("tile_q" in source for source in sources))

    def test_reduction_runs_count_a_broadcast_value(self):
        # A value that does not vary by run (x[0] broadcast over N, which
        # shares no read with x's own sum and gets a kernel of its own) counts
        # each of the 3 copies: over_tile_r() broadcasts it over tile_q, and
        # tile_q's block of 4 masks its fourth lane.
        x = torch.randn(3, 16, 128, device=DEVICE)
        fn = lambda x: (x.sum([0, 2]), x[0].expand_as(x).sum([0, 2]))  # noqa: E731
        sources = self.compile(fn, x, tol=1e-4)
        self.assertEqual(len(sources), 2)
        self.assertTrue(all("tile_q" in source for source in sources))
        self.assertIn(".expand(tile_x, tile_q, rdim)", sources[1])

    def test_split_reduction_takes_its_producer(self):
        # A pointwise output that a split reduction sums (an activation's
        # backward and its channel sums, a copy and its sums over y) is
        # computed in the split's first kernel (reindex_onto_reduction()): the
        # pointwise node's loops follow the y (chunks), r and x the
        # first kernel reads, which then stores the output and sums it,
        #     tmp10 = tmp9.to(torch.float32)  # tmp9 = tmp8.to(torch.bfloat16)
        #     out0[tile_y, tile_r, tile_x] = tmp10.to(torch.bfloat16)
        #     acc = acc + torch.sum(tmp10, -2)
        # instead of reading it back from a pointwise kernel of its own.
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))
        cl = torch.channels_last

        def silu_backward(g, x):
            s = torch.sigmoid(x.float())
            y = (g.float() * s * (1 + x.float() * (1 - s))).to(g.dtype)
            return y, y.sum([0, 2, 3]).float()

        def y_sum(g, x):
            y = g * torch.sigmoid(x)
            y = y.view(-1, y.size(-1))
            return y, y.sum(0)

        def copy_y_sum(x):
            y = x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1) * x.size(3))
            return y, y.sum(0, dtype=torch.float32)

        def scale_shift(x, w, b):
            y = (x.float() * w + b).to(x.dtype)
            return y, y.sum([0, 2, 3], dtype=torch.float32)

        f32 = torch.float32
        cases = [
            # channels-last bf16: the split's r runs over images and pixels, its
            # x over the 32 channels
            (
                silu_backward,
                randn(8, 32, 28, 28).to(memory_format=cl),
                randn(8, 32, 28, 28).to(memory_format=cl),
            ),
            # fp32 [64, 96, 120] viewed as [6144, 120]: an x extent of 120,
            # which no block divides
            (y_sum, randn(64, 96, 120, dtype=f32), randn(64, 96, 120, dtype=f32)),
            # a copy of heads into a new layout, x[b, h, s, d] -> y[b * s,
            # h * d], contiguous along d on both sides (not a transposing one,
            # transposes_onto())
            (copy_y_sum, randn(16, 12, 128, 64)),
            # a sliced (non-contiguous) channels-last input with 33 pixels along
            # W, and per-channel fp32 operands broadcast over N, H, W
            (
                scale_shift,
                randn(16, 48, 33, 66).to(memory_format=cl)[..., ::2],
                randn(1, 48, 1, 1, dtype=f32),
                randn(1, 48, 1, 1, dtype=f32),
            ),
        ]
        for fn, *args in cases:
            # The reference in bf16: with fp32 inputs .to(g.dtype) would not
            # round.
            first, *rest = self.compile(fn, *args, expected=fn(*args), tol=2e-2)
            self.assertTrue(rest, fn.__name__)
            self.assertRegex(first, r"out0\[[^\]]*tile_r[^\]]*\] = ")
            self.assertIn("acc = acc + torch.sum(", first)

    def test_split_reduction_sums_its_producer_unrounded(self):
        # The split's first kernel sums the producer's fp32 value, which it
        # stores rounded to bf16, as Inductor keeps the value of any producer
        # fused with its consumer (config.emulate_precision_casts is off) and
        # as the float64 reference computes it: y = x + 0.001 of equal numbers
        # of bf16 1 and -1 rounds to y = x, whose channel sums eager reads as
        # 0, while every pair adds 0.002 unrounded (6.272 per channel).
        # compile() checks the outputs against fp32 eager, which does not
        # round y either.
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))

        def fn(x):
            y = x + 0.001
            return y, y.sum([0, 2, 3], dtype=torch.float32)

        x = torch.ones(8, 32, 28, 28, dtype=torch.bfloat16, device=DEVICE)
        x[1::2] = -1
        # tol: the sums of 6272 terms of magnitude 1 run in another order than
        # eager's; a rounded sum (0) would be off by 6.27.
        first, *rest = self.compile(
            fn, x.to(memory_format=torch.channels_last), tol=1e-2
        )
        self.assertTrue(rest)
        self.assertIn("acc = acc + torch.sum(", first)

    def test_split_reduction_keeps_unaligned_producer(self):
        # A sum over every other W of a returned output, which the split
        # reads two elements apart: no reindex of the output's loops makes
        # them the split's, and the pointwise node keeps its kernel.
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))
        f32 = torch.float32
        a = randn(32, 40, 28, 56, dtype=f32).to(memory_format=torch.channels_last)
        b = randn(32, 40, 28, 56, dtype=f32).to(memory_format=torch.channels_last)

        def fn(a, b):
            y = a + b
            return y, y[..., ::2].sum([0, 2, 3])

        first, second, _ = self.compile(fn, a, b, tol=1e-3)
        self.assertNotIn("acc", first)
        self.assertIn("acc = acc + torch.sum(", second)

    def test_reduction_in_memory_order(self):
        # A sum over N, H and W of the returned sum of a channels-last tensor
        # whose H and W are swapped in memory and another one, reduced over N,
        # W and H (reduce_in_memory_order()): the split's first kernel reads
        # the output as tiles, not by // and % of (n, h, w), and
        # computes, stores and sums it,
        #     tmp0 = in0[tile_y, tile_r, tile_x].to(torch.float32)
        #     out0[tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
        #     acc = acc + torch.sum(tmp2, -2)
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))

        def fn(a, b):
            y = a + b
            return y, y.sum([0, 2, 3]).float()

        cl = torch.channels_last
        # [64, 48, 14, 14]: a stored as [N, W, H, C], b as [N, H, W, C]
        a = randn(64, 14, 14, 48).permute(0, 3, 2, 1)
        b = randn(64, 48, 14, 14).to(memory_format=cl)
        first, second = self.compile(fn, a, b, tol=2e-2)
        self.assertIn("in0[tile_y, tile_r, tile_x]", first)
        self.assertRegex(first, r"out0\[tile_y, tile_r, tile_x\] = ")
        self.assertIn("acc = acc + torch.sum(", first)
        self.assertIn("torch.sum(tmp0, -2)", second)

    def test_unsplit_reduction_keeps_its_producer(self):
        # A sum over y that Inductor does not split (an x of 16384 over a y
        # of 256) reduces all of y in one kernel, which loads tile_x's whole
        # slice (in0[:, tile_x]): the GELU backward that writes the summed output
        # keeps its kernel with Triton (Backend.loads_slices_fast()),
        # as in better-benchmark's sum_139a3020e8bf, also when another
        # reduction reads the sums over y (the sum of their squares, which
        # no split's later stage is), and when that reduction is lowered from
        # an op the sums over y are lowered from too (t, inlined into both).
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))

        def gelu_backward(g, x):
            n = g.size(1)
            xf = x.view(16, -1, n).float()
            cdf = 0.5 * (1 + torch.erf(xf * 0.7071067811865476))
            pdf = torch.exp(-0.5 * xf * xf) * 0.3989422804014327
            y = (g.view(16, -1, n).float() * (cdf + xf * pdf)).to(g.dtype)
            return y.view(-1, n)

        def y_sums(g, x):
            y = gelu_backward(g, x)
            return y, y.t(), y.sum(0, dtype=torch.float32)

        def squared_y_sums(g, x):
            y = gelu_backward(g, x)
            return y, y.sum(0, dtype=torch.float32).pow(2).sum()

        def shared_origin_sums(g, x):
            y = gelu_backward(g, x)
            t = y * 2.0
            return y, (t * t.sum(0)).sum()

        # fp32: GELU's erf and exp may round a bf16 y one step off eager's.
        f32 = torch.float32
        for fn in (y_sums, squared_y_sums, shared_origin_sums):
            first, second, *_ = self.compile(
                fn,
                randn(256, 16384, dtype=f32),
                randn(256, 16384, dtype=f32),
                tol=1e-3,
            )
            self.assertNotIn("torch.sum(", first, fn.__name__)
            self.assertIn("in0[:, tile_x]", second, fn.__name__)

    def test_split_reduction_keeps_masked_producer(self):
        # A pointwise node that loads under a mask, a pad's source here (a
        # cat's inputs alike), keeps its kernel: reindexed onto the split, its
        # masked loads would run one element at a time.
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))
        cl = torch.channels_last

        def fn(x, g):
            y = g * torch.nn.functional.pad(x, (0, 0, 1, 1))
            return y, y.sum([0, 2, 3], dtype=torch.float32)

        # fp32: a bf16 y is summed unrounded by Inductor and rounded by eager.
        f32 = torch.float32
        x = randn(32, 64, 54, 56, dtype=f32).to(memory_format=cl)
        g = randn(32, 64, 56, 56, dtype=f32).to(memory_format=cl)
        first, second, _ = self.compile(fn, x, g, tol=1e-3)
        self.assertNotIn("acc", first)
        self.assertIn("acc = acc + torch.sum(", second)

    def test_split_reduction_keeps_transposing_producer(self):
        # A copy that transposes, x[b, c, s] -> y[b * s, c] with x contiguous
        # along s and y along c, keeps its pointwise kernel (transposes_onto()):
        # reindexed onto the split, it would read x 512 elements apart along
        # the c the split's first kernel walks contiguously.
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))

        def fn(x):
            y = x.permute(0, 2, 1).contiguous().view(-1, x.size(1))
            return y, y.sum(0, dtype=torch.float32)

        first, second, _ = self.compile(fn, randn(32, 384, 512), tol=2e-2)
        self.assertNotIn("acc", first)
        self.assertIn("acc = acc + torch.sum(", second)

    def test_split_reduction_fused_producer(self):
        # A pointwise node that reads another pointwise node's output keeps
        # its loops until the two fuse, and the fused node is reindexed onto
        # the split whole: a = x * w (returned) and y = silu(a) become one
        # kernel with the split's first kernel, which stores both and sums y
        # (two kernels), rather than y alone reindexed and a's kernel apart.
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))
        cl = torch.channels_last
        f32 = torch.float32

        def scaled_silu(x, w):
            a = x * w
            y = a * torch.sigmoid(a)
            return a, y, y.sum([0, 2, 3])

        x = randn(8, 32, 28, 28, dtype=f32).to(memory_format=cl)
        w = randn(1, 32, 1, 1, dtype=f32)
        first, second = self.compile(scaled_silu, x, w, tol=1e-3)
        self.assertEqual(len(re.findall(r"out\d\[[^\]]*tile_r[^\]]*\] = ", first)), 2)
        self.assertIn("acc = acc + torch.sum(", first)

        # A fused node one of whose nodes transposes keeps its kernel, though
        # that node does not access the buffer the split reads: t = x
        # transposed (returned) and y = 2 * t fuse, and the split's first
        # kernel would read x 512 elements apart (transposes_onto()).
        def transposed_double(x):
            t = x.permute(0, 2, 1).contiguous()
            y = (t * 2).view(-1, x.size(1))
            return t, y, y.sum(0)

        first, second, _ = self.compile(
            transposed_double, randn(32, 384, 512, dtype=f32), tol=1e-3
        )
        self.assertNotIn("acc", first)
        self.assertIn("acc = acc + torch.sum(", second)

    def test_split_reduction_unfused_producer_keeps_its_loops(self):
        # y, which the split's first kernel of y.sum([0, 2, 3]) could take
        # (reindex_onto_reduction()), stays apart when that kernel fuses with
        # y.sum(1) as a mix-order pair instead: y's own kernel walks its flat
        # loop, not the split's r innermost (restore_unfused_reindex()).
        # The loops the reindex took are held by name and dropped when y's
        # kernel is emitted: no entry outlives the compile.
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))
        cl = torch.channels_last
        f32 = torch.float32
        g = randn(32, 64, 56, 56, dtype=f32).to(memory_format=cl)
        x = randn(32, 64, 56, 56, dtype=f32).to(memory_format=cl)

        def fn(g, x):
            y = g * torch.sigmoid(x)
            return y, y.sum([0, 2, 3]), y.sum(1)

        seen = []
        restore = choices_module.restore_unfused_reindex

        def counting_restore(node):
            seen.extend(sn for sn in node.get_nodes() if sn in _UNFUSED_REINDEX)
            restore(node)

        with patch.object(
            scheduling_module, "restore_unfused_reindex", counting_restore
        ):
            first, *_ = self.compile(fn, g, x, tol=1e-3)
        self.assertRegex(first, r"for tile_x in hl\.tile\(\d+\):")
        self.assertNotIn("acc", first)
        self.assertTrue(seen)
        seen.clear()
        torch._dynamo.reset()
        gc.collect()
        self.assertEqual(len(_UNFUSED_REINDEX), 0)

    def test_mix_order_pair_keeps_a_producer_of_its_contiguous_node(self):
        # y = x * w fused into y.sum(1), the contiguous reduction: its
        # producer runs before the pair's reductions, and the pair with
        # (x * g).sum(0) forms as without the reindex (one mix-order kernel,
        # its partials in a workspace).
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))
        f32 = torch.float32
        x, g = (randn(8192, 640, dtype=f32) for _ in range(2))
        w = randn(640, dtype=f32)

        def fn(x, w, g):
            y = x * w
            return y, y.sum(1), (x * g).sum(0)

        # Pin blocks [1, 8], for the reason test_mix_order_reduction gives.
        with pin_blocks(8):
            sources = self.compile(fn, x, w, g, tol=1e-3)
        self.assertTrue(any("ws[" in source for source in sources))

    def test_split_reduction_producer_beside_mix_order(self):
        # y = silu(a) reindexed into the split's first kernel of its channel
        # sums, beside a.sum(1): the fused node holds y, a producer of its
        # reduction, and pairs with no mix-order kernel, which would emit y
        # after the kernel that reads it (holds_reduction_prologue()).
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))
        cl = torch.channels_last
        f32 = torch.float32
        x = randn(32, 64, 56, 56, dtype=f32).to(memory_format=cl)
        w = randn(1, 64, 1, 1, dtype=f32)

        def fn(x, w):
            a = x * w
            t = a.sum(1)
            y = a * torch.sigmoid(a)
            return t, y, y.sum([0, 2, 3])

        self.compile(fn, x, w, tol=1e-3)

    def test_split_reduction_takes_its_producer_without_loop_ordering(self):
        # With config.loop_ordering_after_fusion off (fbcode's default), the
        # reindexed producer's dependencies are normalized as the split's
        # are, and the SiLU backward still fuses into the first kernel.
        self.enterContext(
            config.patch(
                {
                    "triton.mix_order_reduction": True,
                    "loop_ordering_after_fusion": False,
                }
            )
        )
        cl = torch.channels_last
        f32 = torch.float32

        def silu_backward(g, x):
            s = torch.sigmoid(x)
            y = g * s * (1 + x * (1 - s))
            return y, y.sum([0, 2, 3])

        g = randn(8, 32, 28, 28, dtype=f32).to(memory_format=cl)
        x = randn(8, 32, 28, 28, dtype=f32).to(memory_format=cl)
        first, *rest = self.compile(silu_backward, g, x, tol=1e-3)
        self.assertTrue(rest)
        self.assertRegex(first, r"out0\[[^\]]*tile_r[^\]]*\] = ")
        self.assertIn("acc = acc + torch.sum(", first)

    @skipIfRefEager("reference mode sequences nothing: it searches no config")
    def test_kernels_tuned_in_sequence(self):
        # The two kernels of a split sum over y: the second one's first call
        # is timed behind the first's (helion.inductor.kernel_sequence),
        #     helion_fused_sum_1 = PyCodeCache.load(helion_fused_sum_1_source, "<key>").kernel
        #     helion_fused_sum_1 = helion_in_sequence(
        #         helion_fused_sum_1, globals(), "helion_fused_sum_1", after="helion_fused_sum_0"
        #     )
        preludes = []
        timed_behind = kernel_sequence.timed_behind
        self.enterContext(
            patch.object(
                kernel_sequence,
                "timed_behind",
                lambda prelude: preludes.append(prelude) or timed_behind(prelude),
            )
        )
        # The sequence on Triton, whose searches read CUDA events and so tune
        # alone (times_short_kernels, which test_inductor_kernel_sequence.py
        # checks): taken as if they read the trace, as CuTe's do.
        self.enterContext(
            patch.object(kernel_sequence, "times_short_kernels", lambda bound: True)
        )
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))
        x = torch.randn(100000, 96, device=DEVICE)
        self.assertEqual(len(self.compile(lambda x: x.sum(0), x, tol=1e-3)), 2)
        # The second kernel names the first, whose call is just before its
        # (helion.inductor.codegen.sequence); the first names none.
        definitions = re.findall(
            r'(\w+) = helion_in_sequence\(\1, globals\(\), "\1", after=([^)]*)\)',
            self.code,
        )
        self.assertEqual(len(definitions), 2)
        (first, first_after), (second, second_after) = definitions
        self.assertEqual((first_after, second_after), ("None", repr(first)))
        # The second loads a module of its own, under the first's source.
        self.assertIn(f"{first} = PyCodeCache.load({first}_source).kernel", self.code)
        self.assertRegex(
            self.code,
            rf"{second} = PyCodeCache.load\({second}_source, '[0-9a-f]{{16}}'\).kernel",
        )
        self.assertEqual([prelude is None for prelude in preludes], [True, False])
        self.assertEqual(len(preludes[1].steps), 1)
        # Off, the kernels are called as they are loaded.
        with helion_config.patch(tune_in_sequence=False):
            torch._dynamo.reset()
            self.compile(lambda x: x.sum(0), x, tol=1e-3)
        self.assertNotIn("helion_in_sequence", self.code)

    def test_consecutive_same_kernel_marked_followed(self):
        # Back-to-back calls of the same kernel (e.g. unbind + pad over 3
        # slices) mark the kernel definition ``followed=True`` so its autotune
        # search considers releasing dependents for the next launch.
        def unbind_pad(x):
            a, b, c = x.unbind(1)
            return (
                torch.nn.functional.pad(a, (0, 4)),
                torch.nn.functional.pad(b, (0, 4)),
                torch.nn.functional.pad(c, (0, 4)),
            )

        x = torch.randn(8, 3, 16, 12, device=DEVICE, dtype=torch.bfloat16)
        self.compile(unbind_pad, x)
        self.assertIn("followed=True)", self.code)

    def test_gather_atomic_add(self):
        # Indirect atomic_add into a 2-D buffer uses gather_subscript() to
        # keep the trailing tile axis structured for vectorization (covering
        # both aligned and partial tile extents).
        def scatter(idx, grad):
            out = torch.zeros(32, grad.size(1), device=DEVICE, dtype=torch.float32)
            return out.index_put((idx,), grad, accumulate=True)

        for n, width in ((128, 64), (129, 65)):
            idx = torch.randint(0, 32, (n,), device=DEVICE, dtype=torch.int64)
            grad = torch.randn(n, width, device=DEVICE, dtype=torch.float32)
            with config.patch(assert_indirect_indexing=False):
                self.compile(scatter, idx, grad, tol=1e-4)
            self.assertRegex(self.code, r"hl\.atomic_add\(out0, \[tmp\d+, tile_x\],")

    @skipIfRefEager("reference mode searches no config")
    def test_tuner_process(self):
        # A kernel that searches names the tuner process's autotuner_fn
        # (helion.inductor.tuner), whose search gets the kernel's arguments
        # and the call it is timed behind through a file. The tuner process's
        # side runs here, with a stand-in for its search that returns the
        # default config, and fails behind a kernel call: the second kernel,
        # whose search runs behind the first kernel's call, is then tuned
        # alone (kernel_sequence), as when its search fails in this process.
        searches = []
        seeds = []
        followed = []
        # The tuner process's side loads each kernel's module again, as the
        # tuner process does (not the module the graph runs), and keeps it
        # for the next search of that kernel (the second kernel's two).
        modules = {}
        own_settings = {}

        def load_by_key_path(key, path):
            if path not in modules:
                spec = importlib.util.spec_from_file_location(f"_tuner_{key}", path)
                modules[path] = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(modules[path])
                own_settings[path] = modules[path].kernel.settings
            return modules[path]

        def stand_in(bound_kernel, args, **kwargs):
            seeds.append(bound_kernel.settings.autotune_random_seed)
            followed.append(is_followed_in_sequence())
            # A binding made for this search, on the tuner side's kernel: its
            # code is generated with this search's settings.
            self.assertIn(
                bound_kernel.kernel, [module.kernel for module in modules.values()]
            )
            self.assertIs(bound_kernel.env.settings, bound_kernel.kernel.settings)
            # (the tuner process unloads the prelude's functions after the
            # search, which leaves the prelude no fingerprint)
            prelude = active_prelude()
            searches.append(
                None if prelude is None else (len(prelude.steps), prelude.fingerprint())
            )
            if prelude is not None:
                raise PreludeSearchFailed
            config = bound_kernel.config_spec.default_config()
            return SimpleNamespace(autotune=lambda skip_cache: config)

        # The search runs with the parent's settings, here a seed of its own.
        settings_data = tuner._settings_data
        self.enterContext(
            patch.object(
                tuner,
                "_settings_data",
                lambda settings: {
                    **settings_data(settings),
                    "autotune_random_seed": 12345,
                },
            )
        )

        def request(process, request, name):
            with (
                patch.object(tuner, "_in_tuner", True),
                patch.object(tuner, "default_autotuner_fn", stand_in),
                patch.object(tuner.PyCodeCache, "load_by_key_path", load_by_key_path),
                # The tuner process does not see this process's mark of a
                # kernel that another runs right behind: the request has it.
                followed_in_sequence(False),
            ):
                return tuner._reply(pickle.loads(request))

        preludes = []
        timed_behind = kernel_sequence.timed_behind
        self.enterContext(
            patch.object(
                kernel_sequence,
                "timed_behind",
                lambda prelude: preludes.append(prelude) or timed_behind(prelude),
            )
        )
        self.enterContext(patch.object(tuner._TunerProcess, "_request", request))
        # (no autotune cache entry answers in its place)
        self.enterContext(patch.dict(os.environ, {"HELION_SKIP_CACHE": "1"}))
        # Triton's searches read CUDA events and tune alone
        # (test_kernels_tuned_in_sequence): taken as CuTe's, which read the trace.
        self.enterContext(
            patch.object(kernel_sequence, "times_short_kernels", lambda bound: True)
        )
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))
        # (on even where tune_in_subprocess defaults to off: _request is
        # patched, so the tuner process's side runs in this process, and no
        # tuner process starts)
        self.enterContext(
            helion_config.patch(autotune_effort="quick", tune_in_subprocess=True)
        )
        x = torch.randn(100000, 96, device=DEVICE)
        for source in self.compile(lambda x: x.sum(0), x, tol=1e-3):
            self.assertIn("import helion.inductor.tuner\n", source)
            self.assertIn("autotuner_fn=helion.inductor.tuner.autotuner_fn)", source)
        # The first kernel searched alone; the second behind the first's call,
        # whose fingerprint, which keys the winner in the autotune cache, the
        # tuner process's prelude has as this process's has it; then alone.
        first, behind, alone = searches
        self.assertIsNone(first)
        self.assertIsNotNone(preludes[1].fingerprint())
        self.assertEqual(behind, (1, preludes[1].fingerprint()))
        self.assertIsNone(alone)
        self.assertEqual(seeds, [12345] * 3)
        # The first kernel's search knows that the second runs right behind
        # it (followed_in_sequence, which the final verification of
        # LFBOTreeSearch reads: on CuTe such a kernel keeps that search at
        # this effort, where the default is HeuristicSearch otherwise, in
        # this process and in the tuner process alike); the second's two do
        # not.
        self.assertEqual(followed, [True, False, False])
        # The tuner side's kernels hold their own settings again, and no
        # binding of a search's.
        self.assertEqual(len(modules), 2)
        for path, module in modules.items():
            self.assertIs(module.kernel.settings, own_settings[path])
            self.assertEqual(module.kernel._bound_kernels, {})

    @skipIfRefEager("reference mode searches no config")
    def test_tuner_process_module_global(self):
        # A kernel that reads a global of its module, whose generated code
        # imports the module by name: the tuner process's side, run here on
        # a PyCodeCache of its own, loads the module again under that name.
        module = PyCodeCache.load(
            "import torch, helion, helion.inductor.tuner, helion.language as hl\n"
            "SCALE = 2.0\n"
            "@helion.kernel(static_shapes=True, autotune_effort='quick',\n"
            "               autotuner_fn=helion.inductor.tuner.autotuner_fn)\n"
            "def kernel(x: torch.Tensor) -> torch.Tensor:\n"
            "    out = torch.empty_like(x)\n"
            "    for tile in hl.tile(x.size(0)):\n"
            "        out[tile] = x[tile] * SCALE\n"
            "    return out\n"
        )

        def stand_in(bound_kernel, args, **kwargs):
            self.assertIsNot(bound_kernel.kernel, module.kernel)
            config = bound_kernel.config_spec.default_config()
            code = bound_kernel.to_triton_code(config)
            self.assertRegex(code, r" as _source_module(,|\n)")
            bound_kernel.compile_config(config)
            return SimpleNamespace(autotune=lambda skip_cache: config)

        def request(process, request, name):
            try:
                with (
                    patch.object(tuner, "_in_tuner", True),
                    patch.object(tuner, "default_autotuner_fn", stand_in),
                    patch.object(PyCodeCache, "modules_no_attr", {}),
                ):
                    return tuner._reply(pickle.loads(request))
            finally:
                sys.modules[module.__name__] = module

        self.enterContext(patch.object(tuner._TunerProcess, "_request", request))
        self.enterContext(patch.dict(os.environ, {"HELION_SKIP_CACHE": "1"}))
        x = torch.randn(1000, device=DEVICE)
        torch.testing.assert_close(module.kernel(x), x * 2.0)

    @skipIfRefEager("reference mode searches no config")
    def test_tuner_process_declined(self):
        # A kernel whose config space or autotune cache key differs in the
        # tuner process (a space built for another current GPU, a key part the
        # tuner process derives otherwise), or whose kernel there cannot take
        # this process's settings, is searched in this process instead. The
        # tuner process's side runs here; the search here is a stand-in.
        searched_here = []

        def search_here(cache, *, skip_cache=False):
            searched_here.append(cache.kernel.kernel.name)
            return cache.kernel.config_spec.default_config()

        def request(process, request, name):
            with patch.object(tuner, "_in_tuner", True):
                return tuner._reply(pickle.loads(request))

        def differs(_):
            return "tuner" if tuner._in_tuner else "parent"

        # (a kernel bound to a structural policy that the parent's CuTe
        # structural settings contradict)
        bind = Kernel.bind

        def refusing_bind(kernel, args):
            if tuner._in_tuner:
                raise StructuralPolicyError("Kernel settings: another policy")
            return bind(kernel, args)

        self.enterContext(patch.object(tuner._TunerProcess, "_request", request))
        self.enterContext(patch.object(AutotuneCacheBase, "autotune", search_here))
        self.enterContext(patch.dict(os.environ, {"HELION_SKIP_CACHE": "1"}))
        # (on even where tune_in_subprocess defaults to off: _request is
        # patched, so the tuner process's side runs in this process, and no
        # tuner process starts)
        self.enterContext(
            helion_config.patch(autotune_effort="quick", tune_in_subprocess=True)
        )
        x = torch.randn(64, 128, device=DEVICE)
        for patcher, fn, reason in (
            (
                patch.object(tuner, "_config_space", differs),
                lambda x: x * 2,
                "its config space in the tuner process differs",
            ),
            (
                patch.object(tuner, "_cache_key", differs),
                lambda x: x + 3,
                "its autotune cache key in the tuner process differs",
            ),
            (
                patch.object(Kernel, "bind", refusing_bind),
                lambda x: x - 1,
                "its kernel in the tuner process cannot take the settings",
            ),
        ):
            with (
                patcher,
                self.assertLogs("helion.inductor.tuner", "WARNING") as logs,
            ):
                self.compile(fn, x)
            self.assertIn(reason, logs.output[0])
        self.assertEqual(searched_here, ["kernel"] * 3)

    def test_split_reduction_chunks(self):
        # Inductor cuts x.sum(0), an rdim of 100000, into chunks by a
        # factor of the GPU (782 chunks of 128 on a B200 or an H100), the last
        # past the end of the rdim, which masks every load of the first
        # kernel; HelionChoices.reduction_split_factor() picks a divisor of
        # the rdim near it (800 chunks of 125 there), whose loads are tiles of
        # a view of x, with x's contiguous dim last (an outer reduction).
        x = torch.randn(100000, 96, device=DEVICE)
        # Inductor marks the split (_split_size) only with mix_order_reduction
        # on, its default outside fbcode.
        self.enterContext(config.patch({"triton.mix_order_reduction": True}))
        # The sums of 100000 values, in chunks, differ from eager's by 1e-4.
        first, _ = self.compile(lambda x: x.sum(0), x, tol=1e-3)
        chunks = re.search(r"for tile_y, tile_x in hl\.tile\(\[(\d+), 96\]\):", first)
        chunk = re.search(r"for tile_r in hl\.tile\((\d+)\):", first)
        assert chunks is not None and chunk is not None, first
        self.assertEqual(int(chunks.group(1)) * int(chunk.group(1)), 100000)
        self.assertNotIn("extra_mask", first)
        self.assertIn("tmp0 = in0[tile_y, tile_r, tile_x]", first)

    def test_welford_layer_norm(self):
        # bf16 with its affine epilogue, in one kernel.
        x, w, b = (
            torch.randn(*shape, device=DEVICE, dtype=torch.bfloat16)
            for shape in ((64, 1000), (1000,), (1000,))
        )
        expected = torch.nn.functional.layer_norm(
            x.float(), (1000,), w.float(), b.float()
        ).bfloat16()
        fn = lambda x: torch.nn.functional.layer_norm(x, (1000,), w, b)  # noqa: E731
        self.assertEqual(len(self.compile(fn, x, expected=expected, tol=2e-2)), 1)

    @parametrize(
        "case",
        [
            subtest(
                "rows",
                decorators=[
                    skipIfRefEager(
                        "ref mode runs each hl.tile as one block over its whole "
                        "range, not the pinned blocks of 64: the block scale is "
                        "1 / 963, not 1 / 64, so row 3's mean of 2e19 rounds "
                        "and its deviations give the variance 4.8e24, not 0"
                    )
                ],
            ),
            "split",
            "split_empty",
        ],
    )
    @looped
    def test_welford_extremes(self, case):
        # Blocks of tile_r pinned to 64, or 1 for split_empty (by default one
        # block covers a row). rows, R = 963, whose last block has 3 lanes:
        # rows 1 and 2, of inf, get the mean inf, as from Triton's persistent
        # reductions (eager gives nan), since the delta of two equal means is
        # 0, where inf - inf is nan. Row 3, of 2e19, gets the variance 0, as on
        # its first block acc_weight is 0 and delta 2e19, whose square is inf in
        # float32. Rdim 4, of 100553424 (c): the last block's sum of 3c rounds,
        # so its mean, sum(x) / 3 as Inductor's persistent reductions take it,
        # is 100553432, and its deviations of 8 give the variance (3 * 64 + 64 *
        # 960 * 3 / 963) / 962, where eager gives 0. Rdim 5, of 1e38 and 0 in
        # turn, gets the mean 5e37: its deviations of 5e37 are scaled before
        # they are summed. split: test_welford_cases' masked split, whose first
        # kernel has partials of weight 0 and mean 0 past the end of R: rdims of
        # 2e19, whose squared deviation from that 0 is inf, get the variance 0,
        # and so does rdim 0, of -134217720, whose chunks' equal means the
        # combine keeps (their max equals their min), where their weighted sum
        # rounds and gives the variance 64.9.
        # split_empty: the same split, whose last block of the last chunk holds
        # only a partial of weight 0, whose mean would be 0 / 0, and whose 0
        # would make the mean of rdim 1, of inf, nan in the merge.
        rows = case == "rows"
        if rows:
            x = torch.randn(6, 963, device=DEVICE)
            x[1], x[2, 480:] = float("inf"), float("inf")
            x[3], x[4], x[5] = 2e19, 100553424.0, 0.0
            x[5, ::2] = 1e38
        elif case == "split":
            x = torch.randn(8, 65537, device=DEVICE) * 3 + 100
            x[0], x[4:] = -134217720.0, 2e19
        else:
            x = torch.randn(8, 65537, device=DEVICE)
            x[1] = float("inf")
        var, mean = torch.var_mean(x, -1)
        if rows:
            mean[1:3] = float("inf")
            var[4] = (3 * 64 + 64 * 960 * 3 / 963) / 962
        elif case == "split_empty":
            mean[1] = float("inf")
        with pin_blocks(1 if case == "split_empty" else 64):
            fn = lambda x: torch.var_mean(x, -1)  # noqa: E731
            sources = self.compile(fn, x, expected=(var, mean))
        self.assertEqual(len(sources), 1 if rows else 2)

    def test_cast_round_trip(self):
        # A bool widened to int64 and cast back is the bool (exact_cast()):
        # torch.any reads the comparison, where each lane would widen to int64
        # and back.
        x = torch.randn(64, 300, device=DEVICE)
        (source,) = self.compile(lambda x: (x > 0).long().bool().any(-1), x)
        self.assertNotIn(".to(torch.bool)", source)
        # float8_e8m0fnu has no 0: False casts to 2**-127 and back to True. A
        # bf16 value widened to float32 is not folded back: under compute
        # types its cast to bf16 is the float32 value itself.
        self.assertFalse(exact_cast(torch.bool, torch.float8_e8m0fnu))
        self.assertTrue(exact_cast(torch.bool, torch.float8_e4m3fn))
        self.assertTrue(exact_cast(torch.int16, torch.float32))
        self.assertFalse(exact_cast(torch.int32, torch.float32))
        self.assertFalse(exact_cast(torch.bfloat16, torch.float32))

    def test_mean_beside_var(self):
        # torch.mean(x, -1) beside torch.var(x, -1) in one block: the kernel
        # sums x first, torch.sum(tmp0, -1), and the Welford block takes that
        # block sum: two block sums, the other m2's. A loop over tile_r keeps
        # the sum's own, in either order: three (a loop's sums accumulate in
        # acc lines, which the CSE does not hold). Rdim 0, of 1e37, whose sum
        # overflows: its mean is inf, as in eager, and so is its variance
        # where the Welford block takes the graph's sum, as from Inductor's
        # persistent reductions (eager gives 0).
        x = torch.randn(64, 1024, device=DEVICE)
        x[0] = 1e37
        mean_var = lambda x: (x.mean(-1), x.var(-1))  # noqa: E731
        mean, var = mean_var(x)
        var[0] = float("inf")
        (source,) = self.compile(mean_var, x, expected=(mean, var), tol=1e-4)
        self.assertIn("torch.sum(tmp0, -1)", source)
        self.assertEqual(source.count("torch.sum("), 2)
        x[0] = 1.0
        for fn in (mean_var, lambda x: (x.var(-1), x.mean(-1))):
            with looped:
                (source,) = self.compile(fn, x, tol=1e-4)
            self.assertEqual(source.count("torch.sum("), 3)

    def test_welford_share(self):
        # An rdim of 41 values of 3.0 in a block of 64: the merge's share, the
        # block's weight over the accumulated weight, divides a 0-d tensor of
        # the weight, 41 / 41 = 1, where Tensor.__rtruediv__ of the number
        # would take 1 / 41 * 41 = 0.99999994, and the mean 2.9999998:
        #     tmp7 = hl.full([], tmp3, dtype=torch.float32)
        #     tmp19 = tmp7 / tmp14
        # rather than tmp19 = tmp3 / tmp14. The block's mean, sum(x * s) /
        # (weight * s), is a float32 division, which the backend need not
        # round exactly (2 ulp without fast_math), so the values are checked to
        # 5e-7, absolute and relative (about 8 ulp of 3.0), and the share, the
        # fix, by the code.
        x = torch.full((8, 41), 3.0, device=DEVICE)
        with pin_blocks(64), looped, config.patch(split_reductions=False):
            (source,) = self.compile(lambda x: torch.var_mean(x, -1), x, tol=5e-7)
        weight = re.search(
            r"(tmp\d+) = hl\.full\(\[\], tmp\d+, dtype=torch\.float32\)", source
        )
        self.assertIsNotNone(weight)
        self.assertRegex(source, rf"= {weight[1]} / tmp\d+\n")
        # In float64 the weight and the scale are 0-d tensors of
        # hl.full([], 1.0, dtype=torch.float64), not numbers to wrap again in
        # hl.full([], tmp3, dtype=torch.float64).
        with pin_blocks(64), looped, config.patch(split_reductions=False):
            (source,) = self.compile(lambda x: torch.var_mean(x, -1), x.double())
        self.assertNotRegex(source, r"hl\.full\(\[\], tmp")

    @skipIfRefEager(
        "ref mode runs each hl.tile as one block over its whole range, so the "
        "block scale is 1 / 65536, not the pinned 1 / 64, and x * s is "
        "subnormal: the mean 4.4e-5 off"
    )
    def test_welford_small_values(self):
        # A loop over blocks of 64 of rdims of 65536 values of 1.0005e-36: each
        # block is scaled by 1 / 64, its size, so x * s stays normal, where
        # 1 / 65536, R's, would make it subnormal (1.5e-41), which keeps some
        # 13 bits (the mean 4.4e-5 off) or flushes to 0.
        x = torch.full((8, 65536), 1.0005e-36, device=DEVICE)
        with pin_blocks(64), looped, config.patch(split_reductions=False):
            var, mean = self.torch_compile(torch.var_mean, fullgraph=True)(x, -1)
        torch.testing.assert_close(mean, x.mean(-1), rtol=1e-5, atol=0)

    @parametrize("case", ["persistent", "looped"])
    def test_welford_large_mean(self, case):
        # Rdims whose squared deviations overflow float32, as eager's float32
        # Welford does: [2**87] * 15 + [2**87 + 2**64], whose mean rounds to
        # 2**87, so that its deviation of 2**64 squared is inf (its m2, 3.19e38,
        # would fit), and 1e38 * rand(16), 1e37 in a persistent rdim, whose mean
        # is the unscaled sum(x) / 16 (HelionKernel.welford()), inf where the
        # sum overflows. Their variance is inf, not nan, and their mean finite.
        # looped: blocks of 8.
        x = torch.full((4, 16), 2.0**87, device=DEVICE)
        x[:2, -1] = 2.0**87 + 2.0**64
        scale = 1e37 if case == "persistent" else 1e38
        x[2:] = scale * torch.rand(2, 16, device=DEVICE)
        fn = lambda x: torch.var_mean(x, -1)  # noqa: E731
        if case == "persistent":
            self.compile(fn, x)
        else:
            with pin_blocks(8), looped:
                self.compile(fn, x)

    def test_masked_view(self):
        # A pad of x from 250 to 256: tile_x.index < 250 masks the last
        # 6 lanes, which bounds tile_x to 250 in x's load (masked_extents()),
        # so it reads x through its own [64, 250] view, tiled as the output,
        #     tmp5 = hl.load(in0, [tile_y, tile_x], extra_mask=tmp4)
        # rather than at the flat index tile_x.index + 250*tile_y.index[:, None].
        x = torch.randn(64, 250, device=DEVICE)
        (source,) = self.compile(lambda x: F.pad(x, (0, 6)) * 2, x)
        self.assertRegex(source, MASKED_VIEW_LOAD)

    def test_where_wrapped_cast(self):
        # int8(arange(256))[128:] < 0 holds on every lane, as the cast wraps
        # 128..255 to -128..-1, where Inductor's value ranges of the condition
        # say it never does: the torch.where keeps a (HelionKernel.proven()).
        def fn(a):
            wrapped = torch.arange(256, dtype=torch.int8, device=a.device)[128:]
            return torch.where(wrapped < 0, a, 0.0)

        self.compile(fn, torch.randn(128, device=DEVICE))

    def test_masked_view_wrapped_cast(self):
        # A mask of an index cast to int8 bounds no tile: int8(tile_x.index) <
        # 100 holds at 128..255 too, where the cast wraps negative, so y is
        # read through its own [256] view, not a [100] one whose lanes past 100
        # the mask leaves on.
        def fn(y):
            mask = torch.arange(256, dtype=torch.int8, device=y.device) < 100
            index = torch.arange(256, device=y.device)
            return torch.ops.aten._unsafe_masked_index(y, mask, [index], 0.0) * 2

        (source,) = self.compile(fn, torch.randn(256, device=DEVICE))
        self.assertIn("hl.load(in0, [tile_x], extra_mask=", source)
        self.assertNotIn("(100, ), (1, )", self.code)

    def test_gather(self):
        x = torch.randn(64, 100, device=DEVICE)
        i = torch.randint(0, 100, (64, 10), device=DEVICE)
        with config.patch(assert_indirect_indexing=False):
            (source,) = self.compile(lambda x, i: x.gather(1, i) * 2, x, i)
        self.assertExpectedInline(
            source,
            """\
import torch
import helion
import helion.language as hl

@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def kernel(in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile([64, 10]):
        tmp0 = in0[tile_y, tile_x]
        tmp1 = tmp0.to(torch.int64)
        tmp2 = in1[tmp1 + 100*tile_y.index.reshape([tile_y, 1])]
        tmp3 = 2.0
        tmp4 = tmp2 * tmp3
        out0[tile_y, tile_x] = tmp4
""",
        )

    @parametrize(
        "case",
        [
            "embedding",
            "embedding_norm",
            "embedding_softmax",
            "maxpool_offsets",
            "index_select",
            "negative",
            "arange",
            "cross_entropy",
            "argmax",
            "masked_index",
            "masked_constant",
            "index_put",
            "scatter_add",
        ],
    )
    def test_gather_cases(self, case):
        # One case per lowering of an indirect index, and embedding_softmax for
        # a gathered rdim that the online softmax reads whole (13 > 8).
        # embedding_norm:
        # w's rdims read at i[tile_x] in a reduction over them, as a view of
        # w at the value, in1[tmp1, :] (gather_subscript()), as index_select's
        # slices are, in1[tmp5, tile_x]: with an x of 16384, enough for Inductor's
        # hint DEFAULT, an inner reduction, whose gathered rdims are contiguous
        # along it (contiguous_reads()). embedding_softmax: such rdims through an
        # online softmax to a store of the whole rdim. maxpool_offsets: max_pool2d's backward
        # over a width of 300, which scatters at 298 * (o // 2) + ... of its int8
        # offsets o. negative: x[i] with i < 0 reads x[i + 100], at an index that
        # is only the value read. arange: an index computed from iota,
        # which the body holds as a direct index and a check_bounds that passes,
        # so it is Helion with assert_indirect_indexing. cross_entropy: the
        # gather of the target's logit in a reduction kernel. argmax: an index
        # that is a fused reduction's accumulator. masked_index: a load at one
        # index for all lanes, out of range, under a mask that turns them off;
        # masked_constant: the same at a constant index, a direct load.
        # index_put: a store at an index read from a tensor (no repeats), and
        # scatter_add an atomic add.
        x, w = torch.randn(64, 100, device=DEVICE), torch.randn(1000, 64, device=DEVICE)
        ids = torch.randint(0, 1000, (32,), device=DEVICE)
        fn, args = {
            "embedding": (
                lambda i, w: torch.nn.functional.embedding(i, w) * 3,
                (ids, w),
            ),
            "embedding_norm": (
                lambda i, w: torch.nn.functional.embedding(i, w).pow(2).sum(-1),
                (torch.randint(0, 1000, (16384,), device=DEVICE), w),
            ),
            "embedding_softmax": (
                lambda i, w: torch.nn.functional.embedding(i, w).softmax(-1),
                (ids, w),
            ),
            "maxpool_offsets": (
                lambda o, g: torch.zeros(2, 1200, device=g.device).scatter_add(
                    1,
                    torch.ops.prims._low_memory_max_pool_offsets_to_indices(
                        o, [2, 2], [4, 300], [2, 2], [0, 0], [1, 1]
                    ).view(2, 300),
                    g.view(2, 300),
                ),
                (
                    torch.randint(0, 4, (1, 2, 2, 150), device=DEVICE).to(torch.int8),
                    torch.randn(1, 2, 2, 150, device=DEVICE),
                ),
            ),
            "index_select": (lambda w, i: w.index_select(0, i) + 1, (w, ids)),
            "negative": (
                lambda x, i: x[i] * 2,
                (x[0], torch.randint(-100, 100, (64,), device=DEVICE)),
            ),
            "arange": (
                lambda x: x.gather(
                    1, torch.arange(10, device=x.device).expand(64, 10) * 7
                ),
                (x,),
            ),
            "cross_entropy": (
                torch.nn.functional.cross_entropy,
                (
                    torch.randn(128, 1000, device=DEVICE),
                    torch.randint(0, 1000, (128,), device=DEVICE),
                ),
            ),
            "argmax": (
                lambda x, y: y.gather(1, x.argmax(1, keepdim=True)),
                (x, torch.randn(64, 100, device=DEVICE)),
            ),
            "masked_index": (
                lambda w, m, i: torch.ops.aten._unsafe_masked_index(w, m, [i], 0.0),
                (
                    w.flatten(),
                    torch.zeros(64, dtype=torch.bool, device=DEVICE),
                    torch.tensor([2**40], device=DEVICE).expand(64),
                ),
            ),
            "masked_constant": (
                lambda w, m: torch.ops.aten._unsafe_masked_index(
                    w, m, [torch.full((64,), 2**40, device=w.device)], 0.0
                ),
                (w.flatten(), torch.zeros(64, dtype=torch.bool, device=DEVICE)),
            ),
            "index_put": (
                lambda i, v: torch.zeros(1000, 64, device=v.device).index_put((i,), v),
                (
                    torch.randperm(1000, device=DEVICE)[:32],
                    torch.randn(32, 64, device=DEVICE),
                ),
            ),
            "scatter_add": (
                lambda i, s: torch.zeros(64, 100, device=s.device).scatter_add(1, i, s),
                (
                    torch.randint(0, 100, (64, 10), device=DEVICE),
                    torch.randn(64, 10, device=DEVICE),
                ),
            ),
        }[case]
        with config.patch(assert_indirect_indexing=case == "arange"):
            sources = self.compile(fn, *args, tol=1e-4)
        self.assertNotIn("@triton.jit", self.code)
        views = {
            "embedding_norm": r"in1\[tmp\d+, :\]",
            "embedding_softmax": r"in1\[tmp\d+, :\]",
            "index_select": r"in1\[tmp\d+, tile_x\]",
        }
        if case in views:
            self.assertRegex("\n".join(sources), views[case])

    @skipIfLowVRAM("x takes 2 GiB", required_bytes=3 * 2**30)
    def test_gather_wide_index(self):
        # x[i] with an int32 i into x of 2**31 + 8 elements (2 GB of uint8): -1
        # reads x at i + 2147483656, past int32.
        x = torch.empty(2**31 + 8, dtype=torch.uint8, device=DEVICE)
        x[-1] = 7
        i = torch.tensor([-1, 5, 2**31 - 1], dtype=torch.int32, device=DEVICE)
        with config.patch(assert_indirect_indexing=False):
            self.compile(lambda x, i: x[i] + 1, x, i)

    @parametrize("case", ["check_bounds", "dynamic_index", "where_index"])
    def test_gather_unsupported(self, case):
        # check_bounds: Inductor checks an index of unknown range, Triton with
        # tl.device_assert; Helion kernels do not. dynamic_index: x[i] into a
        # dynamic dim, which a negative i wraps by. where_index: x[arange - 1], at
        # the direct index Where(p0 - 1 < 0, p0 + 9, p0 - 1).
        x = torch.randn(64, 100, device=DEVICE)
        if case == "check_bounds":
            fn = lambda x, i: x.gather(1, i) * 2  # noqa: E731
            args = (x, torch.randint(0, 100, (64, 10), device=DEVICE))
        elif case == "where_index":
            fn = lambda x: x[torch.arange(10, device=x.device) - 1] + 1  # noqa: E731
            args = (x,)
        else:
            torch._dynamo.mark_dynamic(x, 0)
            fn = lambda x, i: x[i] * 2  # noqa: E731
            args = (x, torch.randint(-64, 64, (32,), device=DEVICE))
        with config.patch(assert_indirect_indexing=case == "check_bounds"):
            self.assertUnsupported(case, fn, *args)

    @looped
    def test_any(self):
        x = torch.randn(64, 100, device=DEVICE)
        (source,) = self.compile(lambda x: torch.any(x > 2.0, -1), x)
        self.assertIn("acc = acc | torch.any(", source)

    def test_pointwise(self):
        (source,) = self.compile(
            lambda x: torch.relu(x) * 2 + 1, torch.randn(64, 100, device=DEVICE)
        )
        self.assertIn("for tile_x in hl.tile(6400):", source)

    @parametrize("case", ["float_to_uint8", "int_to_fp8", "bool_to_fp8"])
    def test_cast(self, case):
        x = torch.randn(64, 100, device=DEVICE) * 100
        fn, line = {
            # eager wraps a negative value: (-5.3).to(torch.uint8) is 251.
            "float_to_uint8": (
                lambda x: (x * 2 - 1).to(torch.uint8),
                ".to(torch.int16).to(torch.uint8)",
            ),
            "int_to_fp8": (
                lambda x: (x.int() + 1).to(torch.float8_e4m3fn).float(),
                ".to(torch.float32).to(torch.float8_e4m3fn)",
            ),
            "bool_to_fp8": (
                lambda x: (x > 0).to(torch.float8_e5m2).float(),
                ".to(torch.float32).to(torch.float8_e5m2)",
            ),
        }[case]
        if case == "int_to_fp8" and torch.cuda.get_device_capability() < (8, 9):
            # "Conversion from/to f8e4m3nv is only supported on compute capability
            # >= 89"
            self.skipTest("Triton converts to float8_e4m3fn on SM89 and later")
        (source,) = self.compile(fn, x)
        self.assertIn(line, source)

    def test_inplace_param(self):
        # The conv's output, which the kernel adds 1 to and stores again (buf1
        # takes over buf0), is one parameter that the kernel reads and writes
        # (kernel_params()), passed once, not an input and an output passed
        # buf1 each: kernel(in_out0, out0), not kernel(in0, out0, out1).
        x = torch.randn(1, 1, 64, 128, device=DEVICE)
        w = torch.randn(1, 1, 3, 3, device=DEVICE)
        (source,) = self.compile(conv_inplace, x, w, tol=1e-4)
        self.assertIn("def kernel(in_out0: torch.Tensor, out0: torch.Tensor)", source)
        self.assertRegex(source, r"= in_out0\[tile_x, :\]")
        self.assertRegex(source, r"in_out0\[tile_x, :\] = ")

    def test_inplace_reuse_chain(self):
        def fn(x, w):
            y = torch.nn.functional.conv2d(x, w, padding=1)
            for i in range(32):
                y = y * 0.999 + 0.001 * (i + 1)
            return y + y.cos()

        x = torch.randn(1, 1, 64, 128, device=DEVICE)
        w = torch.randn(1, 1, 3, 3, device=DEVICE)
        (source,) = self.compile(fn, x, w, tol=1e-4)
        # The conv output buf0 becomes buf1, which becomes buf2, so buf0 is passed as buf2.
        self.assertIn("buf2 = buf1; del buf1  # reuse", self.code)
        self.assertRegex(self.code, r"helion_\w+\(reinterpret_tensor\(buf2, ")

    def test_rand(self):
        # rand_like(x) draws stock Inductor's tl.rand numbers, bit for bit.
        x = torch.randn(64, 1000, device=DEVICE)
        expected = self.stock_inductor(torch.rand_like, x)
        (source,) = self.compile(torch.rand_like, x, expected=expected, tol=0)
        self.assertExpectedInline(
            source,
            """\
import torch
import helion
import helion.language as hl

@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def kernel(in0: torch.Tensor, out0: torch.Tensor) -> None:
    for tile_x in hl.tile(64000):
        tmp0 = in0[()]
        tmp1 = (tile_x.index).to(torch.int32)
        tmp2 = hl.rand([], seed=tmp0, offsets=tmp1.to(torch.int64) & 0xFFFFFFFF)
        out0[tile_x] = tmp2
""",
        )

    @parametrize("case", ["pointwise", "reduction", "two_seeds"])
    def test_dropout(self, case):
        # Stock Inductor's masks, bit for bit. reduction: a dropout in a
        # softmax's kernel; two_seeds: two dropouts, which read seeds[0] and
        # seeds[1] through 0-d views of the seed buffer.
        x = torch.randn(64, 1000, device=DEVICE)
        drop = torch.nn.functional.dropout
        fn = {
            "pointwise": lambda x: drop(x, 0.5) == 0,
            "reduction": lambda x: drop(torch.softmax(x, -1), 0.1) == 0,
            "two_seeds": lambda x: (drop(x, 0.3) == 0) & (drop(x * 2, 0.6) == 0),
        }[case]
        (source,) = self.compile(fn, x, expected=self.stock_inductor(fn, x))
        self.assertEqual(source.count("hl.rand("), 2 if case == "two_seeds" else 1)
        if case == "two_seeds":
            # Both seeds are loads that need no computed value: they come ahead
            # of the computation, before the first draw.
            seeds = [m.start() for m in re.finditer(r"= in\d+\[\(\)\]", source)]
            self.assertEqual(len(seeds), 2)
            self.assertLess(max(seeds), source.index("hl.rand("))

    def test_number_over_tensor(self):
        # 1e-39 / x divides a 0-d tensor of the number by x: as a Python
        # number, Python would evaluate it as x.__rtruediv__(1e-39), which
        # Helion traces as a reciprocal times 1e-39, inf where x is 1e-39 (its
        # reciprocal overflows float32).
        x = torch.full((64, 128), 1e-39, device=DEVICE)
        (source,) = self.compile(lambda x: torch.full_like(x, 1e-39) / x, x)
        self.assertRegex(source, r"= hl\.full\(\[\], tmp\d+, dtype=torch\.float32\)")

    def test_constants_keep_their_dtype(self):
        # A float32 constant is a Python number beside a tensor, which rounds it
        # to float32 as eager does. Of constants alone the operator is a tensor
        # one: 16777217.0 == 16777216.0 in float32, not in Python's doubles.
        # Inductor folds a comparison of two constants before codegen, so the
        # test turns that folding off for the kernel to compare them.
        x = torch.randn(8, 16, device=DEVICE)
        with config.patch(joint_graph_constant_folding=False):
            (source,) = self.compile(
                lambda x: torch.full_like(x, 16777217.0).eq(16777216.0), x
            )
        self.assertIn("hl.full([], tmp", source)
        # A float64 constant stays a float64 tensor: the 0.1 of clamp_min is not
        # rounded to float32.
        y = torch.rand(8, 16, device=DEVICE, dtype=torch.float64) * 0.2
        (source,) = self.compile(lambda y: torch.clamp_min(y, 0.1), y, tol=0)
        self.assertIn("dtype=torch.float64", source)

    def test_rotate_half_rdim_segments(self):
        # RMSNorm then RoPE over head dims of 256, as Gemma's q/k norm: the cat
        # of rotate_half cuts the persistent rdim at 128, and the elementwise
        # tail is emitted once per half (HelionKernel.rdim_segment()), which
        # reads and writes slices of the rdims, as the hand-written kernel does,
        # where the whole rdim read the halves as flat loads masked by r < 128
        # and selected between them. (The part a half proves unselected keeps its
        # masked loads, which nothing reads and Helion drops.)
        fn, args = rotate_half_case()
        (source,) = self.compile(fn, *args, tol=1e-4)
        self.assertNotIn("torch.where", source)
        # Each half is a slice of the whole rdim's parameters (segment_subscript()),
        # whose tries take no rdim where they decline: the kernel names no rdim.
        # (The unselected part's masked load reads a flat view of x, in2.)
        self.assertIn("[tile_y, tile_x, 128:256]", source)
        self.assertIn("out0[tile_y, tile_x, 0:128] = ", source)
        self.assertIn("out0[tile_y, tile_x, 128:256] = ", source)
        self.assertNotIn("rdim", source)

    def test_rdim_parts(self):
        check_rdim_parts(self, "triton")

    def test_channel_cat_segments(self):
        check_channel_cat_segments(self, "triton")

    def test_norm_over_a_cat(self):
        check_norm_over_a_cat(self, "triton")

    def test_unequal_cat_segment_loops(self):
        check_unequal_cat_segment_loops(self, "triton")

    def test_max_pool_gradient(self):
        check_max_pool_gradient(self, "triton")

    def test_max_pool_gradient_declines(self):
        check_max_pool_gradient(self, "triton", MAX_POOL_SCATTERS)

    def test_max_pool_gradient_written_indices(self):
        check_max_pool_gradient_written_indices(self, "triton")

    def test_max_pool_gradient_computed_offsets(self):
        check_max_pool_gradient_computed_offsets(self, "triton")

    def test_window_spans(self):
        check_window_spans(self, "triton")

    def test_group_rdims(self):
        check_group_rdims(self, "triton")

    @skipIfRefEager(
        "ref mode runs each hl.tile as one block over its whole range, where a "
        "group with an infinity has the mean inf"
    )
    def test_group_variances(self):
        check_group_variances(self, "triton")

    def test_arg_reduction_keys(self):
        check_arg_reduction_keys(self, "triton")

    def test_rdims_of_one_value(self):
        check_rdims_of_one_value(self, "triton")

    def test_index_comparisons(self):
        check_index_comparisons(self, "triton")

    def test_split_axis(self):
        check_split_axis(self, "triton")

    def test_split_axes(self):
        check_split_axes(self, "triton")

    def test_one_hot(self):
        check_one_hot(self, "triton")

    def test_message_of_an_assertion(self):
        check_message_of_an_assertion(self, "triton")

    def test_sliding_window_unfold(self):
        check_sliding_window_unfold(self, "triton")

    def test_long_rdims_join_dims_split_by_r_invariant_reads(self):
        # An rdim of 2048 over (y, x) = [4, 16], with an r-invariant value of
        # a [4, 17] tensor sliced [:, 1:], whose dims do not join: y and x are
        # tiled as one axis of 64 (natural_tiling(), R_INVARIANT_JOIN_MIN),
        # and the r-invariant value is read flat, once per (y, x).
        x = torch.randn(4, 16, 2048, device=DEVICE)
        m = torch.randn(4, 17, device=DEVICE)
        fn = lambda x, m: (x - m[:, 1:, None]).exp().sum(-1)  # noqa: E731
        (source,) = self.compile(fn, x, m, tol=1e-4)
        self.assertIn("for tile_x in hl.tile(64):", source)
        self.assertRegex(source, r"in\d\[1 \+ 17\*\(tile_x\.index // 16\)")
        # An rdim of 256 keeps both pointwise dims.
        x = torch.randn(4, 16, 256, device=DEVICE)
        (source,) = self.compile(fn, x, m, tol=1e-4)
        self.assertIn("for tile_y, tile_x in hl.tile([4, 16]):", source)

    def test_written_before_keeps_the_whole_rdim(self):
        # z = x * 2, an output an earlier node of the kernel writes, which the
        # trailing nodes read beside a cat: a segment of them would read the
        # whole rdim's z (the value the CSE keeps of its store), so the rdim is
        # not cut (HelionScheduling.rdim_segments()).
        x, w = (torch.randn(64, 8, 256, device=DEVICE) for _ in range(2))
        sin = torch.randn(64, 256, device=DEVICE)

        def fn(x, w, sin):
            z = x * 2
            norm = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-6)
            rotated = torch.cat([-w[..., 128:], w[..., :128]], -1)
            return z, norm + rotated * sin[:, None]

        (source,) = self.compile(fn, x, w, sin, tol=1e-4)
        self.assertNotIn("128:256]", source)

    def test_long_rdim_keeps_one_tail(self):
        # rotate_half over rdims of 2048, past UNROLLED_RDIM_MAX: the tail is one
        # emission over the whole rdim, which Helion can roll, not segments of
        # 1024, whose literal dims it cannot (HelionKernel.rdim_code()).
        x = torch.randn(16, 2048, device=DEVICE)

        def fn(x):
            y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
            return torch.cat([-y[..., 1024:], y[..., :1024]], -1)

        (source,) = self.compile(fn, x, tol=1e-4)
        self.assertIn("rdim = in0[tile_x, :].size(1)", source)
        self.assertNotIn("0:1024", source)

    def test_rotate_half_rdim_segments_in_place(self):
        # The tail adds rotate_half of an RMSNorm of w into x in place: the
        # node reads x and stores x, so that each half must read its own x,
        # not the half before's x stored through the CSE store cache.
        x = torch.randn(64, 8, 256, device=DEVICE)
        w = torch.randn(64, 8, 256, device=DEVICE)
        cos = torch.randn(64, 256, device=DEVICE)
        sin = torch.randn(64, 256, device=DEVICE)

        def fn(x, w, cos, sin):
            y = w * torch.rsqrt(w.pow(2).mean(-1, keepdim=True) + 1e-6)
            rotated = torch.cat([-y[..., 128:], y[..., :128]], -1)
            return x.add_(y * cos[:, None] + rotated * sin[:, None])

        expected = fn(x.clone(), w, cos, sin)
        (source,) = self.compile(
            fn, x.clone(), w, cos, sin, expected=expected, tol=1e-4
        )
        self.assertIn("[tile_y, tile_x, 128:256]", source)

    def test_rotate_half_rdim_segments_of_a_wider_buffer(self):
        # As test_rotate_half_rdim_segments, of rdims that are the first 256
        # of a matmul's rdims of 768 (q of a fused qkv projection): the part
        # of the cat the second half proves unselected reads r = 256-383,
        # which the view of the matmul's buffer holds, so that its
        # masked load reads a slice too,
        #     hl.load(in0, [tile_y, tile_x, slice(0, 128)], extra_mask=tmp44)
        # where in0[tile_y, tile_x, 0:128] in an index list is a SyntaxError.
        a = torch.randn(512, 64, device=DEVICE)
        wqkv = torch.randn(64, 768, device=DEVICE)
        w = torch.randn(256, device=DEVICE)
        cos = torch.randn(64, 256, device=DEVICE)
        sin = torch.randn(64, 256, device=DEVICE)

        def fn(a, wqkv, w, cos, sin):
            x = (a @ wqkv).view(64, 8, 768)[..., :256]
            y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + w)
            rotated = torch.cat([-y[..., 128:], y[..., :128]], -1)
            return y * cos[:, None] + rotated * sin[:, None]

        sources = self.compile(fn, a, wqkv, w, cos, sin, tol=1e-3)
        self.assertTrue(any("slice(0, 128)" in source for source in sources))

    def test_reduced_dim_quotient(self):
        # A reduced dim's quotient (w.repeat_interleave(2) read at r // 2 in a
        # persistent rdim) keeps the flat read: quotient_subscript() takes a
        # tile's only.
        x = torch.randn(64, 256, device=DEVICE)
        w = torch.randn(128, device=DEVICE)
        fn = lambda x, w: (x * w.repeat_interleave(2)).sum(-1)  # noqa: E731
        (source,) = self.compile(fn, x, w, tol=1e-4)
        self.assertIn("// 2", source)
        self.assertNotIn("tile_r.index // 2", source)

    def test_repeat_kv_reads_the_quotient_as_a_view_dim(self):
        # TestInductorCute's test under the Triton backend: each head reads
        # the [Hk, S, D] view at its head // 2 (quotient_subscript()).
        fn, args = repeat_kv_case()
        (source,) = self.compile(fn, *args)
        self.assertIn("in0[tile_z.index // 2, tile_y, tile_x]", source)

    def test_constant_index(self):
        # upsample_nearest over an output dim of size 1 reads a constant index,
        # index_expr(0, torch.float32): a Python number, which its cast takes as
        # a tensor.
        x = torch.randn(2, 3, 1, 8, device=DEVICE)
        self.compile(lambda x: F.interpolate(x, size=(1, 16), mode="nearest"), x)

    @pytest.mark.slow
    @skipIfLowVRAM("two masks of 2 GiB", required_bytes=8 * 2**30)
    @skipIfRefEager(
        "ref mode materializes hl.rand's 2**31 + 16 int64 offsets at once: "
        "CUDA out of memory for 16 GiB on CI's A10G"
    )
    def test_rand_wide_offset(self):
        # 2**31 + 16 elements: Inductor's int32 offset wraps for the last 16,
        # which stock Inductor draws at offset.to(tl.uint32).
        fn = lambda x: torch.rand(2**31 + 16, device=x.device) > 0.5  # noqa: E731
        x = torch.zeros(1, device=DEVICE)
        self.compile(fn, x, expected=self.stock_inductor(fn, x))

    # One case per name that unsupported() and HelionScheduling report.
    # test_gather_unsupported has the index ones.
    @parametrize(
        "case",
        [
            "xor_sum",
            "dynamic",
            "strict_reduction",
            "batch_invariant",
            "deterministic",
            "pytorch_libdevice",
            "cpp_wrapper",
            "combo_kernels",
        ],
    )
    def test_unsupported(self, case):
        # What the kernel uses that HelionKernel does not support, by name.
        x = torch.randn(64, 100, device=DEVICE)
        fn = lambda x: x.sum(-1)  # noqa: E731
        args = [x]
        if case == "xor_sum":
            # The one reduction type of Inductor's that Helion kernels lack.
            fn = lambda x: torch.ops.prims.xor_sum(x, [1])  # noqa: E731
            args = [torch.randint(0, 100, (64, 100), device=DEVICE, dtype=torch.int32)]
        elif case == "dynamic":
            torch._dynamo.mark_dynamic(x, 0)
        elif case == "combo_kernels":
            fn = lambda x, y: (x * 2, y + 1)  # noqa: E731
            args = [x, torch.randn(32, 50, device=DEVICE)]
        names, patches = {
            "xor_sum": ("xor_sum", {}),
            "dynamic": ("dynamic_shape", {}),
            "strict_reduction": ("strict_reduction", {"numerics": "strict_reduction"}),
            "batch_invariant": ("batch_invariant", {"batch_invariant": True}),
            "deterministic": ("deterministic", {"deterministic": True}),
            "pytorch_libdevice": (
                "eager_numerics.use_pytorch_libdevice",
                {"eager_numerics.use_pytorch_libdevice": True},
            ),
            "cpp_wrapper": ("cpp_wrapper", {"cpp_wrapper": True}),
            "combo_kernels": ("combo_kernels", {"combo_kernels": True}),
        }[case]
        with config.patch(patches):
            if case == "combo_kernels" and MIX_ORDER_REDUCTION is not None:
                # From PyTorch 2.17 on Inductor groups no node of a backend
                # without foreach kernels into a combo kernel
                # (https://github.com/pytorch/pytorch/pull/207501, which
                # landed with the mix-order feature): each output is a Helion
                # kernel of its own.
                sources = self.compile(fn, *args)
                self.assertEqual(len(sources), 2)
            else:
                self.assertUnsupported(names, fn, *args)

    @looped
    def test_broadcast_reduction(self):
        # The max over a broadcast dim of z, all -0.0, is -0.0, as in eager.
        z = torch.full((64, 1), -0.0, device=DEVICE)
        fn = lambda z: torch.signbit(torch.amax(z.expand(64, 300), -1))  # noqa: E731
        (source,) = self.compile(fn, z)
        self.assertNotIn("torch.amax(", source)

    def test_expanded_input(self):
        # A graph input expanded along a dim (stride 0) reads no tile of that
        # dim, and the store expands the value over it: x.expand(64, 7, 31) * 2
        # (its tiles [64, 217]), and an embedding of expanded indices.
        x = torch.randn(1, 7, 31, device=DEVICE).expand(64, 7, 31)
        (source,) = self.compile(lambda x: x * 2, x)
        self.assertIn("out0[tile_y, tile_x] = tmp2.expand(tile_y, tile_x)", source)
        i = torch.randint(0, 17, (1, 7), device=DEVICE).expand(64, 7)
        w = torch.randn(17, 31, device=DEVICE)
        with config.patch(assert_indirect_indexing=False):
            (source,) = self.compile(lambda i, w: F.embedding(i, w) * 2, i, w)
        self.assertIn(".expand(tile_z, tile_y, tile_x)", source)
        # A 0-d value stores as it is: torch.zeros(256) is out0[tile_x] = tmp0
        # of tmp0 = hl.full([], 0.0, ...).
        fn = lambda x: (x * 2, torch.zeros(256, device=DEVICE))  # noqa: E731
        sources = self.compile(fn, torch.randn(64, 256, device=DEVICE))
        (fill,) = [source for source in sources if "in0" not in source]
        self.assertRegex(fill, r"out0\[tile_x\] = tmp\d+\n")
        # Nor does a value align() gives the store's rank: each rdim's max,
        # stored over that rdim, out0[tile_x, :] = tmp3.reshape([tile_x, 1]).
        fn = lambda x: x.amax(-1, keepdim=True).expand_as(x) * 2  # noqa: E731
        (source,) = self.compile(fn, torch.randn(64, 256, device=DEVICE))
        self.assertRegex(
            source, r"out0\[tile_x, :\] = tmp\d+\.reshape\(\[tile_x, 1\]\)\n"
        )

    def test_natural_tiling_joins(self):
        # natural_tiling() joins dims past three pointwise and one reduction
        # dim by the cheapest joins. A 5-D permuted copy keeps three pointwise
        # dims, reading the joined ones through // and %:
        #     for tile_z, tile_y, tile_x in hl.tile([384, 6, 10]):
        # and a sum over dims 1 and 3 one reduction dim, an rdim of 16 * 64:
        #     for tile_y, tile_x in hl.tile([8, 32]):
        #         ... 2048*(hl.arange(rdim) // 64) ... ((hl.arange(rdim) % 64))
        x = torch.randn(4, 6, 8, 10, 12, device=DEVICE)
        (source,) = self.compile(lambda x: x.permute(0, 2, 4, 1, 3).contiguous(), x)
        self.assertIn("for tile_z, tile_y, tile_x in hl.tile([384, 6, 10]):", source)
        x = torch.randn(8, 16, 32, 64, device=DEVICE)
        (source,) = self.compile(lambda x: x.sum((1, 3)), x, tol=1e-4)
        self.assertIn("for tile_y, tile_x in hl.tile([8, 32]):", source)
        self.assertIn("(hl.arange(rdim) // 64)", source)

    @config.patch({"triton.codegen_upcast_to_fp32": False})
    @looped
    def test_reduction_low_precision(self):
        # A bf16 value sums into an fp32 accumulator, as in Triton kernels.
        (source,) = self.compile(lambda x: x.sum(-1), randn(64, 1000))
        self.assertIn("acc = hl.zeros([tile_x], dtype=torch.float32)", source)
        self.assertIn("= tmp0.to(torch.float32)", source)

    def test_many_size_1_dims(self):
        # out0 has 25 dims of size 1, and tile_x has 1 element.
        x = torch.randn(*[1] * 24, 128, device=DEVICE)
        self.compile(lambda x: x.sum(-1, keepdim=True), x, tol=1e-4)

    def test_fast_math(self):
        self.enterContext(helion_config.patch(fast_math=True))
        fn = torch.nn.functional.gelu
        (source,) = self.compile(fn, torch.randn(64, 100, device=DEVICE), tol=1e-4)
        self.assertIn("fast_math=True", source)


# A script that calls its compiled function at its top level, with no
# `if __name__ == "__main__":` guard. On {device}, with a cache of its own
# ({cache}); the split sum over y is two kernels, the second's first call timed
# behind the first's on CuTe (test_kernels_tuned_in_sequence).
_UNGUARDED_SCRIPT = """\
import torch

print("top level")
options = {{"helion.backend": {backend!r}, "triton.mix_order_reduction": True}}
f = torch.compile(lambda x: x.sum(0), backend="helion", options=options)
x = torch.randn(100000, 96, device={device!r})
torch.testing.assert_close(f(x), x.sum(0), atol=1e-2, rtol=1e-3)
"""


@pytest.mark.slow
# (two runs of a script that searches two CuTe kernels, each by its default
# search at this effort: two to three minutes alone. On CuTe that is
# LFBOTreeSearch for the first kernel, which the second runs right behind,
# and HeuristicSearch for the second.)
@pytest.mark.timeout(900)
@skipIfRefEager("reference mode searches no config")
# The script compiles for Triton or CuTe and puts its input on a CUDA device,
# which the torch of the Pallas and Metal jobs does not have.
@onlyBackends(["triton", "cute"])
@skipIfFn(lambda: not torch.cuda.is_available(), "the script runs on a CUDA device")
@skipIfFn(
    lambda: not helion_config.tune_in_subprocess,
    "no tuner process starts here (helion.inductor.config.tune_in_subprocess)",
)
# The script's interpreter finds backend="helion" through the entry point.
@skipUnlessPackageMetadata("the entry point is in helion's package metadata")
class TestTunerProcessScript(TestCase):
    """Scripts that compile with backend="helion" in an interpreter of their
    own, whose kernels search in the tuner process (helion.inductor.tuner)."""

    def run_script(self, device: str) -> list[str]:
        """The tuner process's log lines of two runs of _UNGUARDED_SCRIPT on
        ``device``, which share the autotune cache."""
        backend = "cute" if _get_backend() == "cute" else "triton"
        logs = []
        with tempfile.TemporaryDirectory() as directory:
            script = pathlib.Path(directory) / "script.py"
            script.write_text(_UNGUARDED_SCRIPT.format(backend=backend, device=device))
            env = {
                **os.environ,
                "TORCHINDUCTOR_CACHE_DIR": str(pathlib.Path(directory) / "cache"),
                "HELION_AUTOTUNE_EFFORT": "quick",
                # (a short search, one generation of each kernel's default
                # search at this effort: the test is of where it runs)
                "HELION_AUTOTUNE_MAX_GENERATIONS": "1",
                "HELION_LOGS": "+helion.inductor.tuner",
            }
            env.pop("HELION_CACHE_DIR", None)
            env.pop("HELION_FORCE_AUTOTUNE", None)
            for _ in range(2):
                result = subprocess.run(
                    [sys.executable, script], capture_output=True, text=True, env=env
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                # The benchmark workers ran nothing of the script.
                self.assertEqual(result.stdout.count("top level"), 1, result.stdout)
                logs.append(
                    "\n".join(
                        line
                        for line in result.stderr.splitlines()
                        if "[helion.inductor.tuner]" in line
                    )
                )
        return logs

    def test_unguarded_script(self):
        # The script's kernels search in the tuner process, which a search in
        # this process's benchmark worker would fail (NoConfigFound): it
        # reruns the script first. The second run finds both winners in the
        # autotune cache, the second kernel's under the fingerprint of the
        # first's call on CuTe, and starts no tuner process.
        first, second = self.run_script("cuda")
        self.assertIn("Started helion.inductor's tuner process", first)
        self.assertEqual(first.count("Searching kernel on cuda:0"), 2, first)
        if _get_backend() == "cute":
            self.assertIn("behind 1 kernel call(s), in pid", first)
        self.assertEqual(second, "")

    @unittest.skipIf(torch.cuda.device_count() < 2, "needs two CUDA devices")
    def test_unguarded_script_on_another_device(self):
        # On cuda:1 the tuner process searches on cuda:1 too, the same GPU.
        first, _second = self.run_script("cuda:1")
        self.assertEqual(first.count("Searching kernel on cuda:1"), 2, first)


if __name__ == "__main__":
    unittest.main()
