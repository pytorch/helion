from __future__ import annotations

import functools
import itertools
import re
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pytest
import sympy
import torch
from torch._inductor import config
from torch._inductor import metrics
from torch._inductor.codecache import PyCodeCache
from torch._inductor.codegen.common import CSEVariable
from torch._inductor.codegen.common import IndentedBuffer
from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import FixedLayout
from torch._inductor.ir import InputBuffer
from torch._inductor.lowering import user_lowerings
from torch._inductor.utils import sympy_index_symbol
from torch._inductor.virtualized import V
import torch.nn.functional as F
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import ModularIndexing
from torch.utils._sympy.value_ranges import ValueRanges

import helion
from helion._compat import requires_torch_version
from helion._compiler.cute import fuse_two_pass_loads
from helion._compiler.metal._constants import MAX_DIRECT_BUFFER_SLOTS
from helion._compiler.tile_dispatch import TileStrategyDispatch
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing import skipIfFn
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing import skipUnlessCuteAvailable
import helion.language as hl

if not requires_torch_version("2.16"):
    pytest.skip("helion.inductor needs torch 2.16", allow_module_level=True)

from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import run_cpu_reference
from helion._testing.inductor_cpu import FAKE_MODE
from helion._testing.inductor_cpu import cuda_tensor
from helion._testing.inductor_cpu import helion_output_code
from helion._testing.inductor_cpu import helion_sources
from helion._testing.inductor_cpu import inductor_names_z0
from helion._testing.inductor_cpu import stock_inductor_fusion
from helion._testing.inductor_cpu import symbolic_size
from helion.inductor.codegen import bucketize as bucketize_helper
from helion.inductor.codegen.kernel import HelionKernel
from helion.inductor.codegen.kernel import misplaces_a_term
from helion.inductor.codegen.kernel import split_low_part
from helion.inductor.codegen.unroll_runs import unroll_runs
from helion.inductor.lowering import register_lowerings
from helion.inductor.lowering.bucketize import BUCKETIZE
from helion.inductor.lowering.bucketize import SEARCH
from helion.runtime.settings import _get_backend

pytestmark = pytest.mark.cpu_only

# Kernels over a z0_ tiling, which the torch nightlies from before the rename
# of Inductor's z axis to z0_ cannot build.
z0_axis = skipIfFn(
    lambda: not inductor_names_z0(),
    "the installed Inductor names its z axis z, not z0_ as HelionKernel does",
)


def features(numel: int) -> SIMDKernelFeatures:
    """The features of a pointwise kernel of `numel` elements and no nodes."""
    return SIMDKernelFeatures([], sympy.Integer(numel))


def norm(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.layer_norm(x, x.shape[-1:])


class TestBucketize(TestCase):
    def test_bucketize_in_gather(self):
        def fn(x, edges, data):
            return data[torch.bucketize(-x, edges[1::2])]

        (source,) = helion_sources(
            fn,
            cuda_tensor(37),
            cuda_tensor(12),
            cuda_tensor(7),
            assert_indirect_indexing=True,
        )
        self.assertIn("binary_search(", source)
        self.assertNotIn(" < 0", source)
        self.assertIn(", 6, 2, 1, False, torch.int64, lookahead=True)", source)
        self.assertIn("in2[tmp", source)

    def test_padding_searches_inside_the_edges(self):
        # The base of a row of padding is 0. Another row y of the pad holds row y - 1 of z,
        # whose base is 31 * (y - 1).
        def fn(edges, x):
            z = torch.searchsorted(edges, x)
            return F.pad(z, (0, 0, 1, 3)), F.pad(z.t(), (1, 3))

        with stock_inductor_fusion():
            (source,) = helion_sources(fn, cuda_tensor(16, 31), cuda_tensor(16, 4))
        self.assertRegex(
            source,
            r"(tmp\d+) = hl\.full\(\[\], 0, dtype=torch\.int64\)\n(?s:.*)"
            r"(tmp\d+) = \(\(-31\) \+ 31\*tile_y\.index\)\.to\(torch\.int64\)\n"
            r" *(tmp\d+) = torch\.where\(tmp\d+, \2, \1\)\n"
            r" *(tmp\d+) = \3\.reshape\(\[tile_y, 1\]\)\n"
            r" *tmp\d+ = binary_search\(tmp\d+, in1, 31, 1, \4, ",
        )

    @skipUnlessBackends(["cute"])
    @skipUnlessCuteAvailable("the two-sweep load cache is CuTe's")
    def test_bucketize_gather_across_reduction_sweeps(self):
        def center(x, edges, table):
            a = table[torch.bucketize(x, edges)]
            return a - a.mean(-1, True)

        shapes = [(2048,), (63,), (64, 128)]
        (source,) = helion_sources(
            center,
            *itertools.starmap(cuda_tensor, shapes),
            assert_indirect_indexing=True,
        )
        self.assertIn("binary_search(", source)
        self.assertIn("torch.sum(", source)
        # Even six search steps used to make the key for a single load
        # several times longer than the entire kernel. Watch the keys, not
        # the emitted code alone: it only contains the short index name.
        keys = []
        canonical = fuse_two_pass_loads._canonical_load_text

        def record(*args, **kwargs):
            key = canonical(*args, **kwargs)
            keys.append(key)
            return key

        args = tuple(torch.empty(s) for s in [*shapes, (2048, 128)])
        with (
            cpu_target(),
            patch.object(fuse_two_pass_loads, "_canonical_load_text", record),
        ):
            bound = cpu_bind(PyCodeCache.load(source).kernel, args)
            # Two sweeps over the row, and a cache of the first one's loads.
            config = helion.Config(
                block_sizes=[32],
                num_threads=[8, 8],
                cute_vector_widths=[1, 4],
                reduction_loops=[None],
            )
            code = bound.to_code(config)
        self.assertLess(max(len(key) for key in keys if key is not None), len(code))
        self.assertIn(None, keys)
        self.assertEqual(code.count("in2.iterator"), 2)

    @skipUnlessBackends(["triton", "cute"])
    def test_search_beside_a_reduction(self):
        # HelionChoices.can_fuse() by search_apart(): the kernels of a search and
        # a reduction over the last dim, of [X, R] elements.
        def once_a_row(x, edges):
            i = torch.bucketize(x[:, 0].contiguous(), edges)
            return (x * i[:, None]).sum(-1)

        def in_front(x, edges):
            return torch.bucketize(x, edges).float().sum(-1)

        rows = {"few": cuda_tensor(16, 512), "many": cuda_tensor(4096, 512)}
        for fn, count, effort, kernels in (
            # Without tuning, one kernel searches for a value of the row while all
            # lanes of all rows are resident, but not for each element.
            (once_a_row, "few", "none", 1),
            (once_a_row, "many", "none", 2),
            (in_front, "few", "none", 2),
            (in_front, "many", "none", 2),
            # With tuning, one kernel but for fewer rows than the GPU has SMs.
            (once_a_row, "many", "quick", 1),
            (in_front, "many", "quick", 1),
            (once_a_row, "few", "quick", 2),
            (in_front, "few", "quick", 2),
        ):
            if effort == "none" and _get_backend() == "triton":
                continue  # ATen searches.
            with (
                self.subTest(f"{fn.__name__} {count} {effort}"),
                config.patch(assert_indirect_indexing=False),
            ):
                sources = helion_sources(
                    fn,
                    rows[count],
                    cuda_tensor(31),
                    backend=_get_backend(),
                    autotune_effort=effort,
                )
                self.assertEqual(len(sources), kernels)
                searches = {s for s in sources if "binary_search(" in s}
                self.assertEqual(len(searches), 1)

    @skipUnlessBackends(["triton", "cute"])
    def test_search_behind_or_beside_a_reduction(self):
        # A kernel of its own (search_apart()), without tuning and with it, and the
        # reduction's kernel keeps what computes the queries or reads its result
        # beside the search: its store, over whole rows where they are elements.
        x, y, row = cuda_tensor(64, 512), cuda_tensor(64, 512), cuda_tensor(64)
        w, bias = cuda_tensor(512, 512), cuda_tensor(512)
        elements, rows = "[tile_x, :] = ", "[tile_x] = "
        for name, fn, args, store in (
            (
                "softmax",
                lambda x, e, t: torch.bucketize(x.softmax(-1), e),
                (x,),
                elements,
            ),
            ("norm", lambda x, e, t: t[torch.bucketize(norm(x), e)], (x,), elements),
            (
                "both",
                lambda x, e, t: (q := norm(x), torch.bucketize(q, e)),
                (x,),
                elements,
            ),
            ("mean", lambda x, e, t: torch.bucketize(x.mean(-1) + 1, e), (x,), rows),
            ("product", lambda x, w, e, t: torch.bucketize(x @ w, e), (x, w), None),
            (
                "bias",
                lambda x, w, b, e, t: (q := x @ w + b, torch.bucketize(q, e)),
                (x, w, bias),
                None,
            ),
            # The last op reads the sum as well, but the search stands between them.
            (
                "reader",
                lambda x, e, t: (q := x.sum(-1)) + t[torch.bucketize(q, e)],
                (x,),
                rows,
            ),
            # The sum's kernel cannot load its own result at another row.
            (
                "other row",
                lambda x, v, e, t: x.sum(-1)[torch.bucketize(v, e)],
                (x, row),
                rows,
            ),
            # Beside a search for something else.
            (
                "sum",
                lambda x, y, e, t: (x.sum(-1), torch.bucketize(y, e)),
                (x, y),
                rows,
            ),
            (
                "scaled",
                lambda x, y, e, t: norm(x) * t[torch.bucketize(y, e)],
                (x, y),
                elements,
            ),
            ("own", lambda x, e, t: norm(x) * t[torch.bucketize(x, e)], (x,), elements),
            (
                "per row",
                lambda x, v, e, t: x.mean(-1) * t[torch.bucketize(v, e)],
                (x, row),
                rows,
            ),
            (
                "gemm",
                lambda x, w, y, e, t: x @ w + t[torch.bucketize(y, e)],
                (x, w, y),
                None,
            ),
        ):
            for effort in ("none", "quick"):
                if effort == "none" and _get_backend() == "triton":
                    continue  # ATen searches.
                with (
                    self.subTest(f"{name} {effort}"),
                    config.patch(assert_indirect_indexing=False),
                ):
                    sources = helion_sources(
                        fn,
                        *args,
                        cuda_tensor(31),
                        cuda_tensor(32),
                        backend=_get_backend(),
                        autotune_effort=effort,
                    )
                    self.assertEqual(len(sources), 2)
                    ((search,), (reduction,)) = (
                        [s for s in sources if ("binary_search(" in s) == found]
                        for found in (True, False)
                    )
                    products = ("torch.sum(", "torch.amax(", "mm(")
                    self.assertFalse(any(p in search for p in products), search)
                    self.assertTrue(any(p in reduction for p in products), reduction)
                    if store is not None:
                        self.assertIn(store, reduction)
                    if name == "bias":
                        self.assertIn(" + ", reduction.split("mm(")[-1])

    @skipUnlessBackends(["cute"])
    def test_search_in_front_of_a_matrix_product(self):
        # The kernel of a matrix-vector product can compute what scales a row, but
        # does not search for it (search_apart()).
        def fn(x, values, vector, edges, table):
            return (table[torch.bucketize(values, edges)][:, None] * x) @ vector

        args = (cuda_tensor(512, 512), cuda_tensor(512), cuda_tensor(512, 1))
        for effort in ("none", "quick"):
            with self.subTest(effort), config.patch(assert_indirect_indexing=False):
                sources = helion_sources(
                    fn, *args, cuda_tensor(31), cuda_tensor(32), autotune_effort=effort
                )
                self.assertEqual(len(sources), 2)
                ((product,), (search,)) = (
                    [s for s in sources if ("mm(" in s) == found]
                    for found in (True, False)
                )
                self.assertNotIn("binary_search(", product)
                self.assertIn("binary_search(", search)

    @skipUnlessBackends(["cute"])
    def test_bounds_checks_keep_the_search_beside_its_gather(self):
        # Both searches run once a row, for more lanes than the GPU holds at once.
        def gathered(x, edges, table):
            i = torch.bucketize(x[:, 0].contiguous(), edges)
            return i, table[i].sum(-1)

        def gathered_and_once_a_row(x, edges, table):
            i = torch.bucketize(x[:, 0].contiguous(), edges)
            return torch.bucketize(table[i].sum(-1), edges[:15])

        def scaled(x, edges, table):
            i = torch.bucketize(x[:, 0].contiguous(), edges)
            return x.sum(-1) * table[i, 0]

        def reader(x, edges, table):
            q = x.sum(-1)
            return q + table[torch.bucketize(q, edges), 0]

        # The second gather reads the first sum as data, not as its index.
        def behind(x, edges, table):
            i = torch.bucketize(x[:, 0].contiguous(), edges)
            q = table[i].sum(-1) + 1
            return table[torch.bucketize(q, edges), 0]

        args = (cuda_tensor(4096, 512), cuda_tensor(31), cuda_tensor(32, 512))
        for fn, checks, kernels in (
            (gathered, False, 2),
            (gathered, True, 1),
            # Only the search for i stays with the gather.
            (gathered_and_once_a_row, False, 3),
            (gathered_and_once_a_row, True, 2),
            # The gather leaves the reduction that it scales for its search.
            (scaled, False, 2),
            (scaled, True, 2),
            (reader, False, 2),
            (reader, True, 2),
            (behind, False, 3),
            (behind, True, 2),
        ):
            with self.subTest(fn=fn.__name__, checks=checks):
                sources = helion_sources(fn, *args, assert_indirect_indexing=checks)
                self.assertEqual(len(sources), kernels)
                self.assertIn("binary_search(", "".join(sources))

    @skipUnlessBackends(["cute"])
    def test_aten_searches_beside_checked_loads_through_other_indices(self):
        # Only the kernel that computes i knows its range. A search in a kernel could
        # take i, or what is loaded through it, away from the sum.
        def index(x):
            return torch.arange(4096, device=x.device).unsqueeze(0)

        def computed(x, edges, table):
            i = index(x)
            return i, torch.bucketize(i, edges), x[i].sum(-1)

        def masked(x, edges, table):
            i = index(x)
            j = torch.nn.functional.pad(i, (1, 0))[:, 1:]
            return i, torch.bucketize(i, edges), x[j].sum(-1)

        def copied(x, edges, table):
            i = (torch.arange(4096, device=x.device) // 128)[:, None]
            j = i.expand(4096, 512).clone()
            return i, j, torch.bucketize(i, edges), (x * table[j, 0]).sum(-1)

        def loaded(x, edges, table):
            i = index(x)
            y = x[i]
            return i, y, torch.bucketize(y, edges), y.sum(-1)

        # ATen looks up the positions here, so that nothing checks them.
        def looked_up(x, edges, table):
            i = index(x)
            p = torch.bucketize(i, edges)
            weights = torch.nn.functional.embedding(p, table, sparse=True)
            return i, p, x[i].sum(-1), weights

        args = (cuda_tensor(4096, 512), cuda_tensor(31), cuda_tensor(32, 512))
        for fn in (computed, masked, copied, loaded, looked_up):
            for checks in (False, True):
                with self.subTest(fn=fn.__name__, checks=checks):
                    with config.patch(assert_indirect_indexing=checks):
                        code = helion_output_code(fn, *args, backend="cute")
                    self.assertEqual("aten.bucketize.Tensor(" in code, checks)
                    self.assertEqual("binary_search(" in code, not checks)

        # The only index here is a position, whose range the kernel knows.
        def histogram(x, edges, table):
            y = x[:, 0].contiguous()
            return table[:, 0].scatter_add(0, torch.bucketize(y, edges), y)

        with config.patch(assert_indirect_indexing=True):
            code = helion_output_code(histogram, *args, backend="cute")
        self.assertIn("binary_search(", code)

    def test_indices_are_stored_dense(self):
        # Inductor would store rows of 1042 with a stride of 1056. The search
        # then loops over [32, 1042], and a sum in chunks of 521 over [32, 2].
        def fn(x, edges, table):
            return table[torch.bucketize(x, edges)].sum(-1)

        x, edges, table = cuda_tensor(32, 1042), cuda_tensor(31), cuda_tensor(32)
        with config.patch(assert_indirect_indexing=False):
            code = helion_output_code(fn, x, edges, table)
        self.assertIn("in hl.tile(33344):", code)
        self.assertIn("empty_strided_cuda((32, 1042), (1042, 1), torch.int64)", code)

    def test_a_search_looks_ahead_up_to_two_thirds_of_a_wave_of_queries(self):
        # A wave has 2,048 threads for each of 152 SMs.
        for queries, edges, lookahead in (
            (4096, 4, True),
            (207530, 31, True),
            (207531, 31, False),
            (207530, 2**16, True),
        ):
            (source,) = helion_sources(
                torch.bucketize, cuda_tensor(queries), cuda_tensor(edges)
            )
            self.assertIn("binary_search(", source)
            self.assertEqual("lookahead=True" in source, lookahead)

    @skipUnlessBackends(["cute"])
    def test_untuned_cute_keeps_atens_search_where_no_probe_waits(self):
        # Its kernel would have the tile of every pointwise loop, 32 threads a block.
        for queries, edges, effort, searched in (
            (4096, 1, "none", False),
            (311297, 1, "none", False),
            # For few queries all three probes of three edges start at once,
            (4096, 3, "none", False),
            (4096, 4, "none", True),
            # and for many the second probe waits for the first.
            (311297, 2, "none", True),
            (4096, 1, "quick", True),
        ):
            with self.subTest(queries=queries, edges=edges, effort=effort):
                code = helion_output_code(
                    torch.bucketize,
                    cuda_tensor(queries),
                    cuda_tensor(edges),
                    autotune_effort=effort,
                )
                self.assertEqual("binary_search(" in code, searched)

    def test_binary_search_matches_eager(self):
        def load(tensor, index):
            return tensor[index[0]]

        nan, inf = float("nan"), float("inf")
        with patch.object(bucketize_helper.hl, "load", load):
            for n in (1, 2, 4, 5, 128, 255, 256, 257, 1024):
                for nans in {0, 1, n // 2}:
                    # Two rows with equal edges and with NaNs at the end.
                    edges = torch.arange(2 * n).view(2, n) // 3 + 0.0
                    edges[:, 0] -= 1
                    edges[:, n - nans :] = nan
                    x = torch.cat(
                        [
                            edges,
                            edges - 1,
                            edges + 0.5,
                            edges.new([[nan, inf, -inf]] * 2),
                        ],
                        dim=1,
                    )
                    base = n * torch.arange(2).view(2, 1)
                    for right in (False, True):
                        want = torch.searchsorted(edges, x, right=right)
                        for ahead in (False, True):
                            got = bucketize_helper.binary_search(
                                x, edges.view(-1), n, 1, base, right, torch.int64, ahead
                            )
                            case = (n, nans, right, ahead)
                            self.assertTrue(torch.equal(got, want), case)

    def test_searchsorted_broadcast(self):
        def fn(x, edges):
            return torch.searchsorted(edges, x.expand(5, 17), side="right")

        (source,) = helion_sources(fn, cuda_tensor(17), cuda_tensor(5, 13))
        self.assertIn("13*tile_y.index", source)
        self.assertIn(".reshape([tile_y, 1])", source)
        self.assertIn("binary_search(", source)
        self.assertIn("out0[tile_y, tile_x]", source)

    def test_bucketize_dynamic(self):
        # Two of n edges have a static size and start at n - 2. No tile
        # index holds that offset ("Unsupported: dynamic_index").
        def search_a_slice_twice(x, edges):
            # The first search stores (x + 1), which gives the slice a layout.
            part = (x + 1)[edges.size(0) :][:2]
            return torch.bucketize(x, part), torch.bucketize(x, part, right=True)

        def search_a_half_slice(x, edges):
            # No kernel rounds the slice for ATen, which would load at n, too.
            part = (x.half() + 1)[edges.size(0) :][:2]
            return torch.bucketize(part, x.int())

        mode, n = symbolic_size(28)
        x, edges = cuda_tensor(64, mode=mode), cuda_tensor(n, mode=mode)
        for fn in (
            lambda x, edges: torch.bucketize(x, edges),
            # Nor does one convert n edges, "Unsupported: dynamic_shape".
            lambda x, edges: torch.bucketize(x.double(), edges),
            lambda x, edges: torch.bucketize(edges, x.double()),
            search_a_half_slice,
            lambda x, edges: torch.bucketize(x, edges[-2:]),
            lambda x, edges: torch.bucketize(edges[-2:], x),
            lambda x, edges: torch.bucketize(x, (x + 1)[edges.size(0) :][:2]),
            lambda x, edges: torch.bucketize((x + 1)[edges.size(0) :][:2], x),
            search_a_slice_twice,
        ):
            # Tuned, for which CuTe takes a search in two edges, too.
            code = helion_output_code(fn, x, edges, autotune_effort="quick")
            self.assertIn("aten.bucketize.Tensor(", code)
            self.assertNotIn("binary_search(", code)
        # A static input takes the dtype of n edges in the kernel that computes it.
        # ATen would convert it in a kernel of its own.
        code = helion_output_code(
            lambda x, edges: torch.bucketize(x.sigmoid(), edges),
            x,
            cuda_tensor(n, dtype=torch.float64, mode=mode),
        )
        self.assertRegex(code, r" = \w+\.to\(torch\.float64\)\n")
        # A row of a computed tensor starts where the tile index says.
        code = helion_output_code(
            lambda x, edges: torch.bucketize(x, (x + 1).view(8, 8)[2]), x, edges
        )
        self.assertIn("binary_search(", code)

    @skipUnlessBackends(["triton"])
    def test_triton_searches_only_with_tuning(self):
        # Without it the kernel would have the tile of a pointwise loop
        # (_outruns_untuned_kernel()).
        for effort, searched in (("none", False), ("quick", True), ("full", True)):
            with self.subTest(effort):
                code = helion_output_code(
                    torch.bucketize,
                    cuda_tensor(4096),
                    cuda_tensor(1023),
                    backend="triton",
                    autotune_effort=effort,
                )
                self.assertEqual("binary_search(" in code, searched)
                self.assertEqual("aten.bucketize.Tensor(" in code, not searched)

    @skipUnlessBackends(["triton"])
    def test_aten_searches_promoted_queries(self):
        def code(x, edges):
            return helion_output_code(
                lambda x, edges: torch.bucketize(x + 0.0001, edges),
                x,
                edges,
                backend=_get_backend(),
            )

        # The kernel that computes x + 0.0001 stores the fp64 that ATen compares
        # with fp64 edges, instead of fp32 for ATen to convert.
        promoted = code(cuda_tensor(64), cuda_tensor(1, dtype=torch.float64))
        self.assertIn("aten.bucketize.Tensor(", promoted)
        self.assertIn(".to(torch.float64)", promoted)

    @skipUnlessBackends(["cute"])
    def test_a_16_bit_value_is_searched_as_computed(self):
        def code(fn, *dtypes):
            args = [
                cuda_tensor(n, dtype=t) for n, t in zip((64, 5), dtypes, strict=True)
            ]
            text = helion_output_code(fn, *args, backend="cute")
            self.assertNotIn("aten.bucketize.Tensor(", text)
            return text

        def beside(y, edges):
            return torch.bucketize(y, edges) - y.float()

        half, eps = torch.float16, 2**-12
        # The search and the subtraction take one value.
        text = code(lambda x, edges: beside(x + eps, edges), half, half)
        self.assertRegex(text, r"(tmp\d+) = tmp\d+ \+ tmp\d+\n.*binary_search\(\1, ")
        self.assertRegex(text, r"binary_search\((tmp\d+), (?s:.*) - \1\n")
        self.assertEqual(text.count(".to(torch.float16)"), 0)
        # A cast of the program rounds for both, and so does the conversion of
        # bucketize itself.
        rounded = r"\.to\(torch\.float16\)\n *(tmp\d+) = tmp\d+\.to\(torch\.float32\)"
        text = code(
            lambda x, edges: beside((x + eps).half(), edges), torch.float32, half
        )
        self.assertRegex(text, rounded + r"\n.*binary_search\(\1, (?s:.*) - \1\n")
        text = code(torch.bucketize, torch.int64, half)
        self.assertRegex(text, rounded + r"\n.*binary_search\(\1, ")

    @skipUnlessBackends(["cute"])
    def test_a_16_bit_value_behind_a_reduction_is_stored_as_the_edges(self):
        def fn(x, edges):
            return torch.bucketize(x.amax(-1) + 2**-12, edges)

        x = cuda_tensor(64, 512, dtype=torch.float16)
        for dtype, stored in (
            (torch.float16, r"tmp\d+\.to\(torch\.float16\)\n"),
            (torch.float32, r"tmp\d+\n"),
        ):
            reduction, search = helion_sources(fn, x, cuda_tensor(4, dtype=dtype))
            self.assertRegex(reduction, r"out0\[tile_x\] = " + stored)
            self.assertIn("binary_search(", search)

    @skipUnlessBackends(["cute"])
    def test_aten_searches_computed_16_bit_edges(self):
        # As computed, 1 + 2**-12 is behind the edge that holds it, 1 in fp16.
        x, edges = (cuda_tensor(64, dtype=torch.float16) for _ in range(2))
        eps = 2**-12
        for search, in_kernel in (
            (lambda x, _: torch.searchsorted(y := x + eps, y), False),
            (lambda x, _: torch.searchsorted(y := x + eps, y.flip(0)), False),
            (lambda x, _: torch.bucketize((y := x + eps).flip(0), y), False),
            (
                lambda x, _: torch.searchsorted(
                    (y := x + eps).flip(0).sort().values, y
                ),
                False,
            ),
            (lambda x, _: torch.searchsorted((y := x + eps).cumsum(0), y), False),
            (lambda x, edges: torch.bucketize(edges, x * 2), False),
            (lambda x, _: torch.searchsorted(y := x.float() + eps, y), True),
            (lambda x, edges: torch.searchsorted(edges, x + eps), True),
        ):
            text = helion_output_code(search, x, edges, backend="cute")
            self.assertEqual("binary_search(" in text, in_kernel, text)

    @skipUnlessBackends(["cute"])
    def test_aten_rejects_an_unknown_side(self):
        def search(side):
            return lambda x, edges: torch.searchsorted(edges, x, side=side)

        args = [cuda_tensor(n) for n in (64, 5)]
        for side, searched in (("left", True), ("right", True), ("middle", False)):
            with self.subTest(side=side):
                code = helion_output_code(search(side), *args, backend="cute")
                self.assertEqual("binary_search(" in code, searched, code)
                self.assertEqual("side='middle'" in code, not searched, code)

    @skipUnlessBackends(["cute"])
    def test_aten_rejects_too_many_edges_for_int32(self):
        def bucketize(x, edges):
            return torch.bucketize(x, edges, out_int32=True)

        def searchsorted(x, edges):
            return torch.searchsorted(edges, x, out_int32=True)

        for fn in (bucketize, searchsorted):
            for n, searched in ((2**31 - 2, True), (2**31 - 1, False)):
                with self.subTest(fn=fn.__name__, n=n):
                    with FAKE_MODE:
                        edges = cuda_tensor(1).expand(n)
                    code = helion_output_code(
                        fn, cuda_tensor(64), edges, backend="cute"
                    )
                    self.assertEqual("binary_search(" in code, searched, code)
                    self.assertEqual("out_int32=True" in code, not searched, code)

    @skipUnlessBackends(["cute"])
    def test_calls_with_keywords(self):
        # A pass of the user can write a call so.
        def keywords(graph):
            for target, kept in ((BUCKETIZE, 1), (SEARCH, 0)):
                names = [argument.name for argument in target._schema.arguments]
                for node in graph.find_nodes(op="call_function", target=target):
                    named = dict(zip(names[kept:], node.args[kept:], strict=False))
                    node.args, node.kwargs = node.args[:kept], named | node.kwargs

        for fn in (torch.bucketize, lambda x, edges: torch.searchsorted(edges, x)):
            code = helion_output_code(
                fn,
                cuda_tensor(64),
                cuda_tensor(5),
                backend="cute",
                post_grad_custom_pre_pass=keywords,
            )
            self.assertIn("binary_search(", code)

    def test_query_views(self):
        # Keep ATen for bitcasts ("Unsupported: to_dtype_bitcast").
        x, edges = cuda_tensor(7)[:6], cuda_tensor(4)

        def search(view):
            return lambda x, edges: torch.bucketize(view(x), edges)

        for view, searched in (
            (lambda x: x.as_strided((2, 3), (1, 2)), True),
            (lambda x: x.narrow(0, 1, 2), True),
            (lambda x: x.as_strided((3,), (3,)), True),
            (lambda x: x[1:3].as_strided((3,), (0,), 6), True),
            (lambda x: x.view(torch.int32), False),
            (lambda x: (x + 1).view(torch.int32), False),
            (lambda x: (x.short() + 1).view(torch.float16), False),
        ):
            with self.subTest(searched=searched):
                code = helion_output_code(search(view), x, edges)
                self.assertEqual("binary_search(" in code, searched)

    def test_a_replaced_lowering_sees_every_search(self):
        # A sorter keeps ATen, but only after the lowering that was there.
        seen = []

        def declining(a, b, **kwargs):
            seen.append(sorted(kwargs))

        with patch.dict(user_lowerings, {BUCKETIZE: declining, SEARCH: declining}):
            register_lowerings()
            code = helion_output_code(
                lambda x, edges, order: (
                    torch.searchsorted(edges, x, sorter=order),
                    torch.bucketize(x, edges),
                ),
                cuda_tensor(17),
                cuda_tensor(9),
                cuda_tensor(9, dtype=torch.int64),
            )
        self.assertEqual(len(seen), 2)
        self.assertIn("aten.searchsorted.Tensor(", code)
        self.assertIn("binary_search(", code)

    def test_searchsorted_wide_base(self):
        with FAKE_MODE:
            edges = cuda_tensor(2**31 + 2, dtype=torch.int8).as_strided(
                (2, 2), (2**31, 1)
            )
        code = helion_output_code(
            lambda x, edges: torch.searchsorted(edges, x, out_int32=True),
            cuda_tensor(2, 1, dtype=torch.int8),
            edges,
            autotune_effort="quick",
        )
        self.assertIn("aten.searchsorted.Tensor(", code)

    def test_searchsorted_sorter(self):
        code = helion_output_code(
            lambda x, edges, order: torch.searchsorted(edges, x, sorter=order),
            cuda_tensor(17),
            cuda_tensor(9),
            cuda_tensor(9, dtype=torch.int64),
        )
        self.assertIn("aten.searchsorted.Tensor(", code)


class TestIndexWidening(TestCase):
    @skipUnlessBackends(["triton"])
    def test_randn_and_randint_share_the_offset(self):
        # The two helpers in one kernel take the same offset and separate seeds.
        def fn(x):
            return torch.randn_like(x) + torch.randint(3, x.shape, device=x.device)

        (source,) = helion_sources(fn, cuda_tensor(17), backend="triton")
        self.assertIn("randn(tmp0, tmp1)", source)
        self.assertIn("randint64(tmp3, tmp1, 0, 3)", source)
        # Run the imported helper on the wrapped int32 offsets directly
        # instead of allocating more than 2**31 elements.
        seed = torch.tensor(1234567890123)
        offsets = torch.tensor([2**31 - 1, 2**31, 2**32 - 1])
        with cpu_render_target():
            module = PyCodeCache.load(source)
            bound = cpu_bind(module.kernel, (seed, torch.tensor(1), torch.empty(17)))
            torch.testing.assert_close(
                run_cpu_reference(bound, module.randn, (seed, offsets.int())),
                run_cpu_reference(bound, module.randn, (seed, offsets)),
                atol=0,
                rtol=0,
            )

    def test_sum_without_values(self):
        # 2**30*x + 2**30*y + (2**30 + 1)*tmp0 prints its terms without the
        # value first: each fits int32, but their sum, taken in int32 before the
        # int64 value joins, reaches 2**31, so the tile indices widen.
        graph = GraphLowering(torch.fx.symbolic_trace(lambda x: x + 1))
        with V.set_graph_handler(graph):
            kernel = HelionKernel({"y": 2, "x": 2}, features=features(4))
            with V.set_kernel_handler(kernel):
                value = kernel.cse.generate(
                    kernel.compute, "src", dtype=torch.int64, shape=("tile_y", "tile_x")
                )
                tmp = sympy_index_symbol(str(value))
                kernel.indirect[tmp] = value
                x, y = kernel.symbols["x"], kernel.symbols["y"]
                index = 2**30 * x + 2**30 * y + (2**30 + 1) * tmp
                self.assertEqual(
                    kernel.index_tensor_expr(index, ["y", "x"]),
                    "1073741824*tile_x.index.to(torch.int64)"
                    " + 1073741824*tile_y.index.reshape([tile_y, 1]).to(torch.int64)"
                    " + 1073741825*tmp0",
                )

    def test_scalar_value(self):
        # A 0-d value, as in x.repeat(2**26).view(-1, 4).gather(0, i) with one
        # i, does not promote the int32 tile index it is added to: in int32,
        # (tile_x.index + 4*tmp0) % 100 wraps for tmp0 = 2**29.
        graph = GraphLowering(torch.fx.symbolic_trace(lambda x: x + 1))
        with V.set_graph_handler(graph):
            kernel = HelionKernel({"x": 4}, features=features(4))
            with V.set_kernel_handler(kernel):
                value = kernel.cse.generate(
                    kernel.compute, "src", dtype=torch.int64, shape=()
                )
                tmp = sympy_index_symbol(str(value))
                kernel.indirect[tmp] = value
                x = kernel.symbols["x"]
                index = ModularIndexing(x + 4 * tmp, 1, 100)
                self.assertEqual(
                    kernel.index_tensor_expr(index, ["x"]),
                    "((tile_x.index.to(torch.int64) + 4*tmp0) % 100)",
                )


class TestMisplacesATerm(TestCase):
    @skipIfRefEager("reads the shapes while the Triton code is generated")
    @skipUnlessBackends(["triton"])
    def test_finds_the_terms_that_helion_misplaces(self):
        """The sum of each two operands over four tiles, against the dims where
        Helion puts the operand of the lower rank."""
        place = TileStrategyDispatch.broadcast_expand_dims
        scope = ("z0_", "y", "r0_", "x")
        found = []

        def place_all(dispatch, source, tiles):
            for i, j in itertools.product(range(1, 16), repeat=2) if not found else ():
                higher, lower = ([k for k in range(4) if n >> k & 1] for n in (i, j))
                top, first = higher[0], lower[0]
                if top >= first:
                    continue
                shape = tuple(tiles[k] if k in lower else 1 for k in range(first, 4))
                total = tuple(
                    tiles[k] if k in higher or k in lower else 1 for k in range(top, 4)
                )
                parts = place(dispatch, shape, total) or [":"] * len(total)
                dims = [top + k for k, part in enumerate(parts) if part == ":"]
                misplaced = any(dims[k - first] != k for k in lower)
                a, b = sympy.symbols("a b")
                term_axes = {
                    a: [scope[k] for k in higher],
                    b: [scope[k] for k in lower],
                }
                self.assertEqual(
                    misplaces_a_term(a + 8 * b, term_axes, scope), misplaced, term_axes
                )
                found.append(misplaced)
            return place(dispatch, source, tiles)

        @helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
        def shifted(x: torch.Tensor, out: torch.Tensor) -> None:
            for tiles in hl.tile(out.shape):
                out[tiles] = x[tiles] + tiles[3].index

        with patch.object(TileStrategyDispatch, "broadcast_expand_dims", place_all):
            x = torch.zeros(4, 4, 4, 4)
            shifted.bind((x, x.clone())).to_triton_code()
        self.assertEqual((len(found), sum(found)), (70, 4))

    def test_terms_join_in_the_order_of_the_printer(self):
        z, y, r, x = sympy.symbols("z y r x")
        scope = ("z0_", "y", "r0_", "x")
        term_axes = {
            symbol: [axis] for symbol, axis in zip((z, y, r, x), scope, strict=True)
        }
        # The coefficients order the terms.
        for index, misplaced in (
            (z + 8 * r + 64 * x + 512 * y, True),
            (r + 8 * x + 64 * y + 512 * z, False),
            (z + 8 * y + 64 * r + 512 * x, False),
            (z + 8 * x + 64 * r + 512 * y, True),
            # The last axis has no 1 behind it.
            (z + 8 * x + 64 * y + 512 * r, False),
            # A quotient or a remainder is a sum of its own.
            (x + 8 * FloorDiv(z + 7 * r, 2) + 64 * y, True),
            (x + 8 * ModularIndexing(z + 7 * r, 1, 4) + 64 * y, True),
            (x + 8 * FloorDiv(z + 7 * y, 2) + 64 * r, False),
        ):
            with self.subTest(index=str(index)):
                self.assertEqual(misplaces_a_term(index, term_axes, scope), misplaced)


@z0_axis
class TestIndexTensorExpr(TestCase):
    """index_tensor_expr() writes a flat index in the printer's order; the CuTe
    backend moves a flat gather's lane last where the reordering keeps each
    add's dtype and value (flat_gather_lane.reassociate_flat_gather_lanes(),
    whose tests, the declines among them, are in
    test_cute_flat_gather_sink.py)."""

    def check(self, index_of, expected):
        graph = GraphLowering(torch.fx.symbolic_trace(lambda x: x + 1))
        with V.set_graph_handler(graph):
            sizes = {"z0_": 128, "y": 4, "x": 160}
            kernel = HelionKernel(sizes, features=features(128 * 4 * 160))
            with V.set_kernel_handler(kernel):
                # A gathered index read from a tensor (an embedding's), [tile_y].
                value = kernel.cse.generate(
                    kernel.compute, "src", dtype=torch.int64, shape=("tile_y",)
                )
                tmp = sympy_index_symbol(str(value))
                kernel.indirect[tmp] = value
                symbols = kernel.symbols
                index = index_of(symbols["z0_"], symbols["y"], symbols["x"], tmp)
                self.assertEqual(kernel.index_tensor_expr(index, list(sizes)), expected)

    def test_the_printers_order(self):
        # The H/W-swapped operand of better-benchmark's sum_9683f50f2dcf, read
        # flat: the innermost tile's index first, as the printer writes it.
        self.check(
            lambda z, y, x, tmp: (
                x + 160 * FloorDiv(y, 2) + 4480 * ModularIndexing(y, 1, 2) + 125440 * z
            ),
            "tile_x.index + 160*(tile_y.index.reshape([tile_y, 1]) // 2)"
            " + 4480*((tile_y.index.reshape([tile_y, 1]) % 2))"
            " + 125440*tile_z.index.reshape([tile_z, 1, 1])",
        )

    def test_a_rest_whose_partial_sums_may_wrap_widens(self):
        # A term read from a tensor beside int32 terms whose sum fits int32
        # but whose partial sums need not: -2**31 - 8*((y + 1) // 2) leaves
        # it before 64*((y + 4) // 3) brings it back, and 16*tmp0 (int64) can
        # join between them (the index 56 of x = 0, y = 1, tmp0 = 2**27 read
        # as 4294967352). The tile indices widen to int64, so no order wraps:
        # neither the printer's nor the CuTe backend's reassociated one.
        self.check(
            lambda z, y, x, tmp: (
                x - 2**31 - 8 * FloorDiv(y + 1, 2) + 16 * tmp + 64 * FloorDiv(y + 4, 3)
            ),
            "((-2147483648) + tile_x.index.to(torch.int64)"
            " + (-8)*((1 + tile_y.index.reshape([tile_y, 1]).to(torch.int64)) // 2)"
            " + 16*tmp0.reshape([tile_y, 1])"
            " + 64*((4 + tile_y.index.reshape([tile_y, 1]).to(torch.int64)) // 3))"
            ".expand(tile_z, tile_y, tile_x)",
        )

    def test_a_value_in_a_nested_sum_widens(self):
        # The same sum inside a ModularIndexing, whose dividend wraps the
        # same way before 16*tmp0 joins (56 % 257 read as 4294967352 % 257,
        # 57): the tile indices widen too.
        self.check(
            lambda z, y, x, tmp: ModularIndexing(
                x - 2**31 - 8 * FloorDiv(y + 1, 2) + 16 * tmp + 64 * FloorDiv(y + 4, 3),
                1,
                257,
            ),
            "((((-2147483648) + tile_x.index.to(torch.int64)"
            " + (-8)*((1 + tile_y.index.reshape([tile_y, 1]).to(torch.int64)) // 2)"
            " + 16*tmp0.reshape([tile_y, 1])"
            " + 64*((4 + tile_y.index.reshape([tile_y, 1]).to(torch.int64)) // 3))"
            " % 257)).expand(tile_z, tile_y, tile_x)",
        )

    def test_a_rest_whose_partial_sums_fit_stays_int32(self):
        # The same kind of rest with no negative term but the constant (8*y):
        # every partial sum of the int32 terms stays in [-2**31, -2**31 +
        # 24], so nothing widens.
        self.check(
            lambda z, y, x, tmp: x - 2**31 + 8 * y + 16 * tmp,
            "((-2147483648) + tile_x.index + 8*tile_y.index.reshape([tile_y, 1])"
            " + 16*tmp0.reshape([tile_y, 1])).expand(tile_z, tile_y, tile_x)",
        )


class TestSplitLowPart(TestCase):
    """split_low_part(): what of an index cannot carry into the rest leaves its
    comparisons (HelionKernel.compare_high_part())."""

    def test_splits(self):
        r, y, x = (sympy_index_symbol(name) for name in ("r0_index", "y", "x"))
        ranges = {
            r: ValueRanges(0, 143),
            y: ValueRanges(0, 15),
            x: ValueRanges(0, 999),
        }
        back = ModularIndexing(y - 1, 1, 16)
        cases = (
            # An rdim of 144 in groups 144 apart, and in groups 288 apart.
            (r + 144 * x, 55296, (x, 144, r)),
            (r + 288 * x, 55296, (x, 288, r)),
            # An offset goes where it fits: 7 with r in groups 288 apart, a
            # pad's -144 with the multiples of 144.
            (r + 288 * x + 7, 55296, (x, 288, r + 7)),
            (r + 144 * x - 144, 55296, (x - 1, 144, r)),
            # Two tiles below a third, a strided one, a group read backwards.
            (r + 144 * y + 2304 * x, 4608, (x, 2304, r + 144 * y)),
            (4 * y + 64 * x, 1024, (x, 64, 4 * y)),
            (r - 144 * x, 55296, (-x, 144, r)),
            # The other tiles by quotient and modulo, as a flattened axis.
            (
                r + 144 * ModularIndexing(x, 1, 8) + 1152 * FloorDiv(x, 8),
                2304,
                (FloorDiv(x, 8), 1152, r + 144 * ModularIndexing(x, 1, 8)),
            ),
            # The low part may carry: groups overlap, start 7 elements in or 96
            # before their multiple, or the modulus cuts a group.
            (r + 100 * x, 55296, None),
            (r + 144 * x + 7, 55296, None),
            (r + 144 * x - 96, 55296, None),
            (r + 144 * x, 55260, None),
            (r, 80, None),
            # (y - 1) % 16 at y = 0 is -1 to bound_sympy() and 15 as printed.
            (4 + 4 * back + 64 * x, 1024, None),
            (r + 144 * back + 144, 1152, None),
            # So are x // -2 and a remainder by -3.
            (2 + 64 * x - ModularIndexing(r, -2, 3), 1024, None),
            (64 * x + ModularIndexing(r, 1, -3), 1024, None),
        )
        for index, whole, expected in cases:
            split = split_low_part(index, whole, ranges)
            self.assertEqual(split, expected, f"{index} by {whole}")
            if split is not None:
                high, step, low = split
                self.assertEqual(sympy.expand(step * high + low - index), 0)

    @staticmethod
    def rms_of_groups(*parts: torch.Tensor) -> torch.Tensor:
        y = torch.cat(parts, 1).view(64, -1, 32)
        return y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)

    def test_a_group_is_in_one_part_of_a_cat(self):
        # An RMSNorm over groups of 32 values of three tensors side by side: 4,
        # 8 and 4 groups. One mask for each group, over tile_x alone.
        parts = [cuda_tensor(64, size) for size in (128, 256, 128)]
        (source,) = helion_sources(self.rms_of_groups, *parts)
        self.assertIn("for tile_y, tile_x in hl.tile([64, 16]):", source)
        self.assertIn(" = (tile_x.index).to(torch.int64)", source)
        for load in ("in0", "in1", "in2"):
            self.assertRegex(
                source,
                load + r", \[[^\n]*slice\(None\)\], extra_mask=[^\n]*tile_x, 1\]",
            )

        def lane_comparisons(source: str) -> list[str]:
            """The comparisons of (hl.arange(rdim) + 32*tile_x.index...)."""
            (lane,) = re.findall(r"(tmp\d+) = \(hl\.arange\(rdim\) \+ 32", source)
            return re.findall(rf"(tmp\d+) = {lane} (?:<|>=)", source)

        self.assertEqual(lane_comparisons(source), [])
        # Parts of 100 and 412 values cut the fourth group: its lanes ask.
        parts = [cuda_tensor(64, size) for size in (100, 412)]
        (source,) = helion_sources(self.rms_of_groups, *parts)
        self.assertGreater(
            max(
                len(re.findall(rf"\b{name}\b", source))
                for name in lane_comparisons(source)
            ),
            1,
        )

    def test_a_group_of_a_cat_cuts_no_tile(self):
        # tile_x.index < 16 of 32 groups is one mask for each rdim, and no cut of
        # tile_x into two segments (HelionKernel.pointwise_segments()), whose kernel
        # would hold the norm twice. So for the variances of 12 groups of 3136, whose
        # rdim is a loop: one for the groups of both parts.
        parts = [cuda_tensor(64, 512) for _ in range(2)]
        (source,) = helion_sources(self.rms_of_groups, *parts)
        self.assertIn("for tile_y, tile_x in hl.tile([64, 32]):", source)
        self.assertEqual(source.count("torch.sum("), 1)
        parts = [cuda_tensor(64, 3136 * groups) for groups in (4, 8)]
        (source,) = helion_sources(
            lambda a, b: torch.cat([a, b], 1).view(64, 12, 3136).var(-1),
            *parts,
        )
        self.assertIn("for tile_y, tile_x in hl.tile([64, 12]):", source)
        self.assertEqual(source.count("for tile_r in hl.tile("), 1)

    def test_two_batches_are_segments_of_their_rows(self):
        # The rows of cat([a, b]), two [8, 256, 3000] batches, are one axis of 4096.
        # Its cut is x // 256 < 8: the kernel tiles the 2048 rows of a part, and
        # reads and writes both as views. One tile over all rows loaded each part
        # behind a mask, and selected between them for every element.
        def fn(a, b):
            z = torch.cat([a.relu(), b.relu()])
            return z, z.mean(-1)

        parts = [cuda_tensor(8, 256, 3000) for _ in range(2)]
        (source,) = helion_sources(fn, *parts)
        self.assertIn("for tile_x in hl.tile(2048):", source)
        self.assertNotIn("torch.where", source)
        self.assertEqual(len(re.findall(r" = in\d\[tile_x, :\]\n", source)), 2)
        self.assertEqual(len(re.findall(r"out\d\[tile_x, :\] = ", source)), 2)

    @skipUnlessBackends(["cute"])
    @skipUnlessCuteAvailable("the refused configs are the CuTe backend's")
    def test_parts_beside_an_update_in_place_keep_one_tile(self):
        # The joined rows, times w, are stored over w, and each is centered. A view
        # of w for each part would be another tensor to CuTe, and one that may overlap
        # the rest where an unversioned AOT bundle may hold the code: no config of a
        # row of 2048 compiles there ("synthetic-lane reduction would reorder a
        # potentially aliasing write").
        def fn(a, b, w):
            z = torch.cat([a, b]) * w
            w.copy_(z)
            return z - z.mean(-1, keepdim=True)

        parts = [cuda_tensor(16, 2048) for _ in range(2)]
        (source,) = helion_sources(fn, *parts, cuda_tensor(32, 2048))
        self.assertIn("for tile_x in hl.tile(32):", source)
        self.assertEqual(source.count("extra_mask="), 2)
        kernel = PyCodeCache.load(source).kernel
        shapes = {
            name: (16 if f"hl.load({name}," in source else 32, 2048)
            for name in re.findall(r"(\w+): torch\.Tensor", source)
        }
        with cpu_target():
            bound = cpu_bind(kernel, [torch.empty(shape) for shape in shapes.values()])
            self.assertIn(
                "_helion_kernel", bound.to_code(bound.config_spec.default_config())
            )

    def test_parts_stored_through_one_parameter_keep_one_tile(self):
        # The cat of two [2, 64, 2, 64] parts is stored as it is and transposed, beside
        # the maximum of each row. No view over the rows reads the transposed store, so
        # two segments of 256 rows would store flat through one parameter. CuTe refused
        # the default config of that ("threads sharing a tile axis race on a tensor in a
        # body a later pass rewrites").
        def fn(a, b):
            z = torch.cat([a + 1, b])
            return z.amax(-1), z.transpose(0, 1).contiguous(), z

        parts = [cuda_tensor(2, 64, 2, 64) for _ in range(2)]
        metrics.reset()
        (source,) = helion_sources(fn, *parts)
        self.assertIn("for tile_x in hl.tile(512):", source)
        self.assertEqual(source.count("extra_mask="), 2)
        # The kernel of the declined segments does not count.
        self.assertEqual(metrics.generated_kernel_count, 1)

    def test_a_rolled_reduction_of_two_batches_keeps_one_loop(self):
        # A reduction that loops over tile_r is cut only where the index itself is
        # compared, as in cat([x[:, :1], y], 1): x // 16 < 4 leaves one loop over
        # tile_r with both parts behind masks, where a loop for each part would
        # stand twice in the kernel.
        def fn(a, b):
            z = torch.cat([a.relu(), b.relu()])
            return z, z.mean(-1)

        parts = [cuda_tensor(4, 16, 70000) for _ in range(2)]
        rolled, final = helion_sources(fn, *parts)
        self.assertEqual(rolled.count("for tile_r in hl.tile("), 1)
        self.assertIn("extra_mask=", rolled)
        self.assertNotIn("tile_r", final)

    @z0_axis
    def test_segments_of_a_dim_that_a_store_moves(self):
        # Parts of [16, maps, rows, 60], joined and stored with the maps behind their
        # rows. Inductor tiles maps and rows as one axis, which the store reads as
        # y // 32 and y % 32: the kernel tiles both dims again
        # (HelionKernel.axis_splits()), and in the segments of equal parts, too.
        def fn(*parts):
            z = torch.cat([part[..., :60] for part in parts], 1)
            return z.view(16, -1, 32, 60).permute(0, 2, 1, 3).contiguous()

        for shapes, tiles, stores in (
            # Cut at 64 of 128.
            ([(2, 32)] * 2, "[16, 2, 32, 60]", 2),
            # In a segment of 32, y // 32 is a constant.
            ([(2, 16)] * 4, "[16, 32, 60]", 4),
            # Cut at 64 of 160: no equal segments.
            ([(2, 32), (3, 32)], "[16, 5, 32, 60]", 1),
        ):
            with self.subTest(shapes=shapes):
                parts = [cuda_tensor(16, *shape, 64) for shape in shapes]
                (source,) = helion_sources(fn, *parts)
                self.assertIn(f"in hl.tile({tiles}):", source)
                views = re.findall(r"out\d\[tile_\w+(?:, tile_\w+)+\] = ", source)
                self.assertEqual(len(views), stores)

    @z0_axis
    def test_unequal_maps_leave_the_segments_of_another_cat(self):
        # cat([a, b], 1) cuts 128 rows at 64, into two segments. The cut of
        # cat([c, d], 1), 2 and 6 maps of 16 rows, at 32, as y // 16 < 2, leaves them
        # alone, and that cat keeps its masks.
        def fn(a, b, c, d):
            return torch.cat([a, b], 1) * torch.cat([c, d], 1).view(16, 128, 300)

        parts = [cuda_tensor(16, 64, 300) for _ in range(2)]
        maps = [cuda_tensor(16, count, 16, 300) for count in (2, 6)]
        (source,) = helion_sources(fn, *parts, *maps)
        self.assertIn("in hl.tile([16, 64, 300]):", source)
        self.assertEqual(
            len(re.findall(r"out\d\[tile_\w+(?:, tile_\w+)+\] = ", source)), 2
        )

    def test_cuts_of_an_index_come_before_those_of_a_quotient(self):
        # Of 128 rows and 64 columns: x < 64, y < 32 and x // 16 < 2, by their cuts.
        halves = {"x": [64], "y": [32]}
        graph = GraphLowering(torch.fx.symbolic_trace(lambda x: x + 1))
        for plain, quotient, expected in (
            ({"x": [64]}, {"x": [32]}, ("x", [(0, 64), (64, 128)], False)),
            ({}, {"x": [64]}, ("x", [(0, 64), (64, 128)], False)),
            ({"y": [8]}, {"x": [64]}, ("x", [(0, 64), (64, 128)], False)),
            # Two axes in equal parts have no segments, and a cut of x that leaves its
            # parts unequal does not decide for y.
            (halves, {}, None),
            (halves, {"x": [32]}, None),
            ({}, halves, None),
        ):
            with (
                self.subTest(plain=plain, quotient=quotient),
                V.set_graph_handler(graph),
            ):
                kernel = HelionKernel(
                    {"y": sympy.Integer(64), "x": sympy.Integer(128)},
                    features=features(64 * 128),
                )
                for cuts, noted in (
                    (plain, kernel.axis_cuts),
                    (quotient, kernel.quotient_cuts),
                ):
                    noted.update({a: OrderedSet(at) for a, at in cuts.items()})
                self.assertEqual(kernel.pointwise_segments(), expected)

    def test_segments_fit_the_buffer_slots_of_metal(self):
        # Every segment has views of its own: four parts, their output and the six
        # tensors added to them are 32 buffers of the shader, one more than Metal binds
        # (and 36 parameters, four of which no segment reads). That kernel keeps one
        # tile and its 11 tensors. With three tensors added, the parameters are 24.
        def fn(*tensors):
            z = torch.cat(tensors[:4])
            for tensor in tensors[4:]:
                z = z + tensor
            return z

        parts = [cuda_tensor(64, 300) for _ in range(4)]
        for count, rows in ((3, 64), (6, 256)):
            with self.subTest(count=count):
                added = [cuda_tensor(256, 300) for _ in range(count)]
                (source,) = helion_sources(fn, *parts, *added, backend="metal")
                self.assertIn(f"in hl.tile([{rows}, 300]):", source)
                signature = source[
                    source.index("def kernel(") : source.index("-> None")
                ]
                self.assertLessEqual(
                    signature.count("torch.Tensor"), MAX_DIRECT_BUFFER_SLOTS
                )

    def test_a_cat_beside_the_sum_of_one_is_stored_whole(self):
        # The sum reads the first cat back from what the kernel stores of it: the
        # kernel names an rdim of 768, and no other of 512 or 256 for the second cat
        # (HelionScheduling.rdim_segments()).
        def fn(a, b, c, d):
            x = torch.cat([a, b], -1)
            return x, torch.cat([c, d], -1) * x.float().mean(-1, keepdim=True)

        parts = [cuda_tensor(64, size, dtype=torch.bfloat16) for size in (512, 256)]
        (source,) = helion_sources(fn, *parts, *parts)
        self.assertIn("out1[tile_x, :] = ", source)
        self.assertNotRegex(source, r"\d+:\d+\]")

    def test_an_inspected_group_counts_once(self):
        # A variance over groups of 2048 is emitted to tell what it needs of its rdim,
        # to tell whether it would loop with r in its comparisons, and for good:
        # metrics.generated_kernel_count, which tests compare with the kernels a graph
        # launches, has one kernel.
        def fn(x):
            groups = torch.cat([x[:8], x[8:]], 1).view(8, 4, -1)
            return torch.var_mean(groups, -1)

        metrics.reset()
        options = {"split_reductions": False, "triton.multi_kernel": 1}
        (source,) = helion_sources(fn, cuda_tensor(16, 4096), **options)
        self.assertNotIn("for tile_r in", source)
        self.assertEqual(metrics.generated_kernel_count, 1)

    def test_a_comparison_stays_in_its_range(self):
        # (r - 32*x + 224).to(torch.uint8) < 160 is -x < -2, which is 254 in uint8,
        # and (r - 16*x + 112).to(torch.uint8) < 112 is -x < 0, where -1 is 255.
        def first(a, b):
            x, r = (torch.arange(n, device=a.device) for n in (8, 32))
            i = (224 - 32 * x[:, None] + r).to(torch.uint8)
            return torch.where(i < 160, a, b).sum(-1)

        def second(a, b):
            x, r = (torch.arange(n, device=a.device) for n in (8, 16))
            i = (112 - 16 * x[:, None] + r).to(torch.uint8)
            return torch.where(i < 112, a, b).sum(-1)

        # The product wraps in int64 at x = 2, where the minimum is no longer 3.
        def wraps(a, b):
            y, x = (torch.arange(n, device=a.device) for n in (3, 16))
            low = torch.minimum(x * (2**62 + 1), torch.full_like(x, 3))
            return torch.where(4 * y[:, None] + low < 4, a, b).sum(-1)

        (source,) = helion_sources(wraps, cuda_tensor(3, 1), cuda_tensor(16))
        self.assertRegex(source, r"(tmp\d+) = .*torch\.minimum\((.|\n)*= \1 < tmp")

        # The bound of these would be 2**63: an offset of -2**62 pairs, and the
        # pairs below 2**64.
        def third(a, b):
            x, r = (torch.arange(n, device=a.device) for n in (2, 16))
            i = (r - 8) * (2**60 + 2) + 16 + x[:, None]
            return torch.where(i <= 2**63 - 1, a, b).sum(-1)

        def fourth(a, b):
            x, r = (torch.arange(n, device=a.device) for n in (2, 16))
            i = (2 * r + x[:, None]).to(torch.uint64)
            return torch.where(i <= 2**64 - 1, a, b).sum(-1)

        args = cuda_tensor(2, 1), cuda_tensor(16)
        for fn in (third, fourth):
            (source,) = helion_sources(fn, *args)
            self.assertNotIn(f"hl.full([], {2**63}", source)
        for fn, sizes, index, bound in (
            (first, (8, 32), "(-1)*tile_x.index", -2),
            (second, (8, 16), "(-1)*tile_x.index", 0),
        ):
            args = cuda_tensor(*sizes), cuda_tensor(sizes[1])
            (source,) = helion_sources(fn, *args)
            self.assertIn(f" = ({index}).to(torch.int64)", source)
            self.assertIn(f" = hl.full([], {bound}, dtype=torch.int64)", source)

    def test_a_pointwise_kernel_compares_each_element(self):
        # It has no rdim to share a mask: the select of a cat of [n, 16, 32] and
        # [n, 8, 32] values over tiles of 24 and 32 is as without groups.
        def fn(a, w, b):
            scaled = (a.view(64, 16, 32) * w).view(64, 512)
            return torch.cat([scaled, b], 1)

        args = cuda_tensor(64, 512), cuda_tensor(32), cuda_tensor(64, 256)
        (source,) = helion_sources(fn, *args)
        self.assertIn(" = (tile_x.index + 32*tile_y.index", source)
        self.assertNotIn(" = (tile_y.index).to(torch.int64)", source)

    def test_a_comparison_leaves_one_value_in_an_rdim(self):
        # With r + 8*x < 128 as x < 16 the value is the same on all lanes of an
        # rdim, and its sum is 8 times the value (HelionKernel.reduce_one_value()).
        def fn(a, b):
            i = torch.arange(384, device=a.device).view(48, 8)
            return torch.where(i < 128, a, b).sum(-1)

        b = cuda_tensor(48, 1)
        (source,) = helion_sources(fn, b, b)
        self.assertIn(" = 8.0\n", source)
        self.assertNotIn("torch.sum(", source)
        # Also where another node of the kernel has the index than the one that
        # compares it.

        def apart(a, b):
            i = torch.arange(384, device=a.device).as_strided((48, 8), (8, 1))
            return torch.where(i < 128, a, b).sum(-1)

        (source,) = helion_sources(apart, b, b)
        self.assertIn(" = 8.0\n", source)
        self.assertNotIn("torch.sum(", source)
        # With an `a` that has the rdim one mask for each rdim is enough.
        (source,) = helion_sources(fn, cuda_tensor(48, 8), b)
        self.assertIn(" = (tile_x.index).to(torch.int64)", source)

        # Over 4 runs of 12 (tile_q, reduced behind the loop over tile_r).
        def runs(a, b):
            i = torch.arange(48 * 4 * 12, device=a.device).view(48, 4, 12)
            return torch.where(i < 1152, a[:, None], b[:, None]).sum((1, 2))

        a = cuda_tensor(48, 12)
        (source,) = helion_sources(runs, a, a)
        self.assertIn("(tile_r.index + 12*tile_q.index", source)
        self.assertNotIn(".expand(tile_x, tile_q, tile_r)", source)

        # In the segment of the first 32 of 64 x, where x + r is below 64.
        def segments(a, b, c):
            x = torch.arange(32, device=a.device)[:, None]
            r = torch.arange(8, device=a.device)
            chosen = torch.where(64 * (x // 3) + x + r < 128, a, b)
            return torch.cat([chosen, c.expand(32, 8)], 0).sum(-1)

        a = cuda_tensor(32, 1)
        (source,) = helion_sources(segments, a, a, a)
        self.assertIn("for tile_x in hl.tile(32):", source)
        self.assertRegex(source, r"= \(hl\.arange\(rdim\) \+ tile_x.*\+ 64\*\(tile_x")
        self.assertNotIn("(tile_x.index // 3).to(", source)

        # The pad's tile_x.index >= 32 would cut x into segments, and
        # 16*x + 2*r < 511 is true all over the first and false in the second.
        def constant_segments(a, b, c):
            i = torch.arange(0, 1024, 2, device=a.device).view(64, 8)
            tail = F.pad(c.expand(256), (256, 0)).view(64, 8)
            return (torch.where(i < 511, a, b) + tail).sum(-1)

        args = cuda_tensor(64, 1), cuda_tensor(64, 1), cuda_tensor(1)
        (source,) = helion_sources(constant_segments, *args)
        self.assertIn("for tile_x in hl.tile(64):", source)
        self.assertNotIn(".expand(tile_x, rdim)", source)


class TestSpanSubscript(TestCase):
    """HelionKernel.span_subscript(): a flat index that adds the innermost
    tile, with coefficient 1, to a multiple of its extent the other tiles
    select reads a view of spans of that extent."""

    def span(
        self, sizes, index, numel, dtype=torch.bfloat16, persistent=None, axes=None
    ):
        axes = list(sizes) if axes is None else axes
        graph = GraphLowering(torch.fx.symbolic_trace(lambda x: x + 1))
        with V.set_graph_handler(graph):
            total = 1
            for size in sizes.values():
                total *= size
            reduction = sizes.get("r0_")
            kernel = HelionKernel(
                sizes,
                features=SIMDKernelFeatures(
                    [],
                    sympy.Integer(total // (reduction or 1)),
                    sympy.Integer(reduction or 1),
                ),
                **(
                    {}
                    if persistent is None
                    else {"override_persistent_reduction": persistent}
                ),
            )
            buffer = InputBuffer(
                name="arg0_1",
                layout=FixedLayout(torch.device("cuda"), dtype, [numel], [1]),
            )
            with V.set_kernel_handler(kernel):
                found = kernel.span_subscript(buffer, index(**kernel.symbols), axes)
                # A store's subscript, and one with spans off, as store() asks
                # within a kernel emitted over segments.
                stores = [
                    kernel.subscript(
                        buffer,
                        index(**kernel.symbols),
                        axes,
                        output=True,
                        spans=spans,
                    )[1]
                    for spans in (True, False)
                ]
        if found is None:
            return None, stores
        arg, coordinates, shape = found
        layout = arg.operand.get_layout()
        layout_facts = (list(layout.size), list(layout.stride), layout.offset)
        return (*layout_facts, coordinates, shape), stores

    @z0_axis
    def test_swin_window_partition(self):
        # Swin's window partition after a roll of 3 over [28672, 7, 128]
        # tiles: x plus 128 times the rolled, windowed token, of a [64, 56,
        # 56, 128] input, reads the [200704, 128] view by the token's span.
        token = lambda z, y: (  # noqa: E731
            ModularIndexing(3 + y + 7 * ModularIndexing(z, 1, 8), 1, 56)
            + 56
            * ModularIndexing(
                3 + 7 * ModularIndexing(z, 56, 8) + ModularIndexing(z, 8, 7), 1, 56
            )
            + 3136 * FloorDiv(z, 448)
        )
        found, stored = self.span(
            {"z0_": 28672, "y": 7, "x": 128},
            lambda z0_, y, x: x + 128 * token(z0_, y),
            25690112,
        )
        assert found is not None
        sizes, strides, offset, coordinates, shape = found
        self.assertEqual((sizes, strides, offset), ([200704, 128], [128, 1], 0))
        self.assertEqual(coordinates[1], "tile_x")
        self.assertNotIn("tile_x", coordinates[0])
        self.assertIn("tile_z.index.reshape([tile_z, 1])", coordinates[0])
        self.assertEqual(shape, ("tile_z", "tile_y", "tile_x"))
        # Its store writes the span view too, but within a kernel emitted over
        # segments (store() turns spans off) through the flat index: the CuTe
        # backend cannot tell the segments' spans of one output apart.
        span_store, flat_store = stored
        self.assertEqual(len(span_store), 2)
        self.assertEqual(span_store[1], "tile_x")
        self.assertEqual(len(flat_store), 1)
        self.assertTrue(flat_store[0].startswith("tile_x.index + "))

    def test_persistent_rdim_and_offset(self):
        # A persistent rdim is the innermost tile: a cat's second part, read
        # from 128 elements before x's span (an offset of -128 = -1 span),
        # and a part starting 32 elements into a span (an offset that is no
        # multiple of the extent) keeps a view starting there.
        found, _ = self.span(
            {"x": 1000, "r0_": 128},
            lambda x, r0_: r0_ - 128 + 128 * ModularIndexing(x, 1, 500),
            128000,
            persistent=True,
        )
        assert found is not None
        sizes, strides, offset, coordinates, shape = found
        self.assertEqual((sizes, strides, offset), ([1000, 128], [128, 1], 0))
        self.assertEqual(coordinates[1], ":")
        self.assertEqual(shape, ("tile_x", "tile_r"))
        found, _ = self.span(
            {"x": 999, "r0_": 128},
            lambda x, r0_: r0_ + 32 + 128 * ModularIndexing(x, 1, 500),
            128000,
            persistent=True,
        )
        assert found is not None
        self.assertEqual(found[:3], ([999, 128], [128, 1], 32))

    @z0_axis
    def test_declines(self):
        # An offset no multiple of the extent, a scaled innermost tile, a
        # looped rdim (the backend reads its flat index as a lane of the
        # loop's tile, match_flat_gather_lane()) and a span outside the view's
        # whole spans keep the flat index.
        cases = [
            (
                {"y": 7, "x": 128},
                lambda y, x: x + 100 * ModularIndexing(y, 1, 5),
                1024,
                None,
            ),
            (
                {"y": 7, "x": 64},
                lambda y, x: 2 * x + 128 * ModularIndexing(y, 1, 5),
                1024,
                None,
            ),
            (
                {"x": 64, "r0_": 4096},
                lambda x, r0_: r0_ + 4096 * ModularIndexing(x, 1, 32),
                262144,
                False,
            ),
            # F.pad(x, (0, 4)) of a [4, 17, 304] tensor's [:, :16, :300]: its
            # last tokens' span (15 + 17 * 3 = 66) reaches past the 66 whole
            # spans of 304 its 20364-element storage holds.
            (
                {"z0_": 4, "y": 16, "r0_": 304},
                lambda z0_, y, r0_: r0_ + 304 * (y + 17 * z0_),
                20364,
                True,
            ),
            # F.pad(x, (96, 0)) of a [2, 128] tensor's [:, :32]: a view from
            # 32 elements in, whose span y - 1 is -1 for y = 0, where the
            # left pad's lanes read the storage's first 32 elements.
            (
                {"y": 2, "r0_": 128},
                lambda y, r0_: r0_ - 96 + 128 * y,
                160,
                True,
            ),
        ]
        for sizes, index, numel, persistent in cases:
            found, _ = self.span(sizes, index, numel, persistent=persistent)
            self.assertIsNone(found, sizes)
        # So does any access in the loop over tile_r, whose flat index (an
        # offset plus the lane) the backend's V-loop sink reads in packets:
        # a load there over tiles of y and x only, x + 128 * (y % 4), which
        # outside the loop reads the [4, 128] view by span.
        index = lambda y, x, r0_: x + 128 * ModularIndexing(y, 1, 4)  # noqa: E731
        sizes = {"y": 8, "x": 128, "r0_": 4096}
        for persistent in (False, True):
            found, _ = self.span(
                sizes, index, 512, persistent=persistent, axes=["y", "x"]
            )
            self.assertEqual(found is None, not persistent)

    @z0_axis
    def test_spans_on_16_byte_boundaries(self):
        # Spans of 6156 elements: 24624 bytes in fp32, on 16-byte boundaries,
        # read the view; 12312 bytes in bf16, every other span 8 bytes off
        # them, and spans of 257 bf16 elements keep the flat index.
        index = lambda y, x: x + 6156 * ModularIndexing(y, 1, 4)  # noqa: E731
        found, _ = self.span({"y": 8, "x": 6156}, index, 24624, dtype=torch.float32)
        assert found is not None
        self.assertEqual(found[:3], ([4, 6156], [6156, 1], 0))
        found, _ = self.span({"y": 8, "x": 6156}, index, 24624)
        self.assertIsNone(found)
        found, _ = self.span(
            {"z0_": 512, "x": 257},
            lambda z0_, x: x + 257 * ModularIndexing(z0_, 1, 256),
            65792,
        )
        self.assertIsNone(found)

    def test_a_stride_the_span_does_not_divide(self):
        # x [16, 64] rolled along dim 0 and summed reads its rolled rdims as
        # spans of 64; x[:, :64] of x [16, 72], 72 elements apart, keeps the
        # flat index: its span would be (9/8)*((15 + y) % 16).
        def fn(x):
            return torch.roll(x[:, :64], 1, 0).sum(-1)

        (source,) = helion_sources(fn, cuda_tensor(16, 64), backend="triton")
        self.assertIn("in0[((15 + tile_x.index) % 16), :]", source)
        (source,) = helion_sources(fn, cuda_tensor(16, 72), backend="triton")
        self.assertIn("in0[hl.arange(rdim) + 72*(((15 + tile_x.index", source)
        # x[:16] of a dynamic x [s0, 64]: a kernel of static tiles over a
        # symbolic storage, no count of spans, keeps the flat index.
        mode, s0 = symbolic_size(32)
        x = cuda_tensor(s0, 64, mode=mode)
        (source,) = helion_sources(
            lambda x: torch.roll(x[:16], 1, 0).sum(-1), x, backend="triton"
        )
        self.assertIn("in0[hl.arange(rdim) + 64*(((15 + tile_x.index", source)

    @z0_axis
    def test_masked_off_load_keeps_the_flat_index(self):
        # b's load of cat([a, b], 1), a and b bf16 [4, 256, 64], over tiles of
        # a's 256 y: under its mask y >= 256, which the tiles' ranges prove
        # false, it reads nothing and keeps its flat index (load()); under a
        # mask they prove nothing of, it reads b's [1024, 64] view by span.
        layout = FixedLayout(
            torch.device("cuda"), torch.bfloat16, [4, 256, 64], [16384, 64, 1]
        )
        graph = GraphLowering(torch.fx.symbolic_trace(lambda x: x + 1))
        graph.name_to_buffer["buf0"] = InputBuffer(name="buf0", layout=layout)
        masks = [
            CSEVariable(name, ValueRanges.unknown(), torch.bool, ("tile_y",))
            for name in ("off", "unknown")
        ]
        interpreter = SimpleNamespace(current_node=None)
        # The kernel's device, as in a compile: from PyTorch 2.17 on, the bf16
        # load's compute dtype is asked of it (upcast_compute_type()).
        with (
            V.set_graph_handler(graph),
            V.set_interpreter_handler(interpreter),
            graph.set_current_device(layout.device),
        ):
            features = SIMDKernelFeatures([], sympy.Integer(65536), sympy.Integer(1))
            kernel = HelionKernel({"z0_": 4, "y": 256, "x": 64}, features=features)
            z, y, x = (kernel.symbols[axis] for axis in ("z0_", "y", "x"))
            kernel.predicates["off"] = [sympy.Ge(y, 256, evaluate=False)]
            with V.set_kernel_handler(kernel):
                for mask in masks:
                    kernel.load_masks.append(mask)
                    kernel.load("buf0", x + 64 * (y - 256) + 16384 * z)
                    kernel.load_masks.pop()
        off, unknown = kernel.compute.getvalue().splitlines()
        self.assertIn(
            "[(-16384) + tile_x.index + 64*tile_y.index.reshape([tile_y, 1])"
            " + 16384*tile_z.index.reshape([tile_z, 1, 1])]",
            off,
        )
        self.assertIn("extra_mask=off.reshape([tile_y, 1])", off)
        self.assertIn(
            "[(-256) + tile_y.index + 256*tile_z.index.reshape([tile_z, 1]), tile_x]",
            unknown,
        )

    @z0_axis
    def test_non_innermost_unit_stride_span_and_declines(self):
        # Sliding-window gather over [4096, 192, 7] tiles where tile_y (192
        # bf16 = 384B, a multiple of 16B) has unit stride and tile_z + tile_x
        # selects the span: reads the [4096, 192] view as [span, tile_y] and
        # load() permutes back to [tile_z, tile_y, tile_x].
        sizes = {"z0_": 4096, "y": 192, "x": 7}
        index = lambda z0_, y, x: (-576) + y + 192 * x + 192 * z0_  # noqa: E731
        found, stores = self.span(sizes, index, 4096 * 192)
        assert found is not None
        self.assertEqual(found[:3], ([4096, 192], [192, 1], 0))
        self.assertEqual(
            found[3],
            ["(-3) + tile_x.index + tile_z.index.reshape([tile_z, 1])", "tile_y"],
        )
        self.assertEqual(found[4], ("tile_z", "tile_x", "tile_y"))
        # Stores keep the flat index rather than emitting a permuted view.
        self.assertEqual(len(stores[0]), 1)
        self.assertEqual(stores[0], stores[1])

        # load() permutes the loaded tile back to kernel axis order and aligns
        # an extra_mask over (tile_z, tile_x) to (tile_z, tile_x, 1).
        layout = FixedLayout(
            torch.device("cuda"), torch.bfloat16, [4096, 192], [192, 1]
        )
        graph = GraphLowering(torch.fx.symbolic_trace(lambda x: x + 1))
        graph.name_to_buffer["buf0"] = InputBuffer(name="buf0", layout=layout)
        mask_zx = CSEVariable(
            "m_zx", ValueRanges.unknown(), torch.bool, ("tile_z", "tile_x")
        )
        mask_zyx = CSEVariable(
            "m_zyx", ValueRanges.unknown(), torch.bool, ("tile_z", "tile_y", "tile_x")
        )
        interpreter = SimpleNamespace(current_node=None)
        with (
            V.set_graph_handler(graph),
            V.set_interpreter_handler(interpreter),
            graph.set_current_device(layout.device),
        ):
            features = SIMDKernelFeatures(
                [], sympy.Integer(4096 * 192 * 7), sympy.Integer(1)
            )
            kernel = HelionKernel(sizes, features=features)
            z, y, x = (kernel.symbols[axis] for axis in ("z0_", "y", "x"))
            expr = (-576) + y + 192 * x + 192 * z
            with V.set_kernel_handler(kernel):
                kernel.load_masks.append(mask_zx)
                res_ok = kernel.load("buf0", expr)
                kernel.load_masks.pop()
                # A mask that mixes tile_y and tile_x declines the permuted view.
                kernel.load_masks.append(mask_zyx)
                res_flat = kernel.load("buf0", expr)
                kernel.load_masks.pop()
        self.assertEqual(res_ok.shape, ("tile_z", "tile_y", "tile_x"))
        self.assertEqual(res_flat.shape, ("tile_z", "tile_y", "tile_x"))
        lines = kernel.compute.getvalue().splitlines()
        self.assertIn(
            "[(-3) + tile_x.index + tile_z.index.reshape([tile_z, 1]), tile_y],"
            " extra_mask=m_zx.reshape([tile_z, tile_x, 1])).permute(0, 2, 1)",
            lines[0],
        )
        self.assertNotIn(".permute(", lines[1])

        # Reduction axes in `axes` decline non-innermost span views.
        found_r, _ = self.span(
            {"y": 192, "r0_": 7},
            lambda y, r0_: y + 192 * r0_,
            192 * 7,
            persistent=True,
        )
        self.assertIsNone(found_r)

    @z0_axis
    def test_sliding_window_unfold_non_innermost_span_end_to_end(self):
        def fn(x):
            b, seq, chan, win = 16, 256, 192, 7
            pad = (win - 1) // 2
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

        (source,) = helion_sources(fn, cuda_tensor(4096, 192), backend="triton")
        self.assertIn(
            "[(-3) + tile_x.index + tile_z.index.reshape([tile_z, 1]), tile_y]",
            source,
        )
        self.assertIn(".permute(0, 2, 1)", source)


@skipUnlessBackends(["triton", "cute"])
class TestStridedInputs(TestCase):
    """Views of a graph input that leave it."""

    @staticmethod
    def code(fn, x):
        return helion_output_code(fn, x, backend=_get_backend())

    def test_a_kernel_takes_what_the_views_read(self):
        for fn in (
            lambda x: x.as_strided((3,), (2,)) + 1,
            lambda x: torch.as_strided_copy(x, (3,), (2,)) + 1,
            lambda x: F.pad(x.as_strided((3,), (2,)), (0, 2)) + 1,
        ):
            code = self.code(fn, cuda_tensor(2))
            # Not in0[2*tile_x.index] of the two elements of x.
            self.assertIn("reinterpret_tensor(arg0_1, (3, ), (2, ), 0)", code)
            self.assertRegex(code, r"in0(\[tile_x\]|, \[tile_x\])")

        # The view starts at the first element of the storage, x at the third.
        x = cuda_tensor(8)[2:3]
        for fn, subscript in (
            (lambda x: x.as_strided((4,), (1,), 0) + 1, "tile_x"),
            (
                lambda x: x.as_strided((4,), (1,), 0).flip(0) + 1,
                "3 + ((-1)*tile_x.index)",
            ),
        ):
            code = self.code(fn, x)
            self.assertIn("reinterpret_tensor(arg0_1, (4, ), (1, ), -2)", code)
            self.assertIn(f"in0[{subscript}]", code)

    def test_a_dynamic_input_may_be_shorter_than_its_view(self):
        mode, n = symbolic_size(28)
        x = cuda_tensor(n, mode=mode)
        code = self.code(lambda x: x.as_strided((3,), (1,)).flip(0) + 1, x)
        self.assertRegex(code, r"reinterpret_tensor\(arg0_1, \(max\(3, s\d+\), \)")

    def test_a_view_at_a_dynamic_offset(self):
        def beside_another_read(x, y):
            # ATen sorts the view, which may start before x or past it.
            part = x.as_strided((2,), (1,), y.size(0))
            return x.flip(0) + 1, part.sort()[0]

        def cut_at_a_static_one(x, y, start):
            n = y.size(0)
            return x.as_strided((16,), (1,), n)[start - n : start + 3 - n] + 1

        def of_an_input_at_one(x, y):
            s = x.size(0)
            torch._check(s >= 18)
            torch._check(s <= 29)
            return x.as_strided((16,), (1,), 0)[s - 17 : s - 14] + 1

        mode, n = symbolic_size(24)
        data, y = cuda_tensor(64, mode=mode), cuda_tensor(n, mode=mode)
        x = data[27:35]
        for fn, args, expected in (
            # The storage of x starts at -27, so in0 does.
            (beside_another_read, (x, y), "in0[34 + ((-1)*tile_x.index)]"),
            (
                functools.partial(cut_at_a_static_one, start=34),
                (x, y),
                "reinterpret_tensor(arg0_1, (3, ), (1, ), 7)",
            ),
            (
                functools.partial(cut_at_a_static_one, start=24),
                (x, y),
                "reinterpret_tensor(arg0_1, (3, ), (1, ), -3)",
            ),
            (
                of_an_input_at_one,
                (data.as_strided((n,), (0,), n), y),
                "reinterpret_tensor(arg0_1, (3, ), (1, ), -17)",
            ),
        ):
            code = helion_output_code(fn, *args, backend=_get_backend())
            self.assertIn(expected, code)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_a_view_at_an_offset_that_a_kernel_computes(self):
        def fn(x):
            y = x.flip(0) + 1
            n = y[0].item()
            torch._check(n >= 0)
            torch._check(n <= 7)
            part = x.as_strided((16,), (1,), n)
            return y, part.sort()[0], part[7 - n : 10 - n] + 1

        # The flip runs before u0 = buf0.item(): NameError for a view of x that
        # ends at u0 + 16, for 16 it is fine.
        code = helion_output_code(
            fn,
            cuda_tensor(64, dtype=torch.int32, mode=symbolic_size(5)[0])[:2],
            backend=_get_backend(),
        )
        self.assertIn("(reinterpret_tensor(arg0_1, (16, ), (1, ), 0), buf0)", code)
        self.assertIn("(reinterpret_tensor(arg0_1, (3, ), (1, ), 7), ", code)

    def test_a_view_inside_its_input_changes_nothing(self):
        code = self.code(lambda x: x.as_strided((3,), (2,)).flip(0) + 1, cuda_tensor(6))
        self.assertIn("(arg0_1, buf0)", code)
        self.assertIn("in0[4 + ((-2)*tile_x.index)]", code)

    def test_an_empty_view_changes_nothing(self):
        def fn(x):
            return x.as_strided((0, 3), (1, 1)), x + 1

        code = helion_output_code(fn, cuda_tensor(6), backend=_get_backend())
        self.assertRegex(code, r"helion_\w+\(arg0_1, ")


@z0_axis
class TestAxisSplit(TestCase):
    """HelionKernel.axis_splits() and split_axes(): the pointwise axes that
    the kernel's indices no view reads divide, or take modulo, by sizes that
    form a mixed radix of their extents are tiled as one tile per size, over
    which those indices are affine; where one divided axis cannot be split,
    none is."""

    def split(
        self,
        sizes,
        *indices,
        loads=(),
        cuts=(),
        then=None,
        itemsize=4,
        load_bounds=None,
    ):
        """The splits axis_splits() takes after the kernel over `sizes` saw
        the stores' `indices` and the `loads`' (note_unit_strides(),
        note_axis_divisors()), of tensors of `itemsize` bytes, with `cuts`
        axes that segments cut and optional `load_bounds` passed as masked
        extents to load divisor checks; and `then` over the tile indices once
        split_axes() took them."""
        graph = GraphLowering(torch.fx.symbolic_trace(lambda x: x + 1))
        with V.set_graph_handler(graph):
            total = 1
            for size in sizes.values():
                total *= size
            kernel = HelionKernel(
                sizes,
                features=SIMDKernelFeatures([], sympy.Integer(total), sympy.Integer(1)),
            )
            for axis in cuts:
                kernel.axis_cuts[axis] = OrderedSet([1])
            bounds = (
                {axis: sympy.Integer(bound) for axis, bound in load_bounds.items()}
                if load_bounds is not None
                else None
            )
            with V.set_kernel_handler(kernel):
                for index, output in [
                    *((index, True) for index in indices),
                    *((index, False) for index in loads),
                ]:
                    kernel.note_unit_strides(index(**kernel.symbols), itemsize)
                    kernel.note_axis_divisors(
                        index(**kernel.symbols),
                        output,
                        itemsize,
                        None if output else bounds,
                    )
                found = kernel.axis_splits()
                if not found or then is None:
                    return found, None
                symbols = dict(kernel.symbols)
                kernel.split_axes(found)
                index = kernel.tile_index(then(**symbols))
                axes = kernel.outer_axes
                extents = [kernel.extents[axis] for axis in axes]
                # The index over tile_w (w), tile_v (v) and the other tiles,
                # by axis.
                names = {kernel.symbols[axis]: axis.rstrip("0_") for axis in axes}
                return found, (
                    str(
                        index.xreplace(
                            {
                                symbol: sympy.Symbol(name)
                                for symbol, name in names.items()
                            }
                        )
                    ),
                    axes,
                    extents,
                )

    def test_unfold(self):
        # MobileViT's unfold, a cat of three trimmed [512, 4, 256, 40] parts
        # copied to [512, 256, 3, 4, 36]: the store divides y of 1024 by 256
        # and takes it modulo 256, so y is tiled as tile_w of 4 by tile_y of
        # 256, over which the store and the load are affine.
        store = lambda z0_, y, x: (  # noqa: E731
            x + 36 * FloorDiv(y, 256) + 432 * ModularIndexing(y, 1, 256) + 110592 * z0_
        )
        load = lambda z0_, y, x: x + 40 * y + 40960 * z0_  # noqa: E731
        found, split = self.split(
            {"z0_": 512, "y": 1024, "x": 36}, store, loads=[load], then=store
        )
        self.assertEqual(found, [("y", [256])])
        self.assertEqual(
            split,
            (
                "36*w + x + 432*y + 110592*z",
                ("z0_", "w_", "y", "x"),
                [512, 4, 256, 36],
            ),
        )
        # The load: 40 * y is 10240 * tile_w + 40 * tile_y.
        _, split = self.split({"z0_": 512, "y": 1024, "x": 36}, store, then=load)
        self.assertEqual(split[0], "10240*w + x + 40*y + 40960*z")

    def test_several_sizes_and_axes(self):
        sizes = {"y": 1024, "x": 36}
        # Two sizes of one axis, each dividing the next: y of 1024 is tiled
        # as tile_v of 4 by tile_w of 2 by tile_y of 128.
        two = lambda y, x: FloorDiv(y, 256) + ModularIndexing(y, 1, 128)  # noqa: E731
        found, split = self.split(sizes, two, then=two)
        self.assertEqual(found, [("y", [128, 256])])
        self.assertEqual(split, ("v + y", ("v_", "w_", "y", "x"), [4, 2, 128, 36]))
        # Two outer axes, named outermost first.
        both = lambda z0_, y, x: FloorDiv(y, 256) + 7 * ModularIndexing(z0_, 1, 4)  # noqa: E731
        found, split = self.split({"z0_": 64, **sizes}, both, then=both)
        self.assertEqual(found, [("z0_", [4]), ("y", [256])])
        self.assertEqual(
            split, ("v + 7*z", ("w_", "z0_", "v_", "y", "x"), [16, 4, 4, 256, 36])
        )
        # The innermost axis beside an outer one, where no index reads it
        # with a unit stride: x of 36 is tiled as 9 by 4.
        outer = lambda y, x: FloorDiv(y, 256) + 7 * ModularIndexing(x, 1, 4)  # noqa: E731
        found, split = self.split(sizes, outer, then=outer)
        self.assertEqual(found, [("y", [256]), ("x", [4])])
        self.assertEqual(split, ("w + 7*x", ("w_", "y", "v_", "x"), [4, 256, 9, 4]))
        # A size of the whole extent divides nothing: y // 1024 is 0.
        whole = lambda y, x: FloorDiv(y, 1024) + FloorDiv(y, 256)  # noqa: E731
        self.assertEqual(self.split(sizes, whole)[0], [("y", [256])])

    def test_innermost_packets(self):
        # The per-(z, x) statistics of a LayerNorm that an unfold stores at
        # 2*(x % 4) + 16*(x // 4): split at 4, x holds runs of four float32
        # values where a load reads it with a unit stride, one 16-byte
        # packet, and splits; four bfloat16 values are half a packet.
        sizes = {"y": 240, "x": 16}
        store = lambda y, x: (  # noqa: E731
            2 * ModularIndexing(x, 1, 4) + 16 * FloorDiv(x, 4) + 64 * y
        )
        stats = lambda y, x: x + 16 * y  # noqa: E731
        self.assertEqual(self.split(sizes, store, loads=[stats])[0], [("x", [4])])
        self.assertEqual(self.split(sizes, store, loads=[stats], itemsize=2)[0], [])
        # The store alone reads x with a stride of 2, and x splits whatever
        # the element size.
        self.assertEqual(self.split(sizes, store, itemsize=2)[0], [("x", [4])])
        # Runs of 513 float32 values, as the band kernels of a Longformer
        # graph read x of 512 * 513: odd and misaligned for packets.
        band = lambda y, x: (  # noqa: E731
            ModularIndexing(x, 1, 513) + 1024 * FloorDiv(x, 513) + 524288 * y
        )
        self.assertEqual(self.split({"y": 4, "x": 512 * 513}, band)[0], [])

    def test_a_view_read_of_the_innermost_axis_keeps_its_packets(self):
        # check_split_axes()'s fold after a LayerNorm (test_inductor_backend.py),
        # scaled by g [16] per patch position, which the normalize reads at x
        # through its own view: four float32 values of g are a 16-byte
        # packet and the axes split; four bf16 values are half of one, so x
        # stays whole, and with it the other axes.
        def fold(x, a, w, b, g):
            h = F.layer_norm((x + a).float(), (48,), w.float(), b.float())
            h = (h * g.float().view(1, 16, 1)).to(torch.bfloat16)
            h = h.view(32, 4, 16, 48).permute(0, 3, 2, 1).contiguous()
            h = h.view(-1, 4, 2, 2).permute(0, 2, 1, 3).contiguous()
            return h.view(32, 48, 8, 8)

        args = [
            *(cuda_tensor(128, 16, 48, dtype=torch.bfloat16) for _ in range(2)),
            *(cuda_tensor(48, dtype=torch.bfloat16) for _ in range(2)),
        ]
        sources = helion_sources(fold, *args, cuda_tensor(16))
        self.assertTrue(
            any("hl.tile([2, 2, 32, 48, 4, 4])" in source for source in sources)
        )
        sources = helion_sources(fold, *args, cuda_tensor(16, dtype=torch.bfloat16))
        self.assertFalse(any("tile_w" in source for source in sources))

    def test_declines(self):
        sizes = {"y": 1024, "x": 36}
        # Two sizes of one axis, neither dividing the other: no tiles make
        # both affine.
        apart = lambda y, x: FloorDiv(y, 256) + ModularIndexing(y, 1, 96)  # noqa: E731
        self.assertEqual(self.split({"y": 768, "x": 36}, apart)[0], [])
        # A size that does not divide the extent.
        self.assertEqual(self.split(sizes, lambda y, x: FloorDiv(y, 300))[0], [])
        # Where one divided axis cannot be split, neither is the other: its
        # accesses would stay flat anyway.
        some = lambda y, x: FloorDiv(y, 256) + 7 * FloorDiv(x, 5)  # noqa: E731
        self.assertEqual(self.split(sizes, some)[0], [])
        # An axis the segments cut, which they make affine.
        self.assertEqual(
            self.split(sizes, lambda y, x: FloorDiv(y, 256), cuts=["y"])[0], []
        )
        # A load that adds a size the store does not divide: Swin's window
        # partition stores z of 3584 at 7*((z // 2) % 7) + 49*(z % 2)
        # + 98*(z // 14), and its roll reads z // 28.
        swin = lambda z0_, y, x: (  # noqa: E731
            x
            + 512 * y
            + 3584 * ModularIndexing(z0_, 2, 7)
            + 25088 * ModularIndexing(z0_, 1, 2)
            + 50176 * FloorDiv(z0_, 14)
        )
        roll = lambda z0_, y, x: x + 512 * y + 100352 * FloorDiv(z0_, 28)  # noqa: E731
        self.assertEqual(
            self.split({"z0_": 3584, "y": 7, "x": 512}, swin, loads=[roll])[0], []
        )
        # More sizes than split tiles.
        many = lambda z0_, y, x: (  # noqa: E731
            FloorDiv(z0_, 2)
            + FloorDiv(z0_, 4)
            + FloorDiv(y, 2)
            + FloorDiv(y, 4)
            + FloorDiv(y, 8)
        )
        self.assertEqual(self.split({"z0_": 64, **sizes}, many)[0], [])

    def test_unpaired_or_non_contiguous_loads_do_not_split(self):
        # A broadcast copy of [2048, 12, 257] to [8, 256, 12, 257] (G02's
        # sum_7ba9dcb96142_39dafa96): the load reads in0[x + 257*(z % 256)]
        # (no z // 256 and stride 257), while the store is a tile store.
        # Unpaired or non-contiguous load-only divisions stay unsplit.
        sizes = {"z0_": 2048, "y": 12, "x": 257}
        load = lambda z0_, y, x: x + 257 * ModularIndexing(z0_, 1, 256)  # noqa: E731
        store = lambda z0_, y, x: x + 257 * y + 3084 * z0_  # noqa: E731
        self.assertEqual(self.split(sizes, store, loads=[load])[0], [])
        # A Longformer band copy whose load divides y of 768 by 256 with
        # non-contiguous remainder stride 2052 (neither 1 nor extent(x)=513):
        # no split either.

        def band(y, x):
            return x + 513 * FloorDiv(y, 256) + 2052 * ModularIndexing(y, 1, 256)

        self.assertEqual(
            self.split({"y": 768, "x": 513}, lambda y, x: x + 513 * y, loads=[band])[0],
            [],
        )
        # The same division in a store splits.
        self.assertEqual(self.split(sizes, load, loads=[store])[0], [("z0_", [256])])

    def test_paired_contiguous_load_splits(self):
        # A reshaped permute-copy or masked slice-scatter load whose remainder
        # is contiguous (stride `step == 1`, or `step` equal to a unit-stride
        # innermost axis's extent or masked bound) with contiguous byte span
        # `K * step * itemsize` filling whole 16-byte packets splits its axis
        # even when the store is a tile store:
        # 1) load in0[(z % 16) + 16*x + 1024*(z // 16) + 16384*y] (bf16).
        sizes = {"z0_": 256, "y": 512, "x": 64}
        store = lambda z0_, y, x: x + 64 * y + 32768 * z0_  # noqa: E731
        load = lambda z0_, y, x: (  # noqa: E731
            ModularIndexing(z0_, 1, 16) + 16 * x + 1024 * FloorDiv(z0_, 16) + 16384 * y
        )
        found, split = self.split(sizes, store, loads=[load], then=load, itemsize=2)
        self.assertEqual(found, [("z0_", [16])])
        self.assertEqual(
            split,
            (
                "1024*w + 16*x + 16384*y + z",
                ("w_", "z0_", "y", "x"),
                [16, 16, 512, 64],
            ),
        )
        # 2) load in0[x + 128*(z % 128) + 16384*y + 262144*(z // 128)] (bf16):
        # remainder stride equals extent(x) == 128 while x has unit stride.
        sizes2 = {"z0_": 4096, "y": 16, "x": 128}
        store2 = lambda z0_, y, x: x + 128 * y + 2048 * z0_  # noqa: E731
        load2 = lambda z0_, y, x: (  # noqa: E731
            x
            + 128 * ModularIndexing(z0_, 1, 128)
            + 16384 * y
            + 262144 * FloorDiv(z0_, 128)
        )
        found2, split2 = self.split(
            sizes2, store2, loads=[load2], then=load2, itemsize=2
        )
        self.assertEqual(found2, [("z0_", [128])])
        self.assertEqual(
            split2,
            (
                "262144*w + x + 16384*y + 128*z",
                ("w_", "z0_", "y", "x"),
                [32, 128, 16, 128],
            ),
        )
        # 3) A paired load whose remainder is smaller than a 16-byte packet
        # (2 bf16 = 4 bytes at unit stride) does not split.
        load_small = lambda z0_, y, x: (  # noqa: E731
            ModularIndexing(z0_, 1, 2) + 2 * x + 128 * FloorDiv(z0_, 2) + 16384 * y
        )
        self.assertEqual(
            self.split(sizes, store, loads=[load_small], itemsize=2)[0], []
        )
        # 4) An outer paired load above a unit-stride innermost axis whose own
        # remainder K*itemsize is not a multiple of 16 bytes (K=12 bf16 = 24B)
        # still splits when its contiguous byte span K*step*itemsize fills
        # whole 16-byte packets (12*64*2 = 1536B).
        sizes3 = {"z0_": 384, "y": 512, "x": 64}
        store3 = lambda z0_, y, x: x + 64 * y + 32768 * z0_  # noqa: E731
        load3 = lambda z0_, y, x: (  # noqa: E731
            x + 64 * ModularIndexing(z0_, 1, 12) + 768 * y + 393216 * FloorDiv(z0_, 12)
        )
        found3, split3 = self.split(
            sizes3, store3, loads=[load3], then=load3, itemsize=2
        )
        self.assertEqual(found3, [("z0_", [12])])
        self.assertEqual(
            split3,
            (
                "393216*w + x + 768*y + 64*z",
                ("w_", "z0_", "y", "x"),
                [32, 12, 512, 64],
            ),
        )
        # 5) A masked slice-scatter load whose remainder stride equals the
        # masked innermost bound (36 < extent 40) splits when `load_bounds`
        # supplies that bound (4*36*2 = 288B % 16 == 0), and stays unsplit
        # without the bound (stride 36 != extent 40).
        sizes4 = {"z0_": 2048, "y": 256, "x": 40}
        store4 = lambda z0_, y, x: x + 40 * y + 10240 * z0_  # noqa: E731
        load4 = lambda z0_, y, x: (  # noqa: E731
            x + 36 * ModularIndexing(z0_, 1, 4) + 144 * y + 36864 * FloorDiv(z0_, 4)
        )
        self.assertEqual(self.split(sizes4, store4, loads=[load4], itemsize=2)[0], [])
        found4, split4 = self.split(
            sizes4,
            store4,
            loads=[load4],
            then=load4,
            itemsize=2,
            load_bounds={"x": 36},
        )
        self.assertEqual(found4, [("z0_", [4])])
        self.assertEqual(
            split4,
            (
                "36864*w + x + 144*y + 36*z",
                ("w_", "z0_", "y", "x"),
                [512, 4, 256, 40],
            ),
        )
        # 6) An outer paired load whose combined byte span K*step*itemsize is
        # still not a multiple of 16 bytes (3*3*2 = 18B) does not split.
        sizes5 = {"z0_": 12, "y": 16, "x": 3}
        store5 = lambda z0_, y, x: x + 3 * y + 48 * z0_  # noqa: E731
        load5 = lambda z0_, y, x: (  # noqa: E731
            x + 3 * ModularIndexing(z0_, 1, 3) + 9 * y + 144 * FloorDiv(z0_, 3)
        )
        self.assertEqual(self.split(sizes5, store5, loads=[load5], itemsize=2)[0], [])

    def test_permute_copy_load_splits_axis_end_to_end(self):
        # End-to-end Inductor codegen check: a 4D permute-copy whose load
        # divides tile_z into paired quotient/contiguous-remainder terms splits
        # into a 4-axis view loop with no // or % in the emitted Helion source.
        def permute_copy(x):
            return x.permute(1, 3, 0, 2).clone(memory_format=torch.contiguous_format)

        sources = helion_sources(
            permute_copy, cuda_tensor(32, 16, 64, 16, dtype=torch.bfloat16)
        )
        self.assertTrue(
            any(
                "for tile_w, tile_z, tile_y, tile_x in hl.tile([16, 16, 32, 64]):"
                in source
                and "in0[tile_w, tile_z, tile_y, tile_x]" in source
                and "//" not in source
                and "%" not in source
                for source in sources
            )
        )

        # Outer head-permute [B, S, H, D] -> [B, H, S, D] with H=12, D=64
        # (H*itemsize = 24B not a multiple of 16B, H*D*itemsize = 1536B is):
        # splits tile_z into [32, 12] so in0 becomes a direct 4D view.
        def head_permute(x):
            return (
                x.view(32, 512, 12, 64)
                .permute(0, 2, 1, 3)
                .clone(memory_format=torch.contiguous_format)
            )

        head_sources = helion_sources(
            head_permute, cuda_tensor(16384, 768, dtype=torch.bfloat16)
        )
        self.assertTrue(
            any(
                "for tile_w, tile_z, tile_y, tile_x in hl.tile([32, 12, 512, 64]):"
                in source
                and "in0[tile_w, tile_z, tile_y, tile_x]" in source
                and "//" not in source
                and "%" not in source
                for source in head_sources
            )
        )

        # Masked slice_scatter of a 4D head-permute [B, S, 4, 36] into
        # [B, 4, S, 40]: remainder stride 36 equals the masked tile_x bound,
        # splitting tile_z into [512, 4] for a masked 4D strided load.
        def permute_slice_scatter(x, dst):
            p = x.view(512, 256, 4, 36).permute(0, 2, 1, 3)
            return torch.ops.aten.slice_scatter.default(dst, p, -1, 0, 36)

        scatter_sources = helion_sources(
            permute_slice_scatter,
            cuda_tensor(131072, 144, dtype=torch.bfloat16),
            cuda_tensor(512, 4, 256, 40, dtype=torch.bfloat16),
        )
        self.assertTrue(
            any(
                "for tile_w, tile_z, tile_y, tile_x in hl.tile([512, 4, 256, 40]):"
                in source
                and "hl.load(in0, [tile_w, tile_z, tile_y, tile_x], extra_mask="
                in source
                and "//" not in source
                and "%" not in source
                for source in scatter_sources
            )
        )


class TestSegmentLoopView(TestCase):
    """HelionKernel.flat_subscript() in a segment's loop of its own
    (segment_axis() with loops): the flat view starts at the index's positive
    constant term only where it holds every element the rest of the index
    reaches."""

    def view(self, index, size):
        """The offset of the view, of a storage of `size` elements, that
        flat_subscript() reads at `index` in the loop of the second segment
        of x, cut at 64 of 160 in a [4, 160] kernel over an rdim of 2048, and
        the subscript."""
        graph = GraphLowering(torch.fx.symbolic_trace(lambda x: x + 1))
        with V.set_graph_handler(graph):
            sizes = {"y": 4, "x": 160, "r0_": 2048}
            kernel = HelionKernel(
                sizes,
                features=SIMDKernelFeatures(
                    [], sympy.Integer(4 * 160), sympy.Integer(2048)
                ),
                override_persistent_reduction=False,
            )
            buffer = InputBuffer(
                name="arg0_1",
                layout=FixedLayout(torch.device("cuda"), torch.float32, [size], [1]),
            )
            kernel.segment_axis("x", [(0, 64), (64, 160)], loops=True)
            with V.set_kernel_handler(kernel), kernel.pointwise_segment(64, 160):
                arg, coordinates, _ = kernel.flat_subscript(
                    buffer, index(**kernel.symbols), list(sizes)
                )
        return arg.operand.get_layout().offset, coordinates[0]

    def test_view_from_the_segment_start(self):
        # The second segment's part of a [4, 160, 2048] storage, 64 x of 2048
        # elements in: 131072 + 2048*x + ... reads a view at 131072.
        part = lambda y, x, r0_: 131072 + 2048 * x + 327680 * y + r0_  # noqa: E731
        offset, subscript = self.view(part, 4 * 160 * 2048)
        self.assertEqual(offset, 131072)
        self.assertNotIn("131072", subscript)
        # A storage of a symbolic size (a dynamic dim) is not known to hold
        # 131072 elements, where comparing them crashed: the whole storage.
        s0 = sympy.Symbol("s0", integer=True, positive=True)
        offset, subscript = self.view(part, s0)
        self.assertEqual(offset, 0)
        self.assertIn("131072", subscript)
        # Nor a storage that ends at the constant: another part's load, whose
        # mask the segment proves false.
        self.assertEqual(self.view(part, 64 * 2048)[0], 0)
        # A flip along x reads below its constant: 194560 - 2048*x reaches 0.
        flip = lambda y, x, r0_: 194560 - 2048 * x + 327680 * y + r0_  # noqa: E731
        self.assertEqual(self.view(flip, 4 * 160 * 2048)[0], 0)

    def test_equal_loops_share_block_sizes(self):
        # x cut at 64 and 96 of 128: the two loops over 32 share their blocks
        # (y, x and the r of their loop over tile_r); the loop over 64 keeps
        # its own.
        graph = GraphLowering(torch.fx.symbolic_trace(lambda x: x + 1))
        with V.set_graph_handler(graph):
            kernel = HelionKernel(
                {"y": 4, "x": 128, "r0_": 2048},
                features=SIMDKernelFeatures(
                    [], sympy.Integer(4 * 128), sympy.Integer(2048)
                ),
                override_persistent_reduction=False,
            )
            kernel.segment_axis("x", [(0, 64), (64, 96), (96, 128)], loops=True)
            with V.set_kernel_handler(kernel):
                self.assertIsNone(kernel.shared_segment_blocks(64))
                self.assertEqual(
                    kernel.shared_segment_blocks(32),
                    {"y": "block_y0", "x": "block_x0", "r0_": "block_r0"},
                )

    def test_shared_loops_keep_a_block_per_pass(self):
        # A reduction a later pass reads again loops over tile_r once per pass:
        # the loops of the two segments of 32 share a block per pass, block_r0
        # and then block_r0_1, and the loop over 64 keeps its own.
        graph = GraphLowering(torch.fx.symbolic_trace(lambda x: x + 1))
        with V.set_graph_handler(graph):
            kernel = HelionKernel(
                {"y": 4, "x": 128, "r0_": 2048},
                features=SIMDKernelFeatures(
                    [], sympy.Integer(4 * 128), sympy.Integer(2048)
                ),
                override_persistent_reduction=False,
            )
            segments = [(0, 64), (64, 96), (96, 128)]
            kernel.segment_axis("x", segments, loops=True)
            with V.set_kernel_handler(kernel):
                for start, end in segments:
                    with kernel.pointwise_segment(start, end):
                        for index in range(2):
                            kernel.loads.writeline(f"tmp{index} = {index}")
                            kernel.codegen_body()
                        kernel.end_segment_loop(start, end)
                code = IndentedBuffer()
                kernel.codegen_segment_loops(code)
        source = code.getvalue()
        for name in ("block_r0", "block_r0_1"):
            self.assertIn(f"{name} = hl.register_block_size(2048)", source)
            self.assertEqual(source.count(f"block_size={name})"), 2)
        self.assertEqual(source.count("for tile_r in hl.tile(2048):"), 2)


class TestPersistentLoad(TestCase):
    def test_masked_load_through_layout(self):
        # In a persistent reduction a masked load through its buffer's own
        # layout lists the whole row as slice(None), as [tile_x, :] is a
        # SyntaxError in hl.load's index list (HelionKernel.index_list()).
        # Inductor's cat and pad index their inputs through Identity(), e.g.
        # F.pad(x[:32], (0, 0, 0, 32)) reads x at r0_1 + 32*Identity(x0), which
        # matches no layout and reads through a flat view, so this emits such a
        # load directly.
        layout = FixedLayout(torch.device("cuda"), torch.float32, [64, 300], [300, 1])
        graph = GraphLowering(torch.fx.symbolic_trace(lambda x: x + 1))
        graph.name_to_buffer["buf0"] = InputBuffer(name="buf0", layout=layout)
        mask = CSEVariable("mask", ValueRanges.unknown(), torch.bool, ("tile_x",))
        interpreter = SimpleNamespace(current_node=None)
        with V.set_graph_handler(graph), V.set_interpreter_handler(interpreter):
            reduction = SIMDKernelFeatures([], sympy.Integer(64), sympy.Integer(300))
            kernel = HelionKernel(
                {"x": 64, "r0_": 300},
                features=reduction,
                override_persistent_reduction=True,
            )
            with V.set_kernel_handler(kernel):
                kernel.load_masks.append(mask)
                x, r = kernel.symbols["x"], kernel.symbols["r0_"]
                kernel.load("buf0", 300 * x + r)
        self.assertEqual(
            kernel.compute.getvalue(),
            "tmp0 = hl.load(__arg0__, [tile_x, slice(None)],"
            " extra_mask=mask.reshape([tile_x, 1]))\n",
        )

    @z0_axis
    def test_an_index_that_skips_an_axis_has_the_full_rank_for_triton_alone(self):
        # The column sums of x + z.t() over 1025 rows, which Inductor splits
        # into 5 x 205 rows and those into 103 and 102 for a loop over tile_r
        # (with triton.mix_order_reduction, stock_inductor_fusion()). The index
        # of in0 sums the terms of z, r, x and y in this order, so that Helion
        # would put the 1 of reshape([tile_r, 1]) at tile_y's dim
        # (misplaces_a_term()). That of in1 sums r, x, y and z, and stays.
        def column_sums(x, z):
            return (x + z.t()).sum(0)

        args = (
            cuda_tensor(1025, 128, dtype=torch.bfloat16),
            cuda_tensor(128, 1025, dtype=torch.bfloat16),
        )
        for backend, r, y in (
            ("triton", "[1, 1, tile_r, 1]", "[1, tile_y, 1, 1]"),
            ("cute", "[tile_r, 1]", "[tile_y, 1, 1]"),
        ):
            with self.subTest(backend=backend), stock_inductor_fusion():
                sources = helion_sources(column_sums, *args, backend=backend)
                (source,) = [source for source in sources if "in1" in source]
                self.assertIn("for tile_r in hl.tile(103):", source)
                self.assertIn(
                    "hl.load(in0, [tile_z.index.reshape([tile_z, 1, 1, 1])"
                    f" + 128*tile_r.index.reshape({r}) + 13184*tile_x.index"
                    f" + 26240*tile_y.index.reshape({y})]",
                    source,
                )
                self.assertIn(
                    "hl.load(in1, [tile_r.index.reshape([tile_r, 1])"
                    " + 103*tile_x.index + 205*tile_y.index.reshape([tile_y, 1, 1])"
                    " + 1025*tile_z.index.reshape([tile_z, 1, 1, 1])]",
                    source,
                )

    @skipUnlessBackends(["cute"])
    @skipUnlessCuteAvailable("the refused configs are the CuTe backend's")
    def test_masked_load_of_an_in_place_buffer_reads_its_parameter(self):
        # A conv's output y, updated in place under a mask (y[:, :, :8] * 2)
        # beside its amax over rdims of 513: the kernel writes y in place and
        # reads it under tile_x < 8 through the in-place parameter, so it takes
        # y once. Through a view of the mask's bound, y was two parameters,
        #     kernel(in0: torch.Tensor, in_out0: torch.Tensor, out0: ...)
        # and the CuTe backend refused the configs whose lane loops run the
        # reduction (256 threads over 513): "synthetic-lane reduction would
        # reorder a potentially aliasing write".
        def fn(x, w):
            y = torch.nn.functional.conv2d(x, w, padding=1)
            z = y.clone()
            z[:, :, :8] = y[:, :, :8] * 2
            return z, z.float().amax(-1)

        sources = helion_sources(
            fn,
            cuda_tensor(8, 16, 32, 513, dtype=torch.bfloat16),
            cuda_tensor(16, 16, 3, 3, dtype=torch.bfloat16),
        )
        (source,) = [source for source in sources if "torch.amax" in source]
        self.assertIn("def kernel(in_out0: torch.Tensor, out0: torch.Tensor)", source)
        self.assertRegex(
            source, r"hl\.load\(in_out0, \[tile_y, tile_x, slice\(None\)\]"
        )
        kernel = PyCodeCache.load(source).kernel
        y = torch.randn(8, 16, 32, 513).to(torch.bfloat16)
        args = (y.view(128, 32, 513), torch.empty(128, 32))
        with cpu_target():
            bound = cpu_bind(kernel, args)
            lanes = {
                **bound.config_spec.default_config(),
                "num_threads": [0, 0, 256],
                "cute_vector_widths": [1, 1, 1],
                "cute_reduction_reloads": ["register"],
            }
            self.assertIn("_helion_kernel", bound.to_code(helion.Config(**lanes)))

    def test_a_norm_over_a_cat_keeps_one_rdim(self):
        # LayerNorm over cat([a, b], -1), 512 and 256 values: its sums read the
        # whole rdim under the masks of the parts, and so does the pass that writes
        # it. As slices, out0[tile_x, 0:512] and out0[tile_x, 512:768], that pass
        # would have two rdims of its own.
        def norm(a, b, w, v):
            return torch.nn.functional.layer_norm(torch.cat([a, b], -1), (768,), w, v)

        parts = [cuda_tensor(64, size, dtype=torch.bfloat16) for size in (512, 256)]
        args = [*parts, *(cuda_tensor(768, dtype=torch.bfloat16) for _ in range(2))]
        for backend, effort in itertools.product(("cute", "triton"), ("none", "quick")):
            with self.subTest(backend, effort=effort):
                (source,) = helion_sources(
                    norm, *args, backend=backend, autotune_effort=effort
                )
                self.assertIn("out0[tile_x, :] = ", source)
                self.assertNotRegex(source, r"\d+:\d+\]")

        # An RMSNorm of whole rdims whose result is written in swapped halves
        # (RoPE's rotate_half) reads no part in its sum, and keeps the slices.
        def rotated(x):
            y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
            return torch.cat([-y[:, 128:], y[:, :128]], -1)

        (source,) = helion_sources(
            rotated, cuda_tensor(64, 256), autotune_effort="quick"
        )
        for part in ("0:128", "128:256"):
            self.assertIn(f"out0[tile_x, {part}] = ", source)

    def test_short_rdim_is_named_by_an_input(self):
        # A softmax over rdims of 9 (ConvBert's dynamic convolution), its
        # bias read at (r + 9*x) % 54: no factory names an rdim of under 16
        # that is no power of two, hl.zeros([tile_x, 9]).size(1) being 9, so
        # the kernel looped over tile_r in one block of 16, twice,
        #     for tile_r in hl.tile(9):
        #         tmp0 = in0[tile_x, tile_r].to(torch.float32)
        #     ...
        #     for tile_r in hl.tile(9):
        #         tmp31 = in0[tile_x, tile_r].to(torch.float32)
        # reading x from memory again for the normalize pass. Named by the
        # input's full rdim, the reduction is persistent.
        def softmax(x, b):
            y = (x + b.to(torch.bfloat16)).view(-1, 9).float()
            return torch.softmax(y, -1).to(torch.bfloat16)

        args = cuda_tensor(512, 54, dtype=torch.bfloat16), cuda_tensor(54)
        (source,) = helion_sources(softmax, *args)
        self.assertIn("rdim = in0[tile_x, :].size(1)", source)
        self.assertIn("tmp0 = in0[tile_x, :].to(torch.float32)", source)
        self.assertNotIn("tile_r", source)

        # A sum over rdims of 12 needs no name: one block too.
        def total(x):
            return x.view(-1, 12).float().sum(-1)

        (source,) = helion_sources(total, cuda_tensor(512, 48))
        self.assertIn("tmp0 = in0[tile_x, :]", source)
        self.assertNotIn("tile_r", source)

        # No input reads the full rdim, which the flip gathers at 8 - r, and
        # the kernel names it (hl.arange(rdim)): the loop stays.
        def flipped(x):
            return torch.softmax(x.view(-1, 9).flip(-1).float(), -1)

        (source,) = helion_sources(flipped, cuda_tensor(512, 54, dtype=torch.bfloat16))
        self.assertIn("for tile_r in hl.tile(9):", source)

        # A Welford reduction over rdims of 9 keeps its loop, whose mean is the
        # scaled sum's (9 values of 2**126 keep a finite mean there and overflow
        # summed), and so do the runs of 12 of a sum over the first and last
        # dims (rdim_runs()).
        def var_mean(x):
            return torch.var_mean(x.view(-1, 9), -1)

        (source,) = helion_sources(var_mean, cuda_tensor(512, 54))
        self.assertIn("for tile_r in hl.tile(9):", source)

        def runs(x):
            return x.sum([0, 2])

        sources = helion_sources(runs, cuda_tensor(3, 16, 12))
        self.assertTrue(any("for tile_r in hl.tile(12):" in s for s in sources))

        # A BatchNorm's statistics over a channels-last [128, 64, 147, 147]:
        # the split var_mean's last kernel combines 14 partials per channel
        # (welford_combine) as one block, reading them as in0[:, tile_x],
        # rather than a loop over tile_r in hl.tile(14).
        x = cuda_tensor(128, 64, 147, 147, dtype=torch.bfloat16)
        with FAKE_MODE:
            x = x.contiguous(memory_format=torch.channels_last)
        stats = helion_sources(
            lambda x: torch.var_mean(x.float(), (0, 2, 3), correction=0), x
        )
        self.assertEqual(len(stats), 3)
        self.assertIn("tmp0 = in0[:, tile_x]", stats[2])
        self.assertNotIn("tile_r", stats[2])


# A persistent kernel that reads its rdim as 2 runs of a tile of the runs
# (HelionKernel.rdim_runs()): the mean over both runs, each run centered on it,
# and the mean written in place into in1.
RUNS_KERNEL = """\
@helion.kernel(backend="cute", static_shapes=True)
def kernel(in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor) -> None:
    for tile_x, tile_q in hl.tile([8, 2], block_size=[None, 2]):
        tmp0 = in0[tile_x, tile_q, :].to(torch.float32)
        tmp1 = in1[tile_x]
        tmp2 = torch.sum(tmp0, -1)
        tmp3 = torch.sum(tmp2, -1)
        tmp4 = tmp3.reshape([tile_x, 1, 1])
        tmp5 = tmp1.reshape([tile_x, 1, 1])
        out0[tile_x, tile_q, :] = ((tmp0 - tmp4) * tmp5).to(torch.bfloat16)
        in1[tile_x] = tmp3
"""


# The forms of a run's index that the kernel of a cat's parts takes (DenseNet's
# BatchNorm over a cat of channels): a masked load of a part's view at the
# runs' tile, one flat over a part, and rdim from a run's load.
CAT_RUNS_KERNEL = """\
@helion.kernel(backend="cute", static_shapes=True)
def kernel(in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor) -> None:
    for tile_x, tile_q in hl.tile([96, 2], block_size=[None, 2]):
        rdim = in0[tile_x, tile_q, :].size(2)
        tmp0 = tile_x.index < 64
        tmp1 = hl.load(in0, [tile_x, tile_q, slice(None)], extra_mask=tmp0.reshape([tile_x, 1, 1]))
        tmp2 = hl.load(in1, [(-64) + tile_x.index.reshape([tile_x, 1]) + 32*tile_q.index, slice(None)])
        tmp3 = hl.load(in1, [hl.arange(rdim) + 49*tile_x.index.reshape([tile_x, 1, 1]) + 1568*tile_q.index.reshape([tile_q, 1])])
        tmp4 = torch.where(tmp0.reshape([tile_x, 1, 1]), tmp1, tmp2 + tmp3)
        tmp5 = torch.sum(tmp4, -1)
        tmp6 = torch.sum(tmp5, -1)
        out0[tile_x] = tmp6
"""


class TestUnrollRuns(TestCase):
    """unroll_runs(): one value per run instead of a tile of the runs, added
    elementwise before each reduction over the run; None for a kernel it does
    not recognize."""

    def test_one_value_per_run(self):
        source = unroll_runs(RUNS_KERNEL, 2)
        assert source is not None
        lines = [line.strip() for line in source.splitlines()]
        for line in (
            "for tile_x in hl.tile(8):",
            "tmp0_0 = in0[tile_x, 0, :].to(torch.float32)",
            "tmp0_1 = in0[tile_x, 1, :].to(torch.float32)",
            # The sum over each run and the sum over the runs: one sum of the
            # runs' values added elementwise.
            "tmp3 = torch.sum(tmp0_0 + tmp0_1, -1)",
            # Reshapes drop the runs' dim, also of values that are no run's.
            "tmp4 = tmp3.reshape([tile_x, 1])",
            "tmp5 = tmp1.reshape([tile_x, 1])",
            "out0[tile_x, 0, :] = ((tmp0_0 - tmp4) * tmp5).to(torch.bfloat16)",
            "out0[tile_x, 1, :] = ((tmp0_1 - tmp4) * tmp5).to(torch.bfloat16)",
            "in1[tile_x] = tmp3",
        ):
            self.assertIn(line, lines)
        self.assertNotIn("tile_q", source)
        self.assertNotIn("tmp2", source)

    def test_padded_block_of_runs(self):
        # 3 runs in a block of 4, whose lane past the runs the tile masks: the
        # copies are the runs' 3.
        source = unroll_runs(
            RUNS_KERNEL.replace(
                "[8, 2], block_size=[None, 2]", "[8, 3], block_size=[None, 4]"
            ),
            3,
        )
        assert source is not None
        self.assertIn("tmp3 = torch.sum(tmp0_0 + (tmp0_1 + tmp0_2), -1)", source)
        self.assertNotIn("tmp0_3", source)

    def test_run_indices(self):
        source = unroll_runs(CAT_RUNS_KERNEL, 2)
        assert source is not None
        lines = [line.strip() for line in source.splitlines()]
        for line in (
            "rdim = in0[tile_x, 0, :].size(1)",
            "tmp1_1 = hl.load(in0, [tile_x, 1, slice(None)], extra_mask=tmp0.reshape([tile_x, 1]))",
            "tmp2_1 = hl.load(in1, [-64 + tile_x.index.reshape([tile_x]) + 32 * 1, slice(None)])",
            "tmp3_1 = hl.load(in1, [hl.arange(rdim) + 49 * tile_x.index.reshape([tile_x, 1]) + 1568 * 1])",
            "tmp6 = torch.sum(tmp4_0 + tmp4_1, -1)",
        ):
            self.assertIn(line, lines)
        self.assertNotIn("tile_q", source)

    def test_declines(self):
        # Another count of runs than the tile's.
        self.assertIsNone(unroll_runs(RUNS_KERNEL, 3))
        cases = {
            # A block of fewer lanes than runs.
            "block": RUNS_KERNEL.replace(
                "[8, 2], block_size=[None, 2]", "[8, 2], block_size=[None, 1]"
            ),
            # A tiled outer axis.
            "tiled x": RUNS_KERNEL.replace("block_size=[None, 2]", "block_size=[4, 2]"),
            # A reshape that keeps a dim of the runs.
            "reshape": RUNS_KERNEL.replace(
                "tmp4 = tmp3.reshape([tile_x, 1, 1])",
                "tmp4 = tmp0.reshape([tile_x, 2, 16])",
            ),
            # A sum over each run that something but the sum over the runs
            # reads.
            "partial": RUNS_KERNEL.replace(
                "tmp3 = torch.sum(tmp2, -1)", "tmp3 = torch.sum(tmp2 * 2.0, -1)"
            ),
            # Another reduction over each run than a sum: its reduction over
            # the runs would take the runs' values otherwise than added.
            "amax": RUNS_KERNEL.replace(
                "tmp2 = torch.sum(tmp0, -1)\n        tmp3 = torch.sum(tmp2, -1)",
                "tmp2 = torch.amax(tmp0, -1)\n        tmp3 = torch.amax(tmp2, -1)",
            ),
            # A sum over each run read twice, which the first sum over the
            # runs drops.
            "twice": RUNS_KERNEL.replace(
                "tmp4 = tmp3.reshape([tile_x, 1, 1])",
                "tmp4 = torch.sum(tmp2, -1).reshape([tile_x, 1, 1])",
            ),
            # A run's values stored where no index of the run tells them apart.
            "store": RUNS_KERNEL.replace(
                "out0[tile_x, tile_q, :] = ", "out0[tile_x, 0, :] = "
            ),
            # A statement that is no assignment.
            "statement": RUNS_KERNEL.replace(
                "in1[tile_x] = tmp3", "if tmp3:\n            in1[tile_x] = tmp3"
            ),
            # tile_q read as a tile, which a run's index cannot stand for:
            # its begin, and its size in a shape.
            "begin": RUNS_KERNEL.replace(
                "tmp1 = in1[tile_x]", "tmp1 = in1[tile_x] + tile_q.begin"
            ),
            "shape": RUNS_KERNEL.replace(
                "tmp1 = in1[tile_x]",
                "tmp1 = hl.zeros([tile_x, tile_q], dtype=torch.float32)",
            ),
            # A tensor method of an expression of the run's index alone,
            # which the run's number, a Python int, lacks.
            "method": RUNS_KERNEL.replace(
                "tmp1 = in1[tile_x]",
                "tmp1 = in1[tile_x] + tile_q.index.reshape([tile_q, 1]).to(torch.int64)",
            ),
            "method of an expression": RUNS_KERNEL.replace(
                "tmp1 = in1[tile_x]",
                "tmp1 = in1[tile_x] + (784 * tile_q.index).to(torch.int64)",
            ),
            # Dims named by position, which the unrolled kernel numbers one
            # lower past the runs' dim.
            "unsqueeze": RUNS_KERNEL.replace(
                "tmp4 = tmp3.reshape([tile_x, 1, 1])", "tmp4 = tmp3.unsqueeze(1)"
            ),
            "dim": RUNS_KERNEL.replace(
                "tmp2 = torch.sum(tmp0, -1)", "tmp2 = torch.sum(tmp0, 2)"
            ),
            "indexing": RUNS_KERNEL.replace(
                "tmp4 = tmp3.reshape([tile_x, 1, 1])", "tmp4 = tmp3[:, None, None]"
            ),
        }
        for name, source in cases.items():
            with self.subTest(name):
                self.assertNotEqual(source, RUNS_KERNEL)
                self.assertIsNone(unroll_runs(source, 2))

    @skipUnlessCuteAvailable("the kernels are the CuTe backend's")
    def test_an_index_of_half_the_run(self):
        # A BatchNorm's normalized x [4, 32, 7, 7] plus y with each image
        # twice, y read at w + 1568*(q // 2) + 49*c: equal at runs 0 and 1,
        # which broadcast_run_loads() takes for constant along the runs, so
        # the kernel reads its rdim flat, where its runs would unroll.
        def fn(x, y):
            var, mean = torch.var_mean(x, dim=(0, 2, 3), correction=0, keepdim=True)
            return (x - mean) * torch.rsqrt(var + 1e-5) + y.repeat_interleave(2, 0)

        (source,) = helion_sources(
            fn, cuda_tensor(4, 32, 7, 7), cuda_tensor(2, 32, 7, 7)
        )
        self.assertIn("1568*(hl.arange(rdim) // 98)", source)
        self.assertNotIn("tmp0_3", source)

    @skipUnlessCuteAvailable("the kernels are the CuTe backend's")
    def test_two_pointwise_tiles(self):
        # The statistics of x [4, 6, 8, 7, 7] over N, H and W: the kernel of
        # tiles (y, x) unrolls its 4 runs of 49, both tiles kept in the loop.
        def norm(x, w):
            y = x * w.view(1, -1, 1, 1, 1)
            var, mean = torch.var_mean(y, dim=(0, 3, 4), correction=0, keepdim=True)
            return (y - mean) * torch.rsqrt(var + 1e-5)

        args = cuda_tensor(4, 6, 8, 7, 7), cuda_tensor(6)
        (source,) = helion_sources(norm, *args)
        self.assertIn("for tile_y, tile_x in hl.tile([6, 8]):", source)
        self.assertIn("tmp0_3 = in0[tile_y, tile_x, 3, :]", source)

        # w[y] read with the statistics over y and x, as their [tile_y, 1]:
        # a value of fewer dims than tile_q's place in (y, x, q), which the
        # unroll declines, and the rdim is read flat.
        def scaled(x, w):
            var, mean = torch.var_mean(x, dim=(0, 3, 4), correction=0, keepdim=True)
            return (x - mean) * (w.view(1, -1, 1, 1, 1) * torch.rsqrt(var + 1e-5))

        (source,) = helion_sources(scaled, *args)
        self.assertIn("tmp14 = tmp9.reshape([tile_y, 1])", source)
        self.assertIn("2352*(hl.arange(rdim) // 49)", source)
        self.assertNotIn("tile_q", source)


class TestGatherSubscript(TestCase):
    def test_gather_subscript_for_atomic_add(self):
        # An embedding-backward atomic_add into [V, E] at tile_x + E * tmp
        # uses gather_subscript() to keep the trailing tile axis structured so
        # backends can vectorize along E:
        #     hl.atomic_add(out0, [tmp..., tile_x], ...)
        # Without gather_subscript(), store() linearized the address to
        # tile_x.index + E * tmp.reshape([tile_y, 1]), forcing scalar atomics.
        def scatter_2d(idx, grad):
            out = torch.zeros(64, 128, device=grad.device, dtype=grad.dtype)
            return out.index_put((idx,), grad, accumulate=True)

        with config.patch(assert_indirect_indexing=False):
            sources = helion_sources(
                scatter_2d,
                cuda_tensor(256, dtype=torch.int64),
                cuda_tensor(256, 128),
            )
        (atomic_src,) = [s for s in sources if "hl.atomic_add" in s]
        self.assertRegex(atomic_src, r"hl\.atomic_add\(out0, \[tmp\d+, tile_x\],")
        self.assertNotIn("128*tmp", atomic_src)

        # A 1-D indirect atomic_add has no trailing tile axis and stays flat.
        def scatter_1d(idx, grad):
            out = torch.zeros(64, device=grad.device, dtype=grad.dtype)
            return out.index_put((idx,), grad, accumulate=True)

        with config.patch(assert_indirect_indexing=False):
            sources_1d = helion_sources(
                scatter_1d,
                cuda_tensor(256, dtype=torch.int64),
                cuda_tensor(256),
            )
        (atomic_1d,) = [s for s in sources_1d if "hl.atomic_add" in s]
        self.assertRegex(atomic_1d, r"hl\.atomic_add\(out0, \[tmp\d+\],")


@z0_axis
class TestNaturalTilingGrouping(TestCase):
    def test_rotary_with_transposed_output_keeps_both_stores_affine(self):
        # Partial rotary over [128, 16, 256] with a broadcast [128, 1, 32]
        # table, pair-swap on [:64], and a transposed [16, 256, 128] output.
        # Distinct-byte weighting and exact grouping with the 16-byte inner
        # tie-break choose [128, 16, 256] so both outputs stay affine tiles:
        #     for tile_z, tile_y, tile_x in hl.tile([128, 16, 256]):
        #         out0[tile_z, tile_y, tile_x] = ...
        #         out1[tile_z, tile_y, tile_x] = ...
        # Without this, greedy pairwise joining with full-space weights on
        # broadcast loads and repeated index expressions joined (128, 16) first
        # into [2048, 128, 2], scattering out1 and capping tile_x at 2.
        def rotary_transpose(q, k, cos, sin):
            q4 = q.view(128, 16, 256)
            k4 = k.view(128, 16, 256)
            cos2 = (
                cos.unsqueeze(1).unsqueeze(-1).expand(128, 1, 32, 2).reshape(128, 1, 64)
            )
            sin2 = (
                sin.unsqueeze(1).unsqueeze(-1).expand(128, 1, 32, 2).reshape(128, 1, 64)
            )
            q_rot, q_pass = q4[:, :, :64], q4[:, :, 64:]
            k_rot, k_pass = k4[:, :, :64], k4[:, :, 64:]
            q_pair = torch.stack((-q_rot[..., 1::2], q_rot[..., 0::2]), dim=-1).reshape(
                128, 16, 64
            )
            k_pair = torch.stack((-k_rot[..., 1::2], k_rot[..., 0::2]), dim=-1).reshape(
                128, 16, 64
            )
            q_out = torch.cat((q_rot * cos2 + q_pair * sin2, q_pass), dim=-1)
            k_out = torch.cat((k_rot * cos2 + k_pair * sin2, k_pass), dim=-1)
            return q_out, k_out.permute(1, 2, 0).contiguous()

        sources = helion_sources(
            rotary_transpose,
            cuda_tensor(128, 4096, dtype=torch.bfloat16),
            cuda_tensor(128, 4096, dtype=torch.bfloat16),
            cuda_tensor(128, 32, dtype=torch.bfloat16),
            cuda_tensor(128, 32, dtype=torch.bfloat16),
        )
        (rope_src,) = [s for s in sources if "out1[" in s]
        self.assertIn(
            "for tile_z, tile_y, tile_x in hl.tile([128, 16, 256]):", rope_src
        )
        self.assertIn("out0[tile_z, tile_y, tile_x] =", rope_src)
        self.assertIn("out1[tile_z, tile_y, tile_x] =", rope_src)

    def test_innermost_unit_stride_broadcast_stays_affine(self):
        # Channels-last [128, 14, 14, 672] reading a padded [128, 17, 17, 672]
        # slice alongside 1-D per-channel [672] weights: joining the inner
        # (14, 672) pair into 9408 would break the unit-stride [672] loads
        # into scalar `in[tile_x.index % 672]` gathers across every element.
        # Paying full-space cost when joining into the innermost pointwise dim
        # breaks a unit-stride access keeps [1792, 14, 672] so the [672] loads
        # stay affine `in[tile_x]` while the padded input still loads
        # contiguously along `tile_x`.
        def padded_channels_last_affine(padded, w0, w1, w2):
            cropped = padded[:, 1:15, 1:15, :]
            return (cropped * w0 + w1) * w2

        sources = helion_sources(
            padded_channels_last_affine,
            cuda_tensor(128, 17, 17, 672, dtype=torch.bfloat16),
            cuda_tensor(672, dtype=torch.float32),
            cuda_tensor(672, dtype=torch.float32),
            cuda_tensor(672, dtype=torch.float32),
        )
        self.assertEqual(len(sources), 1)
        self.assertIn(
            "for tile_z, tile_y, tile_x in hl.tile([1792, 14, 672]):", sources[0]
        )
        self.assertIn("in1[tile_x]", sources[0])
        self.assertNotIn("% 672", sources[0])


if __name__ == "__main__":
    unittest.main()
