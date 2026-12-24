from __future__ import annotations

import re
import unittest
from unittest import mock

import pytest
import torch

from helion.runtime.settings import _get_backend

if _get_backend() != "triton":
    raise unittest.SkipTest("the gluon tests run in the triton lane")

import triton
from triton.runtime.jit import JITFunction

import helion
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessGluon
from helion._testing.triton_codegen import GLUON_RING_CONFIG as RING
import helion.language as hl
from helion.runtime.triton import prefetch_code
from helion.runtime.triton import tma_cache_policy
from helion.runtime.triton.stage_hooks import install
from helion.runtime.triton.stage_hooks import stage_passes

_LOGGER = "helion.runtime.triton.tma_cache_policy"
_TILE = (
    "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
    " [%r1], [{map}, {{%r2, %r3}}], [%r4]"
)
# The orders Triton 3.8 writes: a CTA group or load mode ahead of the spaces.
_MULTICAST = (
    "cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global"
    ".mbarrier::complete_tx::bytes.multicast::cluster"
    " [%r1], [{map}, {{%r2, %r3, %r5}}], [%r4], %rs1"
)
_GATHER4 = (
    "cp.async.bulk.tensor.2d.tile::gather4.shared::cta.global"
    ".mbarrier::complete_tx::bytes [%r1], [{map}, {{%r2, %r3, %r5, %r6, %r7}}], [%r4]"
)
_STORE = (
    "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [{map}, {{%r2, %r3}}], [%r1]"
)
# A copy form the pass does not know (a qualifier it has not seen).
_UNKNOWN = (
    "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.foo::bar"
    " [%r1], [{map}, {{%r2, %r3}}], [%r4]"
)


def _ptx(copies: list[str], marker: str | None) -> str:
    """A kernel of three tensor-map parameters (each one's address in a register:
    %rd5 from k_param_0 through ``cvta.param``, %rd6 / %rd7 from k_param_2 /
    k_param_3 directly), its copies, and the marker's comment if any."""
    body = "".join(f"\t@%p1 {copy};\n" for copy in copies)
    mark = f"\tmov.u32 %r9, 0; // {marker}\n" if marker else ""
    return (
        ".version 8.7\n.target sm_100a\n.address_size 64\n"
        ".visible .entry k(\n"
        "\t.param .align 64 .b8 k_param_0[128],\n\t.param .u32 k_param_1,\n"
        "\t.param .align 64 .b8 k_param_2[128],\n"
        "\t.param .align 64 .b8 k_param_3[128]\n)\n{\n"
        f"{mark}"
        "\tmov.b64 %rd4, k_param_0;\n\tcvta.param.u64 %rd5, %rd4;\n"
        "\tmov.b64 %rd6, k_param_2;\n\tmov.u64 %rd7, k_param_3;\n"
        f"{body}\tret;\n}}\n"
    )


def _hinted(copy: str, policy: str) -> str:
    op, operands = copy.split(" ", 1)
    return (
        f"\t{{ .reg .b64 %hl2pol; createpolicy.fractional.L2::{policy}.b64 %hl2pol, "
        f"1.0; @%p1 {op}.L2::cache_hint {operands}, %hl2pol; }}\n"
    )


def _marker(sites: str, descriptors: int = 3) -> str:
    return f"helion_tma_cache_policy n={descriptors} {sites}"


@helion.kernel(static_shapes=True, backend="gluon")
def mm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def mm_streamed_y(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``mm`` whose ``y`` tiles, read once, evict first."""
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            w = hl.load(y, [tile_k, tile_n], eviction_policy="evict_first")
            acc = hl.dot(x[tile_m, tile_k], w, acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def two_dots_disagreeing(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Two products of one loop reading ``y`` through one descriptor, its loads
    resolving to different policies."""
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        twice = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            w = hl.load(y, [tile_k, tile_n], eviction_policy="evict_first")
            acc = hl.dot(x[tile_m, tile_k], w, acc=acc)
            twice = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=twice)
        out[tile_m, tile_n] = acc + 2 * twice
    return out


def _compiled(
    kernel: object, args: tuple[torch.Tensor, ...], **config: object
) -> tuple[str, str, torch.Tensor]:
    """The generated code of ``kernel`` for ``args`` under ``config``, its PTX
    and its output."""
    bound = kernel.bind(args)  # pyrefly: ignore [missing-attribute]
    config_ = helion.Config(**config)
    code = bound.to_triton_code(config_)
    fn = bound.compile_config(config_)
    out = fn(*args)
    jit = fn.__globals__[f"_helion_{kernel.name}"]  # pyrefly: ignore [missing-attribute]
    assert isinstance(jit, JITFunction)
    (compiled,) = jit.device_caches[args[0].device.index][0].values()
    return code, compiled.asm["ptx"], out


def _pass_name(module: object) -> str:
    return module.__name__.rsplit(".", 1)[1]  # pyrefly: ignore [missing-attribute]


def _stage_order(hook: object) -> list[str]:
    """The order in which a compilation's PTX stage under ``hook`` runs: Triton's
    own, then the passes' (by module name)."""
    order: list[str] = []
    stages = {
        "ptx": lambda src, metadata: order.append("ptx") or src,
        "cubin": lambda src, metadata: src,
    }
    hook(None, stages, None, None, None)  # pyrefly: ignore [not-callable]
    with (
        mock.patch.object(
            prefetch_code,
            "prefetch_code_ptx",
            side_effect=lambda ptx: order.append("prefetch_code") or ptx,
        ),
        mock.patch.object(
            tma_cache_policy,
            "tma_cache_policy_ptx",
            side_effect=lambda ptx: order.append("tma_cache_policy") or ptx,
        ),
    ):
        stages["ptx"]("", {})
    return order


class TestTmaCachePolicy(TestCase):
    @pytest.mark.cpu_only
    def test_marked_copies_take_their_policy(self) -> None:
        """A copy of a descriptor whose sites all resolve to a policy takes it as
        ``tl.load`` does (tile, multicast and gather forms in Triton's orders,
        the policy operand last); a descriptor without a policy, a store, a form
        the pass does not know, a copy outside the entry (its registers are its
        own) and an unmarked kernel stay as they are; the marker goes."""
        first = _TILE.format(map="%rd5")  # k_param_0, through cvta.param
        last = _MULTICAST.format(map="%rd6")  # k_param_2
        gather = _GATHER4.format(map="%rd5")
        plain = _TILE.format(map="%rd7")  # k_param_3: no policy
        kept = [plain, _STORE.format(map="%rd5"), _UNKNOWN.format(map="%rd5")]
        helper = (
            ".func f(.param .b64 f_param_0)\n{\n\tld.param.u64 %rd5, [f_param_0];\n"
            f"\t@%p1 {first};\n\tret;\n}}\n"
        )
        marker = _marker("0:a:evict_first 1:b:evict_last 0:a:evict_first 2:c:-")
        tma_cache_policy._warn.cache_clear()
        with self.assertLogs(_LOGGER, "WARNING") as said:
            out = tma_cache_policy.tma_cache_policy_ptx(
                _ptx([first, last, gather, *kept], marker) + helper
            )
        warning = (
            f"WARNING:{_LOGGER}:TMA cache policy of k: a TMA copy of a form this "
            "pass does not know, or outside the entry; the copies stay unhinted"
        )
        self.assertEqual(said.output, [warning])
        expected = _ptx(kept, None).replace(
            f"\t@%p1 {plain};\n",
            _hinted(first, "evict_first")
            + _hinted(last, "evict_last")
            + _hinted(gather, "evict_first")
            + f"\t@%p1 {plain};\n",
        )
        self.assertEqual(out, expected + helper)
        # Unmarked PTX is unchanged.
        unmarked = _ptx([first, last], None)
        self.assertEqual(tma_cache_policy.tma_cache_policy_ptx(unmarked), unmarked)

    @pytest.mark.cpu_only
    def test_widened_map_address(self) -> None:
        """Trace the 32-bit move and widening emitted by Triton 3.9 on
        Blackwell. Ignore commented instructions and refuse ambiguous maps."""
        copy = _TILE.format(map="%rd5")
        old = "mov.b64 %rd4, k_param_0;"
        widened = (
            "mov.b32 %r12, k_param_0; // mov.b32 %r12, k_param_2;\n"
            "\t/* ignored } .entry other()\n\tmov.b32 %r12, k_param_3;\n"
            f"\t@%p1 {copy};\n"
            "\t*/\n"
            "\tcvt.u64.u32 %rd4, %r12;"
        )
        code = _ptx([copy], _marker("0:x:evict_first")).replace(old, widened)
        tma_cache_policy._warn.cache_clear()
        with self.assertNoLogs(_LOGGER, "WARNING"):
            actual = tma_cache_policy.tma_cache_policy_ptx(code)
        # Add the example in the comment after hinting the real copy.
        expected = (
            _ptx([copy], None)
            .replace(f"\t@%p1 {copy};\n", _hinted(copy, "evict_first"))
            .replace(old, widened)
        )
        self.assertEqual(actual, expected)
        # A sample with no semicolon must not consume the copy after it.
        sample = f"/* Example:\n\t@%p1 {copy}\n*/\n"
        prefix = "\tmov.u64 %rd7, k_param_3;\n"
        with self.assertNoLogs(_LOGGER, "WARNING"):
            actual = tma_cache_policy.tma_cache_policy_ptx(
                code.replace(prefix, prefix + sample)
            )
        self.assertEqual(actual, expected.replace(prefix, prefix + sample))
        for ambiguous in (
            code.replace("cvt.u64.u32", "mov.b32 %r12, 0;\n\tcvt.u64.u32"),
            code.replace("cvta.param", "mov.b64 %rd4, 0;\n\tcvta.param"),
            code.replace("cvt.u64.u32", "cvt.s64.s32"),
        ):
            tma_cache_policy._warn.cache_clear()
            with self.assertLogs(_LOGGER, "WARNING") as said:
                actual = tma_cache_policy.tma_cache_policy_ptx(ambiguous)
            self.assertIn("no descriptor parameter it can trace", "".join(said.output))
            self.assertNotIn("cache_hint", actual)

    @pytest.mark.cpu_only
    def test_unmatched_marker_leaves_copies_unhinted(self) -> None:
        """A marker whose descriptor count is not the entry's tensor-map
        parameters', a descriptor whose sites disagree, and a tensor map in a
        register written twice leave those copies unhinted, with a warning."""
        copies = [_TILE.format(map="%rd5"), _TILE.format(map="%rd6")]
        cases = (
            (_marker("0:a:evict_first", descriptors=2), copies, "the marker counts 2"),
            (
                _marker("0:a:evict_first 0:a:- 1:b:evict_first"),
                copies[:1],
                "the TMA loads of a resolve to different policies",
            ),
            (
                _marker("1:b:evict_first"),
                [*copies[1:], "mov.b64 %rd6, %rd4"],
                "a TMA copy's tensor map is no descriptor parameter it can trace",
            ),
        )
        for marker, body, message in cases:
            with self.subTest(message=message):
                tma_cache_policy._warn.cache_clear()
                with self.assertLogs(_LOGGER, "WARNING") as said:
                    out = tma_cache_policy.tma_cache_policy_ptx(_ptx(body, marker))
                self.assertIn(message, "".join(said.output))
                self.assertNotIn("helion_tma_cache_policy", out)
                self.assertNotIn("cache_hint", out)
        # The disagreeing descriptor's copies stay unhinted, the other's do not.
        out = tma_cache_policy.tma_cache_policy_ptx(_ptx(copies, cases[1][0]))
        self.assertIn(f"\t@%p1 {copies[0]};\n", out)
        self.assertIn(_hinted(copies[1], "evict_first"), out)

    @pytest.mark.cpu_only
    def test_hook_chains_with_prefetch_code(self) -> None:
        """Either pass installed first, the stage hook keeps the other: the cache
        key carries both passes' source hashes in install order, the PTX stage
        runs both in that order, and a reload of either installs nothing."""
        for order in (
            (prefetch_code, tma_cache_policy),
            (tma_cache_policy, prefetch_code),
        ):
            with (
                self.subTest(first=order[0].__name__),
                mock.patch.object(
                    triton.knobs.runtime, "add_stages_inspection_hook", None
                ),
            ):
                for module in (*order, *order):
                    install(module.__name__, module._KEY, module._wrap_stages)
                hook = triton.knobs.runtime.add_stages_inspection_hook
                self.assertEqual(
                    stage_passes(hook), tuple(module.__name__ for module in order)
                )
                key, digest = hook()
                self.assertEqual(key, order[0]._KEY + order[1]._KEY)
                self.assertEqual(digest, order[0]._KEY + order[1]._KEY)
                self.assertEqual(_stage_order(hook), ["ptx", *map(_pass_name, order)])

    @skipIfRefEager("checks generated code")
    @skipUnlessGluon()
    def test_ring_loads_take_their_resolved_policy(self) -> None:
        """A ring load's TMA copies take its eviction policy, from ``hl.load`` or
        its ``load_eviction_policies`` slot alike, and compute what the unhinted
        kernel does; a descriptor whose loads disagree stays unhinted."""
        x = torch.randn([256, 512], device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn([512, 128], device=DEVICE, dtype=torch.bfloat16)
        config = {
            "block_sizes": [128, 64, 64],
            "range_warp_specializes": [None, True],
            **RING,
        }
        code, ptx, expected = _compiled(mm, (x, y), **config)
        self.assertNotIn("helion_tma_cache_policy", code)
        self.assertNotIn("cache_hint", ptx)
        hint = "createpolicy.fractional.L2::evict_first.b64 %hl2pol, 1.0; @%p"
        for kernel, slots in (
            (mm_streamed_y, {}),
            (mm, {"load_eviction_policies": ["", "first"]}),
        ):
            with self.subTest(kernel=kernel.name, **slots):
                code, ptx, out = _compiled(kernel, (x, y), **config, **slots)
                # Each TMA load site: its descriptor's place among the kernel's
                # three (x's, y's, out's) and its policy.
                (marker,) = re.findall(r"helion_tma_cache_policy n=3 ([^']*)'", code)
                self.assertCountEqual(
                    re.sub(r"\d:", "", marker).split(),
                    ["x_ring_desc:-", "y_ring_desc:evict_first"],
                )
                # y's copy alone, once per ring load site.
                self.assertEqual(ptx.count("L2::cache_hint ["), 1)
                self.assertIn(hint, ptx)
                self.assertNotIn("helion_tma_cache_policy", ptx)
                self.assertTrue(torch.equal(out, expected))
        tma_cache_policy._warn.cache_clear()
        with self.assertLogs(_LOGGER, "WARNING") as said:
            code, ptx, out = _compiled(
                two_dots_disagreeing, (x, y), **RING, block_sizes=[128, 64, 64]
            )
        (index,) = set(re.findall(r"(\d):y_ring_desc:evict_first", code))
        self.assertIn(f"{index}:y_ring_desc:-", code)
        self.assertIn("resolve to different policies", "".join(said.output))
        self.assertNotIn("cache_hint", ptx)
        expected = 3 * (x.float() @ y.float())
        torch.testing.assert_close(out, expected, atol=1e-1, rtol=1e-2)


if __name__ == "__main__":
    unittest.main()
