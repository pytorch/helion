"""Tests for the target-agnostic Triton dot subtiling pass."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
import unittest

import pytest
import torch

import helion
from helion._compiler.backend_registry import get_backend
from helion._compiler.device_function import MEMORY_OP_SLOT_OVERRIDE_META
from helion._compiler.device_ir import codegen_memory_op_fact_pairs
from helion._compiler.device_ir import memory_op_slots
from helion._compiler.triton.state import triton_env_state
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cuda_metadata_trace
from helion.autotuner.config_spec import ConfigSpec
from helion.exc import InvalidConfig
import helion.language as hl
from helion.language.matmul_ops import MATMUL_DIM_BLOCK_IDS_META
from helion.language.matmul_ops import MATMUL_FACT_ID_META

if TYPE_CHECKING:
    from helion.runtime.config import EvictionPolicyLiteral
    from helion.runtime.config import IndexingLiteral


def _subtile_cfg(
    *,
    block_sizes: list[int] | None = None,
    dot_subtile_size: int | None = 32,
    num_warps: int = 16,
    indexing: IndexingLiteral | list[IndexingLiteral] = "tensor_descriptor",
    loop_orders: list[list[int]] | None = None,
    reduction_loops: list[int | None] | None = None,
    load_eviction_policies: list[EvictionPolicyLiteral] | None = None,
) -> helion.Config:
    return helion.Config(
        block_sizes=block_sizes if block_sizes is not None else [128],
        num_warps=num_warps,
        num_stages=1,
        indexing=indexing,
        dot_subtile_size=dot_subtile_size,
        loop_orders=loop_orders,
        reduction_loops=reduction_loops,
        load_eviction_policies=load_eviction_policies,
    )


def _assert_all_rdim_args_used(testcase: TestCase, code: str) -> None:
    sig_match = re.search(r"def _helion_\w+\(([^)]+)\):", code)
    testcase.assertIsNotNone(sig_match)
    assert sig_match is not None
    sig = sig_match.group(1)
    body = code[sig_match.end() :]
    for rdim_name in re.findall(r"_RDIM_SIZE_\d+", sig):
        testcase.assertIn(
            rdim_name,
            body,
            f"Unused {rdim_name} leaked into kernel signature",
        )


# ---------------------------------------------------------------------------
# Test Kernels (module-level so Helion inspect.getsource works cleanly)
# ---------------------------------------------------------------------------


@helion.kernel(static_shapes=True)
def _direct_o1_nostore(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    p, c, k = a.shape
    _, _, v = b.shape
    _, m, _ = w.shape
    k = hl.specialize(k)
    c = hl.specialize(c)
    m = hl.specialize(m)
    y = torch.empty([p, m, v], dtype=a.dtype, device=a.device)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32)
        y[ip, :, tile_v] = hl.dot(
            w[ip, :, :], s.to(a.dtype), out_dtype=torch.float32
        ).to(a.dtype)
    return y


@helion.kernel(static_shapes=True)
def _direct_o1_with_store(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    p, c, k = a.shape
    _, _, v = b.shape
    _, m, _ = w.shape
    k = hl.specialize(k)
    c = hl.specialize(c)
    m = hl.specialize(m)
    h = torch.empty([p, k, v], dtype=a.dtype, device=a.device)
    y = torch.empty([p, m, v], dtype=a.dtype, device=a.device)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32).to(a.dtype)
        h[ip, :, tile_v] = s
        y[ip, :, tile_v] = hl.dot(w[ip, :, :], s, out_dtype=torch.float32).to(a.dtype)
    return h, y


@helion.kernel(static_shapes=True)
def _direct_o1_store_after_consumer(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct dot pair where ``h`` is stored AFTER the consumer dot."""
    p, c, k = a.shape
    _, _, v = b.shape
    _, m, _ = w.shape
    k = hl.specialize(k)
    c = hl.specialize(c)
    m = hl.specialize(m)
    y = torch.empty([p, m, v], dtype=a.dtype, device=a.device)
    h = torch.empty([p, k, v], dtype=a.dtype, device=a.device)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32).to(a.dtype)
        y[ip, :, tile_v] = hl.dot(w[ip, :, :], s, out_dtype=torch.float32).to(a.dtype)
        h[ip, :, tile_v] = s
    return h, y


@helion.kernel(static_shapes=True)
def _direct_o2_mlp(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    p, m, c = x.shape
    _, _, k = w1.shape
    _, _, n = w2.shape
    m = hl.specialize(m)
    c = hl.specialize(c)
    k = hl.specialize(k)
    y = torch.empty([p, m, n], dtype=x.dtype, device=x.device)
    bn = hl.register_block_size(n)
    for tile_p, tile_n in hl.tile([p, n], block_size=[1, bn]):
        ip = tile_p.id
        s = hl.dot(x[ip, :, :], w1[ip, :, :], out_dtype=torch.float32)
        y[ip, :, tile_n] = hl.dot(
            torch.relu(s).to(x.dtype), w2[ip, :, tile_n], out_dtype=torch.float32
        ).to(x.dtype)
    return y


@helion.kernel
def _direct_o1_low_precision_consumer(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    """Direct O1 dot pair where consumer_dot has bf16 out_dtype (acc=None)."""
    p, k, d = a.shape
    v = b.shape[2]
    k = hl.specialize(k)
    d = hl.specialize(d)
    y = torch.empty(p, k, v, dtype=a.dtype, device=a.device)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32)
        y[ip, :, tile_v] = hl.dot(w[ip, :, :], s.to(a.dtype), out_dtype=a.dtype)
    return y


@helion.kernel
def _direct_mixed_acc(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    p, k, d = a.shape
    k = hl.specialize(k)
    d = hl.specialize(d)
    v = b.shape[2]
    y = torch.empty(p, k, v, dtype=torch.float32, device=a.device)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32)
        acc = hl.full([k, tile_v], -4096.0, dtype=torch.float32)
        y[ip, :, tile_v] = hl.dot(w[ip, :, :], s.to(a.dtype), acc, out_dtype=a.dtype)
    return y


@helion.kernel
def _direct_o1_default_out_dtype(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    """Direct O1 dot pair where consumer_dot omits out_dtype (fp16 -> fp16)."""
    p, k, d = a.shape
    v = b.shape[2]
    k = hl.specialize(k)
    d = hl.specialize(d)
    y = torch.empty(p, k, v, dtype=a.dtype, device=a.device)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32)
        y[ip, :, tile_v] = hl.dot(w[ip, :, :], s.to(a.dtype))
    return y


@helion.kernel
def _direct_o1_with_3d_dot(
    a: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    p3: torch.Tensor,
    q3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Kernel combining a rewritten 2D dot pair and an untouched 3D hl.dot."""
    p, k, d = a.shape
    v = b.shape[2]
    k = hl.specialize(k)
    d = hl.specialize(d)
    y = torch.empty(p, k, v, dtype=a.dtype, device=a.device)
    z = torch.empty(p, 16, 16, dtype=a.dtype, device=a.device)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32)
        y[ip, :, tile_v] = hl.dot(
            w[ip, :, :], s.to(a.dtype), out_dtype=torch.float32
        ).to(a.dtype)
        z[tile_p, :, :] = hl.dot(
            p3[tile_p, :, :], q3[tile_p, :, :], out_dtype=torch.float32
        ).to(a.dtype)
    return y, z


@helion.kernel
def _direct_o1_host_for_alias(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Host for-loop creates an alias of h -> must NOT pass freshness check."""
    p, k, d = a.shape
    v = b.shape[2]
    k = hl.specialize(k)
    d = hl.specialize(d)
    y = torch.empty(p, k, v, dtype=a.dtype, device=a.device)
    h = torch.empty(p, d, v, dtype=a.dtype, device=a.device)
    bv = hl.register_block_size(v)
    for _ in range(1):
        alias = h.view(p, d, v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32)
        h[ip, :, tile_v] = s.to(a.dtype)
        y[ip, :, tile_v] = hl.dot(
            w[ip, :, :], s.to(a.dtype), out_dtype=torch.float32
        ).to(a.dtype)
    return y, alias


@helion.kernel
def _direct_o1_kwargs_out_alias(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor, out_buf: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``torch.empty(..., **kwargs)`` smuggling ``out=`` -> must reject freshness."""
    p, k, d = a.shape
    v = b.shape[2]
    k = hl.specialize(k)
    d = hl.specialize(d)
    y = torch.empty(p, k, v, dtype=a.dtype, device=a.device)
    kw = {"out": out_buf}
    h = torch.empty(p, d, v, dtype=a.dtype, device=a.device, **kw)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32)
        h[ip, :, tile_v] = s.to(a.dtype)
        y[ip, :, tile_v] = hl.dot(
            w[ip, :, :], s.to(a.dtype), out_dtype=torch.float32
        ).to(a.dtype)
    return y, h


@helion.kernel
def _direct_o1_with_rollable_reduction(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct O1 dot pair with an unrelated rollable reduction whose
    length matches a candidate subtile width (128)."""
    p, k, d = a.shape
    v = b.shape[2]
    k = hl.specialize(k)
    d = hl.specialize(d)
    y = torch.empty(p, k, v, dtype=a.dtype, device=a.device)
    z_out = torch.empty(p, dtype=torch.float32, device=a.device)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        z_out[ip] = z[ip, :].sum()
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32)
        y[ip, :, tile_v] = hl.dot(
            w[ip, :, :], s.to(a.dtype), out_dtype=torch.float32
        ).to(a.dtype)
    return y, z_out


@helion.kernel
def _direct_o1_with_stack_store(
    a: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    template: torch.Tensor,
    dev_ptrs: torch.Tensor,
) -> torch.Tensor:
    """Direct O1 dot pair with a StackTensor store preceding the final output store."""
    p, k, d = a.shape
    v = b.shape[2]
    k = hl.specialize(k)
    d = hl.specialize(d)
    y = torch.empty(p, k, v, dtype=a.dtype, device=a.device)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        stack = hl.stacktensor_like(template, dev_ptrs[0])
        stack[ip, tile_v] = 0.0  # pyrefly: ignore [unsupported-operation]
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32)
        y[ip, :, tile_v] = hl.dot(
            w[ip, :, :], s.to(a.dtype), out_dtype=torch.float32
        ).to(a.dtype)
    return y


@pytest.mark.cpu_only
@onlyBackends(["triton"])
@skipIfTileIR("TileIR does not implement dot subtiling")
@skipIfRefEager("inspects Triton DeviceIR and dot pair facts")
class TestTritonDotSubtilingCPU(TestCase):
    """Target-agnostic codegen and ConfigSpec tests (run without a GPU)."""

    def test_target_agnostic_cuda_render(self):
        with cpu_render_target():
            bk_dir = cpu_bind(
                helion.kernel(_direct_o2_mlp.fn, static_shapes=True),
                (
                    torch.empty(4, 64, 64, dtype=torch.bfloat16),
                    torch.empty(4, 64, 256, dtype=torch.bfloat16),
                    torch.empty(4, 256, 256, dtype=torch.bfloat16),
                ),
            )
            self.assertEqual(bk_dir.env.device.type, "cpu")
            self.assertNotEqual(bk_dir.env.device.type, "xpu")
            facts = triton_env_state(bk_dir.env).dot_pair_facts
            self.assertEqual(len(facts), 1)
            self.assertEqual(facts[0].split_extent, 256)
            self.assertEqual(facts[0].split_axis, 1)

            default_cfg = bk_dir.config_spec.default_config()
            self.assertIsNone(default_cfg.dot_subtile_size)
            self.assertNotIn("dot_subtile_size", default_cfg.config)
            code_unsplit = bk_dir.to_triton_code(default_cfg)
            self.assertEqual(code_unsplit.count("tl.dot("), 2)
            _assert_all_rdim_args_used(self, code_unsplit)

            code_sub32 = bk_dir.to_triton_code(
                helion.Config(block_sizes=[128], dot_subtile_size=32)
            )
            self.assertEqual(code_sub32.count("tl.dot("), 16)
            _assert_all_rdim_args_used(self, code_sub32)

            # Epilogue pieces share one indexing slot but still consume
            # separate store cache modifiers when the dot pass pins slots.
            assert bk_dir.host_function is not None
            with bk_dir.env, bk_dir.host_function:
                graphs = bk_dir.host_function.device_ir.build_codegen_graphs(
                    helion.Config(
                        block_sizes=[128], dot_subtile_size=32, epilogue_subtile=2
                    )
                )
                ir = bk_dir.host_function.device_ir
                self.assertEqual(
                    codegen_memory_op_fact_pairs(graphs, ir.root_ids),
                    ir.config_memory_op_fact_pairs(default_cfg),
                )
            stores = [
                node.meta[MEMORY_OP_SLOT_OVERRIDE_META][0]
                for info in graphs
                for node in info.graph.nodes
                if "epilogue_subtile_group_id" in node.meta
            ]
            self.assertEqual(
                [(s.indexing_index, s.cache_modifier_index) for s in stores],
                [(3, 0), (3, 1)],
            )

    def test_rolled_config_analyzes_subtiled_graph(self):
        with cpu_render_target():
            bk = cpu_bind(
                helion.kernel(_direct_o1_with_rollable_reduction.fn),
                (
                    *(torch.empty(4, 64, 256, dtype=torch.bfloat16) for _ in range(3)),
                    torch.empty(4, 128),
                ),
            )
            assert bk.host_function is not None
            ir = bk.host_function.device_ir
            indexing: list[IndexingLiteral] = [
                "pointer"
            ] * bk.config_spec.indexing.length
            # Slot 5 is the output store; the reserved rolling graph follows it.
            indexing[5] = "tensor_descriptor"
            baseline = _subtile_cfg(
                indexing=indexing, reduction_loops=[32], dot_subtile_size=None
            )
            split = _subtile_cfg(
                indexing=indexing, reduction_loops=[32], dot_subtile_size=64
            )
            with bk.env:
                original = ir.config_codegen_graphs(baseline)
                expected = codegen_memory_op_fact_pairs(original, ir.root_ids)
                graphs = ir.config_codegen_graphs(split)
                self.assertTrue(
                    any(
                        MEMORY_OP_SLOT_OVERRIDE_META in node.meta
                        for info in graphs
                        for node in info.graph.nodes
                    )
                )
                self.assertEqual(
                    codegen_memory_op_fact_pairs(graphs, ir.root_ids), expected
                )
                self.assertEqual(
                    [slot for _, _, slot in memory_op_slots(graphs, ir.root_ids)],
                    [slot for _, _, slot in memory_op_slots(original, ir.root_ids)],
                )
            self.assertEqual(bk._descriptor_memory_ops(split), frozenset({5}))

    def test_explicit_width_limits(self):
        with cpu_render_target():
            bk = cpu_bind(
                helion.kernel(_direct_o2_mlp.fn, static_shapes=True),
                (
                    torch.empty(4, 64, 64, dtype=torch.bfloat16),
                    torch.empty(4, 64, 512, dtype=torch.bfloat16),
                    torch.empty(4, 512, 128, dtype=torch.bfloat16),
                ),
            )
            # Sixteen pieces are legal when requested explicitly, but not 32.
            for width, dots in ((32, 32), (16, 2)):
                code = bk.to_triton_code(
                    helion.Config(block_sizes=[128], dot_subtile_size=width)
                )
                self.assertEqual(code.count("tl.dot("), dots)

    def test_cross_loop_access_stays_unsplit(self):
        def pipeline(a: torch.Tensor, b: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            tmp = torch.empty_like(a)
            out = torch.empty_like(b)
            for i in hl.tile(a.size(0), block_size=1):
                tmp[i.id, :, :] = a[i.id, :, :] + 1
            for j in hl.tile(a.size(0), block_size=1):
                s = hl.dot(tmp[j.id, :, :].T, b[j.id, :, :])
                out[j.id, :, :] = hl.dot(w[j.id, :, :], s.to(a.dtype)).to(a.dtype)
            return out

        with cuda_metadata_trace():
            x = torch.empty(4, 64, 256, dtype=torch.bfloat16)
            bk = cpu_bind(
                helion.kernel(pipeline, static_shapes=True),
                (x, torch.empty_like(x), torch.empty_like(x)),
            )
            assert bk.host_function is not None
            graph = bk.host_function.device_ir.tile_dependency_graph
            assert graph is not None and graph.edges
            self.assertFalse(triton_env_state(bk.env).dot_pair_facts)
            self.assertNotIn(
                "dot_subtile_size",
                {dim.name for dim in bk.config_spec.iter_search_dimensions()},
            )

    def test_config_validation_and_backend_gating(self):
        """Validate dot_subtile_size domain checks across devices and backends."""
        triton_backend = get_backend("triton")
        for dev in (torch.device("cuda"), torch.device("xpu"), torch.device("cpu")):
            spec = ConfigSpec(device=dev, backend=triton_backend)
            self.assertTrue(spec.supports_config_key("dot_subtile_size"))
            self.assertNotIn(
                "dot_subtile_size",
                {dim.name for dim in spec.iter_search_dimensions()},
            )
            for bad_val in (0, -32, 8, 24, 48, True, "32"):
                with self.subTest(dev=dev.type, bad_val=bad_val):
                    with self.assertRaises(InvalidConfig):
                        spec.normalize({"dot_subtile_size": bad_val})
                    fixed: dict[str, object] = {"dot_subtile_size": bad_val}
                    spec.normalize(fixed, _fix_invalid=True)
                    self.assertNotIn("dot_subtile_size", fixed)

            raw_false: dict[str, object] = {"dot_subtile_size": False}
            spec.normalize(raw_false)
            self.assertNotIn("dot_subtile_size", raw_false)

            raw_valid: dict[str, object] = {"dot_subtile_size": 32}
            spec.normalize(raw_valid, _fix_invalid=True)
            self.assertEqual(raw_valid["dot_subtile_size"], 32)

        for other_backend in ("gluon", "tileir", "pallas"):
            other_spec = ConfigSpec(
                device=torch.device("cuda"), backend=get_backend(other_backend)
            )
            self.assertFalse(other_spec.supports_config_key("dot_subtile_size"))
            with self.assertRaises(InvalidConfig):
                other_spec.normalize({"dot_subtile_size": 32})


@onlyBackends(["triton"])
@skipIfTileIR("TileIR does not implement dot subtiling")
@skipIfRefEager("inspects Triton DeviceIR and dot pair facts")
@unittest.skipUnless(
    DEVICE.type in ("cuda", "xpu"), "Requires CUDA or XPU device for Triton execution"
)
class TestTritonDotSubtiling(TestCase):
    def test_direct_o1_and_o2_rewrites_and_accuracy(self):
        p = 8
        cfg = _subtile_cfg()

        # Orientation 1: D=256 (bf16), D=128 (fp16), with and without store
        for d, dtype in ((256, torch.bfloat16), (128, torch.float16)):
            with self.subTest(orient="O1", d=d, dtype=dtype):
                torch.manual_seed(0)
                a = torch.randn(p, 64, d, device=DEVICE, dtype=dtype) * 0.05
                b = torch.randn(p, 64, 256, device=DEVICE, dtype=dtype) * 0.05
                w = torch.randn(p, 64, d, device=DEVICE, dtype=dtype) * 0.05
                ref_s = torch.bmm(a.transpose(1, 2).float(), b.float()).to(dtype)
                ref_y = torch.bmm(w.float(), ref_s.float()).to(dtype)

                bk = _direct_o1_nostore.bind((a, b, w))
                facts = triton_env_state(bk.env).dot_pair_facts
                self.assertEqual(len(facts), 1)
                self.assertEqual(facts[0].split_extent, d)
                self.assertEqual(facts[0].split_axis, 0)
                self.assertFalse(facts[0].is_loop_carried)
                y = bk.compile_config(cfg)(a, b, w)
                torch.testing.assert_close(y, ref_y, atol=2e-2, rtol=2e-2)

                bk_s = _direct_o1_with_store.bind((a, b, w))
                facts_s = triton_env_state(bk_s.env).dot_pair_facts
                self.assertEqual(len(facts_s), 1)
                h_out, y_s = bk_s.compile_config(cfg)(a, b, w)
                torch.testing.assert_close(h_out, ref_s, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(y_s, ref_y, atol=2e-2, rtol=2e-2)

        # Direct O1 where store_node appears AFTER consumer_dot (SSA dominance)
        with self.subTest(orient="O1_store_after_consumer"):
            torch.manual_seed(4)
            a = torch.randn(p, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            b = torch.randn(p, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(p, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            ref_s = torch.bmm(a.transpose(1, 2).float(), b.float()).to(torch.bfloat16)
            ref_y = torch.bmm(w.float(), ref_s.float()).to(torch.bfloat16)
            bk_after = _direct_o1_store_after_consumer.bind((a, b, w))
            facts_after = triton_env_state(bk_after.env).dot_pair_facts
            self.assertEqual(len(facts_after), 1)
            h_after, y_after = bk_after.compile_config(cfg)(a, b, w)
            torch.testing.assert_close(h_after, ref_s, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(y_after, ref_y, atol=2e-2, rtol=2e-2)

        # Orientation 2: MLP-style X @ W1 -> relu -> @ W2 (split_axis=1)
        with self.subTest(orient="O2_mlp"):
            torch.manual_seed(1)
            x = torch.randn(p, 64, 64, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w1 = torch.randn(p, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w2 = torch.randn(p, 256, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            ref_y = torch.bmm(
                torch.relu(torch.bmm(x.float(), w1.float())).to(torch.bfloat16).float(),
                w2.float(),
            ).to(torch.bfloat16)

            bk_m = _direct_o2_mlp.bind((x, w1, w2))
            facts_m = triton_env_state(bk_m.env).dot_pair_facts
            self.assertEqual(len(facts_m), 1)
            self.assertEqual(facts_m[0].split_axis, 1)
            self.assertFalse(facts_m[0].is_loop_carried)
            code = bk_m.to_triton_code(cfg)
            self.assertGreaterEqual(code.count("tl.dot("), 16)
            y_m = bk_m.compile_config(cfg)(x, w1, w2)
            torch.testing.assert_close(y_m, ref_y, atol=2e-2, rtol=2e-2)

    def test_consumer_rounds_before_accumulation(self):
        a = torch.ones((1, 64, 128), device=DEVICE, dtype=torch.float16)
        b = torch.full_like(a, 1 / 64)
        w = torch.full_like(a, 32)
        w[:, :, 0] = 33
        bk = _direct_mixed_acc.bind((a, b, w))
        out = bk.compile_config(_subtile_cfg(indexing="pointer"))(a, b, w)
        # The fp16 product rounds 4097 to 4096 before adding -4096 in fp32.
        torch.testing.assert_close(out, torch.zeros_like(out))
        self.assertFalse(triton_env_state(bk.env).dot_pair_facts)

    def test_consumer_low_precision_out_dtype_and_safety_guards(self):
        cfg = _subtile_cfg()

        with self.subTest("direct_o1_bf16_out_dtype"):
            torch.manual_seed(21)
            a = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            b = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            bk = _direct_o1_low_precision_consumer.bind((a, b, w))
            self.assertEqual(len(triton_env_state(bk.env).dot_pair_facts), 1)
            y = bk.compile_config(cfg)(a, b, w)
            self.assertEqual(y.dtype, torch.bfloat16)
            ref_s = torch.bmm(a.transpose(1, 2).float(), b.float()).to(torch.bfloat16)
            ref_y = torch.bmm(w.float(), ref_s.float()).to(torch.bfloat16)
            torch.testing.assert_close(y, ref_y, atol=2e-2, rtol=2e-2)

        with self.subTest("direct_o1_default_fp16_out_dtype"):
            torch.manual_seed(22)
            a = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.float16) * 0.05
            b = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.float16) * 0.05
            w = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.float16) * 0.05
            bk = _direct_o1_default_out_dtype.bind((a, b, w))
            self.assertEqual(len(triton_env_state(bk.env).dot_pair_facts), 1)
            y = bk.compile_config(cfg)(a, b, w)
            self.assertEqual(y.dtype, torch.float16)
            ref_s = torch.bmm(a.transpose(1, 2).float(), b.float()).to(torch.float16)
            ref_y = torch.bmm(w.float(), ref_s.float()).to(torch.float16)
            torch.testing.assert_close(y, ref_y, atol=2e-2, rtol=2e-2)

        with self.subTest("matmul_facts_preserves_3d_dot"):
            torch.manual_seed(24)
            a = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            b = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            p3 = torch.randn(4, 16, 16, device=DEVICE, dtype=torch.bfloat16) * 0.05
            q3 = torch.randn(4, 16, 16, device=DEVICE, dtype=torch.bfloat16) * 0.05
            bk = _direct_o1_with_3d_dot.bind((a, b, w, p3, q3))
            self.assertEqual(len(triton_env_state(bk.env).dot_pair_facts), 1)
            assert bk.host_function is not None
            seen_ids: set[int] = set()
            saw_3d = False
            for ginfo in bk.host_function.device_ir.graphs:
                for node in ginfo.graph.nodes:
                    if MATMUL_FACT_ID_META in node.meta:
                        fid = node.meta[MATMUL_FACT_ID_META]
                        seen_ids.add(fid)
                        fact = bk.config_spec.matmul_facts[fid]
                        out_ndim = max(fact.lhs_ndim, fact.rhs_ndim)
                        dim_bids = node.meta[MATMUL_DIM_BLOCK_IDS_META]
                        self.assertEqual(len(dim_bids), out_ndim)
                        if out_ndim == 3:
                            saw_3d = True
            self.assertTrue(saw_3d)
            self.assertEqual(seen_ids, set(range(len(bk.config_spec.matmul_facts))))
            y, z = bk.compile_config(cfg)(a, b, w, p3, q3)
            ref_s = torch.bmm(a.transpose(1, 2).float(), b.float()).to(torch.bfloat16)
            ref_y = torch.bmm(w.float(), ref_s.float()).to(torch.bfloat16)
            ref_z = torch.bmm(p3.float(), q3.float()).to(torch.bfloat16)
            torch.testing.assert_close(y, ref_y, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(z, ref_z, atol=2e-2, rtol=2e-2)

        with self.subTest("negative_host_for_alias_and_kwargs_out"):
            a = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            b = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            bk_for = _direct_o1_host_for_alias.bind((a, b, w))
            self.assertEqual(triton_env_state(bk_for.env).dot_pair_facts, [])
            out_buf = torch.empty(4, 256, 256, device=DEVICE, dtype=torch.bfloat16)
            bk_kw = _direct_o1_kwargs_out_alias.bind((a, b, w, out_buf))
            self.assertEqual(triton_env_state(bk_kw.env).dot_pair_facts, [])

    def test_subtile_sizes_preserve_memory_op_slots(self):
        """Changing dot_subtile_size preserves indexing and eviction slots."""
        with self.subTest("direct_o2_multi_granularity_and_noop"):
            torch.manual_seed(31)
            x = torch.randn(4, 64, 64, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w1 = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w2 = torch.randn(4, 256, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            ref_y = torch.bmm(
                torch.relu(torch.bmm(x.float(), w1.float())).to(torch.bfloat16).float(),
                w2.float(),
            ).to(torch.bfloat16)
            bk = _direct_o2_mlp.bind((x, w1, w2))
            for subtile, expected_dots in (
                (64, 8),
                (None, 2),
                (256, 2),
                (128, 4),
                (32, 16),
                (16, 32),
            ):
                cfg = _subtile_cfg(dot_subtile_size=subtile)
                code = bk.to_triton_code(cfg)
                self.assertEqual(code.count("tl.dot("), expected_dots)
                _assert_all_rdim_args_used(self, code)
                if subtile in (None, 32, 64, 128):
                    y = bk.compile_config(cfg)(x, w1, w2)
                    torch.testing.assert_close(y, ref_y, atol=2e-2, rtol=2e-2)

        with self.subTest("rollable_reduction_and_stack_store_isolation"):
            torch.manual_seed(41)
            a = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            b = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            z = torch.randn(4, 128, device=DEVICE, dtype=torch.float32)
            bk_red = _direct_o1_with_rollable_reduction.bind((a, b, w, z))
            # Reachable-graph traversal must register exactly 1 dot pair candidate
            # (ignoring ReductionLoopGraphInfo bookkeeping copies).
            self.assertEqual(len(triton_env_state(bk_red.env).dot_pair_facts), 1)
            ref_s = torch.bmm(a.transpose(1, 2).float(), b.float()).to(torch.bfloat16)
            ref_y = torch.bmm(w.float(), ref_s.float()).to(torch.bfloat16)
            ref_z = z.sum(dim=-1)
            n_idx = bk_red.config_spec.indexing.length
            per_op_idx: list[IndexingLiteral] = ["pointer"] * (n_idx - 1)
            per_op_idx.append("tensor_descriptor")
            assert bk_red.host_function is not None
            pairs_by_subtile: dict[int | None, list[object]] = {}
            for subtile in (None, 32, 128):
                cfg_red = _subtile_cfg(
                    dot_subtile_size=subtile,
                    indexing=per_op_idx,
                    reduction_loops=[32],
                )
                with bk_red.env:
                    pairs_by_subtile[subtile] = list(
                        bk_red.host_function.device_ir.config_memory_op_fact_pairs(
                            cfg_red
                        )
                    )
                y, z_out = bk_red.compile_config(cfg_red)(a, b, w, z)
                torch.testing.assert_close(y, ref_y, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(z_out, ref_z, atol=1e-3, rtol=1e-3)
            self.assertEqual(pairs_by_subtile[32], pairs_by_subtile[None])
            self.assertEqual(pairs_by_subtile[128], pairs_by_subtile[None])

            buf = torch.ones(4, 256, device=DEVICE, dtype=torch.float32)
            dev_ptrs = torch.tensor([buf.data_ptr()], dtype=torch.uint64, device=DEVICE)
            bk_stack = _direct_o1_with_stack_store.bind((a, b, w, buf, dev_ptrs))
            n_sidx = bk_stack.config_spec.indexing.length
            s_idx_list: list[IndexingLiteral] = ["pointer"] * (n_sidx - 1)
            s_idx_list.append("tensor_descriptor")
            cfg_stack = _subtile_cfg(dot_subtile_size=32, indexing=s_idx_list)
            y_st = bk_stack.compile_config(cfg_stack)(a, b, w, buf, dev_ptrs)
            torch.testing.assert_close(y_st, ref_y, atol=2e-2, rtol=2e-2)
            self.assertEqual(buf.abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
